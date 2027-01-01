"""The voice-agent daemon: runs every call, and serves the control socket.

The daemon loads the speech models once, and keeps the models for every
call. Clients connect to the control socket in `paths.SOCKET_PATH`, and
speak the protocol that docs/protocol.md describes. Everything on the socket
is asyncio: one reader coroutine per connection, one task per request, and
one writer task per connection that drains an outbox queue, so nothing
blocks and nothing polls.

Run `voice-agent daemon` to start the daemon by hand.
"""

import argparse
import asyncio
import contextlib
import errno
import faulthandler
import functools
import json
import logging
import os
import secrets
import shutil
import signal
import stat
import sys
from datetime import datetime, timezone

import anthropic

from .call import Call, CallResources, CallStart
from .config import sip_settings_load
from .conversation import DEFAULT_MODEL, MODELS
from .events import EventBus
from .line import line_scheme_check
from .paths import (CALL_ID, CALL_LOG_NAME, CALLS_PATH, SOCKET_PATH,
                    call_log_path)
from .connection import ClientConnection
from .pjsip_endpoint import PjsipEndpoint
from .search import CallSearch
from .private_fact import PrivateFacts
from .settings import (AudioSettings, CallSettings, ErrorCode, RequestError,
                       brief_create)
from .speech import DEFAULT_VOICE, SpeechEngine
from .summary import call_summary
from .validation import summary_check
from .verdict import VerdictError, verdict_create

LOG = logging.getLogger("voice_agent.daemon")

# A daemon that takes longer than this to shut down prints where every
# thread is and exits. A thread stuck in the audio driver ignores signals.
SHUTDOWN_LIMIT_S = 10

# The start of the name that the folder of a deleted call takes until the
# folder is erased.
_TRASH_PREFIX = ".deleting-"

def _calls_folder_open(calls_path) -> int:
    """Open the folder of the calls, refusing a symlink in its place, and
    return the descriptor. Paths relative to the descriptor cannot be
    redirected by a change to the path of the folder."""
    return os.open(calls_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _trash_erase(calls_path, name: str) -> None:
    """Erase a trash folder of the calls folder, without following any
    symlink inside the trash folder."""
    folder = _calls_folder_open(calls_path)
    try:
        # A symlink in place of the folder of a call is removed, and the
        # target stays. `rmtree` refuses a symlink, so a symlink that
        # replaces a folder after this check cannot steer the erase.
        mode = os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            os.unlink(name, dir_fd=folder)
        else:
            shutil.rmtree(name, dir_fd=folder)
    finally:
        os.close(folder)


def _recording_read(calls_path, call_id: str, name: str) -> bytes | None:
    """Return a file in the folder of a call, or None when the file does not
    exist.

    Each step opens the next name relative to the descriptor of the folder
    before, and refuses a symlink, so that no change to the folders during
    the read can lead to a file outside the folder of the call.
    """
    descriptors = []
    try:
        descriptors.append(_calls_folder_open(calls_path))
        descriptors.append(os.open(
            call_id, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=descriptors[-1]))
        # Without O_NONBLOCK, opening a named pipe would wait for a writer.
        descriptors.append(os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=descriptors[-1]))
        if not stat.S_ISREG(os.fstat(descriptors[-1]).st_mode):
            return None
        with os.fdopen(descriptors.pop(), "rb") as file:
            return file.read()
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR):
            LOG.warning("Refusing the recording %s of call %s, %s", name,
                        call_id, error)
        return None
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


class CallRegistry:
    """Every call of the daemon: the running calls, and the logs of ended
    calls.

    The registry checks a `call.start` request, and runs each call as a
    task.
    """

    def __init__(self, resources: CallResources,
                 is_notified: bool = False) -> None:
        self._resources = resources
        self._is_notified = is_notified
        self._search = CallSearch(resources.calls_path)
        self._calls: dict[str, Call] = {}
        self._tasks: set[asyncio.Task] = set()
        # The task that gets the verdict on each call, from the start of the
        # call until the verdict is in the call log.
        self._verdicts: dict[str, asyncio.Task] = {}
        # A queue for each connection that follows every call, which gets
        # each call as the call joins the registry.
        self._start_queues: set[asyncio.Queue] = set()

    def start(self, request: dict, by: str,
              fact_values: dict[str, str] | None = None) -> Call:
        """Check a `call.start` request, whose `params` match the schema, and
        return the call, not yet opened. `fact_values` holds the values of the
        private facts that the brief names."""
        to = request["to"]
        line_scheme_check(to, self._resources.sip)
        settings = CallSettings(audio=AudioSettings(**request.get("audio", {})),
                                debug=request.get("debug", False))
        if settings.audio.input_mode != "agent":
            raise RequestError("audio.input_mode must be agent at the start "
                               "of a call, listen in with audio.open")
        if not settings.audio.is_agent_speaking:
            raise RequestError("audio.output_mode must be agent at the start "
                               "of a call")
        return Call(self._call_id_create(),
                    CallStart(to, brief_create(request["brief"]), settings,
                              by, PrivateFacts(fact_values)),
                    self._resources)

    async def run(self, call: Call) -> None:
        """Open the call, and run the call in a task of the registry.

        A line that cannot open raises before the call joins the registry.
        """
        stack = contextlib.AsyncExitStack()
        await stack.enter_async_context(call)
        self._calls[call.call_id] = call
        for queue in self._start_queues:
            queue.put_nowait(("start", call))
        task = asyncio.create_task(self._call_run(call, stack))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if self._is_notified:
            watcher = asyncio.create_task(self._assist_notify(call))
            self._tasks.add(watcher)
            watcher.add_done_callback(self._tasks.discard)
        verdict = asyncio.create_task(
            self._verdict_add(call.call_id, call.closed, call.events))
        self._verdicts[call.call_id] = verdict
        # The callback passes the task as the default of `pop`, for a call
        # that `delete` has already removed from `_verdicts`.
        verdict.add_done_callback(
            functools.partial(self._verdicts.pop, call.call_id))

    async def _verdict_add(self, call_id: str, closed: asyncio.Event,
                           events: EventBus) -> None:
        """Add the `call.verdict` event to the log of a call, once the call
        has closed.

        Because the line, the recordings, and every subscription end before
        Claude gets the request, nobody waits for Claude. The parameters leave
        out the call itself, which holds the audio of the whole call in
        memory.
        """
        await closed.wait()
        try:
            verdict = await verdict_create(
                self._resources.client, self._resources.model, events.backlog)
        except (anthropic.APIError, TimeoutError, VerdictError) as error:
            LOG.warning("Leaving call %s without a verdict, %r", call_id,
                        error)
            return
        # The call closed the log, and the event opens the log again.
        with events:
            events.publish("call.verdict", **verdict)

    async def verdict_wait(self, call_id: str, timeout_s: float) -> None:
        """Return once the log of an ended call holds the verdict, when the
        call does not get a verdict, or when `timeout_s` passes."""
        if call_id in self._verdicts:
            await asyncio.wait({self._verdicts[call_id]}, timeout=timeout_s)

    @staticmethod
    async def _assist_notify(call: Call) -> None:
        """Post a macOS notification for each assist request of a call, so
        that the user notices the request with no client attached."""
        queue = call.events.subscribe(call.events.seq)
        try:
            while True:
                event = await queue.get()
                if event["type"] == "call.state" \
                        and event["state"] == "ended":
                    return
                if event["type"] == "assist.request":
                    await _notification_post(
                        f"Voice agent: help requested ({event['mode']})",
                        event["reason"] or f"call {call.call_id}")
        finally:
            call.events.unsubscribe(queue)

    async def _call_run(self, call: Call,
                        stack: contextlib.AsyncExitStack) -> None:
        try:
            await call.run()
        except Exception as error:  # pylint: disable=broad-exception-caught
            # One failed call must not take the daemon or the other calls
            # down, so the failure ends this call only.
            LOG.exception("Stopping call %s, the call failed", call.call_id)
            call.stop("daemon", "daemon.error", repr(error))
        finally:
            try:
                await stack.aclose()
            finally:
                del self._calls[call.call_id]

    def _call_id_create(self) -> str:
        call_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        # Two calls that start in the same second get a counter.
        base, count = call_id, 1
        while call_id in self._calls \
                or (self._resources.calls_path / call_id).exists():
            count += 1
            call_id = f"{base}-{count}"
        return call_id

    def starts_subscribe(self) -> tuple[asyncio.Queue, list[Call]]:
        """Return a queue of the changes to the calls from now on, and the
        calls that run now.

        The queue gets ("start", call) for each call that starts, and
        ("deleted", call_id) for each call that the user deletes.
        """
        queue: asyncio.Queue = asyncio.Queue()
        self._start_queues.add(queue)
        return queue, list(self._calls.values())

    @property
    def calls_path(self):
        """The folder of the call logs and the recordings."""
        return self._resources.calls_path

    def starts_unsubscribe(self, queue: asyncio.Queue) -> None:
        """Stop putting new calls on a queue from `starts_subscribe`."""
        self._start_queues.discard(queue)

    def delete(self, call_id: str) -> str | None:
        """Move the folder of an ended call out of sight, and return the
        name that the folder takes, or None when no folder exists.

        Erase the trash folder with `trash_erase`. The steps below run
        without a pause in the event loop, so no task of the daemon can
        start, open, or subscribe to the call between the check and the
        moves. See the numbered steps.
        """
        # 1. Only a call ID of the form that the daemon creates names a
        # folder, so no part of the request becomes a path, such as "../x".
        if not CALL_ID.fullmatch(call_id):
            raise RequestError("call_id must be a call ID")
        if call_id in self._calls:
            raise RequestError(f'call "{call_id}" is running, stop the call '
                               "first", ErrorCode.CALL_RUNNING)
        # 2. A verdict that arrives later would create the folder again.
        if call_id in self._verdicts:
            self._verdicts.pop(call_id).cancel()
        # 3. One rename, relative to the descriptor of the calls folder,
        # takes the whole folder of the call out of sight. A rename moves the
        # name itself and never follows a symlink, so a symlink in place of
        # the folder moves, and the target of the symlink stays.
        trash = f"{_TRASH_PREFIX}{call_id}-{secrets.token_hex(8)}"
        folder = _calls_folder_open(self._resources.calls_path)
        try:
            os.rename(call_id, trash, src_dir_fd=folder, dst_dir_fd=folder)
        except FileNotFoundError:
            return None
        finally:
            os.close(folder)
        # 4. The search and each client that follows every call drop the
        # call.
        self._search.forget(call_id)
        for queue in self._start_queues:
            queue.put_nowait(("deleted", call_id))
        return trash

    async def trash_erase(self, trash: str) -> None:
        """Erase a folder that `delete` moved, on a thread."""
        await asyncio.to_thread(_trash_erase, self._resources.calls_path,
                                trash)

    async def trash_erase_left(self) -> None:
        """Erase the folders that a daemon left when the daemon stopped in
        the middle of a deletion."""
        for path in self._resources.calls_path.glob(f"{_TRASH_PREFIX}*"):
            await self.trash_erase(path.name)

    @property
    def running_count(self) -> int:
        """How many calls run."""
        return len(self._calls)

    def running(self, call_id: str) -> Call:
        """Return a running call. An ended or unknown call raises."""
        if call_id in self._calls:
            return self._calls[call_id]
        if self.log_path(call_id).exists():
            raise RequestError(f'call "{call_id}" has ended',
                               ErrorCode.CALL_ENDED)
        raise RequestError(f'unknown call "{call_id}"', ErrorCode.UNKNOWN_CALL)

    def log_path(self, call_id: str):
        """Return the path of the log of a call."""
        return call_log_path(self._resources.calls_path, call_id)

    def find(self, call_id: str) -> Call | None:
        """Return the running call, None for an ended call, or raise for an
        unknown call."""
        if call_id in self._calls:
            return self._calls[call_id]
        if self.log_path(call_id).exists():
            return None
        raise RequestError(f'unknown call "{call_id}"', ErrorCode.UNKNOWN_CALL)

    def events(self, call_id: str) -> list[dict]:
        """Return the logged events of a call, or raise for an unknown
        call."""
        call = self.find(call_id)
        return self._log_read(call_id) if call is None else call.events.backlog

    def get(self, call_id: str) -> tuple[dict, list[dict]]:
        """Return the `call.list` entry of a call, and the logged events of
        the call."""
        call = self.find(call_id)
        if call is not None:
            return call_summary(call_id, call.events.backlog), \
                call.events.backlog
        events = self._log_read(call_id)
        return _ended_summary(call_id, events), events

    def stop(self, call_id: str, by: str, reason: str) -> int:
        """End a call for the party `by`, and return the `seq` of the
        `call.stopped` event, which an ended call already has."""
        call = self.find(call_id)
        events = self._log_read(call_id) if call is None else None
        if call is not None:
            seq = call.stop(by, "client.requested", reason)
            if seq is not None:
                return seq
            events = call.events.backlog
        # A daemon that stopped in the middle of a call left no
        # `call.stopped` event, and the call ended at the last event.
        stopped = [event["seq"] for event in events
                   if event["type"] == "call.stopped"]
        return stopped[-1] if stopped else len(events)

    async def recording_read(self, call_id: str, seq: int) -> bytes | None:
        """Return the FLAC file of the event `seq` of a call, or None when no
        such recording exists."""
        if not CALL_ID.fullmatch(call_id):
            return None
        return await asyncio.to_thread(_recording_read,
                                       self._resources.calls_path, call_id,
                                       f"{seq}.flac")

    def _log_read(self, call_id: str) -> list[dict]:
        """Return the events of an ended call, from the log of the call."""
        return [json.loads(line)
                for line in self.log_path(call_id).read_text().splitlines()]

    def summaries(self, include_ended: bool, limit: int,
                  before: str | None = None) -> tuple[list[dict], bool, int]:
        """Return the `list` entries, whether older calls follow, and how many
        calls there are in all.

        Without `before`, the entries are the running calls, then the ended
        calls, each newest first. With `before`, a call ID, the entries are
        the ended calls older than that call, newest first: the running
        calls came on the first page.
        """
        entries = [] if before is not None else [
            call_summary(call_id, call.events.backlog)
            for call_id, call in sorted(self._calls.items(), reverse=True)]
        if not include_ended:
            return entries[:limit], len(entries) > limit, len(self._calls)
        # Only a folder named after a call ID holds a call. A call ID is the
        # start time, so the IDs sort by age.
        ended_ids = [path.parent.name for path in self._resources.calls_path
                     .glob(f"*/{CALL_LOG_NAME}")
                     if CALL_ID.fullmatch(path.parent.name)
                     and path.parent.name not in self._calls]
        total = len(self._calls) + len(ended_ids)
        call_ids = sorted((call_id for call_id in ended_ids
                           if before is None or call_id < before),
                          reverse=True)
        for call_id in call_ids:
            if len(entries) >= limit:
                return entries, True, total
            try:
                entry = _ended_summary(call_id, self._log_read(call_id))
                summary_check(entry)
            except (OSError, ValueError, KeyError, RequestError) as error:
                # One damaged log, or a log in an older format, must not fail
                # the whole list.
                LOG.warning("Skipping the log %s, %s", self.log_path(call_id),
                            error)
                continue
            entries.append(entry)
        return entries, False, total

    async def search(self, text: str, limit: int) -> tuple[list[dict], bool]:
        """Return the lines of every call that match `text`, newest call
        first, and whether more lines match than `limit`."""
        # The log of a call that waits for the verdict still grows, like the
        # log of a running call.
        growing = {call_id: self._log_read(call_id)
                   for call_id in self._verdicts.keys() - self._calls.keys()}
        growing |= {call_id: call.events.backlog
                    for call_id, call in self._calls.items()}
        return await self._search.find(text, limit, growing)

    async def close(self) -> None:
        """Stop every running call, and wait until every call has closed. A
        call that still waits for the verdict does not get a verdict."""
        for call_id, verdict in self._verdicts.items():
            LOG.info("Leaving call %s without a verdict, the daemon stops",
                     call_id)
            verdict.cancel()
        for call in list(self._calls.values()):
            call.stop("daemon", "daemon.shutdown")
        await asyncio.gather(*self._tasks, *self._verdicts.values(),
                             return_exceptions=True)


def _ended_summary(call_id: str, events: list[dict]) -> dict:
    """Return the `call.list` entry of a call that no daemon runs.

    A daemon that stopped in the middle of a call left the call without an
    end in the log. No daemon runs the call any more, so the call has ended,
    at the last event of the log.
    """
    entry = call_summary(call_id, events)
    if entry["state"] != "ended":
        entry["state"] = "ended"
        entry["end_time"] = events[-1]["time"] if events else None
        entry["assist_open"] = []
    return entry


async def _notification_post(title: str, text: str) -> None:
    """Post a macOS notification. The text goes to the script as arguments,
    so that quotes in the text cannot change the script."""
    process = await asyncio.create_subprocess_exec(
        "osascript", "-e", "on run argv",
        "-e", "display notification (item 2 of argv) with title "
              "(item 1 of argv)",
        "-e", "end run", title, text,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    await process.wait()


async def _socket_prepare() -> None:
    """Refuse to start beside a running daemon, and remove a stale socket."""
    SOCKET_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not SOCKET_PATH.exists():
        return
    try:
        _, writer = await asyncio.open_unix_connection(SOCKET_PATH)
    except (ConnectionRefusedError, FileNotFoundError):
        # Nothing listens: a daemon that stopped without cleaning up left
        # the socket.
        SOCKET_PATH.unlink()
        return
    writer.close()
    raise SystemExit(f"Exiting, a daemon already answers on {SOCKET_PATH}")


async def _connection_serve(registry: CallRegistry,
                            connections: set[asyncio.Task],
                            reader: asyncio.StreamReader,
                            writer: asyncio.StreamWriter) -> None:
    # The server calls this function for each new connection. The set of
    # connection tasks lets a shutdown cancel every connection.
    task = asyncio.current_task()
    connections.add(task)
    try:
        await ClientConnection(registry, reader, writer).run()
    finally:
        connections.discard(task)


async def _serve(args: argparse.Namespace) -> None:
    await _socket_prepare()
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for number in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(number, stopping.set)
    sip_settings = sip_settings_load()
    LOG.info("Loading the speech models")
    async with SpeechEngine(voice=args.voice,
                            openers=not args.no_openers) as speech, \
            anthropic.AsyncAnthropic(
            timeout=30.0,
            http_client=anthropic.DefaultAsyncHttpxClient(http2=True)) \
            as client, \
            (contextlib.nullcontext() if sip_settings is None
             else PjsipEndpoint(sip_settings)) as sip:
        registry = CallRegistry(CallResources(speech, client, CALLS_PATH,
                                              sip, args.model),
                                is_notified=not args.no_notify)
        await registry.trash_erase_left()
        connections: set[asyncio.Task] = set()
        server = await asyncio.start_unix_server(
            functools.partial(_connection_serve, registry, connections),
            path=str(SOCKET_PATH))
        os.chmod(SOCKET_PATH, 0o600)
        LOG.info("Listening on %s", SOCKET_PATH)
        async with server:
            await stopping.wait()
            LOG.info("Stopping, %d calls running", registry.running_count)
            faulthandler.dump_traceback_later(SHUTDOWN_LIMIT_S, exit=True)
            server.close()
            await registry.close()
            for task in list(connections):
                task.cancel()
        SOCKET_PATH.unlink(missing_ok=True)


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run the daemon until SIGINT or SIGTERM."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help="speech model and voice, such as orpheus:leo or "
                             f"chatterbox (default: {DEFAULT_VOICE})")
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL,
                        help="the Claude model that holds the conversation, and "
                             "judges each call after the end "
                             f"(default: {DEFAULT_MODEL})")
    parser.add_argument("--no-openers", action="store_true",
                        help="render every piece, with no stored openers")
    parser.add_argument("--no-notify", action="store_true",
                        help="post no macOS notification for an assist "
                             "request")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    # The media thread of PJSIP needs the GIL for each packet. Python hands
    # the GIL to a waiting thread only every 5 ms by default, and each wait
    # delays the packet.
    sys.setswitchinterval(0.001)
    asyncio.run(_serve(args))
    faulthandler.cancel_dump_traceback_later()
