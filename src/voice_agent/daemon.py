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
import faulthandler
import functools
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import stat
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import anthropic

from .call import Call, CallResources, CallStart
from .config import sip_settings_load
from .conversation import DEFAULT_MODEL, MODELS
from .events import time_now
from .line import line_scheme_check
from .paths import (CALL_ID, CALL_LOG_NAME, CALLS_PATH, SOCKET_PATH,
                    call_log_path)
from .protocol import PROTOCOL_VERSION
from .settings import (AudioSettings, CallSettings, RequestError,
                       audio_settings_update, brief_create, fields_check)
from .speech import DEFAULT_VOICE, SpeechEngine
from .summary import call_summary

LOG = logging.getLogger("voice_agent.daemon")

PARTIES = ("user", "claude")

EVENT_TYPES = ("call", "state", "said", "keys", "interrupt", "latency",
               "assist_request", "assist", "audio", "stop", "error", "levels",
               "speech", "debug")

WAIT_TIMEOUT_MAX_S = 300

# A daemon that takes longer than this to shut down prints where every
# thread is and exits. A thread stuck in the audio driver ignores signals.
SHUTDOWN_LIMIT_S = 10

# A connection whose unsent output exceeds this many bytes is falling
# behind, so the daemon drops `levels` events for the connection.
_LEVELS_BACKLOG_BYTES = 64 * 1024

# The levels of a meter below this count as silence.
_SILENCE_DB = -60


def _db(peak: float) -> float:
    return 20 * math.log10(peak) if peak > 0 else -math.inf


# The start of the name that the folder of a deleted call takes until the
# folder is erased.
_TRASH_PREFIX = ".deleting-"

# A file of a call from before each call had a folder: the call ID, and the
# name of the file in the folder of the call. Worked example:
# 20261229T014508Z.agent.wav -> 20261229T014508Z/agent.wav
_FLAT_FILE = re.compile(r"(?P<call_id>\d{8}T\d{6}Z(?:-\d+)?)\."
                        r"(?P<name>jsonl|agent\.json|(?:agent|them|line)"
                        r"\.(?:wav|flac))")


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


class CallRegistry:
    """Every call of the daemon: the running calls, and the logs of ended
    calls.

    The registry checks a `start` request, runs each call as a task, and
    lets only one call at a time use the audio of this computer.
    """

    def __init__(self, resources: CallResources,
                 is_notified: bool = False) -> None:
        self._resources = resources
        self._is_notified = is_notified
        self._calls: dict[str, Call] = {}
        self._tasks: set[asyncio.Task] = set()
        # A queue for each connection that follows every call, which gets
        # each call as the call joins the registry.
        self._start_queues: set[asyncio.Queue] = set()

    def start(self, request: dict, by: str) -> Call:
        """Check a `start` request, and return the call, not yet opened."""
        fields_check(request, ("to", "brief", "audio", "debug"))
        to = request.get("to")
        if not isinstance(to, str) or not to:
            raise RequestError("to is required")
        line_scheme_check(to, self._resources.sip)
        brief = request.get("brief")
        if not isinstance(brief, dict):
            raise RequestError("brief.goal is required")
        audio = request.get("audio", {})
        if not isinstance(audio, dict):
            raise RequestError("audio has the wrong type")
        settings = CallSettings(
            audio=audio_settings_update(AudioSettings(), audio,
                                        is_running=False),
            debug=request.get("debug", False))
        if not isinstance(settings.debug, bool):
            raise RequestError("debug has the wrong type")
        if to.startswith("local:") and settings.audio.input_mode != "agent":
            raise RequestError("a local: call takes audio.input_mode agent, "
                               "because the user is the other person")
        if not settings.audio.is_agent_speaking:
            raise RequestError("audio.output_mode must include the agent at "
                               "the start of a call")
        call = Call(self._call_id_create(),
                    CallStart(to, brief_create(brief), settings, by),
                    self._resources)
        self.local_audio_check(call)
        return call

    async def run(self, call: Call) -> None:
        """Open the call, and run the call in a task of the registry.

        A line that cannot open raises before the call joins the registry.
        """
        call.local_audio_check = self.local_audio_check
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

    @staticmethod
    async def _assist_notify(call: Call) -> None:
        """Post a macOS notification for each assist request of a call, so
        that the user notices the request with no client attached."""
        queue = call.events.subscribe(call.events.seq)
        try:
            while True:
                event = await queue.get()
                if event["type"] == "state" and event["state"] == "ended":
                    return
                if event["type"] == "assist_request":
                    await _notification_post(
                        f"Voice agent: help requested ({event['mode']})",
                        event["reason"] or f"call {call.call_id}")
        finally:
            call.events.unsubscribe(queue)

    async def _call_run(self, call: Call,
                        stack: contextlib.AsyncExitStack) -> None:
        try:
            await call.run()
        except Exception:  # pylint: disable=broad-exception-caught
            # One failed call must not take the daemon or the other calls
            # down, so the failure ends this call only.
            LOG.exception("Stopping call %s, the call failed", call.call_id)
            call.stop("daemon", "call_dropped", "the call failed")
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

    def local_audio_check(self, call: Call,
                          modes: tuple[str, str] | None = None) -> None:
        """Refuse a call that needs the audio of this computer while another
        call holds the audio.

        `modes`, the input and output modes that an `assist` would set,
        replace the modes of the call in the check.
        """
        audio = call.start.settings.audio
        input_mode, output_mode = modes or (audio.input_mode,
                                            audio.output_mode)
        if not (call.start.to.startswith("local:") or "user" in input_mode
                or "user" in output_mode):
            return
        for other in self._calls.values():
            if other is not call and other.is_local_audio_used:
                raise RequestError(f"the local audio is in use by call "
                                   f"{other.call_id}")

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

    def delete(self, call_id: str) -> str:
        """Move the folder of an ended call out of sight, and return the
        name that the folder takes.

        Erase the trash folder with `trash_erase`. The steps below run
        without a pause in the event loop, so no task of the daemon can
        start, open, or subscribe to the call between the check and the
        moves. See the numbered steps.
        """
        # 1. Only a call ID of the form that the daemon creates names a
        # folder, so no part of the request becomes a path, such as "../x".
        if not isinstance(call_id, str) or not CALL_ID.fullmatch(call_id):
            raise RequestError(f'unknown call "{call_id}"')
        if call_id in self._calls:
            raise RequestError(f'call "{call_id}" is running, stop the call '
                               "first")
        # 2. One rename, relative to the descriptor of the calls folder,
        # takes the whole folder of the call out of sight. A rename moves the
        # name itself and never follows a symlink, so a symlink in place of
        # the folder moves, and the target of the symlink stays.
        trash = f"{_TRASH_PREFIX}{call_id}-{secrets.token_hex(8)}"
        folder = _calls_folder_open(self._resources.calls_path)
        try:
            os.rename(call_id, trash, src_dir_fd=folder, dst_dir_fd=folder)
        except FileNotFoundError as error:
            raise RequestError(f'unknown call "{call_id}"') from error
        finally:
            os.close(folder)
        # 3. A client that follows every call drops the call.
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

    def flat_files_move(self) -> None:
        """Move the files of each call from before each call had a folder
        into the folder of the call."""
        calls_path = self._resources.calls_path
        for path in sorted(calls_path.glob("*.*")):
            match = _FLAT_FILE.fullmatch(path.name)
            if match is None or not path.is_file():
                continue
            name = match["name"]
            folder = calls_path / match["call_id"]
            folder.mkdir(mode=0o700, exist_ok=True)
            path.rename(folder / (CALL_LOG_NAME if name == "jsonl"
                                  else name))

    @property
    def running_count(self) -> int:
        """How many calls run."""
        return len(self._calls)

    def running(self, call_id: str) -> Call:
        """Return a running call. An ended or unknown call raises."""
        if call_id in self._calls:
            return self._calls[call_id]
        if self.log_path(call_id).exists():
            raise RequestError(f'call "{call_id}" has ended')
        raise RequestError(f'unknown call "{call_id}"')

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
        raise RequestError(f'unknown call "{call_id}"')

    def log_read(self, call_id: str) -> list[dict]:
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
                events = self.log_read(call_id)
                entry = call_summary(call_id, events)
            except (OSError, ValueError, KeyError):
                # One damaged log must not fail the whole list.
                LOG.warning("Skipping the log %s, the log is unreadable",
                            self.log_path(call_id))
                continue
            # A daemon that stopped in the middle of a call left the call
            # without an end in the log. No daemon runs the call any more, so
            # the call has ended, at the last event of the log.
            if entry["state"] != "ended":
                entry["state"] = "ended"
                entry["end_time"] = events[-1]["time"] if events else None
                entry["assist_open"] = []
            entries.append(entry)
        return entries, False, total

    async def close(self) -> None:
        """Stop every running call, and wait until every call has closed."""
        for call in list(self._calls.values()):
            call.stop("daemon", "shutdown")
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)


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


class _Levels:
    """The `levels` events of one subscription, at the subscriber's
    resolution and rate.

    The call publishes the peaks of every block of audio. The subscription
    keeps the loudest peaks of one refresh interval, and sends an event
    when the levels change by `resolution_db`, or `is_speech` flips, at
    most `max_refresh_hz` times a second. A change that arrives too soon
    goes out when a timer fires, so nothing polls.

    The loudest peaks start again at each refresh interval, whether or not
    an event went out. Peaks kept until the next event would hold a level
    within `resolution_db` of the last event, and the meter would never
    fall to the quieter audio after the level.
    """

    def __init__(self, resolution_db: float, max_refresh_hz: float,
                 send) -> None:
        self._resolution_db = resolution_db
        self._interval_s = 1 / max_refresh_hz
        self._send = send

        self._loop = asyncio.get_running_loop()
        self._peaks = [0.0, 0.0]
        self._is_speech = False
        self._sent: tuple[float, float, bool] | None = None
        self._sent_at = -math.inf
        self._window_at = -math.inf
        self._timer: asyncio.TimerHandle | None = None

    def add(self, event: dict) -> None:
        """Take the peaks of one block of audio."""
        now = self._loop.time()
        if self._timer is None and now >= self._window_at + self._interval_s:
            self._peaks = [event["input"], event["output"]]
            self._window_at = now
        else:
            self._peaks = [max(self._peaks[0], event["input"]),
                           max(self._peaks[1], event["output"])]
        self._is_speech = event["is_speech"]
        if not self._is_changed() or self._timer is not None:
            return
        due = self._sent_at + self._interval_s
        if now >= due:
            self._flush()
        else:
            self._timer = self._loop.call_at(due, self._flush)

    def _is_changed(self) -> bool:
        if self._sent is None:
            return True
        sent_input, sent_output, sent_is_speech = self._sent
        if self._is_speech != sent_is_speech:
            return True
        levels = (_db(self._peaks[0]), _db(self._peaks[1]))
        sent = (_db(sent_input), _db(sent_output))
        if all(level < _SILENCE_DB for level in levels):
            # One event announces the silence, then nothing until a change.
            return not all(level < _SILENCE_DB for level in sent)
        return any(abs(max(level, _SILENCE_DB) - max(previous, _SILENCE_DB))
                   >= self._resolution_db
                   for level, previous in zip(levels, sent))

    def _flush(self) -> None:
        self._timer = None
        self._sent = (self._peaks[0], self._peaks[1], self._is_speech)
        self._sent_at = self._loop.time()
        self._window_at = self._sent_at
        self._send({"type": "levels", "time": time_now(),
                    "input": self._peaks[0], "output": self._peaks[1],
                    "is_speech": self._is_speech})
        self._peaks = [0.0, 0.0]

    def close(self) -> None:
        """Cancel a pending event."""
        if self._timer is not None:
            self._timer.cancel()


def _event_types_check(types) -> tuple[str, ...] | None:
    """Check the `event` filter of a request, and return the event types."""
    if types is None:
        return None
    if not isinstance(types, list):
        raise RequestError("event has the wrong type")
    for kind in types:
        if kind not in EVENT_TYPES:
            raise RequestError(f'unknown event type "{kind}"')
    return tuple(types)


def _matches(events: list[dict], types: tuple[str, ...] | None) -> list[dict]:
    """Return the events whose type is in `types`, or every event."""
    return [event for event in events
            if types is None or event["type"] in types]


class ClientConnection:
    """One client on the control socket.

    The connection reads one request per line and handles each request in a
    task of its own, so that a `wait_for_event` that blocks does not hold up
    the requests after the request. Every message out goes through one
    outbox queue and one writer task, so that two messages never interleave
    on the socket.
    """

    def __init__(self, registry: CallRegistry, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter) -> None:
        self._registry = registry
        self._reader = reader
        self._writer = writer

        self._party: str | None = None
        self._outbox: asyncio.Queue = asyncio.Queue()
        self._subscriptions: dict[str, asyncio.Task] = {}
        # Follows every call, and adds a subscription for each call. A
        # connection follows every call or single calls, never both, because
        # the stream messages of the two would be the same.
        self._all_calls: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._handlers = {
            "ping": self._ping, "start": self._start, "list": self._list,
            "subscribe": self._subscribe, "unsubscribe": self._unsubscribe,
            "wait_for_event": self._wait_for_event, "assist": self._assist,
            "stop": self._stop, "delete": self._delete}

    async def run(self) -> None:
        """Serve the client until the client disconnects."""
        writer_task = asyncio.create_task(self._write_run())
        try:
            async for line in self._reader:
                self._request_handle(line)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            if self._all_calls is not None:
                self._all_calls.cancel()
            for task in list(self._subscriptions.values()) + list(self._tasks):
                task.cancel()
            writer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionError):
                await writer_task
            self._writer.close()

    async def _write_run(self) -> None:
        while True:
            message = await self._outbox.get()
            self._writer.write(json.dumps(message).encode() + b"\n")
            await self._writer.drain()

    def _send(self, message: dict) -> None:
        self._outbox.put_nowait(message)

    def _request_handle(self, line: bytes) -> None:
        try:
            request = json.loads(line)
        except ValueError:
            self._send({"response_id": None, "response": "error",
                        "error": "the request is not JSON"})
            return
        if not isinstance(request, dict):
            self._send({"response_id": None, "response": "error",
                        "error": "the request is not a JSON object"})
            return
        request_id = request.pop("request_id", None)
        command = request.pop("command", None)
        if command != "ping" and self._party is None:
            self._error(request_id, "ping must be the first command")
            return
        if command not in self._handlers:
            self._error(request_id, f'unknown command "{command}"')
            return
        task = asyncio.create_task(
            self._handle(self._handlers[command], request_id, request))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle(self, handler, request_id, request: dict) -> None:
        try:
            reply = await handler(request_id, request)
        except RequestError as error:
            self._error(request_id, str(error))
            return
        except Exception:  # pylint: disable=broad-exception-caught
            # The client must get a reply to every request, even when the
            # daemon fails, or the client waits forever.
            LOG.exception("Refusing a request, the handler failed")
            self._error(request_id, "the daemon failed, see the daemon log")
            return
        if reply is not None:
            self._send({"response_id": request_id, "response": "ok", **reply})

    def _error(self, request_id, text: str) -> None:
        self._send({"response_id": request_id, "response": "error",
                    "error": text})

    async def _ping(self, _request_id, request: dict) -> dict:
        fields_check(request, ("client",))
        client = request.get("client")
        if client not in PARTIES:
            raise RequestError(f'unknown client "{client}"')
        if self._party is not None and client != self._party:
            raise RequestError(f'client is already "{self._party}"')
        self._party = client
        return {"version": version("voice-agent"),
                "protocol": PROTOCOL_VERSION}

    async def _start(self, _request_id, request: dict) -> dict:
        call = self._registry.start(request, self._party)
        await self._registry.run(call)
        return {"call_id": call.call_id}

    async def _delete(self, _request_id, request: dict) -> dict:
        fields_check(request, ("call_id",))
        call_id = self._call_id_check(request)
        # The call log is the record of the user, which Claude can read but
        # cannot erase.
        if self._party != "user":
            raise RequestError("only the user can delete a call")
        trash = self._registry.delete(call_id)
        await self._registry.trash_erase(trash)
        return {"path": str(self._registry.calls_path / call_id)}

    async def _list(self, _request_id, request: dict) -> dict:
        fields_check(request, ("include_ended", "limit", "before"))
        include_ended = request.get("include_ended", True)
        limit = request.get("limit", 20)
        before = request.get("before")
        if not isinstance(include_ended, bool):
            raise RequestError("include_ended has the wrong type")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise RequestError("limit must be at least 1")
        if before is not None and (not isinstance(before, str)
                                   or not CALL_ID.fullmatch(before)):
            raise RequestError("before must be a call ID")
        entries, is_more, total = self._registry.summaries(
            include_ended, limit, before)
        return {"call": entries, "more": is_more, "total": total}

    @staticmethod
    def _seq_pos_check(request: dict, is_required: bool) -> int:
        if is_required and "seq_pos" not in request:
            raise RequestError("seq_pos is required")
        seq_pos = request.get("seq_pos", 0)
        if not isinstance(seq_pos, int) or isinstance(seq_pos, bool) \
                or seq_pos < 0:
            raise RequestError("seq_pos must be 0 or more")
        return seq_pos

    @staticmethod
    def _call_id_check(request: dict) -> str:
        call_id = request.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise RequestError("call_id is required")
        return call_id

    async def _subscribe(self, request_id, request: dict) -> None:
        fields_check(request, ("call_id", "seq_pos", "levels", "event"))
        types = _event_types_check(request.get("event"))
        if "call_id" not in request:
            return self._subscribe_all(request_id, request, types)
        call_id = self._call_id_check(request)
        seq_pos = self._seq_pos_check(request, is_required=False)
        levels = self._levels_check(request.get("levels"))
        call = self._registry.find(call_id)
        if self._all_calls is not None:
            raise RequestError("this connection follows every call, and "
                               "follows one call only on another connection")
        if call_id in self._subscriptions:
            raise RequestError(f'already subscribed to call "{call_id}" on '
                               "this connection")
        if call is None:
            events = self._registry.log_read(call_id)
            self._send({"response_id": request_id, "response": "ok",
                        "seq_pos": len(events)})
            for event in _matches(events[seq_pos:], types):
                self._send({"call_id": call_id, "event": event})
            self._send({"call_id": call_id, "end": True})
            return None
        if call.is_ended:
            # The ended event is in the past, so no event would end a queue:
            # the backlog replays, and `end` follows once the call closes.
            self._send({"response_id": request_id, "response": "ok",
                        "seq_pos": call.events.seq})
            for event in _matches(call.events.backlog[seq_pos:], types):
                self._send({"call_id": call_id, "event": event})
            await call.closed.wait()
            self._send({"call_id": call_id, "end": True})
            return None
        queue = call.events.subscribe(seq_pos)
        # The reply goes into the outbox before the first event, so the
        # client sees the reply first.
        self._send({"response_id": request_id, "response": "ok",
                    "seq_pos": call.events.seq})
        self._subscriptions[call_id] = asyncio.create_task(
            self._forward(call, queue, levels, types))
        return None

    def _subscribe_all(self, request_id, request: dict,
                       types: tuple[str, ...] | None) -> None:
        if "seq_pos" in request or "levels" in request:
            raise RequestError("seq_pos and levels need a call_id")
        if self._all_calls is not None:
            raise RequestError("already subscribed to every call on this "
                               "connection")
        if self._subscriptions:
            raise RequestError("this connection follows single calls, and "
                               "follows every call only on another "
                               "connection")
        # The queue exists before the reply goes out, so no call that starts
        # after the reply is missed.
        starts, running = self._registry.starts_subscribe()
        self._send({"response_id": request_id, "response": "ok"})
        self._all_calls = asyncio.create_task(
            self._forward_all(starts, running, types))

    async def _forward_all(self, starts: asyncio.Queue, running: list[Call],
                           types: tuple[str, ...] | None) -> None:
        try:
            # 1. A running call sends the events from now on. A call that
            # has already ended has no event left to send.
            for call in running:
                if not call.is_ended:
                    self._subscriptions[call.call_id] = asyncio.create_task(
                        self._forward(call,
                                      call.events.subscribe(call.events.seq),
                                      None, types))
            # 2. A new call sends every event, from the `call` event on.
            while True:
                match await starts.get():
                    case ("start", call):
                        self._subscriptions[call.call_id] = \
                            asyncio.create_task(self._forward(
                                call, call.events.subscribe(0), None, types))
                    case ("deleted", call_id):
                        self._send({"call_id": call_id, "deleted": True})
        finally:
            self._registry.starts_unsubscribe(starts)
            forwarders = list(self._subscriptions.values())
            for task in forwarders:
                task.cancel()
            # Each forwarder sends `end` as the forwarder stops, before the
            # reply to `unsubscribe`.
            await asyncio.gather(*forwarders, return_exceptions=True)

    @staticmethod
    def _levels_check(levels) -> tuple[float, float] | None:
        if levels is None:
            return None
        if not isinstance(levels, dict):
            raise RequestError("levels has the wrong type")
        fields_check(levels, ("resolution_db", "max_refresh_hz"), "levels.")
        resolution_db = levels.get("resolution_db", 1.0)
        max_refresh_hz = levels.get("max_refresh_hz", 20)
        if not isinstance(resolution_db, (int, float)) \
                or isinstance(resolution_db, bool) \
                or not 0.1 <= resolution_db <= 60:
            raise RequestError("levels.resolution_db must be between 0.1 "
                               "and 60")
        if not isinstance(max_refresh_hz, (int, float)) \
                or isinstance(max_refresh_hz, bool) \
                or not 1 <= max_refresh_hz <= 31:
            raise RequestError("levels.max_refresh_hz must be between 1 "
                               "and 31")
        return resolution_db, max_refresh_hz

    def _levels_send(self, call_id: str, event: dict) -> None:
        # A connection that falls behind loses meter readings, never logged
        # events, so that a stalled client cannot grow the daemon's memory.
        if self._writer.transport.get_write_buffer_size() \
                > _LEVELS_BACKLOG_BYTES:
            return
        self._send({"call_id": call_id, "event": event})

    async def _forward(self, call: Call, queue: asyncio.Queue,
                       levels: tuple[float, float] | None,
                       types: tuple[str, ...] | None) -> None:
        meter = None
        if levels is not None:
            meter = _Levels(levels[0], levels[1],
                            functools.partial(self._levels_send,
                                              call.call_id))
        try:
            while True:
                event = await queue.get()
                if event["type"] == "levels":
                    if meter is not None:
                        meter.add(event)
                    continue
                if types is None or event["type"] in types:
                    self._send({"call_id": call.call_id, "event": event})
                if event["type"] == "state" and event["state"] == "ended":
                    break
            # A meter reading that waits for the throttle would follow the
            # `ended` event, and a meter would show the reading after the
            # call ended.
            if meter is not None:
                meter.close()
            # `end` means that the call has closed, with the recordings
            # saved, not only that the last event went out.
            call.events.unsubscribe(queue)
            await call.closed.wait()
        finally:
            if meter is not None:
                meter.close()
            call.events.unsubscribe(queue)
            self._subscriptions.pop(call.call_id, None)
            self._send({"call_id": call.call_id, "end": True})

    async def _unsubscribe(self, _request_id, request: dict) -> dict:
        fields_check(request, ("call_id",))
        if "call_id" not in request:
            if self._all_calls is None:
                raise RequestError("not subscribed to every call")
            task, self._all_calls = self._all_calls, None
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            return {}
        call_id = self._call_id_check(request)
        task = self._subscriptions.get(call_id)
        if task is None:
            raise RequestError(f'not subscribed to call "{call_id}"')
        task.cancel()
        # The forwarder sends `end` as the forwarder stops, which puts `end`
        # in the outbox before this reply.
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return {}

    async def _wait_for_event(self, _request_id, request: dict) -> dict:
        fields_check(request, ("call_id", "seq_pos", "timeout_s", "event"))
        call_id = self._call_id_check(request)
        seq_pos = self._seq_pos_check(request, is_required=True)
        timeout_s = request.get("timeout_s", 60)
        types = _event_types_check(request.get("event"))
        if not isinstance(timeout_s, (int, float)) \
                or isinstance(timeout_s, bool) \
                or not 0 <= timeout_s <= WAIT_TIMEOUT_MAX_S:
            raise RequestError(f"timeout_s must be between 0 and "
                               f"{WAIT_TIMEOUT_MAX_S}")

        def matches(events: list[dict]) -> list[dict]:
            return _matches(events, types)

        call = self._registry.find(call_id)
        if call is None:
            events = self._registry.log_read(call_id)
            return {"seq_pos": max(seq_pos, len(events)),
                    "event": matches(events[seq_pos:])}
        # 1. Take every event after seq_pos as the events arrive, until one
        # matches, the call ends, or the time limit passes.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        found: list[dict] = []
        while not found:
            try:
                events = await asyncio.wait_for(
                    call.events.wait(seq_pos),
                    max(deadline - loop.time(), 0))
            except TimeoutError:
                break
            seq_pos = events[-1]["seq"]
            found = matches(events)
            if events[-1]["type"] == "state" \
                    and events[-1]["state"] == "ended":
                break
        # 2. seq_pos is the last event scanned, matched or not, so the next
        # request does not scan the skipped events again.
        return {"seq_pos": seq_pos, "event": found}

    async def _assist(self, _request_id, request: dict) -> dict:
        call_id = self._call_id_check(request)
        call = self._registry.running(call_id)
        fields = {name: value for name, value in request.items()
                  if name != "call_id"}
        audio = fields.get("audio")
        if isinstance(audio, dict):
            current = call.start.settings.audio
            self._registry.local_audio_check(call, (
                str(audio.get("input_mode", current.input_mode)),
                str(audio.get("output_mode", current.output_mode))))
        return {"seq": call.assist(self._party, fields)}

    async def _stop(self, _request_id, request: dict) -> dict:
        fields_check(request, ("call_id", "reason"))
        call_id = self._call_id_check(request)
        call = self._registry.running(call_id)
        reason = request.get("reason", "")
        if not isinstance(reason, str):
            raise RequestError("reason has the wrong type")
        seq = call.stop(self._party, "requested", reason)
        if seq is None:
            raise RequestError(f'call "{call_id}" has already ended')
        return {"seq": seq}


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
    LOG.info("Loading the speech models")
    async with SpeechEngine(voice=args.voice,
                            openers=not args.no_openers) as speech, \
            anthropic.AsyncAnthropic(
            timeout=30.0,
            http_client=anthropic.DefaultAsyncHttpxClient(http2=True)) \
            as client:
        registry = CallRegistry(CallResources(speech, client, CALLS_PATH,
                                              sip_settings_load(),
                                              args.model),
                                is_notified=not args.no_notify)
        registry.flat_files_move()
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
                        help="the Claude model that holds the conversation "
                             f"(default: {DEFAULT_MODEL})")
    parser.add_argument("--no-openers", action="store_true",
                        help="render every piece, with no stored openers")
    parser.add_argument("--no-notify", action="store_true",
                        help="post no macOS notification for an assist "
                             "request")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    # The RTP send threads need the GIL for each packet. Python hands the GIL
    # to a waiting thread only every 5 ms by default, which let packets slip
    # by up to 51 ms while the event loop was busy, and 1 ms keeps packets
    # within 4 ms of their time.
    sys.setswitchinterval(0.001)
    asyncio.run(_serve(args))
    faulthandler.cancel_dump_traceback_later()
