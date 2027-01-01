"""The client side of the daemon protocol that docs/protocol.md describes.

`ControlClient` is the one client that the terminal interface, the MCP
server, and the practice call use. The messages travel as JSON lines on
HTTP/2, as `server.py` describes. The client is asyncio throughout: one reader task takes every
message from the daemon, resolves the future of the request that a reply
answers, and puts each notification on the queue of the call that the
notification belongs to. Nothing blocks and nothing polls. The client checks
each result and each notification against the OpenRPC documents, as the
daemon checks each request.
"""

import asyncio
import contextlib
import itertools
import json
import logging
from collections.abc import AsyncIterator, Callable

from .callaudio import CallAudio
from .http2 import Http2Connection, Http2Stream
from .settings import RequestError
from .transport import (AbstractTransport, TransportError,
                        transport_load)
from .validation import params_check, result_check

LOG = logging.getLogger("voice_agent.protocol")

# The version of the messages that the daemon and its clients exchange.
# Raise the version when a message changes so that a peer that is one
# version behind would misread the message, such as a field that a client
# needs and an older daemon leaves out.
PROTOCOL_VERSION = 6

# The request that opens a session, and the header that names the session.
# The path of every other request starts with the path of the session.
SESSION_PATH = "/session"
SESSION_HEADER = "x-session"


def audio_path(call_id: str, name: str) -> str:
    """Return the path of a voice of a call, `other` or `agent`, below the
    path of the session."""
    return f"/audio/{call_id}/{name}"


def microphone_path(call_id: str) -> str:
    """Return the path of the microphone for a call, below the path of the
    session. The number of the request follows the path."""
    return f"/microphone/{call_id}"


def recording_path(call_id: str, seq: int) -> str:
    """Return the path of the recording of the event `seq` of a call, below
    the path of the session."""
    return f"/recording/{call_id}/{seq}"


class ControlError(Exception):
    """The daemon refused a request. The message is the daemon's error, and
    `code` the JSON-RPC error code."""

    def __init__(self, message: str, code: int | None = None) -> None:
        self.code = code
        super().__init__(message)


class DaemonAbsentError(ControlError):
    """No daemon answers."""


def _event_from(method: str, params: dict) -> dict:
    """Return the event of a notification in the form of the call log: the
    method as `type`, without `call_id`."""
    return {"type": method, **{name: value for name, value in params.items()
                               if name != "call_id"}}


class ControlClient:
    """One connection to the daemon, as one party: "user" or "claude".

    `async with ControlClient("user") as client:` connects, and sends a
    `ping`, which sets `version`, `protocol`, and `is_debug` to those of the
    daemon.
    Without `transport`, the client connects as `config.ini` says.
    """

    def __init__(self, party: str,
                 transport: AbstractTransport | None = None) -> None:
        self._party = party
        self._transport = transport or transport_load()

        self._http: Http2Connection = None
        # The path of the session, the stream of the messages from the daemon,
        # and the stream of the requests.
        self._path: str = None
        self._messages: Http2Stream = None
        self._rpc: Http2Stream = None
        self._tasks: list[asyncio.Task] = []
        self._request_ids = itertools.count(1)
        self._replies: dict[int, asyncio.Future] = {}
        self._streams: dict[str, asyncio.Queue] = {}
        # The stream of every call, while `calls_follow` runs.
        self._all_calls: asyncio.Queue | None = None
        self.version: str | None = None
        self.protocol: int | None = None
        # Whether the daemon runs with `--debug`.
        self.is_debug = False
        # Set once the daemon has closed the connection.
        self.closed = asyncio.Event()
        self._close_reason = "the daemon closed the connection"

    async def __aenter__(self) -> "ControlClient":
        try:
            self._http = await self._transport.connect()
        except TransportError as error:
            raise DaemonAbsentError(str(error)) from error
        self._tasks = [asyncio.create_task(self._connection_run())]
        try:
            await self._session_open()
            reply = await self.request("ping", client=self._party)
        except BaseException:
            # `async with` calls `__aexit__` only after `__aenter__` returns.
            await self._close()
            raise
        self.version = reply["version"]
        self.protocol = reply["protocol"]
        self.is_debug = reply["debug"]
        return self

    async def _session_open(self) -> None:
        self._messages = self._http.request("POST", SESSION_PATH,
                                            is_ended=True)
        status = await self._status_wait(self._messages)
        if status == 401:
            raise ControlError("the daemon refuses the token")
        if status != 200:
            raise ControlError("the daemon does not open a session, and may "
                               "be older than this program, restart the "
                               f"daemon (status {status})")
        headers = await self._messages.response_wait()
        self._path = f"{SESSION_PATH}/{headers[SESSION_HEADER]}"
        self._rpc = self._http.request("POST", f"{self._path}/rpc")
        self._tasks.append(asyncio.create_task(self._read_run()))

    async def __aexit__(self, *exc) -> None:
        await self._close()

    async def _close(self) -> None:
        self._http.close()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _connection_run(self) -> None:
        """Read the connection until the daemon closes the connection."""
        try:
            await self._http.run()
        except ConnectionError as error:
            self._close_reason = f"the connection to the daemon failed: {error}"

    async def _read_run(self) -> None:
        try:
            async for line in self._messages.lines():
                # The daemon starts the response with an empty line.
                if line:
                    self._message_take(json.loads(line))
        finally:
            self._http.close()
            self.closed.set()
            # The daemon went away: every waiting request fails, and every
            # stream ends.
            for future in self._replies.values():
                if not future.done():
                    future.set_exception(ControlError(self._close_reason))
            for queue in self._streams.values():
                queue.put_nowait(None)
            if self._all_calls is not None:
                self._all_calls.put_nowait(None)

    def _message_take(self, message: dict) -> None:
        """Pass a reply to the request that waits for the reply, and a
        notification to the stream of the call."""
        if "id" in message:
            future = self._replies.pop(message["id"], None)
            if future is not None and not future.done():
                future.set_result(message)
            return
        method, params = message["method"], message["params"]
        try:
            params_check("events.json", method, params)
        except RequestError as error:
            # An exception here would end the reader, and every call of the
            # connection with the reader, so the one bad event goes.
            LOG.warning("Dropping a %s notification, %s", method, error)
            return
        call_id = params["call_id"]
        if call_id in self._streams:
            self._streams[call_id].put_nowait(
                None if method == "subscription.ended"
                else _event_from(method, params))
        elif self._all_calls is not None:
            match method:
                case "call.deleted":
                    self._all_calls.put_nowait({"call_id": call_id,
                                                "deleted": True})
                case "subscription.ended":
                    pass
                case _:
                    self._all_calls.put_nowait(
                        {"call_id": call_id,
                         "event": _event_from(method, params)})

    async def request(self, method: str, **params) -> dict:
        """Send one request, and return the `result` of the reply.

        An `error` reply raises `ControlError`, and so does a `result` that
        does not match the schema of the method in requests.json.
        """
        if self.closed.is_set():
            raise ControlError(self._close_reason)
        request_id = next(self._request_ids)
        future = asyncio.get_running_loop().create_future()
        self._replies[request_id] = future
        self._rpc.write(json.dumps({"jsonrpc": "2.0", "id": request_id,
                                    "method": method, "params": params})
                        .encode() + b"\n")
        reply = await future
        if "error" in reply:
            raise ControlError(reply["error"]["message"],
                               reply["error"]["code"])
        try:
            result_check(method, reply["result"])
        except RequestError as error:
            raise ControlError(str(error)) from error
        return reply["result"]

    async def audio_open(self, call_id: str) -> CallAudio:
        """Start an audio session on a call, and open the streams of the
        session."""
        reply = await self.request("audio.open", call_id=call_id)
        voices = [self._http.request("GET", self._path + reply[name]["path"],
                                     is_ended=True)
                  for name in ("other", "agent")]
        for voice in voices:
            if await self._status_wait(voice) != 200:
                raise ControlError("the daemon ended the audio of the call")
        # One request carries the whole microphone.
        return CallAudio(*voices, self._http.request(
            "POST", f"{self._path}{reply['microphone']['path']}/0"))

    async def recording_read(self, call_id: str, seq: int) -> bytes | None:
        """Return the FLAC file of the event `seq` of a call, or None when no
        such recording exists."""
        if self.closed.is_set():
            raise ControlError(self._close_reason)
        stream = self._http.request(
            "GET", self._path + recording_path(call_id, seq), is_ended=True)
        if await self._status_wait(stream) != 200:
            return None
        return b"".join([chunk async for chunk in stream.chunks()])

    async def _status_wait(self, stream: Http2Stream) -> int:
        try:
            return int((await stream.response_wait())[":status"])
        except ConnectionError as error:
            raise ControlError(self._close_reason) from error

    @contextlib.asynccontextmanager
    async def calls_follow(self, types: list[str] | None = None) \
            -> AsyncIterator[AsyncIterator[dict]]:
        """Follow every call, from now on, while the context lasts.

        `async with client.calls_follow(types) as messages:` subscribes
        before the body runs, so a `call.list` request in the body misses no
        call. `messages` yields `{"call_id", "event"}` for each event, in the
        form of the call log, and `{"call_id", "deleted": True}` for each
        deleted call, until the daemon closes the connection. `types` keeps
        only the events of those types. A connection that follows every
        call cannot also follow one call.
        """
        self._all_calls = asyncio.Queue()
        try:
            await self.request("call.subscribe", **(
                {} if types is None
                else {"event": {kind: {} for kind in types}}))
            yield self._all_calls_read()
            if not self.closed.is_set():
                with contextlib.suppress(ControlError, ConnectionError):
                    await self.request("call.unsubscribe")
        finally:
            self._all_calls = None

    async def _all_calls_read(self) -> AsyncIterator[dict]:
        while (message := await self._all_calls.get()) is not None:
            yield message

    async def subscribe(self, call_id: str, seq_pos: int | None = 0,
                        event: dict | None = None,
                        on_subscribed: Callable[[int | None], None]
                        | None = None) -> AsyncIterator[dict]:
        """Yield the events of a call, in the form of the call log, from the
        event after `seq_pos`, until the daemon ends the subscription.

        `seq_pos` None yields only the events from now on.

        `event` is the filter of `call.subscribe`. Without `event`, every
        type arrives, `audio.levels` included. Leaving the loop early sends
        `call.unsubscribe`.

        `on_subscribed` receives the newest `seq` of the call when the
        subscription started, before the first event. An event up to that
        `seq` is a replay.
        """
        queue: asyncio.Queue = asyncio.Queue()
        # The queue exists before the request goes out, so no event that
        # follows the reply can arrive before the queue.
        self._streams[call_id] = queue
        params = {"call_id": call_id}
        if seq_pos is not None:
            params["seq_pos"] = seq_pos
        if event is not None:
            params["event"] = event
        is_subscribed = False
        try:
            reply = await self.request("call.subscribe", **params)
            is_subscribed = True
            if on_subscribed is not None:
                on_subscribed(reply["seq_pos"])
            while (message := await queue.get()) is not None:
                yield message
            is_subscribed = False
        finally:
            if is_subscribed and not self.closed.is_set():
                with contextlib.suppress(ControlError, ConnectionError):
                    await self.request("call.unsubscribe", call_id=call_id)
            self._streams.pop(call_id, None)
