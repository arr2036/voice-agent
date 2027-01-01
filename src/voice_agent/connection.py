"""One client on the control socket of the daemon, speaking JSON-RPC 2.0.

`openrpc/requests.json` describes the methods that a client calls, and
`openrpc/events.json` the notifications that the daemon sends. The client
opens one HTTP/2 stream with `POST /rpc`, and both sides write the messages
on that stream, each message one JSON object on one line. The connection
reads one request per line and handles each request in a task of its own.
"""

import asyncio
import json
import logging
import re
from importlib.metadata import version

from .audio_session import AUDIO_STREAMS
from .call import Call
from .http2 import Http2Connection, Http2Error, Http2Stream
from .pcm import HEARING_RATE, SPEAKING_RATE
from .private_fact import brief_split
from .protocol import PROTOCOL_VERSION, RPC_PATH, audio_path
from .settings import ErrorCode, RequestError
from .subscription import EventFilter, Subscriptions, logged_filter
from .validation import document, params_check

LOG = logging.getLogger("voice_agent.daemon")

# Each method that needs the party of the connection, and so a `ping` first.
_PARTY_METHODS = ("call.start", "call.assist", "call.stop", "call.delete",
                  "audio.open", "audio.close")

# The path of an audio stream: the call ID, then the name of the stream.
_AUDIO_PATH = re.compile(r"/audio/([0-9TZ-]+)/([a-z]+)")
# The path of a recording: the call ID, then the `seq` of the event.
_RECORDING_PATH = re.compile(r"/recording/([0-9TZ-]+)/([0-9]{1,9})")

# A connection whose unsent output exceeds this many bytes is falling
# behind, so the daemon drops `audio.levels` events for the connection.
_LEVELS_BACKLOG_BYTES = 64 * 1024


def _is_integer(value) -> bool:
    # A bool is an int to Python, and is not an integer of the protocol.
    return isinstance(value, int) and not isinstance(value, bool)


class _EnvelopeError(Exception):
    """A request whose envelope the daemon refuses, with the `id` of the
    reply and the error code."""

    def __init__(self, request_id: int | None, code: ErrorCode,
                 message: str) -> None:
        self.request_id = request_id
        self.code = code
        super().__init__(message)


def _request_read(line: bytes) -> tuple[int, str, dict] | None:
    """Return the id, the method, and the parameters of one request, or None
    for a notification. See the numbered steps."""
    # 1. The line is one JSON object. An array is a batch, which the daemon
    # does not serve.
    try:
        request = json.loads(line)
    except ValueError as error:
        raise _EnvelopeError(None, ErrorCode.PARSE_ERROR,
                             "the request is not JSON") from error
    if isinstance(request, list):
        raise _EnvelopeError(None, ErrorCode.INVALID_REQUEST,
                             "the daemon does not serve batches")
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" \
            or not isinstance(request.get("method"), str):
        raise _EnvelopeError(None, ErrorCode.INVALID_REQUEST,
                             "the request is not a JSON-RPC 2.0 request")
    method = request["method"]
    # 2. A request without an id is a notification, which gets no reply, so
    # the daemon log is the only place to say that the request went nowhere.
    if "id" not in request:
        LOG.warning("Ignoring a %s notification, a request needs an id",
                    method)
        return None
    if not _is_integer(request["id"]):
        raise _EnvelopeError(None, ErrorCode.INVALID_REQUEST,
                             "id must be an integer")
    # 3. Parameters go by name only.
    params = request.get("params", {})
    if not isinstance(params, dict):
        raise _EnvelopeError(request["id"], ErrorCode.INVALID_PARAMS,
                             "params must be an object")
    return request["id"], method, params


class ClientConnection:
    """One client on the control socket.

    Each method of `openrpc/requests.json` has a handler, which returns the
    `result` of the reply, or raises `RequestError` for an `error`.
    """

    def __init__(self, registry, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter) -> None:
        self._registry = registry
        self._http = Http2Connection(reader, writer, self._stream_open)

        # The stream that carries the JSON-RPC messages.
        self._rpc: Http2Stream | None = None
        self._party: str | None = None
        self._subscriptions = Subscriptions(registry, self._send,
                                            self._is_behind)
        # The calls that the connection has steered or listened to.
        self._joined: set[Call] = set()
        self._tasks: set[asyncio.Task] = set()
        self._handlers = {
            "rpc.discover": self._rpc_discover,
            "events.discover": self._events_discover,
            "ping": self._ping, "call.start": self._start,
            "call.list": self._list, "call.search": self._search,
            "call.subscribe": self._subscriptions.subscribe,
            "call.unsubscribe": self._subscriptions.unsubscribe,
            "call.get": self._get,
            "call.wait": self._wait,
            "call.assist": self._assist, "call.stop": self._stop,
            "call.delete": self._delete,
            "audio.open": self._audio_open, "audio.close": self._audio_close}

    async def run(self) -> None:
        """Serve the client until the client disconnects."""
        try:
            await self._http.run()
        except Http2Error as error:
            LOG.warning("Closing a connection, %s", error)
        except ConnectionError:
            pass
        finally:
            self._subscriptions.close()
            for task in list(self._tasks):
                task.cancel()
            for call in self._joined:
                call.client_leave(self)

    def _stream_open(self, stream: Http2Stream) -> None:
        """Serve one HTTP/2 request of the client."""
        method, path = stream.headers[":method"], stream.headers[":path"]
        if (method, path) == ("POST", RPC_PATH) and self._rpc is None:
            self._rpc = stream
            stream.respond(200, "application/x-ndjson")
            self._task_start(self._rpc_run())
        elif match := _AUDIO_PATH.fullmatch(path):
            if not self._audio_stream_open(method, *match.groups(), stream):
                stream.respond(404, is_ended=True)
        elif method == "GET" and (match := _RECORDING_PATH.fullmatch(path)):
            self._task_start(self._recording_send(
                match[1], int(match[2]), stream))
        else:
            stream.respond(404, is_ended=True)

    def _audio_stream_open(self, method: str, call_id: str, name: str,
                           stream: Http2Stream) -> bool:
        """Give a stream to the audio session of the connection on a call.
        Return false when the connection has no such session, or the session
        has no such stream to open."""
        session = next((call.audio_session(self) for call in self._joined
                        if call.call_id == call_id), None)
        return session is not None and AUDIO_STREAMS.get(name) == method \
            and session.stream_open(name, stream)

    async def _recording_send(self, call_id: str, seq: int,
                              stream: Http2Stream) -> None:
        recording = await self._registry.store.recording_read(call_id, seq)
        if recording is None:
            stream.respond(404, is_ended=True)
            return
        stream.respond(200, "audio/flac")
        stream.write(recording)
        stream.end()

    def _task_start(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _rpc_run(self) -> None:
        async for line in self._rpc.lines():
            self._request_handle(line)
        # A client that ends the stream has left.
        self._http.close()

    def _send(self, message: dict) -> None:
        self._rpc.write(json.dumps({"jsonrpc": "2.0", **message}).encode()
                        + b"\n")

    def _is_behind(self) -> bool:
        return self._rpc.unsent_bytes > _LEVELS_BACKLOG_BYTES

    def _error(self, request_id: int | None, code: ErrorCode,
               message: str) -> None:
        self._send({"id": request_id,
                    "error": {"code": int(code), "message": message}})

    def _request_handle(self, line: bytes) -> None:
        """Check one request, and start the handler of the method."""
        try:
            request = _request_read(line)
        except _EnvelopeError as error:
            self._error(error.request_id, error.code, str(error))
            return
        if request is None:
            return
        request_id, method, params = request
        if method not in self._handlers:
            self._error(request_id, ErrorCode.METHOD_NOT_FOUND,
                        f'unknown method "{method}"')
            return
        if method in _PARTY_METHODS and self._party is None:
            self._error(request_id, ErrorCode.PING_REQUIRED,
                        f"{method} needs a ping first")
            return
        try:
            params_check("requests.json", method, params)
        except RequestError as error:
            self._error(request_id, error.code, str(error))
            return
        self._task_start(
            self._handle(self._handlers[method], request_id, params))

    async def _handle(self, handler, request_id: int, params: dict) -> None:
        try:
            result = await handler(params)
        except RequestError as error:
            self._error(request_id, error.code, str(error))
            return
        except Exception:  # pylint: disable=broad-exception-caught
            # The client must get a reply to every request, even when the
            # daemon fails, or the client waits forever.
            LOG.exception("Refusing a request, the handler failed")
            self._error(request_id, ErrorCode.INTERNAL_ERROR,
                        "the daemon failed, see the daemon log")
            return
        self._send({"id": request_id, "result": result})

    @staticmethod
    async def _rpc_discover(_params: dict) -> dict:
        return document("requests.json")

    @staticmethod
    async def _events_discover(_params: dict) -> dict:
        return document("events.json")

    async def _ping(self, params: dict) -> dict:
        client = params["client"]
        if self._party is not None and client != self._party:
            raise RequestError(f'client is already "{self._party}"',
                               ErrorCode.CLIENT_ALREADY_SET)
        self._party = client
        return {"version": version("voice-agent"),
                "protocol": PROTOCOL_VERSION}

    async def _start(self, params: dict) -> dict:
        brief, values = await brief_split(params["brief"], self._party)
        call = self._registry.start({**params, "brief": brief}, self._party,
                                    values)
        await self._registry.run(call)
        return {"call_id": call.call_id}

    async def _list(self, params: dict) -> dict:
        entries, is_more, total = self._registry.summaries(
            params.get("include_ended", True), params.get("limit", 20),
            params.get("before"))
        return {"call": entries, "more": is_more, "total": total}

    async def _search(self, params: dict) -> dict:
        matches, is_more = await self._registry.search(
            params["text"], params.get("limit", 20))
        return {"match": matches, "more": is_more}

    async def _get(self, params: dict) -> dict:
        call_id = params["call_id"]
        seq_pos = params.get("seq_pos", 0)
        events = logged_filter(params.get("event"))
        summary, logged = self._registry.get(call_id)
        return {"call": summary, "seq_pos": len(logged),
                "event": [event for event in logged[seq_pos:]
                          if events.matches(event)]}

    async def _wait(self, params: dict) -> dict:
        """Return the matching logged events after `seq_pos`, once at least
        one exists, the call ends, or `timeout_s` passes."""
        seq_pos = params["seq_pos"]
        events = logged_filter(params.get("event"))
        call = self._registry.find(params["call_id"])
        if call is None or call.is_ended:
            return await self._ended_wait(params, events)
        # The same queue that a subscription reads, from the event after
        # seq_pos.
        queue = call.events.subscribe(seq_pos)
        found: list[dict] = []
        try:
            async with asyncio.timeout(params.get("timeout_s", 60)):
                while not found:
                    event = await queue.get()
                    # An audio.levels event is not logged, and has no seq.
                    if "seq" not in event:
                        continue
                    seq_pos = event["seq"]
                    if events.matches(event):
                        found.append(event)
                    if event["type"] == "call.state" \
                            and event["state"] == "ended":
                        break
        except TimeoutError:
            pass
        finally:
            call.events.unsubscribe(queue)
        # seq_pos is the last event read, matching or not, so the next
        # call.wait does not read the skipped events again.
        return {"seq_pos": seq_pos, "event": found}

    async def _ended_wait(self, params: dict, events: EventFilter) -> dict:
        """Return the matching events of an ended call. Because only the
        verdict can still join the log, a request that names the verdict, and
        does not match another event, waits for the verdict."""
        call_id, seq_pos = params["call_id"], params["seq_pos"]
        logged = self._registry.events(call_id)
        found = [event for event in logged[seq_pos:] if events.matches(event)]
        if not found and events.types is not None \
                and "call.verdict" in events.types:
            await self._registry.verdict_wait(call_id,
                                              params.get("timeout_s", 60))
            # The user can delete the call during the wait, and the request
            # then fails with an unknown call.
            logged = self._registry.events(call_id)
            found = [event for event in logged[seq_pos:]
                     if events.matches(event)]
        return {"seq_pos": max(seq_pos, len(logged)), "event": found}

    async def _assist(self, params: dict) -> dict:
        call = self._registry.running(params["call_id"])
        fields = {name: value for name, value in params.items()
                  if name != "call_id"}
        values: dict[str, str] = {}
        if fields.get("brief") is not None:
            fields["brief"], values = await brief_split(fields["brief"],
                                                        self._party)
            # The call can end while the daemon reads the keychain.
            call = self._registry.running(params["call_id"])
        # Only the user can take a call over, so a request from Claude names
        # no client.
        if self._party != "user":
            return {"seq": call.assist(self._party, fields, None, values)}
        seq = call.assist(self._party, fields, self, values)
        self._join(call)
        return {"seq": seq}

    def _join(self, call: Call) -> None:
        # An ended call has nothing to leave, and holds the recordings of
        # the call in memory.
        self._joined = {joined for joined in self._joined
                        if not joined.is_ended} | {call}

    async def _audio_open(self, params: dict) -> dict:
        call_id = params["call_id"]
        if self._party != "user":
            raise RequestError("only the user can hear a call",
                               ErrorCode.NOT_PERMITTED)
        call = self._registry.running(call_id)
        call.audio_open(self)
        self._join(call)
        return {name: {"path": audio_path(call_id, name), "rate": rate}
                for name, rate in (("other", HEARING_RATE),
                                   ("agent", SPEAKING_RATE),
                                   ("microphone", HEARING_RATE))}

    async def _audio_close(self, params: dict) -> dict:
        for call in self._joined:
            if call.call_id == params["call_id"]:
                call.audio_close(self)
        return {}

    async def _stop(self, params: dict) -> dict:
        return {"seq": self._registry.stop(params["call_id"], self._party,
                                           params.get("reason", ""))}

    async def _delete(self, params: dict) -> dict:
        # The call log is the record of the user, which Claude can read but
        # cannot erase.
        if self._party != "user":
            raise RequestError("only the user can delete a call",
                               ErrorCode.NOT_PERMITTED)
        return {"path": str(await self._registry.delete(params["call_id"]))}
