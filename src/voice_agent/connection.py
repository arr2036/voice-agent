"""One client on the control socket of the daemon, speaking JSON-RPC 2.0.

`openrpc/requests.json` describes the methods that a client calls, and
`openrpc/events.json` the notifications that the daemon sends. The client
opens one HTTP/2 stream with `POST /rpc`, and both sides write the messages
on that stream, each message one JSON object on one line. The connection
reads one request per line and handles each request in a task of its own.
"""

import asyncio
import functools
import json
import logging
import math
import re
from importlib.metadata import version

from .audio_session import AUDIO_STREAMS
from .call import Call
from .events import time_now
from .http2 import Http2Connection, Http2Error, Http2Stream
from .pcm import HEARING_RATE, SPEAKING_RATE
from .private_fact import brief_split
from .protocol import PROTOCOL_VERSION, RPC_PATH, audio_path
from .settings import ErrorCode, RequestError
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

# The levels of a meter below this count as silence.
_SILENCE_DB = -60

_LEVELS_DEFAULT = (1.0, 20.0)


def _db(peak: float) -> float:
    return 20 * math.log10(peak) if peak > 0 else -math.inf


class _Levels:
    """The `audio.levels` events of one subscription, at the subscriber's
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
            self._peaks = [event["from_line"], event["to_line"]]
            self._window_at = now
        else:
            self._peaks = [max(self._peaks[0], event["from_line"]),
                           max(self._peaks[1], event["to_line"])]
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
        sent_from_line, sent_to_line, sent_is_speech = self._sent
        if self._is_speech != sent_is_speech:
            return True
        levels = (_db(self._peaks[0]), _db(self._peaks[1]))
        sent = (_db(sent_from_line), _db(sent_to_line))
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
        self._send({"type": "audio.levels", "time": time_now(),
                    "from_line": self._peaks[0], "to_line": self._peaks[1],
                    "is_speech": self._is_speech})
        self._peaks = [0.0, 0.0]

    def close(self) -> None:
        """Cancel a pending event."""
        if self._timer is not None:
            self._timer.cancel()


class _EventFilter:
    """The `event` parameter of `call.subscribe` and `call.get`: the event
    types to send, and the settings of `audio.levels`.

    Without the parameter, every type passes, and `audio.levels` events go
    out at the default settings.
    """

    def __init__(self, value: dict | None) -> None:
        self.types: frozenset[str] | None = None
        self.levels: tuple[float, float] | None = _LEVELS_DEFAULT
        if value is None:
            return
        self.types = frozenset(value)
        levels = value.get("audio.levels")
        self.levels = None if levels is None else (
            levels.get("resolution_db", _LEVELS_DEFAULT[0]),
            levels.get("max_refresh_hz", _LEVELS_DEFAULT[1]))

    def matches(self, event: dict) -> bool:
        """Whether the filter passes a logged event."""
        return self.types is None or event["type"] in self.types


def _logged_filter(value: dict | None) -> _EventFilter:
    """Return the event filter of `call.get` or `call.wait`, which return
    logged events only."""
    events = _EventFilter(value)
    if events.types is not None and "audio.levels" in events.types:
        raise RequestError("audio.levels events are not logged")
    return events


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
        # The task that sends the events of each followed call.
        self._subscriptions: dict[str, asyncio.Task] = {}
        # Follows every call, and adds a subscription for each call. A
        # connection follows every call or single calls, never both, because
        # the notifications of the two would be the same.
        self._all_calls: asyncio.Task | None = None
        # The calls that the connection has steered or listened to.
        self._joined: set[Call] = set()
        self._tasks: set[asyncio.Task] = set()
        self._handlers = {
            "rpc.discover": self._rpc_discover,
            "events.discover": self._events_discover,
            "ping": self._ping, "call.start": self._start,
            "call.list": self._list, "call.search": self._search,
            "call.subscribe": self._subscribe,
            "call.unsubscribe": self._unsubscribe, "call.get": self._get,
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
            if self._all_calls is not None:
                self._all_calls.cancel()
            for task in list(self._subscriptions.values()) + list(self._tasks):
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
        recording = await self._registry.recording_read(call_id, seq)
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

    def _error(self, request_id: int | None, code: ErrorCode,
               message: str) -> None:
        self._send({"id": request_id,
                    "error": {"code": int(code), "message": message}})

    def _notify(self, call_id: str, event: dict) -> None:
        """Send an event of a call as a notification: the method is the type
        of the event, and the parameters carry the call ID."""
        self._send({"method": event["type"],
                    "params": {"call_id": call_id,
                               **{name: value for name, value in event.items()
                                  if name != "type"}}})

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
        events = _logged_filter(params.get("event"))
        summary, logged = self._registry.get(call_id)
        return {"call": summary, "seq_pos": len(logged),
                "event": [event for event in logged[seq_pos:]
                          if events.matches(event)]}

    async def _wait(self, params: dict) -> dict:
        """Return the matching logged events after `seq_pos`, once at least
        one exists, the call ends, or `timeout_s` passes."""
        seq_pos = params["seq_pos"]
        events = _logged_filter(params.get("event"))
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

    async def _ended_wait(self, params: dict, events: _EventFilter) -> dict:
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

    async def _subscribe(self, params: dict) -> dict:
        events = _EventFilter(params.get("event"))
        if "call_id" not in params:
            return self._subscribe_all(params, events)
        call_id = params["call_id"]
        has_seq_pos = "seq_pos" in params
        seq_pos = params.get("seq_pos", 0)
        call = self._registry.find(call_id)
        if self._all_calls is not None:
            raise RequestError("this connection follows every call, and "
                               "follows one call only on another connection",
                               ErrorCode.ALREADY_SUBSCRIBED)
        if call_id in self._subscriptions:
            raise RequestError(f'already subscribed to call "{call_id}" on '
                               "this connection",
                               ErrorCode.ALREADY_SUBSCRIBED)
        # The task that sends the events starts after the handler returns,
        # so the reply goes out before the first event.
        if call is None or call.is_ended:
            # The call has ended: the call log replays, and
            # `subscription.ended` follows once the call has closed.
            logged = self._registry.events(call_id)
            self._subscriptions[call_id] = asyncio.create_task(
                self._replay(call_id, call, logged[seq_pos:], events))
            return {"seq_pos": len(logged) if has_seq_pos else None}
        queue = call.events.subscribe(seq_pos if has_seq_pos
                                      else call.events.seq)
        self._subscriptions[call_id] = asyncio.create_task(
            self._forward(call, queue, events))
        return {"seq_pos": call.events.seq if has_seq_pos else None}

    def _subscribe_all(self, params: dict, events: _EventFilter) -> dict:
        if "seq_pos" in params:
            raise RequestError("seq_pos needs a call_id")
        if self._all_calls is not None:
            raise RequestError("already subscribed to every call on this "
                               "connection", ErrorCode.ALREADY_SUBSCRIBED)
        if self._subscriptions:
            raise RequestError("this connection follows single calls, and "
                               "follows every call only on another "
                               "connection", ErrorCode.ALREADY_SUBSCRIBED)
        # The queue exists before the reply goes out, so no call that starts
        # after the reply is missed.
        starts, running = self._registry.starts_subscribe()
        self._all_calls = asyncio.create_task(
            self._forward_all(starts, running, events))
        return {"seq_pos": None}

    async def _replay(self, call_id: str, call, logged: list[dict],
                      events: _EventFilter) -> None:
        try:
            for event in logged:
                if events.matches(event):
                    self._notify(call_id, event)
            if call is not None:
                await call.closed.wait()
        finally:
            self._subscriptions.pop(call_id, None)
            self._ended_send(call_id)

    async def _forward_all(self, starts: asyncio.Queue, running: list,
                           events: _EventFilter) -> None:
        try:
            # 1. A running call sends the events from now on. A call that
            # has already ended has no event left to send.
            for call in running:
                if not call.is_ended:
                    self._subscriptions[call.call_id] = asyncio.create_task(
                        self._forward(call,
                                      call.events.subscribe(call.events.seq),
                                      events))
            # 2. A new call sends every event, from `call.started` on.
            while True:
                match await starts.get():
                    case ("start", call):
                        self._subscriptions[call.call_id] = \
                            asyncio.create_task(self._forward(
                                call, call.events.subscribe(0), events))
                    case ("deleted", call_id):
                        self._send({"method": "call.deleted",
                                    "params": {"call_id": call_id,
                                               "time": time_now()}})
        finally:
            self._registry.starts_unsubscribe(starts)
            forwarders = list(self._subscriptions.values())
            for task in forwarders:
                task.cancel()
            # Each forwarder sends `subscription.ended` as the forwarder
            # stops, before the reply to `call.unsubscribe`.
            await asyncio.gather(*forwarders, return_exceptions=True)

    def _levels_send(self, call_id: str, event: dict) -> None:
        # A connection that falls behind loses meter readings, never logged
        # events, so that a stalled client cannot grow the daemon's memory.
        if self._rpc.unsent_bytes > _LEVELS_BACKLOG_BYTES:
            return
        self._notify(call_id, event)

    def _ended_send(self, call_id: str) -> None:
        self._send({"method": "subscription.ended",
                    "params": {"call_id": call_id, "time": time_now()}})

    async def _forward(self, call, queue: asyncio.Queue,
                       events: _EventFilter) -> None:
        meter = None
        if events.levels is not None:
            meter = _Levels(*events.levels,
                            functools.partial(self._levels_send,
                                              call.call_id))
        try:
            while True:
                event = await queue.get()
                if event["type"] == "audio.levels":
                    if meter is not None:
                        meter.add(event)
                    continue
                if events.matches(event):
                    self._notify(call.call_id, event)
                if event["type"] == "call.state" \
                        and event["state"] == "ended":
                    break
            # A meter reading that waits for the throttle would follow the
            # `ended` state, and a meter would show the reading after the
            # call ended.
            if meter is not None:
                meter.close()
            # `subscription.ended` means that the call has closed, with the
            # recordings saved, not only that the last event went out.
            call.events.unsubscribe(queue)
            await call.closed.wait()
        finally:
            if meter is not None:
                meter.close()
            call.events.unsubscribe(queue)
            self._subscriptions.pop(call.call_id, None)
            self._ended_send(call.call_id)

    async def _unsubscribe(self, params: dict) -> dict:
        if "call_id" in params:
            tasks = [self._subscriptions.get(params["call_id"])]
        else:
            tasks = [self._all_calls, *self._subscriptions.values()]
            self._all_calls = None
        tasks = [task for task in tasks if task is not None]
        for task in tasks:
            task.cancel()
        # Each forwarder sends `subscription.ended` as the forwarder stops,
        # which sends the notification before this reply.
        await asyncio.gather(*tasks, return_exceptions=True)
        return {}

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
        call_id = params["call_id"]
        # The call log is the record of the user, which Claude can read but
        # cannot erase.
        if self._party != "user":
            raise RequestError("only the user can delete a call",
                               ErrorCode.NOT_PERMITTED)
        trash = self._registry.delete(call_id)
        if trash is not None:
            await self._registry.trash_erase(trash)
        return {"path": str(self._registry.calls_path / call_id)}
