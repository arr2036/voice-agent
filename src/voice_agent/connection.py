"""One client on the control socket of the daemon, speaking JSON-RPC 2.0.

`openrpc/requests.json` describes the methods that a client calls, and
`openrpc/events.json` the notifications that the daemon sends. Each message
is one JSON object on one line. The connection reads one request per line
and handles each request in a task of its own. Every message out goes
through one outbox queue and one writer task, so that two messages never
interleave on the socket.
"""

import asyncio
import contextlib
import functools
import json
import logging
import math
from importlib import resources
from importlib.metadata import version

from .events import time_now
from .paths import CALL_ID
from .protocol import PROTOCOL_VERSION
from .settings import ErrorCode, RequestError, fields_check

LOG = logging.getLogger("voice_agent.daemon")

PARTIES = ("user", "claude")

# The types of the events of a call, as `call.subscribe` and `call.get`
# filter the events.
EVENT_TYPES = ("call.started", "call.state", "line.said", "line.keys",
               "line.interrupted", "reply.latency", "assist.request",
               "assist.action", "audio.modify", "call.stopped", "call.error",
               "audio.levels", "debug.speech", "debug.music", "debug.detail")

# Each method that needs the party of the connection, and so a `ping` first.
_PARTY_METHODS = ("call.start", "call.assist", "call.stop", "call.delete")

# A connection whose unsent output exceeds this many bytes is falling
# behind, so the daemon drops `audio.levels` events for the connection.
_LEVELS_BACKLOG_BYTES = 64 * 1024

# The levels of a meter below this count as silence.
_SILENCE_DB = -60

_LEVELS_DEFAULT = (1.0, 20.0)


def _db(peak: float) -> float:
    return 20 * math.log10(peak) if peak > 0 else -math.inf


@functools.cache
def _document(name: str) -> dict:
    """Return one of the OpenRPC documents that the package holds."""
    return json.loads(resources.files("voice_agent.openrpc")
                      .joinpath(name).read_text())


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

    def __init__(self, value) -> None:
        self.types: frozenset[str] | None = None
        self.levels: tuple[float, float] | None = _LEVELS_DEFAULT
        if value is None:
            return
        if not isinstance(value, dict):
            raise RequestError("event has the wrong type")
        for kind, settings in value.items():
            if kind not in EVENT_TYPES:
                raise RequestError(f'unknown event type "{kind}"')
            if not isinstance(settings, dict):
                raise RequestError(f'event."{kind}" has the wrong type')
            if kind != "audio.levels":
                fields_check(settings, (), f'event."{kind}".')
        self.types = frozenset(value)
        self.levels = _levels_check(value["audio.levels"]) \
            if "audio.levels" in value else None

    def matches(self, event: dict) -> bool:
        """Whether the filter passes a logged event."""
        return self.types is None or event["type"] in self.types


def _levels_check(levels: dict) -> tuple[float, float]:
    fields_check(levels, ("resolution_db", "max_refresh_hz"),
                 'event."audio.levels".')
    resolution_db = levels.get("resolution_db", _LEVELS_DEFAULT[0])
    max_refresh_hz = levels.get("max_refresh_hz", _LEVELS_DEFAULT[1])
    if not _is_number(resolution_db) or not 0.1 <= resolution_db <= 60:
        raise RequestError('event."audio.levels".resolution_db must be '
                           "between 0.1 and 60")
    if not _is_number(max_refresh_hz) or not 1 <= max_refresh_hz <= 31:
        raise RequestError('event."audio.levels".max_refresh_hz must be '
                           "between 1 and 31")
    return resolution_db, max_refresh_hz


def _is_number(value) -> bool:
    # A bool is an int to Python, and is not a number of the protocol.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _call_id_check(params: dict) -> str:
    call_id = params.get("call_id")
    if call_id is None:
        raise RequestError("call_id is required")
    if not isinstance(call_id, str) or not CALL_ID.fullmatch(call_id):
        raise RequestError("call_id must be a call ID")
    return call_id


def _seq_pos_check(params: dict) -> int:
    seq_pos = params.get("seq_pos", 0)
    if not _is_integer(seq_pos) or seq_pos < 0:
        raise RequestError("seq_pos must be 0 or more")
    return seq_pos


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
        self._reader = reader
        self._writer = writer

        self._party: str | None = None
        self._outbox: asyncio.Queue = asyncio.Queue()
        # The task that sends the events of each followed call.
        self._subscriptions: dict[str, asyncio.Task] = {}
        # Follows every call, and adds a subscription for each call. A
        # connection follows every call or single calls, never both, because
        # the notifications of the two would be the same.
        self._all_calls: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._handlers = {
            "rpc.discover": self._rpc_discover,
            "events.discover": self._events_discover,
            "ping": self._ping, "call.start": self._start,
            "call.list": self._list, "call.subscribe": self._subscribe,
            "call.unsubscribe": self._unsubscribe, "call.get": self._get,
            "call.assist": self._assist, "call.stop": self._stop,
            "call.delete": self._delete}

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
        self._outbox.put_nowait({"jsonrpc": "2.0", **message})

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
        task = asyncio.create_task(
            self._handle(self._handlers[method], request_id, params))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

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
    async def _rpc_discover(params: dict) -> dict:
        fields_check(params, ())
        return _document("requests.json")

    @staticmethod
    async def _events_discover(params: dict) -> dict:
        fields_check(params, ())
        return _document("events.json")

    async def _ping(self, params: dict) -> dict:
        fields_check(params, ("client",))
        client = params.get("client")
        if client is None:
            raise RequestError("client is required")
        if client not in PARTIES:
            raise RequestError(f'unknown client "{client}"')
        if self._party is not None and client != self._party:
            raise RequestError(f'client is already "{self._party}"',
                               ErrorCode.CLIENT_ALREADY_SET)
        self._party = client
        return {"version": version("voice-agent"),
                "protocol": PROTOCOL_VERSION}

    async def _start(self, params: dict) -> dict:
        call = self._registry.start(params, self._party)
        await self._registry.run(call)
        return {"call_id": call.call_id}

    async def _list(self, params: dict) -> dict:
        fields_check(params, ("include_ended", "limit", "before"))
        include_ended = params.get("include_ended", True)
        limit = params.get("limit", 20)
        before = params.get("before")
        if not isinstance(include_ended, bool):
            raise RequestError("include_ended has the wrong type")
        if not _is_integer(limit) or not 1 <= limit <= 100:
            raise RequestError("limit must be from 1 to 100")
        if before is not None and (not isinstance(before, str)
                                   or not CALL_ID.fullmatch(before)):
            raise RequestError("before must be a call ID")
        entries, is_more, total = self._registry.summaries(
            include_ended, limit, before)
        return {"call": entries, "more": is_more, "total": total}

    async def _get(self, params: dict) -> dict:
        fields_check(params, ("call_id", "seq_pos", "event"))
        call_id = _call_id_check(params)
        seq_pos = _seq_pos_check(params)
        events = _EventFilter(params.get("event"))
        if events.types is not None and "audio.levels" in events.types:
            raise RequestError("audio.levels events are not logged")
        summary, logged = self._registry.get(call_id)
        return {"call": summary, "seq_pos": len(logged),
                "event": [event for event in logged[seq_pos:]
                          if events.matches(event)]}

    async def _subscribe(self, params: dict) -> dict:
        fields_check(params, ("call_id", "seq_pos", "event"))
        events = _EventFilter(params.get("event"))
        if "call_id" not in params:
            return self._subscribe_all(params, events)
        call_id = _call_id_check(params)
        has_seq_pos = "seq_pos" in params
        seq_pos = _seq_pos_check(params)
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
        # so the reply goes into the outbox before the first event.
        if call is None or call.is_ended:
            # The call has ended: the call log replays, and
            # `subscription.ended` follows once the call has closed.
            logged = self._registry.log_read(call_id) if call is None \
                else call.events.backlog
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
        if self._writer.transport.get_write_buffer_size() \
                > _LEVELS_BACKLOG_BYTES:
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
        fields_check(params, ("call_id",))
        if "call_id" in params:
            tasks = [self._subscriptions.get(_call_id_check(params))]
        else:
            tasks = [self._all_calls, *self._subscriptions.values()]
            self._all_calls = None
        tasks = [task for task in tasks if task is not None]
        for task in tasks:
            task.cancel()
        # Each forwarder sends `subscription.ended` as the forwarder stops,
        # which puts the notification in the outbox before this reply.
        await asyncio.gather(*tasks, return_exceptions=True)
        return {}

    async def _assist(self, params: dict) -> dict:
        call = self._registry.running(_call_id_check(params))
        fields = {name: value for name, value in params.items()
                  if name != "call_id"}
        audio = fields.get("audio")
        if isinstance(audio, dict):
            current = call.start.settings.audio
            self._registry.local_audio_check(call, (
                str(audio.get("input_mode", current.input_mode)),
                str(audio.get("output_mode", current.output_mode))))
        return {"seq": call.assist(self._party, fields)}

    async def _stop(self, params: dict) -> dict:
        fields_check(params, ("call_id", "reason"))
        call_id = _call_id_check(params)
        reason = params.get("reason", "")
        if not isinstance(reason, str):
            raise RequestError("reason has the wrong type")
        return {"seq": self._registry.stop(call_id, self._party, reason)}

    async def _delete(self, params: dict) -> dict:
        fields_check(params, ("call_id",))
        call_id = _call_id_check(params)
        # The call log is the record of the user, which Claude can read but
        # cannot erase.
        if self._party != "user":
            raise RequestError("only the user can delete a call",
                               ErrorCode.NOT_PERMITTED)
        trash = self._registry.delete(call_id)
        if trash is not None:
            await self._registry.trash_erase(trash)
        return {"path": str(self._registry.calls_path / call_id)}
