"""The subscriptions of one connection: the calls that the connection follows,
the events that the client gets, and the tasks that send the events.
"""

import asyncio
import functools
import math
from collections.abc import Callable

from .events import time_now
from .settings import ErrorCode, RequestError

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


class EventFilter:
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


def logged_filter(value: dict | None) -> EventFilter:
    """Return the event filter of `call.get` or `call.wait`, which return
    logged events only."""
    events = EventFilter(value)
    if events.types is not None and "audio.levels" in events.types:
        raise RequestError("audio.levels events are not logged")
    return events


class Subscriptions:
    """The calls that one connection follows.

    `send` sends one JSON-RPC message to the client, and `is_behind` returns
    whether the client reads more slowly than the daemon sends.
    """

    def __init__(self, registry, send: Callable[[dict], None],
                 is_behind: Callable[[], bool]) -> None:
        self._registry = registry
        self._send = send
        self._is_behind = is_behind

        # By call ID, the task that sends the events of the call.
        self._calls: dict[str, asyncio.Task] = {}
        # The task that follows every call, and adds a task to `_calls` for
        # each call. A connection follows either every call or single calls,
        # because following both would send each event of a call twice.
        self._all_calls: asyncio.Task | None = None

    def close(self) -> None:
        """Cancel every task, once the connection has closed. The function
        does not wait for the tasks to stop."""
        if self._all_calls is not None:
            self._all_calls.cancel()
        for task in list(self._calls.values()):
            task.cancel()

    def _notify(self, call_id: str, event: dict) -> None:
        """Send an event of a call as a notification: the method is the type
        of the event, and the parameters carry the call ID."""
        self._send({"method": event["type"],
                    "params": {"call_id": call_id,
                               **{name: value for name, value in event.items()
                                  if name != "type"}}})

    async def subscribe(self, params: dict) -> dict:
        """Serve `call.subscribe`."""
        events = EventFilter(params.get("event"))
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
        if call_id in self._calls:
            raise RequestError(f'already subscribed to call "{call_id}" on '
                               "this connection",
                               ErrorCode.ALREADY_SUBSCRIBED)
        # The task that sends the events starts after the handler returns,
        # so the reply goes out before the first event.
        if call is None or call.is_ended:
            # The call has ended: the call log replays, and
            # `subscription.ended` follows once the call has closed.
            logged = self._registry.events(call_id)
            self._calls[call_id] = asyncio.create_task(
                self._replay(call_id, call, logged[seq_pos:], events))
            return {"seq_pos": len(logged) if has_seq_pos else None}
        queue = call.events.subscribe(seq_pos if has_seq_pos
                                      else call.events.seq)
        self._calls[call_id] = asyncio.create_task(
            self._forward(call, queue, events))
        return {"seq_pos": call.events.seq if has_seq_pos else None}

    def _subscribe_all(self, params: dict, events: EventFilter) -> dict:
        if "seq_pos" in params:
            raise RequestError("seq_pos needs a call_id")
        if self._all_calls is not None:
            raise RequestError("already subscribed to every call on this "
                               "connection", ErrorCode.ALREADY_SUBSCRIBED)
        if self._calls:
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
                      events: EventFilter) -> None:
        try:
            for event in logged:
                if events.matches(event):
                    self._notify(call_id, event)
            if call is not None:
                await call.closed.wait()
        finally:
            self._calls.pop(call_id, None)
            self._ended_send(call_id)

    async def _forward_all(self, starts: asyncio.Queue, running: list,
                           events: EventFilter) -> None:
        try:
            # 1. A running call sends the events from now on. A call that
            # has already ended has no event left to send.
            for call in running:
                if not call.is_ended:
                    self._calls[call.call_id] = asyncio.create_task(
                        self._forward(call,
                                      call.events.subscribe(call.events.seq),
                                      events))
            # 2. A new call sends every event, from `call.started` on.
            while True:
                match await starts.get():
                    case ("start", call):
                        self._calls[call.call_id] = \
                            asyncio.create_task(self._forward(
                                call, call.events.subscribe(0), events))
                    case ("deleted", call_id):
                        self._send({"method": "call.deleted",
                                    "params": {"call_id": call_id,
                                               "time": time_now()}})
        finally:
            self._registry.starts_unsubscribe(starts)
            forwarders = list(self._calls.values())
            for task in forwarders:
                task.cancel()
            # Each forwarder sends `subscription.ended` as the forwarder
            # stops, before the reply to `call.unsubscribe`.
            await asyncio.gather(*forwarders, return_exceptions=True)

    def _levels_send(self, call_id: str, event: dict) -> None:
        # A connection that falls behind loses meter readings, never logged
        # events, so that a stalled client cannot grow the daemon's memory.
        if self._is_behind():
            return
        self._notify(call_id, event)

    def _ended_send(self, call_id: str) -> None:
        self._send({"method": "subscription.ended",
                    "params": {"call_id": call_id, "time": time_now()}})

    async def _forward(self, call, queue: asyncio.Queue,
                       events: EventFilter) -> None:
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
            self._calls.pop(call.call_id, None)
            self._ended_send(call.call_id)

    async def unsubscribe(self, params: dict) -> dict:
        """Serve `call.unsubscribe`."""
        if "call_id" in params:
            tasks = [self._calls.get(params["call_id"])]
        else:
            tasks = [self._all_calls, *self._calls.values()]
            self._all_calls = None
        tasks = [task for task in tasks if task is not None]
        for task in tasks:
            task.cancel()
        # Each forwarder sends `subscription.ended` as the forwarder stops,
        # which sends the notification before this reply.
        await asyncio.gather(*tasks, return_exceptions=True)
        return {}
