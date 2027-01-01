"""The assist requests of the agent on one call.

`AssistRequests` numbers and publishes each request, checks that a request can
still get an answer, and ends a request that passes the time limit.
"""

import asyncio

from .conversation import Conversation
from .events import EventBus
from .settings import ErrorCode, RequestError
from .summary import call_summary


class AssistRequests:
    """Every assist request of one call. The events of the call hold the
    requests and the answers, and `AssistRequests` holds only the timers."""

    def __init__(self, call_id: str, events: EventBus,
                 conversation: Conversation) -> None:
        self._call_id = call_id
        self._events = events
        self._conversation = conversation

        # The timers of the requests that have a time limit.
        self._timers: list[asyncio.TimerHandle] = []

    def close(self) -> None:
        """Cancel every timer, at the end of the call."""
        for timer in self._timers:
            timer.cancel()

    def answer_check(self, assist_id) -> None:
        """Refuse an answer to an assist request that does not exist, or that
        has an answer already."""
        if not any(event["type"] == "assist.request"
                   and event["assist_id"] == assist_id
                   for event in self._events.backlog):
            raise RequestError(f'unknown assist "{assist_id}"',
                               ErrorCode.UNKNOWN_ASSIST)
        if any(event["type"] == "assist.action"
               and event["assist_id"] == assist_id
               for event in self._events.backlog):
            raise RequestError(f'assist "{assist_id}" is already answered',
                               ErrorCode.UNKNOWN_ASSIST)
        if any(event["type"] == "assist.timeout"
               and event["assist_id"] == assist_id
               for event in self._events.backlog):
            raise RequestError(f'assist "{assist_id}" has timed out',
                               ErrorCode.UNKNOWN_ASSIST)

    def request(self, request: dict) -> None:
        """Number and publish an assist request of the agent.

        A request for the user to listen in or take over changes no mode.
        The user decides, and the agent carries on until a client joins.
        """
        assist_id = 1 + sum(event["type"] == "assist.request"
                            for event in self._events.backlog)
        self._events.publish("assist.request", assist_id=assist_id,
                            **request)
        notice = (f"You asked for help, as assist request {assist_id}, in "
                  f"mode {request['mode']}: {request['reason']}")
        if request["mode"] != "text":
            notice += (". The user has not joined the call yet. Carry on with "
                       "the call until guidance tells you that the user has "
                       "joined.")
        self._conversation.notice(notice)
        if request["timeout_s"] is not None:
            self._timers.append(asyncio.get_running_loop().call_later(
                request["timeout_s"], self._expire, assist_id))

    def _expire(self, assist_id: int) -> None:
        """End an assist request that nobody has answered in time, and let
        the agent say so at once."""
        if not any(request["assist_id"] == assist_id for request
                   in call_summary(self._call_id, self._events.backlog)
                   ["assist_open"]):
            return
        self._events.publish("assist.timeout", assist_id=assist_id)
        self._conversation.notice(
            f"Nobody answered assist request {assist_id} in time, and the "
            "request is over. Carry on without the answer.")
        self._conversation.reply_request()
