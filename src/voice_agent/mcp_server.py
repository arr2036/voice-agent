"""The MCP server: Claude starts, follows, and steers calls through the daemon.

`voice-agent mcp` serves MCP over stdio. Each tool sends one request of the
daemon protocol in docs/protocol.md, as the "claude" party. The server keeps
no state between tool calls: each tool call opens a connection of its own,
so a new Claude session finds the calls of an earlier session with `list`.

The server also offers the MCP events extension
(`io.modelcontextprotocol/events`), with one event type, `call.event`. A
subscription to `call.event` holds a daemon `call.subscribe` for as long as
the subscription lasts, and passes on each event of the call as an MCP
event. The extension needs Claude Code 2.1.345 or later, started with
`CLAUDE_CODE_EXPERIMENTAL_MCP_EVENTS=1`.

To add the server to Claude Code:

    claude mcp add --scope user voice-agent -- voice-agent mcp
"""

import argparse
import asyncio
import contextlib
import itertools
from collections.abc import AsyncIterator
from typing import Any

from mcp import Method
from mcp.server.extension import Extension
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import NotificationParams, RequestParams, Result
from pydantic import ConfigDict, Field
from pydantic.alias_generators import to_camel

from .paths import SOCKET_PATH
from .protocol import ControlClient, ControlError
from .validation import document

_INSTRUCTIONS = """\
Places phone calls through a voice agent, and lets you follow and steer the
agent during the call. The daemon runs the calls. The tools only send
requests, so a call keeps running between tool calls.

To run a call:
1. start: give the destination URI and the brief. Keep the call_id of the
   result.
2. Follow the call through the call.event events of this server, with the
   arguments {"call_id": <call_id>, "event": ["assist.request",
   "call.stopped"]}, to wake only when the agent asks for help or the call
   ends. Without MCP events, follow the call with wait, with the same event
   types: pass seq_pos 0 the first time, and the seq_pos of the result
   every time after. get reads the call and its events at once.
3. assist: answer an assist.request (pass its assist_id) within its
   timeout_s, if the request has one, or guide the agent unprompted
   (assist_id null). Facts go in brief.may_give_out.
4. stop: end the call, if the agent has not ended the call already.
5. After the call ends, call wait with event ["call.verdict"], and with the
   seq_pos of the last result, or 0. The result holds what the call achieved:
   the outcome, a summary, the facts worth keeping, and the next step for the
   user. Claude judges the transcript in a separate request, some seconds
   after the call. The outcome can differ from the code of call.stopped, in
   which the agent grades its own work. Trust the verdict. An empty result
   before timeout_s passes means that the call has no verdict.

Every event, and the logs of ended calls, stay available to list and get
after the call ends.
"""

# The identifier of the MCP events extension.
EVENTS_EXTENSION = "io.modelcontextprotocol/events"

# The one event type of the server: an event of a call.
EVENT_NAME = "call.event"

# The key of the subscription ID in the `_meta` of the events extension.
_SUBSCRIPTION_KEY = "io.modelcontextprotocol/subscriptionId"

# The events extension recommends a heartbeat every 30 s, and the client
# treats a stream as dead after three missed heartbeats.
_HEARTBEAT_MS = 30_000


class _WireModel(RequestParams):
    """Parameters with the camelCase names of the wire."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class _WireNotification(NotificationParams):
    """Notification parameters with the camelCase names of the wire."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True,
                              serialize_by_alias=True)


class ListEventsParams(_WireModel):
    """The parameters of `events/list`."""

    cursor: str | None = None


class ListEventsResult(Result):
    """The result of `events/list`."""

    events: list[dict[str, Any]]


class StreamEventsParams(_WireModel):
    """The parameters of `events/stream`."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    cursor: str | None = None
    max_age_ms: int | None = None
    heartbeat_ms: int | None = None


class StreamEventsResult(Result):
    """The result of `events/stream`, sent when the subscription ends."""


class ActiveParams(_WireNotification):
    """`notifications/events/active`: the subscription runs."""

    cursor: str | None
    truncated: bool
    heartbeat_ms: int


class EventParams(_WireNotification):
    """`notifications/events/event`: one event of the subscription."""

    event_id: str
    name: str
    timestamp: str
    data: dict[str, Any]
    cursor: str | None


class HeartbeatParams(_WireNotification):
    """`notifications/events/heartbeat`: the subscription still runs."""

    cursor: str | None


_LIST = Method("events/list", ListEventsParams, ListEventsResult)
_STREAM = Method("events/stream", StreamEventsParams, StreamEventsResult)
_ACTIVE = Method("notifications/events/active", ActiveParams)
_EVENT = Method("notifications/events/event", EventParams)
_HEARTBEAT = Method("notifications/events/heartbeat", HeartbeatParams)


def _event_descriptor() -> dict[str, Any]:
    """Return the `events/list` entry of `call.event`, with the schemas of
    the daemon protocol."""
    requests = document("requests.json")["components"]["schemas"]
    # audio.levels is a meter for a screen, many times a second, and is no
    # use to a model.
    types = [kind for kind in requests["EventType"]["enum"]
             if kind != "audio.levels"]
    return {
        "name": EVENT_NAME,
        "description": (
            "An event of a call, in the form of the call log: type, time, "
            "seq, and the fields that docs/protocol-reference.md lists for "
            "the type. With call_id, the events of one call; the cursor is "
            "the seq of the last event, and a subscription with a cursor "
            "replays the logged events after the cursor. Without call_id, "
            "the new events of every call, without a cursor. A subscription "
            "to a running call ends before the call.verdict event, which the "
            "wait tool returns."),
        "delivery": ["push"],
        "inputSchema": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "call_id": {"type": "string",
                            "description": "The call to follow. Without "
                                           "call_id, every call."},
                "event": {"type": "array", "items": {"enum": types},
                          "description": "The event types to receive. "
                                         "Without event, every type."}}},
        "payloadSchema": {
            "type": "object", "required": ["call_id", "type", "time"],
            "properties": {"call_id": {"type": "string"},
                           "type": {"enum": types},
                           "time": {"type": "string", "format": "date-time"},
                           "seq": {"type": "integer", "minimum": 1}}},
    }


async def _call_events(client: ControlClient, arguments: dict[str, Any],
                       cursor: str | None) -> AsyncIterator[dict]:
    """Yield `{"call_id", "event"}` for each event that a subscription with
    `arguments` receives, after `cursor`."""
    types = arguments.get("event")
    event_filter = None if types is None else {kind: {} for kind in types}
    call_id = arguments.get("call_id")
    if call_id is None:
        async with client.calls_follow(types) as messages:
            async for message in messages:
                if "event" in message:
                    yield message
        return
    seq_pos = None if cursor is None else int(cursor)
    async for event in client.subscribe(call_id, seq_pos=seq_pos,
                                        event=event_filter):
        yield {"call_id": call_id, "event": event}


async def _queue_fill(events: AsyncIterator[dict],
                      queue: asyncio.Queue) -> None:
    """Put each event on `queue`, then None at the end of the events."""
    try:
        async for message in events:
            queue.put_nowait(message)
    finally:
        queue.put_nowait(None)


class CallEvents(Extension):
    """The MCP events extension, with the events of calls as `call.event`.

    `events/stream` runs for as long as the subscription lasts: the
    notifications of the subscription go out on the response stream of the
    request, and the result goes out when the daemon ends the subscription.
    A client ends the subscription early by cancelling the request.
    """

    identifier = EVENTS_EXTENSION

    def __init__(self) -> None:
        self._subscription_ids = itertools.count(1)

    def methods(self):
        return [_LIST.server_binding(self._list),
                _STREAM.server_binding(self._stream)]

    @staticmethod
    async def _list(_ctx, _params: ListEventsParams) -> ListEventsResult:
        return ListEventsResult(events=[_event_descriptor()])

    async def _stream(self, ctx,
                      params: StreamEventsParams) -> StreamEventsResult:
        """Pass on the events of a subscription. See the numbered steps."""
        if params.name != EVENT_NAME:
            raise ValueError(f'unknown event "{params.name}"')
        meta = {_SUBSCRIPTION_KEY: next(self._subscription_ids)}
        heartbeat_ms = params.heartbeat_ms or _HEARTBEAT_MS
        # Only the events of one call have a seq that a client can resume
        # from.
        has_cursor = "call_id" in params.arguments
        cursor = params.cursor if has_cursor else None
        queue: asyncio.Queue = asyncio.Queue()
        async with ControlClient("claude", SOCKET_PATH) as client:
            # 1. The daemon subscription runs on a task of its own, so that a
            # heartbeat that waits for an event never cancels the
            # subscription.
            filler = asyncio.create_task(_queue_fill(
                _call_events(client, params.arguments, cursor), queue))
            try:
                # 2. The subscription is active once the daemon accepts the
                # subscription.
                await ctx.session.notify(_ACTIVE, ActiveParams(
                    cursor=cursor, truncated=False, heartbeat_ms=heartbeat_ms,
                    meta=meta))
                # 3. Each event goes out as it arrives, and a heartbeat goes
                # out after each quiet interval.
                while True:
                    try:
                        message = await asyncio.wait_for(
                            queue.get(), heartbeat_ms / 1000)
                    except TimeoutError:
                        await ctx.session.notify(_HEARTBEAT, HeartbeatParams(
                            cursor=cursor, meta=meta))
                        continue
                    if message is None:
                        break
                    event = message["event"]
                    if has_cursor:
                        cursor = str(event["seq"])
                    await ctx.session.notify(_EVENT, EventParams(
                        event_id=f"{message['call_id']}/{event['seq']}",
                        name=EVENT_NAME, timestamp=event["time"],
                        data={"call_id": message["call_id"], **event},
                        cursor=cursor, meta=meta))
            finally:
                filler.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await filler
        # 4. The daemon ended the subscription: the call has closed.
        return StreamEventsResult(meta=meta)


# The SDK logs every tool call at INFO, which only clutters the MCP log of
# the client.
server = MCPServer("voice-agent", instructions=_INSTRUCTIONS,
                   log_level="WARNING", extensions=[CallEvents()])


async def _request(method: str, **params) -> dict:
    """Send one request as Claude, and return the result. A refused request
    raises, so the tool call fails with the daemon's error.

    A parameter set to None goes out as absent, so that the daemon applies
    the default of the parameter. `event`, a list of event types, goes out
    as the event filter of the protocol.
    """
    params = {name: value for name, value in params.items()
              if value is not None}
    if "event" in params:
        params["event"] = {kind: {} for kind in params["event"]}
    try:
        async with ControlClient("claude", SOCKET_PATH) as client:
            return await client.request(method, **params)
    except ControlError as error:
        # The SDK hides the text of any other exception from the client.
        raise ToolError(str(error)) from error


@server.tool()
async def start(to: str, brief: dict, audio: dict | None = None,
                debug: bool = False) -> dict:
    """Start a call, and return the call_id.

    to: who to call, as a URI: tel:+15555550134, sip:sam@example.com,
    local: (the user is the other person, and answers the call in
    voice-agent attach), or simulated: (a scripted test caller).
    brief: what the agent calls for, with these fields:
      goal (required): what the agent calls to achieve.
      may_give_out: facts the agent may tell the other person, each key
        describing its value, such as {"callback number": "555 0134"}.
        Anything not listed stays private.
      private_fact: facts the agent gives out without you or the agent
        seeing them, each key naming the fact, such as
        {"account PIN": {"source": "keychain"}}. The value comes from the
        keychain item that the user added for that name. Ask the user for
        the name, never for the value.
      principal_name: the person the agent calls for. Null keeps the name
        private.
      assist_request_allowed: true lets the agent ask for help during
        the call.
    audio: optional audio settings, as docs/protocol-reference.md
    describes, such as {"save": true}.
    debug: also log the diagnostic events.
    """
    return await _request("call.start", to=to, brief=brief, audio=audio,
                          debug=debug)


@server.tool(name="list")
async def list_calls(include_ended: bool = True, limit: int = 20) -> dict:
    """List the calls, running calls first, each with its state, goal, open
    assist requests, and the last thing said."""
    return await _request("call.list", include_ended=include_ended,
                          limit=limit)


@server.tool()
async def search(text: str, limit: int = 20) -> dict:
    """Search the transcripts of every call, running and ended, newest call
    first. A search covers what every party said, the goal, the number or
    address called, the guidance, why the call ended, and the verdict.

    text: words that must all occur in the same line, in any order, such as
    "refund account". Double quotes keep words together, such as
    "\"reference number\"".
    """
    return await _request("call.search", text=text, limit=limit)


@server.tool()
async def get(call_id: str, seq_pos: int = 0,
              event: list[str] | None = None) -> dict:
    """Return the summary of a call, and the logged events of the call after
    seq_pos, at once.

    seq_pos: the seq read up to. Pass the seq_pos of the previous result,
    so that no event is read twice.
    event: the event types to return, such as ["assist.request",
    "call.stopped"]. An empty list returns the summary alone. Null returns
    every type.
    """
    return await _request("call.get", call_id=call_id, seq_pos=seq_pos,
                          event=event)


@server.tool()
async def wait(call_id: str, seq_pos: int, event: list[str] | None = None,
               timeout_s: float = 60) -> dict:
    """Wait for logged events of a call after seq_pos, and return the
    events.

    seq_pos: the seq read up to. Pass 0 the first time, and the seq_pos of
    the previous result every time after, so that no event is missed or
    read twice.
    event: the event types to wait for, such as ["assist.request",
    "call.stopped"]. Null waits for any event. After the call has ended,
    ["call.verdict"] waits for the verdict on the call.
    timeout_s: the longest wait, up to 300 seconds. When the wait passes
    without a matching event, the result has an empty event list.
    """
    return await _request("call.wait", call_id=call_id, seq_pos=seq_pos,
                          event=event, timeout_s=timeout_s)


# The parameters of a tool are the parameters of the protocol method, so the
# tool takes every parameter of `call.assist`.
@server.tool()
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
async def assist(call_id: str, assist_id: int | None = None,
                 text: str | None = None, brief: dict | None = None,
                 audio: dict | None = None, debug: bool | None = None,
                 keys: str | None = None) -> dict:
    """Guide the agent, give the agent facts, change the audio modes, or
    press keys on the phone keypad.

    assist_id: the assist.request this answers, or null for unprompted
    guidance.
    text: guidance for the agent, which the other person never hears.
    brief: a partial brief update, such as
    {"may_give_out": {"callback number": "555 0134"}}.
    audio: new audio modes, such as {"output_mode": "none"} to pause the
    agent and {"output_mode": "agent"} to resume. {"output_mode": "user"}
    asks the user to take the call over, and the agent carries on until the
    user accepts.
    debug: turn the diagnostic events on or off.
    keys: keys to press on the phone keypad for the agent, such as "1" for an
    automated menu: digits, *, #, and A to D.
    """
    return await _request("call.assist", call_id=call_id,
                          assist_id=assist_id, text=text, brief=brief,
                          audio=audio, debug=debug, keys=keys)


@server.tool()
async def stop(call_id: str, reason: str = "") -> dict:
    """End a call. The reason goes into the log of the call."""
    return await _request("call.stop", call_id=call_id, reason=reason)


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Serve MCP over stdio until the client closes stdin."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    server.run("stdio")
