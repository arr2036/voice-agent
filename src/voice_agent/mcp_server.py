"""The MCP server: Claude starts, follows, and steers calls through the daemon.

`voice-agent mcp` serves MCP over stdio. Each tool is one command of the
daemon protocol in docs/protocol.md, with the same name and the same fields,
sent as the "claude" party. The server keeps no state: each tool call opens
a connection of its own, so a new Claude session finds the calls of an
earlier session with `list`.

To add the server to Claude Code:

    claude mcp add --scope user voice-agent -- voice-agent mcp
"""

import argparse

from mcp.server.fastmcp import FastMCP

from .paths import SOCKET_PATH
from .protocol import ControlClient

_INSTRUCTIONS = """\
Places phone calls through a voice agent, and lets you follow and steer the
agent during the call. The daemon runs the calls. The tools only send
commands, so a call keeps running between tool calls.

To run a call:
1. start: give the destination URI and the brief. Keep the reply's call_id.
2. wait_for_event: pass seq_pos 0 the first time, and the reply's seq_pos
   every time after, with event ["assist.request", "call.stopped"] to wake only when
   the agent asks for help or the call ends.
3. assist: answer an assist_request (pass its assist_id), or guide the agent
   unprompted (assist_id null). Facts go in brief.may_give_out.
4. stop: end the call, if the agent has not ended the call already.

Every event, and the logs of ended calls, stay available to list and
wait_for_event after the call ends.
"""

# The SDK logs every tool call at INFO, which only clutters the MCP log of
# the client.
server = FastMCP("voice-agent", instructions=_INSTRUCTIONS,
                 log_level="WARNING")


async def _request(command: str, **fields) -> dict:
    """Send one command as Claude, and return the reply without the
    protocol fields. A refused command raises, so the tool call fails with
    the daemon's error."""
    async with ControlClient("claude", SOCKET_PATH) as client:
        reply = await client.request(command, **fields)
    return {name: value for name, value in reply.items()
            if name not in ("response_id", "response")}


@server.tool()
async def start(to: str, brief: dict, audio: dict | None = None,
                debug: bool = False) -> dict:
    """Start a call, and return the call_id.

    to: who to call, as a URI: tel:+18005550100, sip:alice@example.com,
    local: (the user at this computer is the other person), or simulated:
    (a scripted test caller).
    brief: what the agent calls for, with these fields:
      goal (required): what the agent calls to achieve.
      may_give_out: facts the agent may tell the other person, each key
        describing its value, such as {"callback number": "555 0134"}.
        Anything not listed stays private.
      principal_name: the person the agent calls for. Null keeps the name
        private.
      assist_request_allowed: true lets the agent ask for help during
        the call.
    audio: optional audio settings, as docs/protocol.md describes, such as
    {"save": true}.
    debug: also log the diagnostic events.
    """
    fields = {"to": to, "brief": brief, "debug": debug}
    if audio is not None:
        fields["audio"] = audio
    return await _request("start", **fields)


@server.tool(name="list")
async def list_calls(include_ended: bool = True, limit: int = 20) -> dict:
    """List the calls, running calls first, each with its state, goal, open
    assist requests, and the last thing said."""
    return await _request("list", include_ended=include_ended, limit=limit)


@server.tool()
async def wait_for_event(call_id: str, seq_pos: int, timeout_s: float = 60,
                         event: list[str] | None = None) -> dict:
    """Wait for events of a call after seq_pos, and return the events.

    seq_pos: the seq read up to. Pass the seq_pos of the previous reply, so
    that no event is missed or read twice.
    timeout_s: the longest wait, up to 300 seconds. When the wait passes
    without a matching event, the reply has an empty event list.
    event: the event types to wait for, such as ["assist.request", "call.stopped"].
    Null waits for any event.
    """
    fields = {"call_id": call_id, "seq_pos": seq_pos, "timeout_s": timeout_s}
    if event is not None:
        fields["event"] = event
    return await _request("wait_for_event", **fields)


# The parameters of a tool are the fields of the protocol command, so the
# tool takes every field of `assist`.
@server.tool()
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
async def assist(call_id: str, assist_id: int | None = None,
                 text: str | None = None, brief: dict | None = None,
                 audio: dict | None = None, debug: bool | None = None,
                 keys: str | None = None) -> dict:
    """Guide the agent, give the agent facts, change the audio modes, or
    press keys on the phone keypad.

    assist_id: the assist_request this answers, or null for unprompted
    guidance.
    text: guidance for the agent, which the other person never hears.
    brief: a partial brief update, such as
    {"may_give_out": {"callback number": "555 0134"}}.
    audio: new audio modes, such as {"output_mode": "none"} to pause the
    agent and {"output_mode": "agent"} to resume.
    debug: turn the diagnostic events on or off.
    keys: keys to press on the phone keypad for the agent, such as "1" for an
    automated menu: digits, *, #, and A to D.
    """
    fields = {"call_id": call_id, "assist_id": assist_id}
    for name, value in (("text", text), ("brief", brief), ("audio", audio),
                        ("debug", debug), ("keys", keys)):
        if value is not None:
            fields[name] = value
    return await _request("assist", **fields)


@server.tool()
async def stop(call_id: str, reason: str = "") -> dict:
    """End a call. The reason goes into the log of the call."""
    return await _request("stop", call_id=call_id, reason=reason)


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Serve MCP over stdio until the client closes stdin."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    server.run("stdio")
