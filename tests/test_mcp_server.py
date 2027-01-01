"""Tests for the MCP server, through an in-process MCP client."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcp import Client, MCPError
from mcp.client.extension import ClientExtension

from voice_agent import mcp_server
from voice_agent.call import CallResources
from voice_agent.registry import CallRegistry
from voice_agent.server import UnixServer
from voice_agent.transport import UnixTransport

from test_daemon import ENDED_CALL, ENDED_CALL_ID


class _EventsSeen(ClientExtension):
    """Keeps every `call.event` notification that the client receives."""

    identifier = mcp_server.EVENTS_EXTENSION

    def __init__(self) -> None:
        self.events: list[mcp_server.EventParams] = []
        self.active: list[mcp_server.ActiveParams] = []

    def notifications(self):
        return [mcp_server._EVENT.client_binding(self._event),
                mcp_server._ACTIVE.client_binding(self._active)]

    async def _event(self, params: mcp_server.EventParams) -> None:
        self.events.append(params)

    async def _active(self, params: mcp_server.ActiveParams) -> None:
        self.active.append(params)


class McpServerTest(unittest.IsolatedAsyncioTestCase):
    """The tools send the protocol methods as the "claude" party, and the
    events extension passes on the events of calls."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / ENDED_CALL_ID).mkdir()
        (folder / ENDED_CALL_ID / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        socket_path = folder / "daemon.sock"
        registry = CallRegistry(CallResources(None, None, folder))
        self._server = UnixServer(registry, socket_path)
        await self._server.start()
        self._patch = mock.patch("voice_agent.protocol.transport_load",
                                 lambda: UnixTransport(socket_path))
        self._patch.start()

    async def asyncTearDown(self) -> None:
        self._patch.stop()
        await self._server.close()
        self._folder.cleanup()

    async def test_the_tools_are_the_protocol_methods(self) -> None:
        async with Client(mcp_server.server) as client:
            tools = {tool.name for tool in (await client.list_tools()).tools}
        self.assertEqual(tools, {"start", "list", "search", "get", "wait",
                                 "assist", "stop"})

    async def test_list_and_get_read_an_ended_call(self) -> None:
        async with Client(mcp_server.server) as client:
            listed = await client.call_tool("list", {})
            got = await client.call_tool("get", {
                "call_id": ENDED_CALL_ID,
                "event": ["assist.request", "call.stopped"]})
        # The tools return JSON text, which is what Claude reads.
        calls = json.loads(listed.content[0].text)["call"]
        self.assertEqual([call["call_id"] for call in calls], [ENDED_CALL_ID])
        types = [event["type"]
                 for event in json.loads(got.content[0].text)["event"]]
        self.assertEqual(types, ["assist.request", "call.stopped"])

    async def test_a_refused_request_fails_the_tool_call(self) -> None:
        async with Client(mcp_server.server) as client:
            result = await client.call_tool("assist",
                                            {"call_id": ENDED_CALL_ID,
                                             "text": "Hello"})
        self.assertTrue(result.is_error)
        self.assertIn("has ended", result.content[0].text)

    async def test_the_server_lists_the_call_event(self) -> None:
        async with Client(mcp_server.server) as client:
            self.assertIn(mcp_server.EVENTS_EXTENSION,
                          client.server_capabilities.extensions)
            result = await client.request(mcp_server._LIST,
                                          mcp_server.ListEventsParams())
        event, = result.events
        self.assertEqual((event["name"], event["delivery"]),
                         ("call.event", ["push"]))
        self.assertNotIn("audio.levels", event["inputSchema"]["properties"]
                         ["event"]["items"]["enum"])

    async def test_a_stream_replays_a_call_after_the_cursor(self) -> None:
        seen = _EventsSeen()
        async with Client(mcp_server.server, extensions=[seen]) as client:
            # The call has ended, so the stream ends after the replay.
            await client.request(mcp_server._STREAM,
                                 mcp_server.StreamEventsParams(
                                     name="call.event", cursor="4",
                                     arguments={"call_id": ENDED_CALL_ID}))
        self.assertEqual(seen.active[0].cursor, "4")
        self.assertEqual([event.cursor for event in seen.events],
                         ["5", "6", "7"])
        self.assertEqual(seen.events[1].data["type"], "call.stopped")
        self.assertEqual(seen.events[1].data["call_id"], ENDED_CALL_ID)
        self.assertEqual(seen.events[1].event_id, f"{ENDED_CALL_ID}/6")

    async def test_a_stream_of_an_unknown_event_is_refused(self) -> None:
        async with Client(mcp_server.server) as client:
            with self.assertRaises(MCPError):
                await client.request(mcp_server._STREAM,
                                     mcp_server.StreamEventsParams(
                                         name="call.dance"))


if __name__ == "__main__":
    unittest.main()
