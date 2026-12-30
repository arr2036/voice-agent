"""Tests for the MCP server, through an in-memory MCP client session."""

import asyncio
import functools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcp.shared.memory import create_connected_server_and_client_session

from voice_agent import mcp_server
from voice_agent.call import CallResources
from voice_agent.daemon import CallRegistry

from test_daemon import ENDED_CALL, ENDED_CALL_ID, _serve


class McpServerTest(unittest.IsolatedAsyncioTestCase):
    """The tools mirror the protocol commands, as the "claude" party."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / ENDED_CALL_ID).mkdir()
        (folder / ENDED_CALL_ID / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        socket_path = folder / "daemon.sock"
        registry = CallRegistry(CallResources(None, None, folder))
        self._server = await asyncio.start_unix_server(
            functools.partial(_serve, registry), path=str(socket_path))
        self._patch = mock.patch.object(mcp_server, "SOCKET_PATH",
                                        socket_path)
        self._patch.start()

    async def asyncTearDown(self) -> None:
        self._patch.stop()
        self._server.close()
        await self._server.wait_closed()
        self._folder.cleanup()

    async def test_the_tools_are_the_protocol_commands(self) -> None:
        async with create_connected_server_and_client_session(
                mcp_server.server) as session:
            tools = {tool.name for tool in (await session.list_tools()).tools}
        self.assertEqual(tools, {"start", "list", "wait_for_event", "assist",
                                 "stop"})

    async def test_list_and_wait_for_event_read_an_ended_call(self) -> None:
        async with create_connected_server_and_client_session(
                mcp_server.server) as session:
            listed = await session.call_tool("list", {})
            waited = await session.call_tool("wait_for_event", {
                "call_id": ENDED_CALL_ID, "seq_pos": 0, "timeout_s": 0,
                "event": ["assist.request", "call.stopped"]})
        # The tools return JSON text, which is what Claude reads.
        calls = json.loads(listed.content[0].text)["call"]
        self.assertEqual([call["call_id"] for call in calls], [ENDED_CALL_ID])
        types = [event["type"]
                 for event in json.loads(waited.content[0].text)["event"]]
        self.assertEqual(types, ["assist.request", "call.stopped"])

    async def test_a_refused_command_fails_the_tool_call(self) -> None:
        async with create_connected_server_and_client_session(
                mcp_server.server) as session:
            result = await session.call_tool("stop",
                                             {"call_id": ENDED_CALL_ID})
        self.assertTrue(result.isError)
        self.assertIn("has ended", result.content[0].text)


if __name__ == "__main__":
    unittest.main()
