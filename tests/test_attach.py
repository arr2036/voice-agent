"""Tests for the terminal interface, driven headless against a test daemon."""

import asyncio
import functools
import json
import tempfile
import unittest
from pathlib import Path

from textual.widgets import DataTable, RichLog

from voice_agent.attach import AttachApp, CallScreen
from voice_agent.call import CallResources
from voice_agent.daemon import CallRegistry

from test_daemon import ENDED_CALL, ENDED_CALL_ID, _serve


class AttachTest(unittest.IsolatedAsyncioTestCase):
    """The list of calls and the call screen, on one ended call."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / f"{ENDED_CALL_ID}.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        self.socket_path = folder / "daemon.sock"
        registry = CallRegistry(CallResources(None, None, folder))
        self._server = await asyncio.start_unix_server(
            functools.partial(_serve, registry), path=str(self.socket_path))

    async def asyncTearDown(self) -> None:
        self._server.close()
        await self._server.wait_closed()
        self._folder.cleanup()

    async def test_the_list_shows_the_call_and_enter_opens_the_call(
            self) -> None:
        app = AttachApp(socket_path=self.socket_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.screen.query_one(DataTable)
            self.assertEqual(table.row_count, 1)
            self.assertEqual(table.get_row_at(0)[0], ENDED_CALL_ID)
            await pilot.press("enter")
            await pilot.pause()
            self.assertIsInstance(app.screen, CallScreen)
            await app.screen.workers.wait_for_complete()
            lines = [str(line.text) for line in
                     app.screen.query_one(RichLog).lines]
            transcript = "\n".join(lines)
            self.assertIn("Them:  Hello?", transcript)
            self.assertIn("Agent: Goodbye.", transcript)
            self.assertIn("Stopped by agent (completed): done", transcript)

    async def test_stopping_an_ended_call_shows_the_daemon_error(self) -> None:
        app = AttachApp(ENDED_CALL_ID, socket_path=self.socket_path)
        async with app.run_test(notifications=True) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+c")
            await pilot.pause()
            messages = [notification.message
                        for notification in app._notifications]
            self.assertIn(f'call "{ENDED_CALL_ID}" has ended', messages)
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, CallScreen)


if __name__ == "__main__":
    unittest.main()
