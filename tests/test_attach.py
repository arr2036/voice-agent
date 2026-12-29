"""Tests for the terminal interface, driven headless against a test daemon."""

import asyncio
import functools
import json
import tempfile
import unittest
from pathlib import Path

from textual.widgets import DataTable, Input, RichLog

from voice_agent.attach import AttachApp, CallScreen
from voice_agent.call import CallResources
from voice_agent.daemon import CallRegistry

from test_daemon import ENDED_CALL, ENDED_CALL_ID, FakeCall, _serve


class AttachTest(unittest.IsolatedAsyncioTestCase):
    """The list of calls and the call screen, on one ended call."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / f"{ENDED_CALL_ID}.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        self.socket_path = folder / "daemon.sock"
        self.registry = CallRegistry(CallResources(None, None, folder))
        self._server = await asyncio.start_unix_server(
            functools.partial(_serve, self.registry),
            path=str(self.socket_path))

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
            await self._screen_workers_wait(app.screen)
            lines = [str(line.text) for line in
                     app.screen.query_one(RichLog).lines]
            transcript = "\n".join(lines)
            self.assertIn("Them:  Hello?", transcript)
            self.assertIn("Agent: Goodbye.", transcript)
            self.assertIn("Stopped by agent (completed): done", transcript)

    async def test_an_ended_call_hides_the_controls(self) -> None:
        app = AttachApp(ENDED_CALL_ID, socket_path=self.socket_path)
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            await self._screen_workers_wait(screen)
            await pilot.pause()
            self.assertFalse(screen.query_one(Input).display)
            self.assertFalse(screen.check_action("stop", ()))
            self.assertFalse(screen.check_action("pause", ()))
            self.assertFalse(screen.check_action("audio", ("take_over",)))
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, CallScreen)

    async def test_a_new_call_joins_the_list_by_itself(self) -> None:
        app = AttachApp(socket_path=self.socket_path)
        async with app.run_test() as pilot:
            table = app.screen.query_one(DataTable)
            await self._rows_wait(pilot, table, 1)
            call = FakeCall("20261229T160000Z", Path(self._folder.name))
            await self.registry.run(call)
            await self._rows_wait(pilot, table, 2)
            # The running call comes first.
            self.assertEqual(table.get_row_at(0)[:2],
                             [call.call_id, "listening"])
            call.end()
            await call.closed.wait()
            while table.get_row_at(0)[1] != "ended":
                await pilot.pause()

    def test_the_audio_keys_show_only_when_the_keys_change_the_modes(
            self) -> None:
        screen = CallScreen("20261229T160000Z")
        screen._state = "listening"
        self.assertTrue(screen.check_action("audio", ("listen_in",)))
        self.assertTrue(screen.check_action("audio", ("take_over",)))
        self.assertFalse(screen.check_action("audio", ("hand_back",)))
        screen._audio = {"input_mode": "agent+user", "output_mode": "user"}
        self.assertFalse(screen.check_action("audio", ("take_over",)))
        self.assertTrue(screen.check_action("audio", ("hand_back",)))

    @staticmethod
    async def _screen_workers_wait(screen) -> None:
        # `workers` is the manager of the whole app, and the worker of the
        # list follows the calls for as long as the app runs, so only the
        # workers of this screen are waited for. A finished worker leaves the
        # manager, and an empty list would wait for every worker.
        workers = [worker for worker in screen.workers
                   if worker.node is screen]
        if workers:
            await screen.workers.wait_for_complete(workers)

    @staticmethod
    async def _rows_wait(pilot, table: DataTable, count: int) -> None:
        # Each pause lets the app handle the messages that have arrived.
        async with asyncio.timeout(5):
            while table.row_count < count:
                await pilot.pause()

if __name__ == "__main__":
    unittest.main()
