"""Tests for the terminal interface, driven headless against a test daemon."""

import asyncio
import functools
import json
import tempfile
import unittest
from pathlib import Path

from textual.widgets import Checkbox, DataTable, Input, RichLog, TextArea

from voice_agent.attach import (AttachApp, CallScreen, FactRow, NewCallScreen,
                                to_address)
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
            self.assertEqual(screen._levels, {"input": 0.0, "output": 0.0,
                                              "is_speech": False})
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

    def test_to_address(self) -> None:
        self.assertEqual(to_address("+1 (613) 555-0142"), "tel:+16135550142")
        self.assertEqual(to_address("sip:alice@example.com"),
                         "sip:alice@example.com")

    async def test_the_form_builds_the_start_request(self) -> None:
        app = AttachApp(socket_path=self.socket_path)
        async with app.run_test(notifications=True) as pilot:
            await pilot.pause()
            await pilot.press("n")
            await pilot.pause()
            screen = app.screen
            self.assertIsInstance(screen, NewCallScreen)
            await pilot.press(*"+1 613 555 0123")
            screen.query_one("#goal", TextArea).text = "Book a table."
            # Enter moves from the description to the value, and from the
            # value of the last row to a new row.
            rows = list(screen.query(FactRow))
            rows[0].query_one(".fact-key", Input).focus()
            await pilot.press(*"party size", "enter", "2", "enter")
            await pilot.pause()
            # An empty fact is left out.
            rows = list(screen.query(FactRow))
            self.assertEqual(len(rows), 2)
            # Every row shows in full, below the row before.
            self.assertEqual(rows[1].region.y,
                             rows[0].region.y + rows[0].region.height)
            self.assertIs(app.focused, rows[1].query_one(".fact-key", Input))
            # Enter on the empty last row moves on, and adds no row.
            await pilot.press("enter", "enter")
            await pilot.pause()
            self.assertEqual(len(screen.query(FactRow)), 2)
            self.assertEqual(app.focused.id, "principal")
            screen.query_one("#debug", Checkbox).value = True
            request = screen.request()
            self.assertEqual(request["to"], "tel:+16135550123")
            self.assertEqual(request["brief"], {
                "goal": "Book a table.", "may_give_out": {"party size": "2"},
                "principal_name": None, "agent_request_user_assist": True})
            self.assertEqual(request["audio"], {
                "input_device": None, "output_device": None,
                "mute_while_speaking": False, "save": True})
            self.assertTrue(request["debug"])
            # The test daemon has no SIP trunk, so the daemon refuses the
            # call, and the form stays open with the error.
            await pilot.press("ctrl+s")
            # Each pause lets the app handle the reply once the reply has
            # arrived.
            async with asyncio.timeout(5):
                while not app._notifications:
                    await pilot.pause()
            self.assertIsInstance(app.screen, NewCallScreen)
            messages = [notification.message
                        for notification in app._notifications]
            self.assertTrue(any("SIP" in message for message in messages),
                            messages)
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, NewCallScreen)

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
