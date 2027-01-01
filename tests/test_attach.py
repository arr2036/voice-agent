"""Tests for the terminal interface, driven headless against a test daemon."""

import asyncio
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
from textual.widgets._footer import FooterKey

from textual.widgets import Checkbox, DataTable, Input, TextArea

from rich.text import Text

from voice_agent import attach, callheadset
from voice_agent.attach import AttachApp, WaitScreen
from voice_agent.callscreen import (GAIN_STEP_DB, HEADSET_GAIN_DB_MAX,
                                    CallScreen)
from voice_agent.callselectscreen import CallSelectScreen
from voice_agent.headset import HeadsetError
from voice_agent.headsetsettings import HeadsetSettings
from voice_agent.newcall import (FactRow, NewCallScreen, start_request,
                                 to_address)
from voice_agent.protocol import PROTOCOL_VERSION
from voice_agent.searchscreen import SearchScreen
from voice_agent.transcript import Transcript, TranscriptLine
from voice_agent.call import CallResources
from voice_agent.registry import CallRegistry
from voice_agent.server import UnixServer
from voice_agent.deletescreen import DeleteScreen
from voice_agent.keypadwidget import Keypad
from voice_agent.transport import UnixTransport

from test_daemon import (ENDED_CALL, ENDED_CALL_ID, VERDICT, FakeCall,
                         FakeJudge)


class FakeHeadset:
    """Stands for the headset of this computer: keeps what played, and
    delivers what the test speaks."""

    opened: list["FakeHeadset"] = []
    error: str | None = None

    def __init__(self, settings: HeadsetSettings, gain_db: float,
                 on_played) -> None:
        self.settings = settings
        self.gain_db = gain_db
        self.played: list = []
        self.is_open = False
        self._on_played = on_played
        self._spoken: asyncio.Queue = asyncio.Queue()

    async def __aenter__(self) -> "FakeHeadset":
        if FakeHeadset.error is not None:
            raise HeadsetError(FakeHeadset.error)
        self.is_open = True
        FakeHeadset.opened.append(self)
        return self

    async def __aexit__(self, *exc) -> None:
        self.is_open = False

    def gain_set(self, gain_db: float) -> None:
        """Keep the gain."""
        self.gain_db = gain_db

    def play(self, other, agent) -> None:
        """Play both voices at once, and report the levels."""
        self.played.append((other, agent))
        self._on_played((float(np.abs(other).max()),
                         float(np.abs(agent).max())))

    def speak(self, frame) -> None:
        """Speak one frame into the microphone."""
        self._spoken.put_nowait(frame)

    async def frames(self):
        """Yield what the test spoke."""
        while True:
            yield await self._spoken.get()


class FakePlayer:
    """Notes each recording, and plays until the test lets the recording
    end."""

    played: list[bytes] = []
    gate: asyncio.Event | None = None

    def __init__(self, _settings, on_played) -> None:
        self._on_played = on_played

    async def __aenter__(self) -> "FakePlayer":
        return self

    async def __aexit__(self, *exc) -> None:
        pass

    async def play(self, recording: bytes) -> None:
        """Play one recording at half of full scale."""
        FakePlayer.played.append(recording)
        self._on_played(0.5)
        if FakePlayer.gate is not None:
            await FakePlayer.gate.wait()


class AttachTest(unittest.IsolatedAsyncioTestCase):
    """The list of calls and the call screen, on one ended call."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / ENDED_CALL_ID).mkdir()
        (folder / ENDED_CALL_ID / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        self.socket_path = folder / "daemon.sock"
        self.judge = FakeJudge()
        self.registry = CallRegistry(CallResources(None, self.judge, folder))
        self._server = UnixServer(self.registry, self.socket_path)
        await self._server.start()
        self.settings_path = folder / "attach.ini"
        FakeHeadset.opened = []
        FakeHeadset.error = None
        FakePlayer.played = []
        for target, name, value in (
                (attach, "ATTACH_SETTINGS_PATH", self.settings_path),
                (attach, "devices_refresh", lambda: None),
                (attach, "RecordingPlayer", FakePlayer),
                (callheadset, "Headset", FakeHeadset)):
            patch = unittest.mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    async def asyncTearDown(self) -> None:
        await self._server.close()
        self._folder.cleanup()

    async def test_the_list_shows_the_call_and_enter_opens_the_call(
            self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await pilot.pause()
            await self._screen_wait(pilot, app, CallSelectScreen)
            table = app.screen.query_one(DataTable)
            self.assertEqual(table.row_count, 1)
            self.assertEqual(table.get_row_at(0)[0], ENDED_CALL_ID)
            await pilot.press("enter")
            await pilot.pause()
            self.assertIsInstance(app.screen, CallScreen)
            await self._screen_workers_wait(app.screen)
            lines = [line.text for line in app.screen._transcript.lines]
            transcript = "\n".join(lines)
            self.assertIn("Them:  Hello?", transcript)
            self.assertIn("Agent: Goodbye.", transcript)
            self.assertIn("Stopped by agent (goal_result.completed): done", transcript)

    async def test_the_verdict_joins_a_call_that_has_just_ended(
            self) -> None:
        self.judge.gate.clear()
        call = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(call)
        app = AttachApp(call.call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallScreen)
            screen = app.screen
            call.stop("other", "call.hung_up")
            # The end of the call shows before Claude has answered.
            await self._until(pilot, lambda: screen._transcript.lines
                              and screen._transcript.lines[-1].text
                              == "The stream ended.")
            self.judge.gate.set()
            await self._screen_workers_wait(screen)
            await self._until(pilot, lambda: VERDICT["summary"]
                              in screen._transcript.lines[-1].text)
            # A call that ended earlier shows the verdict from the log, once.
            await pilot.press("escape")
            app.call_open(call.call_id)
            await self._screen_wait(pilot, app, CallScreen)
            await self._screen_workers_wait(app.screen)
            await pilot.pause()
            self.assertEqual(
                [VERDICT["summary"] in line.text
                 for line in app.screen._transcript.lines][-3:],
                [False, True, False])

    async def test_an_interruption_drops_the_pieces_nobody_heard(
            self) -> None:
        call_id = "20261229T020000Z"
        events = ENDED_CALL[:3] + [
            {"type": "line.said", "time": "2026-12-29T01:45:11.000Z",
             "seq": 4, "by": "agent", "text": "That's right,",
             "audio_path": None},
            {"type": "line.said", "time": "2026-12-29T01:45:11.500Z",
             "seq": 5, "by": "agent", "text": "ending in nine four.",
             "audio_path": None},
            {"type": "line.interrupted", "time": "2026-12-29T01:45:11.700Z",
             "seq": 6, "said_seq": 4, "played_ms": 700,
             "unplayed_said_seq": [5]}]
        folder = Path(self._folder.name) / call_id
        folder.mkdir()
        (folder / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events))
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await pilot.pause()
            await self._screen_workers_wait(app.screen)
            await pilot.pause()
            transcript = "\n".join(line.text for line in app.screen._transcript.lines)
        self.assertIn("Agent: That's right,", transcript)
        self.assertNotIn("nine four", transcript)

    async def test_ctrl_c_twice_quits(self) -> None:
        app = AttachApp(ENDED_CALL_ID, transport=UnixTransport(self.socket_path))
        async with app.run_test(notifications=True) as pilot:
            await pilot.pause()
            await self._screen_workers_wait(app.screen)
            with unittest.mock.patch.object(app, "exit") as app_exit:
                # An ended call has nothing to stop, so the first Ctrl-C
                # only says how to quit.
                await pilot.press("ctrl+c")
                app_exit.assert_not_called()
                self.assertEqual([notification.message for notification
                                  in app._notifications],
                                 ["Press Ctrl-C again to quit"])
                await pilot.press("ctrl+c")
                app_exit.assert_called_once()

    async def test_an_ended_call_hides_the_controls(self) -> None:
        app = AttachApp(ENDED_CALL_ID, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await pilot.pause()
            screen = app.screen
            await self._screen_workers_wait(screen)
            await pilot.pause()
            self.assertFalse(screen.query_one(Input).display)
            self.assertFalse(screen.query_one(Keypad).display)
            self.assertEqual(screen._levels, {"from_line": 0.0, "to_line": 0.0,
                                              "is_speech": False})
            self.assertFalse(screen.check_action("stop", ()))
            self.assertFalse(screen.check_action("pause", ("none",)))
            self.assertFalse(screen.check_action("audio", ("take_over",)))
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, CallScreen)

    @staticmethod
    async def _keys_click(pilot, screen, keys: str) -> None:
        for character in keys:
            await pilot.click(next(key for key in screen.query(".key")
                                   if key.key == character))

    async def test_the_keypad_passes_keys_to_the_agent_after_a_pause(
            self) -> None:
        call = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(call)
        app = AttachApp(call.call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallScreen)
            screen = app.screen
            keypad = screen.query_one(Keypad)
            self.assertTrue(keypad.display)
            # Neither the guidance box nor the keypad has the focus at first.
            self.assertNotIsInstance(screen.focused, (Input, Keypad))
            with unittest.mock.patch.object(
                    screen, "_request", unittest.mock.AsyncMock()) as request, \
                    unittest.mock.patch("voice_agent.keypadwidget."
                                        "KEYS_PAUSE_S", 0.05):
                # 1. While the agent has the call, the keys collect. Both
                # keys go in without a pause in the event loop, so the timer
                # that ends the keys cannot fire between them.
                keypad.press("5")
                keypad.press("1")
                self.assertEqual(keypad.border_title, "51")
                # Keys past the width of the border scroll off to the left.
                for key in "23456789012345":
                    keypad.press(key)
                self.assertEqual(keypad.border_title, "…3456789012345")
                # One keys_press takes at most 32 keys, so the 32nd key
                # sends the keys at once, and the next key starts again.
                for key in "1234567890123456":
                    keypad.press(key)
                await pilot.pause()
                request.assert_awaited_once_with(
                    "call.assist",
                    text="The user typed 51234567890123451234567890123456 "
                         "on the keypad. Press the keys "
                         "51234567890123451234567890123456 now.")
                request.reset_mock()
                keypad.press("5")
                keypad.press("1")
                request.assert_not_awaited()
                # 2. After the pause, the keys go to the agent as guidance.
                async with asyncio.timeout(5):
                    while not request.await_count:
                        await pilot.pause(0.05)
            request.assert_awaited_once_with(
                "call.assist", text="The user typed 51 on the keypad. "
                                    "Press the keys 51 now.")
            self.assertIsNone(keypad.border_title)
        call.end()
        await call.closed.wait()

    async def test_the_keypad_presses_keys_while_the_user_has_the_call(
            self) -> None:
        call = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(call)
        app = AttachApp(call.call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallScreen)
            screen = app.screen
            call.events.publish("audio.modify", by="user", assist_seq=None,
                                audio={"input_mode": "agent+user",
                                       "output_mode": "user",
                                       "save": False})
            async with asyncio.timeout(5):
                while screen.query_one(Keypad).is_collecting:
                    await pilot.pause()
            # The light of a key lasts until the test ends, so that the
            # check of the light does not race the light.
            with unittest.mock.patch.object(
                    screen, "_request",
                    unittest.mock.AsyncMock()) as request, \
                    unittest.mock.patch("voice_agent.keypadwidget._FLASH_S",
                                        60):
                await self._keys_click(pilot, screen, "5")
                await pilot.pause()
                # A key lights up as the key is pressed.
                five = next(key for key in screen.query(".key")
                            if key.key == "5")
                self.assertTrue(five.has_class("-pressed"))
                # With nothing focused, a typed digit goes to the keypad,
                # which keeps the focus, and a letter then presses the key
                # of the letter.
                screen.set_focus(None)
                await pilot.press("7", "a")
                await pilot.pause()
                self.assertIsInstance(screen.focused, Keypad)
                # A click elsewhere takes the focus from the keypad, and a
                # typed letter then goes to the guidance box, with the
                # typing that follows.
                await pilot.click("#transcript")
                await pilot.pause()
                self.assertNotIsInstance(screen.focused, Keypad)
                screen.set_focus(None)
                await pilot.press("h", "1")
                await pilot.pause()
            self.assertEqual(request.await_args_list, [
                unittest.mock.call("call.assist", keys="5"),
                unittest.mock.call("call.assist", keys="7"),
                unittest.mock.call("call.assist", keys="2")])
            self.assertIs(screen.focused, screen.query_one(Input))
            self.assertEqual(screen.query_one(Input).value, "h1")
        call.end()
        await call.closed.wait()

    async def test_a_new_call_joins_the_list_by_itself(self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            table = app.screen.query_one(DataTable)
            await self._rows_wait(pilot, table, 1)
            call = FakeCall("20261229T160000Z", Path(self._folder.name))
            await self.registry.run(call)
            await self._rows_wait(pilot, table, 2)
            # The running call comes first.
            self.assertEqual(table.get_row_at(0)[:2],
                             [call.call_id, "listening.speech"])
            call.end()
            await call.closed.wait()
            while table.get_row_at(0)[1] != "ended":
                await pilot.pause()

    def test_the_audio_keys_switch_by_what_the_user_does(self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        screen = CallScreen("20261229T160000Z")
        screen._state = "listening.speech"
        cases = [
            ("agent", {("ctrl+l", "listen_in"), ("ctrl+t", "take_over")}),
            ("listen_in", {("ctrl+l", "agent"), ("ctrl+t", "take_over")}),
            ("take_over", {("ctrl+l", "listen_in"), ("ctrl+t", "agent")})]
        bindings = {("ctrl+l", "listen_in"), ("ctrl+l", "agent"),
                    ("ctrl+t", "take_over"), ("ctrl+t", "agent")}
        with unittest.mock.patch.object(CallScreen, "app", app):
            for mode, shown in cases:
                with self.subTest(mode=mode), unittest.mock.patch.object(
                        app.audio, "mode", return_value=mode):
                    self.assertEqual(
                        {binding for binding in bindings
                         if screen.check_action("audio", binding)}, shown)

    def test_ctrl_p_shows_pause_or_resume_by_the_output_mode(self) -> None:
        screen = CallScreen("20261229T160000Z")
        screen._state = "listening.speech"
        for output_mode, shown in (("agent", "none"), ("none", "agent")):
            with self.subTest(output_mode=output_mode):
                screen._audio = {"input_mode": "agent",
                                 "output_mode": output_mode}
                self.assertEqual([target for target in ("none", "agent")
                                  if screen.check_action("pause", (target,))],
                                 [shown])

    def test_the_gain_keys_stay_inside_the_range(self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        screen = CallScreen("20261229T160000Z")
        screen._state = "listening.speech"
        with unittest.mock.patch.object(CallScreen, "app", app):
            self.assertTrue(screen.check_action("gain", (GAIN_STEP_DB,)))
            self.assertTrue(screen.check_action("gain", (-GAIN_STEP_DB,)))
            app.audio.gain_db = HEADSET_GAIN_DB_MAX
            self.assertFalse(screen.check_action("gain", (GAIN_STEP_DB,)))

    def test_a_redial_starts_the_same_call(self) -> None:
        call = ENDED_CALL[0]
        request = start_request(call)
        self.assertEqual(request["to"], call["to"])
        self.assertEqual(request["brief"]["goal"], call["brief"]["goal"])
        self.assertEqual(request["debug"], call["debug"])
        # The modes of the old call are not part of the form, so the new
        # call starts with the agent.
        self.assertNotIn("input_mode", request["audio"])

    def test_to_address(self) -> None:
        self.assertEqual(to_address("+1 (613) 555-0142"), "tel:+16135550142")
        self.assertEqual(to_address("sip:alice@example.com"),
                         "sip:alice@example.com")

    async def test_the_form_hides_the_value_of_a_private_fact(self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test(size=(80, 50)) as pilot:
            await pilot.pause()
            await app.push_screen(NewCallScreen({"brief": {"private_fact": {
                "PIN": {"source": "text"}, "card": {"source": "keychain"}}}}))
            await pilot.pause()
            pin, card = app.screen.query(FactRow)
            value = pin.query_one(".fact-value", Input)
            self.assertTrue(value.display and value.password)
            self.assertFalse(card.query_one(".fact-value").display)
            # Every part of the row fits in a narrow window.
            for part in pin.children:
                self.assertGreater(part.region.width, 4, part)
                self.assertLessEqual(part.region.right, 80, part)
            value.value = "4821"
            self.assertEqual(app.screen.request()["brief"]["private_fact"], {
                "PIN": {"source": "text", "value": "4821"},
                "card": {"source": "keychain"}})
            # A public fact has no source, and a box that shows the value.
            pin.query_one(".fact-private", Checkbox).value = False
            await pilot.pause()
            self.assertFalse(pin.query_one(".fact-source").display)
            self.assertFalse(value.password)
            self.assertEqual(app.screen.request()["brief"]["may_give_out"],
                             {"PIN": "4821"})
            # Enter moves on from a fact that has no box for the value.
            card.query_one(".fact-key", Input).focus()
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(len(app.screen.query(FactRow)), 3)

    async def test_the_form_offers_debug_events_only_for_debugging(
            self) -> None:
        for is_debug in (False, True):
            with self.subTest(is_debug=is_debug):
                self.registry.is_debug = is_debug
                app = AttachApp(transport=UnixTransport(self.socket_path))
                async with app.run_test() as pilot:
                    await self._screen_wait(pilot, app, CallSelectScreen)
                    await pilot.press("ctrl+n")
                    await self._screen_wait(pilot, app, NewCallScreen)
                    self.assertEqual(len(app.screen.query("#debug")),
                                     is_debug)
                    self.assertIs(app.screen.request()["debug"], False)

    async def test_the_form_builds_the_start_request(self) -> None:
        self.registry.is_debug = True
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test(notifications=True) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+n")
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
                "private_fact": {}, "principal_name": None, "assist_request_allowed": True})
            self.assertEqual(request["audio"], {"save": True})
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

    def _recordings_write(self, *seqs: int) -> None:
        for seq in seqs:
            (Path(self._folder.name) / ENDED_CALL_ID / f"{seq}.flac") \
                .write_bytes(str(seq).encode())

    async def test_a_search_opens_the_call_at_the_line(self) -> None:
        log = Path(self._folder.name) / ENDED_CALL_ID / "events.jsonl"
        # Enough lines that the match starts out of sight.
        events = ENDED_CALL[:3] + [
            {**ENDED_CALL[2], "seq": seq, "text": f"Line {seq}."}
            for seq in range(4, 80)]
        events[9]["text"] = "Your reference number is ready."
        log.write_text("".join(json.dumps(event) + "\n" for event in events))
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test(size=(120, 30)) as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            await pilot.press("ctrl+f")
            await self._screen_wait(pilot, app, SearchScreen)
            search = app.screen
            table = search.query_one(DataTable)
            await pilot.press(*"line")
            await self._until(pilot, lambda: table.row_count == 75)
            # A newer text replaces the matches.
            search.query_one(Input).value = "refer"
            await self._until(pilot, lambda: table.row_count == 1)
            call_id, who, text = table.get_row_at(0)
            self.assertEqual((call_id, who, text.plain),
                             (ENDED_CALL_ID, "Them",
                              "Your reference number is ready."))
            self.assertEqual([(span.start, span.end) for span in text.spans],
                             [(5, 14)])
            self.assertIn("1 match in 1 call",
                          str(search.query_one("#count").content))
            await pilot.press("enter")
            await self._screen_wait(pilot, app, CallScreen)
            transcript = app.screen.query_one(Transcript)
            await self._until(pilot, lambda: transcript.query(".-found"))
            line = transcript.query_one(".-found", TranscriptLine)
            self.assertIn("reference number", line.text)
            await self._until(pilot, lambda: transcript.region.contains_region(
                line.region))
            # Escape goes back to the matches, and then to the list.
            await pilot.press("escape")
            self.assertIs(app.screen, search)
            await pilot.press("escape")
            self.assertIsInstance(app.screen, CallSelectScreen)

    async def test_a_line_plays_the_recording_and_stops(self) -> None:
        self._recordings_write(16)
        line = TranscriptLine(Text("Agent: Hi."), "agent", 16)
        missing = TranscriptLine(Text("Agent: Bye."), "agent", 17)
        FakePlayer.gate = asyncio.Event()
        self.addCleanup(setattr, FakePlayer, "gate", None)
        app = AttachApp(ENDED_CALL_ID, transport=UnixTransport(self.socket_path))
        async with app.run_test(notifications=True) as pilot:
            await self._screen_wait(pilot, app, CallScreen)
            screen = app.screen
            await self._screen_workers_wait(screen)
            screen._transcript.line_add(line)
            screen._transcript.line_add(missing)
            await pilot.pause()
            # 1. A click plays the recording, shows the stop sign, and moves
            # the meter of the party.
            screen.playback_toggle(line)
            async with asyncio.timeout(5):
                while not line.has_class("-playing"):
                    await pilot.pause()
            self.assertEqual(FakePlayer.played, [b"16"])
            self.assertEqual((screen._levels["from_line"],
                              screen._levels["to_line"]), (0.0, 0.5))
            # 2. A second click stops the recording, and the meter falls.
            screen.playback_toggle(line)
            async with asyncio.timeout(5):
                while line.has_class("-playing"):
                    await pilot.pause()
            self.assertEqual(screen._levels["to_line"], 0.0)
            # 3. A line whose recording does not exist yet says so.
            screen.playback_toggle(missing)
            async with asyncio.timeout(5):
                while not app._notifications:
                    await pilot.pause()
            self.assertFalse(missing.has_class("-playing"))
            self.assertTrue(any("not written yet" in notification.message
                                for notification in app._notifications))

    async def test_backspace_deletes_an_ended_call_once_confirmed(self) -> None:
        folder = Path(self._folder.name) / ENDED_CALL_ID
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            table = app.screen.query_one(DataTable)
            await self._rows_wait(pilot, table, 1)
            # 1. Escape on the dialog cancels.
            await pilot.press("backspace")
            await pilot.pause()
            self.assertIsInstance(app.screen, DeleteScreen)
            await pilot.press("escape")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, DeleteScreen)
            self.assertTrue(folder.exists())
            # 2. Delete and then Enter erases the call, because Delete has
            # the focus, and the row goes.
            await pilot.press("delete")
            await pilot.pause()
            self.assertIsInstance(app.screen, DeleteScreen)
            await pilot.press("enter")
            async with asyncio.timeout(5):
                while table.row_count:
                    await pilot.pause()
            self.assertFalse(folder.exists())

    async def test_backspace_refuses_a_running_call(self) -> None:
        call = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(call)
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test(notifications=True) as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            table = app.screen.query_one(DataTable)
            await self._rows_wait(pilot, table, 2)
            # The running call is first, under the cursor.
            await pilot.press("backspace")
            await pilot.pause()
            self.assertNotIsInstance(app.screen, DeleteScreen)
            self.assertTrue(any("Stop the call" in notification.message
                                for notification in app._notifications))
        call.end()
        await call.closed.wait()

    async def test_attach_waits_for_the_daemon_and_connects_again(
            self) -> None:
        socket_path = Path(self._folder.name) / "later.sock"
        app = AttachApp(transport=UnixTransport(socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, WaitScreen)
            # 1. A daemon starts, and the list of calls shows.
            server = UnixServer(self.registry, socket_path)
            await server.start()
            await self._screen_wait(pilot, app, CallSelectScreen)
            # 2. The daemon goes away, closing every connection, and attach
            # waits again.
            await server.close()
            await self._screen_wait(pilot, app, WaitScreen)

    async def test_a_newer_daemon_restarts_attach(self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        with unittest.mock.patch("voice_agent.attach.PROTOCOL_VERSION",
                                 PROTOCOL_VERSION - 1):
            async with app.run_test() as pilot:
                while app.is_running:
                    await pilot.pause()
        self.assertTrue(app.is_restart)

    async def test_an_older_daemon_waits_for_a_restart(self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        with unittest.mock.patch("voice_agent.attach.PROTOCOL_VERSION",
                                 PROTOCOL_VERSION + 1):
            async with app.run_test() as pilot:
                await self._screen_wait(pilot, app, WaitScreen)
                self.assertIn("Restart the daemon", app.screen._reason)
        self.assertFalse(app.is_restart)

    async def test_enter_on_an_empty_list_starts_a_new_call(self) -> None:
        (Path(self._folder.name) / ENDED_CALL_ID / "events.jsonl").unlink()
        (Path(self._folder.name) / ENDED_CALL_ID).rmdir()
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            await pilot.pause()
            await pilot.press("enter")
            await self._screen_wait(pilot, app, NewCallScreen)

    async def test_the_list_fits_the_window_and_loads_more(self) -> None:
        for hour in range(30):
            folder = Path(self._folder.name) / f"20261228T{hour:02d}0000Z"
            folder.mkdir()
            (folder / "events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test(size=(120, 20)) as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            screen = app.screen
            table = screen.query_one(DataTable)
            await self._rows_wait(pilot, table, 1)
            await pilot.pause()
            shown = table.row_count
            # 1. The first page fills the window, and leaves older calls.
            self.assertLess(shown, 31)
            self.assertEqual(str(screen.query_one("#count").render()),
                             f"Showing {shown} of 31 calls")
            # 2. The cursor on the last row loads the next page.
            table.move_cursor(row=shown - 1)
            await self._rows_wait(pilot, table, shown + 1)

    async def test_ctrl_r_replays_every_line_in_order(self) -> None:
        self._recordings_write(16, 18)
        lines = [TranscriptLine(Text(f"Line {seq}"), by, seq)
                 for seq, by in ((16, "other"), (17, "agent"),
                                 (18, "agent"))]
        app = AttachApp(ENDED_CALL_ID, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallScreen)
            screen = app.screen
            await self._screen_workers_wait(screen)
            for line in lines:
                screen._transcript.line_add(line)
            await pilot.pause()
            # 1. The replay plays each recording in order, and leaves out
            # the line whose recording does not exist yet.
            await pilot.press("ctrl+r")
            async with asyncio.timeout(5):
                while len(FakePlayer.played) < 2 or screen._is_replaying:
                    await pilot.pause()
            self.assertEqual(FakePlayer.played, [b"16", b"18"])
            # 2. Ctrl-R during a replay stops the replay.
            FakePlayer.gate = asyncio.Event()
            self.addCleanup(setattr, FakePlayer, "gate", None)
            await pilot.press("ctrl+r")
            async with asyncio.timeout(5):
                while not lines[0].has_class("-playing"):
                    await pilot.pause()
            self.assertEqual(screen._levels["from_line"], 0.5)
            await pilot.press("ctrl+r")
            async with asyncio.timeout(5):
                while screen._is_replaying or lines[0].has_class("-playing"):
                    await pilot.pause()

    async def test_ctrl_d_deletes_every_ended_call(self) -> None:
        for hour in range(25):
            folder = Path(self._folder.name) / f"20261228T{hour:02d}0000Z"
            folder.mkdir()
            (folder / "events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        call = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(call)
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            await pilot.press("ctrl+d")
            await self._screen_wait(pilot, app, DeleteScreen)
            self.assertIn("Delete all 26 ended calls",
                          str(app.screen.query_one("#question").render()))
            # Delete has the focus.
            await pilot.press("enter")
            async with asyncio.timeout(10):
                while len(list(Path(self._folder.name).glob("2026*"))) > 1:
                    await pilot.pause()
        # The running call stays.
        self.assertTrue((Path(self._folder.name) / call.call_id).exists())
        call.end()
        await call.closed.wait()

    async def test_ctrl_c_on_the_list_stops_the_selected_call(self) -> None:
        call = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(call)
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            screen = app.screen
            table = screen.query_one(DataTable)
            await self._rows_wait(pilot, table, 2)
            # The running call is first, under the cursor, and an ended
            # call offers no stop.
            self.assertTrue(screen.check_action("call_stop", ()))
            table.move_cursor(row=1)
            self.assertFalse(screen.check_action("call_stop", ()))
            table.move_cursor(row=0)
            await pilot.press("ctrl+c")
            async with asyncio.timeout(5):
                await call.closed.wait()

    async def test_the_keys_change_when_the_selected_call_ends(self) -> None:
        call = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(call)
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            screen = app.screen
            table = screen.query_one(DataTable)
            await self._rows_wait(pilot, table, 2)

            def shown() -> set[str]:
                return {key.description for key in screen.query(FooterKey)}

            await pilot.pause()
            self.assertIn("Stop call", shown())
            # The other person hangs up, and the cursor stays on the call.
            call.end()
            async with asyncio.timeout(5):
                while table.get_row_at(0)[1] != "ended":
                    await pilot.pause()
            await pilot.pause()
            self.assertNotIn("Stop call", shown())

    async def test_ctrl_e_fills_the_form_from_the_selected_call(
            self) -> None:
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallSelectScreen)
            await self._rows_wait(pilot, app.screen.query_one(DataTable), 1)
            await pilot.press("ctrl+e")
            await self._screen_wait(pilot, app, NewCallScreen)
            await pilot.pause()
            request = app.screen.request()
            brief = ENDED_CALL[0]["brief"]
            self.assertEqual(request["to"], ENDED_CALL[0]["to"])
            self.assertEqual(request["brief"]["goal"], brief["goal"])
            self.assertEqual(request["brief"]["assist_request_allowed"],
                             brief["assist_request_allowed"])

    async def test_a_retry_from_a_call_goes_back_to_the_list(self) -> None:
        app = AttachApp(ENDED_CALL_ID, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._screen_wait(pilot, app, CallScreen)
            await pilot.press("ctrl+e")
            await self._screen_wait(pilot, app, NewCallScreen)
            # The form starts a call, and the new call takes the place of
            # the call that the user retried.
            app.screen.dismiss(ENDED_CALL_ID)
            await pilot.pause()
            self.assertEqual([type(screen) for screen in app.screen_stack[1:]],
                             [CallSelectScreen, CallScreen])
            await pilot.press("escape")
            await self._screen_wait(pilot, app, CallSelectScreen)

    @staticmethod
    async def _until(pilot, check) -> None:
        """Let the app handle events until `check()` is true."""
        async with asyncio.timeout(5):
            while not check():
                await pilot.pause()

    @staticmethod
    async def _screen_wait(pilot, app, screen_class) -> None:
        # Each pause lets the app handle the connection and the file events
        # that have arrived.
        try:
            async with asyncio.timeout(10):
                while not isinstance(app.screen, screen_class):
                    await pilot.pause()
        except TimeoutError as error:
            raise AssertionError(f"still on {type(app.screen).__name__}, "
                                 f"waiting for {screen_class.__name__}") \
                from error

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
