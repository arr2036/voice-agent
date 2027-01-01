"""Tests for the headset of the terminal interface: real calls on a test
daemon, with a fake headset. No test opens an audio device."""

import asyncio
import unittest
import unittest.mock

import numpy as np
from textual.widgets import Checkbox, Input

from voice_agent import attach, callheadset, headsetscreen
from voice_agent.attach import AttachApp
from voice_agent.callscreen import CallScreen
from voice_agent.callselectscreen import CallSelectScreen
from voice_agent.headsetscreen import HeadsetScreen
from voice_agent.headsetsettings import HeadsetSettings, headset_settings_load
from voice_agent.transcript import RequestLine
from voice_agent.transport import UnixTransport

from test_attach import FakeHeadset
from test_client_audio import LOUD, AbstractCallsTest, OpenLine


class AttachAudioTest(AbstractCallsTest):
    """Listening in, taking over, and answering, from the keys."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        FakeHeadset.opened = []
        FakeHeadset.error = None
        self.settings_path = self.folder / "attach.ini"
        for target, name, value in (
                (attach, "ATTACH_SETTINGS_PATH", self.settings_path),
                (attach, "devices_refresh", lambda: None),
                (headsetscreen, "device_names", lambda _kind: ["Headset"]),
                (callheadset, "Headset", FakeHeadset)):
            patch = unittest.mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        # A client beside attach, which starts the calls and reads the log.
        self.client = await self._connect()

    async def _until(self, pilot, check) -> None:
        """Let the app handle events until `check()` is true."""
        async with asyncio.timeout(5):
            while not check():
                await pilot.pause()

    async def _call_screen(self, pilot, app) -> CallScreen:
        await self._until(pilot, lambda: isinstance(app.screen, CallScreen)
                          and app.screen._state not in ("?", "ringing"))
        return app.screen

    def _call(self):
        call, = self.registry._calls.values()
        return call

    async def test_ctrl_l_plays_the_call_and_shows_the_levels(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            screen = await self._call_screen(pilot, app)
            await pilot.press("ctrl+l")
            await self._until(pilot, lambda: app.audio.call_id == call_id)
            headset, = FakeHeadset.opened
            OpenLine.opened.speak(LOUD)
            await self._until(pilot, lambda: headset.played)
            np.testing.assert_allclose(headset.played[0][0], LOUD, atol=1e-4)
            self.assertAlmostEqual(screen._levels["from_line"], 0.3, places=3)
            # The gain changes the headset of this client alone.
            await pilot.press("ctrl+u")
            self.assertEqual(headset.gain_db, 3.0)
            self.assertIn("level +3 dB",
                          str(screen.query_one("#header").render()))
            # Going back to the list keeps the user on the call.
            await pilot.press("escape")
            await self._until(pilot, lambda: isinstance(app.screen,
                                                        CallSelectScreen))
            self.assertTrue(headset.is_open)
            await pilot.press("enter")
            await self._call_screen(pilot, app)
            await pilot.press("ctrl+l")
            await self._until(pilot, lambda: not headset.is_open)
            await self._until(pilot, lambda: self._call().start.settings
                              .audio.input_mode == "agent")

    async def test_ctrl_t_sends_the_microphone_to_the_line(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            screen = await self._call_screen(pilot, app)
            # A microphone that only listens in sends nothing.
            await pilot.press("ctrl+l")
            await self._until(pilot, lambda: app.audio.call_id == call_id)
            headset, = FakeHeadset.opened
            headset.speak(LOUD)
            await pilot.press("ctrl+t")
            await self._until(pilot, lambda: app.audio.mode(call_id)
                              == "take_over" and screen._state
                              == "listening.user")
            self.assertEqual(OpenLine.opened.heard_by_other, [])
            # The same headset stays open, so the sound does not stop.
            self.assertEqual(len(FakeHeadset.opened), 1)
            headset.speak(LOUD)
            await self._until(pilot, lambda: OpenLine.opened.heard_by_other)
            self.assertAlmostEqual(screen._levels["to_line"], 0.3, places=3)
            # Ctrl-L hands the call back, and the user keeps listening.
            await pilot.press("ctrl+l")
            await self._until(pilot, lambda: screen._audio["output_mode"]
                              == "agent")
            self.assertEqual(app.audio.mode(call_id), "listen_in")
            self.assertTrue(headset.is_open)

    async def test_a_headset_that_fails_leaves_the_take_over(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        FakeHeadset.error = "no input device matches"
        async with app.run_test(notifications=True) as pilot:
            screen = await self._call_screen(pilot, app)
            await pilot.press("ctrl+t")
            await self._until(pilot, lambda: app._notifications)
            self.assertIn("no input device matches", next(
                iter(app._notifications)).message)
            # The agent is muted all the same, and the keypad works.
            self.assertEqual(app.audio.mode(call_id), "take_over")
            await self._until(pilot, lambda: screen._state
                              == "listening.user")
            self.assertTrue(screen.check_action("audio", ("ctrl+t", "agent")))
            # Another device opens the headset, for the take-over that runs.
            FakeHeadset.error = None
            await pilot.press("ctrl+o")
            await self._until(pilot, lambda: isinstance(app.screen,
                                                        HeadsetScreen))
            app.screen.query_one("#input-device").value = "Headset"
            app.screen.query_one("#mute", Checkbox).value = True
            await pilot.press("ctrl+s")
            await self._until(pilot, lambda: FakeHeadset.opened)
            settings = HeadsetSettings("Headset", None, False, True)
            self.assertEqual(FakeHeadset.opened[0].settings, settings)
            self.assertEqual(headset_settings_load(self.settings_path),
                             settings)
            FakeHeadset.opened[0].speak(LOUD)
            await self._until(pilot, lambda: OpenLine.opened.heard_by_other)
            await pilot.press("ctrl+t")
            await self._until(pilot, lambda: app.audio.call_id is None
                              and screen._audio["output_mode"] == "agent")

    async def test_another_client_ends_the_take_over(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._call_screen(pilot, app)
            await pilot.press("ctrl+t")
            await self._until(pilot, lambda: FakeHeadset.opened
                              and FakeHeadset.opened[0].is_open)
            await self.client.request("call.assist", call_id=call_id,
                                      audio={"output_mode": "agent"})
            await self._until(pilot, lambda: app.audio.mode(call_id)
                              == "listen_in")
            # The microphone no longer goes to the daemon.
            self.assertFalse(app.audio._headset.is_talking)

    async def test_the_headset_closes_when_the_call_ends(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._call_screen(pilot, app)
            await pilot.press("ctrl+l")
            await self._until(pilot, lambda: app.audio.call_id == call_id)
            await self.client.request("call.stop", call_id=call_id)
            await self._until(pilot, lambda: app.audio.call_id is None)
            self.assertFalse(FakeHeadset.opened[0].is_open)

    async def test_quitting_closes_the_headset_and_ends_a_take_over(
            self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._call_screen(pilot, app)
            await pilot.press("ctrl+t")
            await self._until(pilot, lambda: app.audio.call_id == call_id)
        self.assertFalse(FakeHeadset.opened[0].is_open)
        stopped = await self._events_until(self.client, call_id,
                                           "call.stopped")
        self.assertEqual(stopped["code"], "client.lost")

    async def test_attach_answers_a_local_call(self) -> None:
        call_id = await self._start(self.client, "local:")
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            screen = await self._call_screen(pilot, app)
            headset, = FakeHeadset.opened
            headset.speak(LOUD)
            # The user is the other person, so the microphone is the audio
            # from the line.
            await self._until(pilot, lambda: screen._levels["from_line"]
                              > 0.2)
            self.assertFalse(screen.check_action("audio",
                                                 ("ctrl+t", "take_over")))

    async def test_a_redial_listens_when_the_user_listened(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        self.assertFalse(app.audio.is_listening)
        async with app.run_test() as pilot:
            await self._call_screen(pilot, app)
            await pilot.press("ctrl+l")
            await self._until(pilot, lambda: app.audio.call_id == call_id)
            await pilot.press("ctrl+y")
            await self._until(pilot, lambda: app.audio.call_id
                              not in (None, call_id))
            self.assertEqual(app.screen.call_id, app.audio.call_id)
            # One headset serves one call at a time.
            self.assertEqual([headset.is_open for headset
                              in FakeHeadset.opened], [False, True])

    def _request_take_over(self) -> None:
        self._call()._assists.request({
            "mode": "take_over", "reason": "They insist on a person.",
            "needed": [], "timeout_s": None})

    async def _request_wait(self, pilot, app) -> RequestLine:
        """Wait for a request whose buttons show."""
        await self._until(pilot, lambda: self._open_requests(app.screen))
        return self._open_requests(app.screen)[-1]

    @staticmethod
    def _open_requests(screen) -> list[RequestLine]:
        return [line for line in screen.query(RequestLine)
                if line.query(".answers")
                and line.query_one(".answers").display]

    async def _answered_wait(self, pilot, app) -> None:
        """Wait until no buttons show. The text of the request stays."""
        await self._until(pilot,
                          lambda: not self._open_requests(app.screen))
        self.assertTrue(app.screen.query(RequestLine))

    async def test_a_request_asks_and_typing_does_not_answer(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            screen = await self._call_screen(pilot, app)
            self.assertFalse(screen.check_action("request_decline", ()))
            box = screen.query_one(Input)
            box.focus()
            await pilot.press("a", "b")
            self._request_take_over()
            line = await self._request_wait(pilot, app)
            self.assertIn("Agent asks you to take over: They insist on a "
                          "person.", line.text)
            self.assertIn("ASKS YOU TO TAKE OVER",
                          str(screen.query_one("#header").content))
            # The typing goes on, and no typed key answers the request.
            await pilot.press("y", "n", "space", "enter")
            action = await self._events_until(self.client, call_id,
                                              "assist.action")
            self.assertEqual((action["text"], action["assist_id"]),
                             ("abyn", None))
            self.assertTrue(self._open_requests(screen))
            self.assertEqual(FakeHeadset.opened, [])
            self.assertTrue(self._call().start.settings.audio
                            .is_agent_speaking)
            # Ctrl-F declines, and the agent learns why.
            await pilot.press("ctrl+f")
            await self._answered_wait(pilot, app)
            action = [event for event in self._call().events.backlog
                      if event["type"] == "assist.action"][-1]
            self.assertEqual(action["assist_id"], 1)
            self.assertIn("cannot take over", action["text"])
            self.assertNotIn("ASKS YOU",
                             str(screen.query_one("#header").content))
            self.assertFalse(screen.check_action("request_decline", ()))

    async def test_each_way_to_accept_takes_over(self) -> None:
        for answer in ("button", "key"):
            with self.subTest(answer=answer):
                call_id = await self._start(self.client)
                app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
                async with app.run_test(size=(120, 40)) as pilot:
                    await self._call_screen(pilot, app)
                    self.registry._calls[call_id]._assists.request({
                        "mode": "take_over", "reason": "Please.",
                        "needed": [], "timeout_s": None})
                    await self._request_wait(pilot, app)
                    await pilot.pause()
                    if answer == "button":
                        await pilot.click("RequestLine .accept")
                    else:
                        await pilot.press("ctrl+t")
                    await self._until(pilot, lambda: app.audio.mode(call_id)
                                      == "take_over")
                    await self._answered_wait(pilot, app)
                    action = [event for event in self.registry._calls[
                        call_id].events.backlog
                        if event["type"] == "assist.action"][-1]
                    self.assertEqual(action["assist_id"], 1)

    async def test_a_click_on_decline_declines(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test(size=(120, 40)) as pilot:
            await self._call_screen(pilot, app)
            self._request_take_over()
            await self._request_wait(pilot, app)
            await pilot.pause()
            await pilot.click("RequestLine .decline")
            await self._answered_wait(pilot, app)
            self.assertEqual(app.audio.mode(call_id), "agent")

    async def test_another_screen_notifies_and_the_call_shows_the_request(
            self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(transport=UnixTransport(self.socket_path))
        async with app.run_test(notifications=True) as pilot:
            await self._until(pilot, lambda: isinstance(
                app.screen, CallSelectScreen) and app.screen._client)
            self._request_take_over()
            await self._until(pilot, lambda: app._notifications)
            notice, = app._notifications
            self.assertIn(call_id, notice.title)
            self.assertIn("They insist on a person.", notice.message)
            # The request still waits when the user opens the call.
            app.call_open(call_id)
            await self._call_screen(pilot, app)
            await self._request_wait(pilot, app)

    async def test_the_buttons_go_once_the_request_is_over(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            screen = await self._call_screen(pilot, app)
            # 1. A newer request takes the place of an older one.
            self._request_take_over()
            self._request_take_over()
            await self._until(pilot, lambda: len(
                screen.query(RequestLine)) == 2
                and len(self._open_requests(screen)) == 1)
            # 2. Another client takes over.
            await self.client.request("call.assist", call_id=call_id,
                                      audio={"output_mode": "user"})
            await self._answered_wait(pilot, app)
            await self.client.request("call.assist", call_id=call_id,
                                      audio={"output_mode": "agent"})
            # 3. Claude asks, and the user declines: nothing to answer.
            claude = await self._connect("claude")
            await self._until(pilot, lambda: screen._audio["output_mode"]
                              == "agent")
            await claude.request("call.assist", call_id=call_id,
                                 audio={"output_mode": "user"},
                                 text="Let the user speak.")
            line = await self._request_wait(pilot, app)
            self.assertIn("Claude asks you to take over: Let the user "
                          "speak.", line.text)
            await pilot.press("ctrl+f")
            await self._answered_wait(pilot, app)
            # 4. The time limit of the request passes.
            self._request_take_over()
            await self._request_wait(pilot, app)
            self._call()._assists._expire(3)
            await self._answered_wait(pilot, app)
            # 5. The call ends.
            self._request_take_over()
            await self._request_wait(pilot, app)
            await self.client.request("call.stop", call_id=call_id)
            await self._answered_wait(pilot, app)

    async def test_a_request_to_listen_joins_by_itself(self) -> None:
        call_id = await self._start(self.client)
        app = AttachApp(call_id, transport=UnixTransport(self.socket_path))
        async with app.run_test() as pilot:
            await self._call_screen(pilot, app)
            await self._until(pilot, lambda: app.screen_stack[1]._client)
            self._call()._assists.request({
                "mode": "listen_in", "reason": "Hear this.", "needed": [], "timeout_s": None})
            await self._until(pilot, lambda: app.audio.call_id == call_id)
            self.assertEqual(app.audio.mode(call_id), "listen_in")


if __name__ == "__main__":
    unittest.main()
