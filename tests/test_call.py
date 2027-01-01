"""Tests for the call: the end of a call, and what the daemon tells the
agent when the audio modes change."""

import asyncio
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

from voice_agent.brief import CallBrief
from voice_agent.audio_modes import mode_message
from voice_agent.call import Call, CallResources, CallStart
from voice_agent.conversation import Conversation
from voice_agent.limits import FIRST_SOUND_S, GOODBYE_S, LENGTH_S
from voice_agent.settings import (AudioSettings, CallSettings, ErrorCode,
                                  RequestError)
from voice_agent.speech import HEARING_RATE

from test_conversation import FakeClient, FakeSpeaker, FakeSpeech


def _modes(input_mode: str, output_mode: str) -> AudioSettings:
    return AudioSettings(input_mode=input_mode, output_mode=output_mode)


class ModeMessageTest(unittest.TestCase):
    """Each change of the modes gets the message that the protocol names."""

    def test_pause_and_take_over_mute_the_agent(self) -> None:
        agent = _modes("agent", "agent")
        self.assertIn("paused", mode_message(agent, _modes("agent", "none")))
        self.assertIn("taken over",
                      mode_message(agent, _modes("agent+user", "user")))

    def test_handing_back_gives_the_call_back(self) -> None:
        self.assertIn("yours again", mode_message(_modes("agent+user", "user"),
                                                  _modes("agent", "agent")))

    def test_listening_in(self) -> None:
        self.assertIn("listening", mode_message(_modes("agent", "agent"),
                                                _modes("agent+user", "agent")))

    def test_no_message_when_nothing_changes_for_the_agent(self) -> None:
        self.assertIsNone(mode_message(_modes("agent+user", "agent"),
                                       _modes("agent", "agent")))


class SilentLine:
    """A line whose other person hangs up, after which no audio arrives, as
    on a SIP call after the BYE."""

    rings = False

    def __init__(self) -> None:
        self.hung_up = asyncio.Event()
        self._never = asyncio.Event()

    async def frames(self):
        """Yield no frame, ever."""
        await self._never.wait()
        yield None

    async def hang_up_wait(self) -> None:
        """Return once the other person hangs up."""
        await self.hung_up.wait()


class CallEndTest(unittest.IsolatedAsyncioTestCase):
    """How a call ends."""

    async def test_a_hang_up_ends_the_call_without_more_audio(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        start = CallStart("simulated:", CallBrief(goal="Test"),
                          CallSettings(), "user")
        call = Call("20261229T180000Z", start,
                    CallResources(None, None, Path(folder.name)))
        with call.events:
            call._conversation_set(Conversation(
                FakeSpeech(), FakeClient("Hi.").stream, start.brief,
                call.events, start.settings))
            call.conversation.speaker = FakeSpeaker()
            call.line = SilentLine()
            run = asyncio.create_task(call.run())
            call.line.hung_up.set()
            # The call ends without waiting for a frame that never comes.
            await asyncio.wait_for(run, 5)
        stop = [event for event in call.events.backlog
                if event["type"] == "call.stopped"]
        self.assertEqual([(event["by"], event["code"]) for event in stop],
                         [("other", "call.hung_up")])


class AudioSettingsTest(unittest.IsolatedAsyncioTestCase):
    """Who can change the audio modes, and when a change takes effect."""

    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        start = CallStart("simulated:", CallBrief(goal="Test"),
                          CallSettings(), "user")
        self.call = Call("20261229T180000Z", start,
                         CallResources(FakeSpeech(), None, Path(folder.name)))
        self.addAsyncCleanup(self.call.operator.close)
        self.call.events.__enter__()
        self.addCleanup(self.call.events.__exit__, None, None, None)
        self.call._conversation_set(Conversation(
            FakeSpeech(), FakeClient("Hi.").stream, start.brief,
            self.call.events, start.settings))
        self.call.conversation.speaker = FakeSpeaker()
        self.user = object()

    def _audio_events(self) -> list[dict]:
        return [event["audio"] for event in self.call.events.backlog
                if event["type"] == "audio.modify"]

    def _audio(self, input_mode: str, output_mode: str,
               save: bool = False) -> dict:
        return {"input_mode": input_mode, "output_mode": output_mode,
                "save": save}

    async def _audio_wait(self) -> None:
        """Return once the change of the audio has taken effect."""
        await asyncio.wait_for(self.call._modes._task, 5)

    async def test_a_save_beside_a_change_of_mode_takes_effect(self) -> None:
        self.call.assist("user", {"audio": {"output_mode": "user",
                                            "save": True}}, self.user)
        self.assertTrue(self.call.start.settings.audio.save)
        await self._audio_wait()
        self.assertEqual(self._audio_events(),
                         [self._audio("agent", "user", save=True)])

    async def test_a_save_while_a_change_of_mode_waits_is_kept(self) -> None:
        # 1. A pause waits for the task that applies the pause.
        self.call.assist("user", {"audio": {"output_mode": "none"}})
        # 2. A change of save arrives before the pause takes effect.
        self.call.assist("user", {"audio": {"save": True}})
        self.assertTrue(self.call.start.settings.audio.save)
        self.assertEqual(self._audio_events(), [])
        await self._audio_wait()
        # One event, with the mode of the pause and the newer save.
        self.assertEqual(self._audio_events(),
                         [self._audio("agent", "none", save=True)])

    async def test_one_client_at_a_time_takes_over(self) -> None:
        self.call.assist("user", {"audio": {"output_mode": "user"}},
                         self.user)
        other = object()
        with self.assertRaises(RequestError) as raised:
            self.call.assist("user", {"audio": {"output_mode": "user"}},
                             other)
        self.assertEqual(raised.exception.code, ErrorCode.AUDIO_BUSY)
        await self._audio_wait()
        self.assertIs(self.call.operator.talker, self.user)
        # Any client can hand the call back, and the other client can then
        # take over.
        self.call.assist("user", {"audio": {"output_mode": "agent"}}, other)
        await self._audio_wait()
        self.assertIsNone(self.call.operator.talker)
        self.call.assist("user", {"audio": {"output_mode": "user"}}, other)
        await self._audio_wait()
        self.assertIs(self.call.operator.talker, other)

    async def test_a_take_over_from_claude_only_asks(self) -> None:
        self.call.assist("claude", {"audio": {"input_mode": "agent+user",
                                              "output_mode": "user"}})
        self.assertIsNone(self.call._modes._task)
        self.assertEqual(self._audio_events(), [])
        self.assertTrue(self.call.start.settings.audio.is_agent_speaking)
        # The request is in the log, for the clients of the user.
        action, = [event for event in self.call.events.backlog
                   if event["type"] == "assist.action"]
        self.assertEqual(action["audio"]["output_mode"], "user")

    async def test_a_lost_listener_leaves_the_call_to_the_agent(self) -> None:
        other = object()
        self.call.audio_open(self.user)
        self.call.audio_open(other)
        await self._audio_wait()
        self.call.client_leave(other)
        self.assertEqual(self.call.start.settings.audio.input_mode,
                         "agent+user")
        # The last listener resets the input mode.
        self.call.client_leave(self.user)
        await self._audio_wait()
        self.assertEqual(self._audio_events(),
                         [self._audio("agent+user", "agent"),
                          self._audio("agent", "agent")])
        self.assertEqual([event["by"] for event in self.call.events.backlog
                          if event["type"] == "audio.modify"],
                         ["user", "daemon"])
        self.assertFalse(self.call.is_ended)

    async def test_a_lost_take_over_ends_the_call(self) -> None:
        self.call.audio_open(self.user)
        self.call.assist("user", {"audio": {"output_mode": "user"}},
                         self.user)
        await self._audio_wait()
        # The end of the audio alone leaves the take-over as it is.
        self.call.audio_close(self.user)
        await self._audio_wait()
        self.assertFalse(self.call.is_ended)
        self.assertEqual(self.call.start.settings.audio.output_mode, "user")
        self.call.client_leave(self.user)
        self.assertEqual([(event["by"], event["code"])
                          for event in self.call.events.backlog
                          if event["type"] == "call.stopped"],
                         [("daemon", "client.lost")])

    async def test_input_mode_agent_ends_every_session(self) -> None:
        other = object()
        self.call.audio_open(self.user)
        self.call.audio_open(other)
        self.call.assist("claude", {"audio": {"input_mode": "agent"}})
        self.assertFalse(self.call.operator.is_heard)
        self.assertIsNone(self.call.audio_session(other))

    async def test_a_hand_back_before_the_take_over_applies_still_replies(
            self) -> None:
        with unittest.mock.patch.object(self.call.conversation,
                                        "reply_request") as reply_request:
            self.call.assist("user", {"audio": {"output_mode": "user"}},
                             self.user)
            self.call.assist("user", {"audio": {"output_mode": "agent"}},
                             self.user)
            await self._audio_wait()
        reply_request.assert_called_once_with()

    async def test_a_pause_is_a_state_of_listening(self) -> None:
        self.call.assist("user", {"audio": {"output_mode": "none"}})
        await self.call._modes._task
        self.assertEqual([event["state"] for event in self.call.events.backlog
                          if event["type"] == "call.state"],
                         ["listening.paused"])

    async def test_a_change_of_save_alone_publishes_the_settings(self) -> None:
        self.call.assist("user", {"audio": {"save": True}})
        self.assertEqual(self._audio_events(), [
            {"input_mode": "agent", "output_mode": "agent", "save": True}])

    def _request_take_over(self, timeout_s: int | None) -> None:
        self.call._assists.request({
            "mode": "take_over", "reason": "They insist on a person.",
            "needed": [], "timeout_s": timeout_s})

    def _timeouts(self) -> list[int]:
        return [event["assist_id"] for event in self.call.events.backlog
                if event["type"] == "assist.timeout"]

    async def test_a_request_without_an_answer_ends_in_time(self) -> None:
        now = asyncio.get_running_loop().time()
        self._request_take_over(None)
        self.assertEqual(self.call._assists._timers, [])
        self._request_take_over(30)
        timer, = self.call._assists._timers
        self.assertAlmostEqual(timer.when() - now, 30, delta=1)
        # The timer runs the same function.
        self.call._assists._expire(2)
        self.assertEqual(self._timeouts(), [2])
        self.assertIn("Nobody answered assist request 2",
                      self.call.conversation._instructions[-1])
        # A late answer fails, and the request without a limit still waits.
        with self.assertRaisesRegex(RequestError, "has timed out"):
            self.call.assist("user", {"assist_id": 2, "text": "Coming."})
        self.call.assist("user", {"assist_id": 1, "text": "Carry on."})
        await self.call.conversation.agent_silence(want_cut=False)

    async def test_an_answered_request_does_not_time_out(self) -> None:
        self._request_take_over(30)
        self.call.assist("user", {"assist_id": 1, "text": "Carry on."})
        self.call._assists._expire(1)
        # A take-over without the assist_id answers the request too.
        self._request_take_over(30)
        self.call.assist("user", {"audio": {"output_mode": "user"}},
                         object())
        await self.call._modes._task
        self.call._assists._expire(2)
        self.assertEqual(self._timeouts(), [])
        await self.call.conversation.agent_silence(want_cut=False)

    def _seconds_push(self, seconds: float, level: float) -> None:
        for _ in range(round(seconds)):
            self.call._limits_check(np.full(HEARING_RATE, level, np.float32))

    async def test_a_dead_line_ends_the_call(self) -> None:
        self._seconds_push(FIRST_SOUND_S - 1, 0.0)
        self.assertFalse(self.call.is_ended)
        self._seconds_push(1, 0.0)
        stop = next(event for event in self.call.events.backlog
                    if event["type"] == "call.stopped")
        self.assertEqual((stop["by"], stop["code"]),
                         ("daemon", "call.silent"))

    async def test_the_agent_says_goodbye_before_a_call_is_too_long(
            self) -> None:
        # A user on the call keeps the call, and gets no goodbye.
        self.call.assist("user", {"audio": {"output_mode": "user"}},
                         self.user)
        await self._audio_wait()
        self._seconds_push(LENGTH_S, 0.05)
        self.assertEqual(self.call.conversation._instructions[1:], [])
        self.call.assist("user", {"audio": {"output_mode": "agent"}},
                         self.user)
        await self._audio_wait()
        await self.call.conversation.agent_silence(want_cut=False)
        with unittest.mock.patch.object(self.call.conversation,
                                        "reply_request") as reply_request:
            self._seconds_push(1, 0.05)
        reply_request.assert_called_once()
        self.assertIn("Say a short goodbye now",
                      self.call.conversation._instructions[-1])
        self.assertFalse(self.call.is_ended)
        self._seconds_push(GOODBYE_S, 0.05)
        self.assertTrue(self.call.is_ended)

    async def test_keys_from_a_client_name_the_assist_action(self) -> None:
        seq = self.call.assist("claude", {"keys": "12"})
        keys, = [event for event in self.call.events.backlog
                 if event["type"] == "line.keys"]
        self.assertEqual((keys["by"], keys["assist_seq"], keys["keys"]),
                         ("claude", seq, "12"))

    async def test_unprompted_guidance_gets_a_reply_at_once(self) -> None:
        with unittest.mock.patch.object(self.call.conversation,
                                        "reply_request") as reply_request:
            self.call.assist("user", {"assist_id": None,
                                      "text": "Press the keys 51 now."})
        reply_request.assert_called_once_with()
