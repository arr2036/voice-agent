"""Tests for the call: the end of a call, and what the daemon tells the
agent when the audio modes change."""

import asyncio
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from voice_agent.brief import CallBrief
from voice_agent.call import Call, CallResources, CallStart, mode_message
from voice_agent.conversation import Conversation
from voice_agent.settings import AudioSettings, CallSettings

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
            call.conversation = Conversation(
                FakeSpeech(), FakeClient("Hi.").stream, start.brief,
                call.events, start.settings)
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


class ListenInStartTest(unittest.IsolatedAsyncioTestCase):
    """A call that starts with the user listening in."""

    async def test_the_user_hears_a_call_that_starts_listening_in(
            self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        start = CallStart("simulated:", CallBrief(goal="Test"),
                          CallSettings(audio=_modes("agent+user", "agent")),
                          "user")
        call = Call("20261229T180000Z", start,
                    CallResources(None, None, Path(folder.name)))
        operator = FakeOperator()
        with call.events, \
                unittest.mock.patch("voice_agent.call.OperatorAudio",
                                    return_value=operator), \
                unittest.mock.patch("voice_agent.call.duplex_create"):
            call.conversation = Conversation(
                FakeSpeech(), FakeClient("Hi.").stream, start.brief,
                call.events, start.settings)
            call.conversation.speaker = FakeSpeaker()
            call.line = SilentLine()
            run = asyncio.create_task(call.run())
            call.line.hung_up.set()
            await asyncio.wait_for(run, 5)
            self.assertIs(call.operator, operator)
            await call._operator_stack.aclose()


class FakeOperator:
    """Records each gain that the call sets on the audio of the user."""

    def __init__(self) -> None:
        self.gains: list[float] = []
        self.audio: AudioSettings | None = None

    async def __aenter__(self) -> "FakeOperator":
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    def gain_set(self, gain_db: float) -> None:
        """Record the gain."""
        self.gains.append(gain_db)


class HeadsetGainTest(unittest.IsolatedAsyncioTestCase):
    """The headset gain takes effect at once, and every `audio` event holds
    the gain in force."""

    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        listening = CallSettings(audio=_modes("agent+user", "agent"))
        start = CallStart("simulated:", CallBrief(goal="Test"), listening,
                          "user")
        self.call = Call("20261229T180000Z", start,
                         CallResources(None, None, Path(folder.name)))
        self.call.events.__enter__()
        self.addCleanup(self.call.events.__exit__, None, None, None)
        self.call.conversation = Conversation(
            FakeSpeech(), FakeClient("Hi.").stream, start.brief,
            self.call.events, start.settings)
        self.call.conversation.speaker = FakeSpeaker()
        self.operator = FakeOperator()
        self.call._operator = self.operator

    def _audio_events(self) -> list[dict]:
        return [event["audio"] for event in self.call.events.backlog
                if event["type"] == "audio.modify"]

    async def test_a_gain_beside_a_change_of_mode_takes_effect(self) -> None:
        self.call.assist("user", {"audio": {"output_mode": "user",
                                            "headset_gain_db": 9}})
        self.assertEqual(self.operator.gains, [9])
        await self.call._audio_task
        self.assertEqual(self._audio_events(), [
            {"input_mode": "agent+user", "output_mode": "user",
             "headset_gain_db": 9, "mute_while_speaking": False,
             "save": False}])

    async def test_a_gain_while_a_change_of_mode_waits_is_kept(self) -> None:
        # 1. A take-over waits for the task that applies the take-over.
        self.call.assist("user", {"audio": {"output_mode": "user"}})
        # 2. A gain arrives before the take-over takes effect.
        self.call.assist("user", {"audio": {"headset_gain_db": 6}})
        self.assertEqual(self.operator.gains, [6])
        self.assertEqual(self._audio_events(), [])
        await self.call._audio_task
        # One event, with the modes of the take-over and the newer gain.
        self.assertEqual(self._audio_events(), [
            {"input_mode": "agent+user", "output_mode": "user",
             "headset_gain_db": 6, "mute_while_speaking": False,
             "save": False}])
        self.assertEqual(self.operator.gains, [6])

    async def test_a_pause_is_a_state_of_listening(self) -> None:
        self.call.assist("user", {"audio": {"output_mode": "none"}})
        await self.call._audio_task
        self.assertEqual([event["state"] for event in self.call.events.backlog
                          if event["type"] == "call.state"],
                         ["listening.paused"])

    async def test_a_change_of_save_alone_publishes_the_settings(self) -> None:
        self.call.assist("user", {"audio": {"save": True}})
        self.assertEqual(self._audio_events(), [
            {"input_mode": "agent+user", "output_mode": "agent",
             "headset_gain_db": 0.0, "mute_while_speaking": False,
             "save": True}])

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
