"""Tests of the conversation with fakes for the speech models and Claude."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from voice_agent.brief import CallBrief
from voice_agent.conversation import (HANG_UP_PAD_S, NOTHING_SAID,
                                      PREROLL_FRAMES, CallState,
                                      Conversation)
from voice_agent.events import EventBus
from voice_agent.settings import CallSettings
from voice_agent.speech import SPEAKING_RATE, VAD_FRAME_SAMPLES


class FakeDetector:
    """Reports the speech decision that the test sets for each frame."""

    def __init__(self) -> None:
        self.is_speech = False
        self.has_changed = False
        self.probability = 0.0
        self.level_db = -60.0

    async def push(self, frame: np.ndarray) -> None:
        """Take the decision from the first sample of the frame."""
        is_speech = bool(frame[0] > 0)
        self.has_changed = is_speech != self.is_speech
        self.is_speech = is_speech
        self.probability = 1.0 if is_speech else 0.0


class FakeSpeech:
    """Records the audio of each turn, and speaks one chunk per piece."""

    opener_words = frozenset()

    def __init__(self, heard: str = "") -> None:
        self.heard = heard
        self.turn_audio: list[np.ndarray] = []

    def detector_create(self, _threshold: float) -> FakeDetector:
        """Return a detector that the test drives through the frames."""
        return FakeDetector()

    async def turn_probability(self, audio: np.ndarray) -> float:
        """Record the audio of the turn, and call the turn finished."""
        self.turn_audio.append(audio)
        return 1.0

    async def transcribe(self, _audio: np.ndarray) -> str:
        """Return the words that the test set."""
        return self.heard

    def opener_audio(self, _piece: str) -> None:
        """Store no openers."""
        return None

    async def speak_stream(self, _text: str, _turn=None):
        """Yield one chunk of silence for the piece."""
        yield np.zeros(240, dtype=np.float32)

    def turn_end(self, _turn) -> None:
        """Release nothing: the fake has no priorities."""


class FakeSpeaker:
    """Takes chunks and plays them at once."""

    is_playing = False
    underflows = 0

    def write(self, _chunk: np.ndarray) -> None:
        """Drop the chunk."""

    def clear(self) -> None:
        """Drop nothing."""


class DrainingSpeaker(FakeSpeaker):
    """Records each chunk, and reports the speaker drained after each
    chunk, as a line does once the line has sent the chunk."""

    def __init__(self, on_drained) -> None:
        self.chunks: list[np.ndarray] = []
        self._on_drained = on_drained

    def write(self, chunk: np.ndarray) -> None:
        self.chunks.append(chunk)
        asyncio.get_running_loop().call_soon(self._on_drained)


class FakeStream:
    """One streamed reply from Claude."""

    def __init__(self, text: str, tool_use: SimpleNamespace | None) -> None:
        self._text = text
        self._tool_use = tool_use

    async def __aenter__(self) -> "FakeStream":
        return self

    async def __aexit__(self, *_exc) -> None:
        return None

    @property
    async def text_stream(self):
        """Yield the reply in one piece."""
        yield self._text

    async def get_final_message(self) -> SimpleNamespace:
        """Return the reply, with the tool call that the test set."""
        if self._tool_use is None:
            return SimpleNamespace(stop_reason="end_turn", content=[])
        return SimpleNamespace(stop_reason="tool_use",
                               content=[self._tool_use])


class FakeClient:
    """Records the messages of each request, and replies with fixed text."""

    def __init__(self, text: str) -> None:
        self.requests: list[list[dict]] = []
        self.beta = SimpleNamespace(
            messages=SimpleNamespace(stream=self._stream))
        self._text = text
        self.tool_use: SimpleNamespace | None = None

    def _stream(self, **request) -> FakeStream:
        self.requests.append(request["messages"])
        return FakeStream(self._text, self.tool_use)


def frames_make(pattern: list[tuple[bool, int]]):
    """Return an async iterator of frames: each `(is_speech, count)` gives
    `count` frames."""
    async def frames():
        for is_speech, count in pattern:
            for _ in range(count):
                yield np.full(VAD_FRAME_SAMPLES, 0.1 if is_speech else 0.0,
                              dtype=np.float32)
    return frames()


class ConversationTest(unittest.IsolatedAsyncioTestCase):
    """Tests of turns and of replies that answer no turn."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.events = EventBus(Path(self._directory.name) / "call.jsonl")
        self.events.__enter__()
        self.speech = FakeSpeech()
        self.client = FakeClient("Thanks for waiting.")
        self.conversation = Conversation(
            self.speech, self.client, CallBrief(goal="Book a table."),
            self.events, CallSettings())
        self.conversation.speaker = FakeSpeaker()

    def tearDown(self) -> None:
        self.events.__exit__(None, None, None)
        self._directory.cleanup()

    def _types(self) -> list[str]:
        return [event["type"] for event in self.events.backlog]

    async def test_silence_before_a_turn_is_dropped(self) -> None:
        await self.conversation.run(
            frames_make([(False, 100), (True, 20), (False, 2)]))
        # The pause started a reply, and the reply passes the audio of the
        # turn to the turn model.
        await asyncio.gather(*asyncio.all_tasks() - {asyncio.current_task()})
        self.assertEqual(len(self.speech.turn_audio), 1)
        self.assertEqual(len(self.speech.turn_audio[0]),
                         (PREROLL_FRAMES + 20 + 2) * VAD_FRAME_SAMPLES)

    async def test_a_requested_reply_answers_the_instructions(self) -> None:
        self.conversation.instruct("The table is booked.", "user")
        self.conversation.reply_request()
        self.assertIs(self.conversation.state, CallState.SPEAKING)
        await self.conversation.playback_wait()
        messages = self.client.requests[0]
        self.assertEqual(messages[0], {"role": "user",
                                       "content": NOTHING_SAID})
        self.assertEqual(messages[1]["role"], "system")
        self.assertIn("The table is booked.", messages[1]["content"])
        said = [event for event in self.events.backlog
                if event["type"] == "said"]
        self.assertEqual([event["by"] for event in said], ["agent"])
        self.assertNotIn("latency", self._types())
        self.assertIs(self.conversation.state, CallState.LISTENING)
        # The instructions reached Claude, so the next turn has none.
        self.assertEqual(self.conversation.messages_for("Hello", [])[-1],
                         {"role": "user", "content": "Hello"})

    async def test_no_reply_without_instructions(self) -> None:
        self.conversation.reply_request()
        self.assertIs(self.conversation.state, CallState.LISTENING)
        self.assertEqual(self.client.requests, [])

    async def test_a_turn_in_progress_carries_the_instructions(self) -> None:
        # The other person starts speaking, and has not paused yet.
        await self.conversation.run(frames_make([(True, 5)]))
        self.conversation.instruct("The table is booked.", "user")
        self.conversation.reply_request()
        self.assertIs(self.conversation.state, CallState.LISTENING)
        self.assertEqual(self.client.requests, [])


    async def test_the_agent_hangs_up_after_the_silence_goes_out(self) -> None:
        speaker = DrainingSpeaker(self.conversation.on_speaker_drained)
        self.conversation.speaker = speaker
        self.client.tool_use = SimpleNamespace(
            type="tool_use", name="end_call",
            input={"code": "completed", "reason": "Done."})
        self.conversation.instruct("Say goodbye.", "user")
        self.conversation.reply_request()
        await self.conversation.playback_wait()
        pad = speaker.chunks[-1]
        self.assertEqual(len(pad), int(HANG_UP_PAD_S * SPEAKING_RATE))
        self.assertFalse(pad.any())
        stop = [event for event in self.events.backlog
                if event["type"] == "stop"]
        self.assertEqual([(event["by"], event["code"]) for event in stop],
                         [("agent", "completed")])


if __name__ == "__main__":
    unittest.main()
