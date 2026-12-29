"""Tests for the user on a call, with a fake device and a fake speech model."""

import asyncio
import unittest

import numpy as np

from voice_agent.operator_audio import OperatorAudio, _limit
from voice_agent.settings import AudioSettings

LOUD = np.full(512, 0.3, dtype=np.float32)
QUIET = np.zeros(512, dtype=np.float32)


class FakeDuplex:
    """Delivers prepared microphone frames, and keeps what the speaker got."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self.played: list[np.ndarray] = []
        self.done = asyncio.Event()

    async def __aenter__(self) -> "FakeDuplex":
        return self

    async def __aexit__(self, *exc) -> None:
        pass

    async def frames(self):
        for frame in self._frames:
            yield frame
        self.done.set()
        await asyncio.get_running_loop().create_future()

    def write(self, chunk: np.ndarray) -> None:
        self.played.append(chunk)


class FakeDetector:
    """Counts a loud frame as speech."""

    def __init__(self) -> None:
        self.is_speech = False

    async def push(self, frame: np.ndarray) -> float:
        self.is_speech = bool(np.abs(frame).max() > 0.1)
        return 1.0 if self.is_speech else 0.0


class FakeSpeech:
    """Transcribes any audio as the number of loud frames in the audio."""

    def detector_create(self, _threshold: float) -> FakeDetector:
        return FakeDetector()

    async def transcribe(self, audio: np.ndarray) -> str:
        loud = int((np.abs(audio.reshape(-1, 512)).max(axis=1) > 0.1).sum())
        return f"{loud} loud frames"


class FakeLine:
    """Keeps what the user sent to the line."""

    def __init__(self) -> None:
        self.sent: list[np.ndarray] = []

    def write(self, chunk: np.ndarray) -> None:
        self.sent.append(chunk)


class OperatorAudioTest(unittest.IsolatedAsyncioTestCase):
    """Listening in and taking over."""

    async def _run(self, modes: tuple[str, str], frames: list[np.ndarray]):
        said: list[str] = []

        def said_add(text: str, turn: np.ndarray) -> None:
            # The audio of the turn goes with the text, for the recording.
            self.assertGreater(len(turn), 0)
            said.append(text)

        line, duplex = FakeLine(), FakeDuplex(frames)
        audio = AudioSettings(input_mode=modes[0], output_mode=modes[1])
        operator = OperatorAudio(line, FakeSpeech(), audio, duplex, said_add)
        async with operator:
            operator.other_hear(LOUD)
            await asyncio.wait_for(duplex.done.wait(), 5)
        return line, duplex, said

    async def test_take_over_sends_the_user_and_transcribes_each_turn(
            self) -> None:
        # Quiet, then 10 loud frames, then 25 quiet frames (800 ms): one turn.
        frames = [QUIET] * 5 + [LOUD] * 10 + [QUIET] * 25
        line, duplex, said = await self._run(("agent+user", "user"), frames)
        self.assertEqual(len(line.sent), len(frames))
        self.assertEqual(said, ["10 loud frames"])
        self.assertEqual(len(duplex.played), 1)

    async def test_listening_in_plays_the_other_person_and_sends_nothing(
            self) -> None:
        line, duplex, said = await self._run(("agent+user", "agent"),
                                             [LOUD] * 10 + [QUIET] * 25)
        self.assertEqual(line.sent, [])
        self.assertEqual(said, [])
        self.assertEqual(len(duplex.played), 1)

    async def test_the_headset_gain_raises_the_other_person(self) -> None:
        duplex = FakeDuplex([])
        operator = OperatorAudio(
            FakeLine(), FakeSpeech(),
            AudioSettings(input_mode="agent+user", headset_gain_db=12.0),
            duplex, lambda _text, _turn: None)
        quiet = np.full(512, 0.05, dtype=np.float32)
        for _ in range(4):
            operator.other_hear(quiet)
        # The resampler settles after the first frame. 12 dB is about 3.98
        # times the level.
        self.assertAlmostEqual(float(np.median(duplex.played[-1])),
                               0.05 * 10 ** (12 / 20), places=2)

    def test_the_limiter_keeps_loud_audio_under_full_scale(self) -> None:
        samples = np.array([-4.0, -0.5, 0.0, 0.5, 0.8, 4.0], dtype=np.float32)
        limited = _limit(samples)
        # Below the knee the limiter leaves the audio alone.
        np.testing.assert_allclose(limited[1:4], samples[1:4])
        self.assertTrue(np.all(np.abs(limited) <= 1.0))
        self.assertGreater(limited[4], 0.7)
        self.assertLess(limited[4], 0.8)

    async def test_without_listening_the_speaker_stays_quiet(self) -> None:
        _, duplex, _ = await self._run(("agent", "user"), [QUIET])
        self.assertEqual(duplex.played, [])


if __name__ == "__main__":
    unittest.main()
