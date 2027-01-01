"""Tests for the user on a call, with the HTTP/2 streams and the speech model
replaced by fakes."""

import asyncio
import unittest

import numpy as np

from voice_agent.audio_session import _BACKLOG_BYTES, AudioSession
from voice_agent.operator_audio import OperatorAudio
from voice_agent.pcm import PcmFramer, SampleQueue, pcm_from

LOUD = np.full(512, 0.3, dtype=np.float32)
QUIET = np.zeros(512, dtype=np.float32)


class FakeStream:
    """One HTTP/2 stream to the client, which keeps what the daemon wrote."""

    def __init__(self) -> None:
        self.written = bytearray()
        self.unsent_bytes = 0
        self.status: int | None = None
        self.is_ended = False

    def respond(self, status: int, _content_type: str,
                **_options) -> None:
        """Keep the status."""
        self.status = status

    def write(self, data: bytes) -> None:
        """Keep the data."""
        self.written += data

    def end(self) -> None:
        """Note the end of the stream."""
        self.is_ended = True

    def samples(self) -> np.ndarray:
        """Return the audio that the daemon wrote."""
        return np.frombuffer(bytes(self.written), dtype="<i2") / 32767


class FakeMicrophone:
    """The microphone of a client, which the test speaks into."""

    def __init__(self) -> None:
        self._sent: asyncio.Queue = asyncio.Queue()
        self.is_ended = False

    def send(self, data: bytes) -> None:
        """Send data as the client."""
        self._sent.put_nowait(data)

    def end(self) -> None:
        """End the microphone, after the data sent so far."""
        self.is_ended = True
        self._sent.put_nowait(None)

    async def chunks(self):
        """Yield the data that the client sent."""
        while (data := await self._sent.get()) is not None:
            yield data


class FakeDetector:
    """Counts a loud frame as speech."""

    def __init__(self) -> None:
        self.is_speech = False

    async def push(self, frame: np.ndarray) -> float:
        """Judge one frame."""
        self.is_speech = bool(np.abs(frame).max() > 0.1)
        return 1.0 if self.is_speech else 0.0


class FakeSpeech:
    """Transcribes any audio as the number of loud frames in the audio."""

    def detector_create(self, _threshold: float) -> FakeDetector:
        """Return a detector."""
        return FakeDetector()

    async def transcribe(self, audio: np.ndarray) -> str:
        """Return the number of loud frames."""
        loud = int((np.abs(audio.reshape(-1, 512)).max(axis=1) > 0.1).sum())
        return f"{loud} loud frames"


class OperatorAudioTest(unittest.IsolatedAsyncioTestCase):
    """Listening in and taking over, by one client and by several."""

    async def asyncSetUp(self) -> None:
        self.sent: list[np.ndarray] = []
        self.said: list[str] = []
        self.operator = OperatorAudio(FakeSpeech(), self.sent.append,
                                      self._said_add)
        self.addAsyncCleanup(self.operator.close)

    def _said_add(self, text: str, turn: np.ndarray) -> None:
        # The audio of the turn goes with the text, for the recording.
        self.assertGreater(len(turn), 0)
        self.said.append(text)

    def _join(self, client: str) -> dict[str, FakeStream]:
        """Open every stream of a client."""
        self.operator.session_open(client)
        streams = {"other": FakeStream(), "agent": FakeStream(),
                   "microphone": FakeMicrophone()}
        session = self.operator.session(client)
        for name in ("other", "agent"):
            self.assertTrue(session.voice_open(name, streams[name]))
        self.assertTrue(session.microphone_open(streams["microphone"]))
        return streams

    async def _speak(self, streams: dict[str, FakeStream],
                     frames: list[np.ndarray]) -> None:
        """Send frames from the microphone, and end the session."""
        for frame in frames:
            streams["microphone"].send(pcm_from(frame))
        await self.operator.close()

    async def test_take_over_sends_the_user_and_transcribes_each_turn(
            self) -> None:
        streams = self._join("user")
        self.operator.talker = "user"
        self.operator.other_hear(LOUD)
        # Quiet, then 10 loud frames, then 25 quiet frames (800 ms): one turn.
        frames = [QUIET] * 5 + [LOUD] * 10 + [QUIET] * 25
        await self._speak(streams, frames)
        self.assertEqual(len(self.sent), len(frames))
        self.assertEqual(self.said, ["10 loud frames"])
        self.assertEqual(len(streams["other"].samples()), 512)

    async def test_listening_in_plays_the_other_person_and_sends_nothing(
            self) -> None:
        streams = self._join("user")
        self.operator.other_hear(LOUD)
        await self._speak(streams, [LOUD] * 10 + [QUIET] * 25)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.said, [])
        np.testing.assert_allclose(streams["other"].samples(), LOUD,
                                   atol=1e-4)

    async def test_only_the_client_that_took_over_is_heard(self) -> None:
        talker, listener = self._join("talker"), self._join("listener")
        self.operator.talker = "talker"
        listener["microphone"].send(pcm_from(LOUD))
        await self._speak(talker, [QUIET] * 3)
        self.assertEqual(len(self.sent), 3)
        self.assertLess(max(float(np.abs(chunk).max())
                            for chunk in self.sent), 0.01)

    async def test_every_client_hears_both_voices_at_the_pace_of_the_call(
            self) -> None:
        # The line took a second of speech at once, and plays the speech at
        # the pace of the call.
        self.operator.agent_hear(np.full(24000, 0.2, dtype=np.float32))
        clients = [self._join("one"), self._join("two")]
        for _ in range(3):
            self.operator.other_hear(LOUD)
        for streams in clients:
            self.assertEqual(len(streams["other"].samples()), 3 * 512)
            np.testing.assert_allclose(streams["agent"].samples(),
                                       np.full(3 * 768, 0.2), atol=1e-4)
        # An interruption drops the rest, and the agent is then silent.
        self.operator.agent_clear()
        self.operator.other_hear(LOUD)
        np.testing.assert_array_equal(
            clients[0]["agent"].samples()[3 * 768:], np.zeros(768))

    async def test_a_client_that_falls_behind_loses_both_voices(self) -> None:
        streams = self._join("user")
        streams["agent"].unsent_bytes = _BACKLOG_BYTES + 1
        self.operator.other_hear(LOUD)
        self.assertEqual(bytes(streams["other"].written), b"")
        streams["agent"].unsent_bytes = 0
        self.operator.other_hear(LOUD)
        self.assertEqual(len(streams["other"].samples()), 512)
        self.assertEqual(len(streams["agent"].samples()), 768)

    async def test_closing_a_session_ends_the_streams(self) -> None:
        streams = self._join("user")
        self.assertTrue(self.operator.session_close("user"))
        self.assertFalse(self.operator.is_heard)
        self.assertTrue(streams["other"].is_ended)
        self.assertTrue(streams["agent"].is_ended)
        self.assertTrue(streams["microphone"].is_ended)


class AudioSessionTest(unittest.IsolatedAsyncioTestCase):
    """The streams of one session."""

    async def test_nothing_goes_out_before_both_streams_are_open(
            self) -> None:
        session = AudioSession()
        other, agent = FakeStream(), FakeStream()
        session.voice_open("other", other)
        session.send(LOUD, np.zeros(768, dtype=np.float32))
        self.assertEqual(bytes(other.written), b"")
        session.voice_open("agent", agent)
        session.send(LOUD, np.zeros(768, dtype=np.float32))
        self.assertEqual(len(other.samples()), 512)
        # A session holds each stream once.
        self.assertFalse(session.voice_open("other", FakeStream()))

    async def test_closing_before_the_microphone_ends_the_frames(
            self) -> None:
        session = AudioSession()
        session.close()
        self.assertEqual([frame async for frame
                          in session.microphone_frames()], [])
        self.assertFalse(session.microphone_open(FakeMicrophone()))


class PcmTest(unittest.TestCase):
    """The format of the streams."""

    def test_frames_survive_any_split_of_the_bytes(self) -> None:
        samples = np.sin(np.arange(1024) / 20).astype(np.float32)
        framer = PcmFramer(512)
        data = pcm_from(samples)
        frames = []
        # 333 bytes split a sample in two.
        for start in range(0, len(data), 333):
            frames += framer.push(data[start:start + 333])
        self.assertEqual(len(frames), 2)
        np.testing.assert_allclose(np.concatenate(frames), samples, atol=1e-4)

    def test_audio_past_full_scale_is_clipped(self) -> None:
        self.assertEqual(np.frombuffer(pcm_from(np.array([2.0, -2.0])),
                                       "<i2").tolist(), [32767, -32767])

    def test_a_queue_pads_the_last_samples_with_silence(self) -> None:
        queue = SampleQueue()
        queue.push(np.ones(3, dtype=np.float32))
        queue.push(np.full(2, 2.0, dtype=np.float32))
        self.assertEqual(queue.take(4).tolist(), [1, 1, 1, 2])
        self.assertTrue(queue)
        self.assertEqual(queue.take(3).tolist(), [2, 0, 0])
        self.assertFalse(queue)


if __name__ == "__main__":
    unittest.main()
