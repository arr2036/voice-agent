"""Tests for the recording of what the agent said."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile

from voice_agent.recordings import AgentRecording, CallRecordings
from voice_agent.pcm import SPEAKING_RATE
from voice_agent.settings import CallSettings


def chunk(seconds: float) -> np.ndarray:
    return np.ones(int(seconds * SPEAKING_RATE), dtype=np.float32)


class AgentRecordingTest(unittest.TestCase):
    """Where an interruption cuts the recording."""

    def setUp(self) -> None:
        self.recording = AgentRecording()

    def test_an_interruption_cuts_the_piece_that_plays(self) -> None:
        self.recording.add(chunk(1.0), 10.0, "Yes,", 1)
        self.assertEqual(self.recording.interrupt(10.25), (1, 250, []))
        self.assertEqual(len(self.recording.piece_audio(1)),
                         SPEAKING_RATE // 4)

    def test_a_queued_piece_that_never_played_is_empty(self) -> None:
        """The speaker queues a piece behind the piece that plays, and the
        other person cuts in before the queued piece starts."""
        self.recording.add(chunk(1.0), 10.0, "that's right,", 1)
        self.recording.add(chunk(1.0), 10.5, "ending in nine four.", 2)
        self.assertEqual(self.recording.interrupt(10.75), (1, 750, [2]))
        self.assertEqual(len(self.recording.piece_audio(1)),
                         SPEAKING_RATE * 3 // 4)
        self.assertEqual(len(self.recording.piece_audio(2)), 0)
        self.assertTrue(all(piece["interrupted"]
                            for piece in self.recording.pieces()))
        self.assertEqual(len(self.recording.audio()),
                         SPEAKING_RATE * 3 // 4 + 1)

    def test_the_same_words_twice_are_two_pieces(self) -> None:
        recording = AgentRecording()
        words = "One moment."
        for said_seq in (1, 2):
            recording.add(np.ones(SPEAKING_RATE, np.float32), said_seq,
                          words, said_seq)
        self.assertEqual([len(recording.piece_audio(said_seq))
                          for said_seq in (1, 2)], [SPEAKING_RATE] * 2)

    def test_nothing_is_cut_after_the_last_chunk_played(self) -> None:
        self.recording.add(chunk(1.0), 10.0, "Goodbye.", 1)
        self.assertIsNone(self.recording.interrupt(11.5))


class WholeSaveTest(unittest.IsolatedAsyncioTestCase):
    """The files of the whole call."""

    async def test_a_call_that_kept_no_heard_audio_saves_an_empty_file(
            self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            recordings = CallRecordings(Path(folder), CallSettings())
            recordings.whole_save(None, None)
            await recordings.wait()
            self.assertEqual(sorted(path.name for path
                                    in Path(folder).iterdir()),
                             ["agent.flac", "agent.json", "them.flac"])

    async def test_saves_the_sent_audio_at_the_rate_of_the_line(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            recordings = CallRecordings(Path(folder), CallSettings())
            chunk = np.zeros(80, np.float32)
            recordings.whole_save([chunk], (8000, [chunk, chunk]))
            await recordings.wait()
            line = soundfile.info(Path(folder) / "line.flac")
            self.assertEqual((line.samplerate, line.frames), (8000, 160))


if __name__ == "__main__":
    unittest.main()
