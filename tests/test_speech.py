"""Tests for the speech detector of one audio stream."""

import unittest

import numpy as np

from voice_agent.speech import SILERO_CONTEXT, SpeechDetector


class FakeSession:
    """Stands in for the Silero session.

    The probability of a frame is the loudest sample of the frame, without
    the context in front of the frame, and the state counts the frames that
    each detector has pushed.
    """

    def __init__(self) -> None:
        self.inputs: list[dict] = []

    def run(self, _outputs, feed: dict) -> tuple[np.ndarray, np.ndarray]:
        self.inputs.append(feed)
        probability = float(np.abs(feed["input"][0, SILERO_CONTEXT:]).max())
        return np.array([[probability]]), feed["state"] + 1


async def _run_here(function, *args):
    return function(*args)


class SpeechDetectorTest(unittest.IsolatedAsyncioTestCase):
    """Each detector keeps the Silero state of its own stream."""

    def setUp(self) -> None:
        self.session = FakeSession()

    def _detector(self) -> SpeechDetector:
        return SpeechDetector(self.session, _run_here, threshold=0.5)

    async def test_two_detectors_do_not_share_state_or_context(self) -> None:
        first, second = self._detector(), self._detector()
        await first.push(np.full(512, 0.9, dtype=np.float32))
        await second.push(np.zeros(512, dtype=np.float32))
        feed = self.session.inputs[-1]
        self.assertEqual(float(feed["state"].max()), 0.0)
        self.assertEqual(float(np.abs(feed["input"][0, :SILERO_CONTEXT]).max()),
                         0.0)

    async def test_the_context_is_the_end_of_the_frame_before(self) -> None:
        detector = self._detector()
        frame = np.arange(512, dtype=np.float32)
        await detector.push(frame)
        await detector.push(np.zeros(512, dtype=np.float32))
        context = self.session.inputs[-1]["input"][0, :SILERO_CONTEXT]
        np.testing.assert_array_equal(context, frame[-SILERO_CONTEXT:])

    async def test_has_changed_marks_only_a_change_of_is_speech(self) -> None:
        detector = self._detector()
        changes = []
        for level in (0.1, 0.9, 0.8, 0.2):
            await detector.push(np.full(512, level, dtype=np.float32))
            changes.append((detector.is_speech, detector.has_changed))
        self.assertEqual(changes, [(False, False), (True, True),
                                   (True, False), (False, True)])
