"""Tests for pause and resume detection."""

import unittest

from voice_agent.turn import PauseDetector, TurnEvent

SPEECH = 0.9
QUIET = 0.1


def events_get(detector: PauseDetector, frames: list[float]) -> list:
    return [event for frame in frames
            if (event := detector.push(frame)) is not None]


class PauseDetectorTest(unittest.TestCase):
    """When a pause starts and ends."""

    def test_pause_after_two_quiet_frames(self) -> None:
        detector = PauseDetector(32)
        self.assertEqual(events_get(detector, [SPEECH, QUIET, QUIET, QUIET]),
                         [TurnEvent.PAUSE])
        self.assertEqual(detector.silence_ms, 96)

    def test_one_quiet_frame_inside_a_word_is_not_a_pause(self) -> None:
        detector = PauseDetector(32)
        self.assertEqual(events_get(detector, [SPEECH, QUIET, SPEECH]), [])
        self.assertEqual(detector.silence_ms, 0)

    def test_resume_after_a_pause(self) -> None:
        detector = PauseDetector(32)
        self.assertEqual(
            events_get(detector, [SPEECH, QUIET, QUIET, SPEECH, QUIET]),
            [TurnEvent.PAUSE, TurnEvent.RESUME])
        self.assertEqual(detector.silence_ms, 0)

    def test_ignores_silence_before_speech(self) -> None:
        detector = PauseDetector(32)
        self.assertEqual(events_get(detector, [QUIET] * 10), [])

    def test_reset_waits_for_speech_again(self) -> None:
        detector = PauseDetector(32)
        events_get(detector, [SPEECH, QUIET, QUIET])
        detector.reset()
        self.assertEqual(events_get(detector, [QUIET] * 5), [])
        self.assertEqual(events_get(detector, [SPEECH, QUIET, QUIET]),
                         [TurnEvent.PAUSE])


if __name__ == "__main__":
    unittest.main()
