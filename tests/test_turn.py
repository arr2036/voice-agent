"""Tests for pause and resume detection."""

import unittest

from voice_agent.turn import PauseDetector, SpeechGate, TurnEvent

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


def _power(level_db: float) -> float:
    return 10 ** (level_db / 10)


class SpeechGateTest(unittest.TestCase):
    """Speech well below the loudest speech of the call does not count."""

    def _push(self, gate: SpeechGate, is_speech: bool, level_db: float,
              frames: int) -> bool:
        """Push the same frame `frames` times, and return the last answer."""
        for _ in range(frames):
            counted = gate.push(is_speech, _power(level_db))
        return counted

    def test_quiet_speech_before_loud_speech_counts(self) -> None:
        self.assertTrue(self._push(SpeechGate(32), True, -47.0, 30))

    def test_background_after_the_caller_spoke_is_dropped(self) -> None:
        gate = SpeechGate(32)
        self.assertTrue(self._push(gate, True, -25.0, 30))
        # A second of background settles the smoothed level near -47 dB.
        self.assertFalse(self._push(gate, True, -47.0, 31))
        self.assertTrue(self._push(gate, True, -27.0, 31))

    def test_a_soft_frame_inside_a_word_still_counts(self) -> None:
        gate = SpeechGate(32)
        self._push(gate, True, -25.0, 30)
        # One frame 20 dB down barely moves the smoothed level.
        self.assertTrue(gate.push(True, _power(-45.0)))

    def test_the_reference_sinks_slowly_in_a_pause(self) -> None:
        gate = SpeechGate(32, gate_db=10, sink_db_s=0.1)
        self._push(gate, True, -25.0, 30)
        # 20 seconds of quiet: the reference sinks by 2 dB, to -27 dB.
        self._push(gate, False, -70.0, 625)
        self.assertFalse(self._push(gate, True, -38.0, 31))
        self.assertTrue(self._push(gate, True, -36.0, 31))

    def test_a_frame_without_speech_never_counts(self) -> None:
        self.assertFalse(SpeechGate(32).push(False, _power(-10.0)))
