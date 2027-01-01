"""Tests for the limits that end a stuck call."""

import unittest

import numpy as np

from voice_agent.limits import (FIRST_SOUND_S, GOODBYE_S, LENGTH_S,
                                SILENCE_S, CallLimits)
from voice_agent.speech import HEARING_RATE

# One second of each, so that hours of a call pass quickly.
NOISE = np.full(HEARING_RATE, 0.001, np.float32)
SOUND = np.full(HEARING_RATE, 0.05, np.float32)


class CallLimitsTest(unittest.TestCase):
    """Each limit, in seconds of audio."""

    def setUp(self) -> None:
        self.limits = CallLimits()

    def _seconds_until_stop(self, frame: np.ndarray, most: float,
                            is_user_talking: bool = False):
        """Push seconds of `frame`, and return the code of the stop and the
        number of seconds, or None when no limit passes."""
        for second in range(1, round(most) + 1):
            stop = self.limits.push(frame, is_user_talking)
            if stop is not None:
                return stop.code, second
        return None

    def test_a_line_that_never_makes_a_sound(self) -> None:
        self.assertEqual(self._seconds_until_stop(NOISE, LENGTH_S),
                         ("call.silent", FIRST_SOUND_S))

    def test_a_line_that_falls_silent_has_longer(self) -> None:
        self.assertIsNone(self._seconds_until_stop(SOUND, 1))
        self.assertIsNone(self._seconds_until_stop(NOISE, SILENCE_S - 1))
        # Any sound starts the count again.
        self.assertIsNone(self._seconds_until_stop(SOUND, 1))
        self.assertEqual(self._seconds_until_stop(NOISE, LENGTH_S),
                         ("call.silent", SILENCE_S))

    def test_a_long_call_gets_time_for_a_goodbye(self) -> None:
        self.assertIsNone(
            self._seconds_until_stop(SOUND, LENGTH_S - GOODBYE_S - 1))
        self.assertFalse(self.limits.goodbye_take())
        self.assertIsNone(self._seconds_until_stop(SOUND, 1))
        self.assertTrue(self.limits.goodbye_take())
        self.assertFalse(self.limits.goodbye_take())
        self.assertEqual(self._seconds_until_stop(SOUND, LENGTH_S),
                         ("call.too_long", GOODBYE_S))

    def test_a_take_over_has_no_limits(self) -> None:
        self.assertIsNone(self._seconds_until_stop(NOISE, 2 * LENGTH_S, True))
        # After the hand-back, the silence counts from zero, and the agent
        # still gets the time for a goodbye.
        self.assertIsNone(self._seconds_until_stop(NOISE, FIRST_SOUND_S - 1))
        self.assertIsNone(self._seconds_until_stop(SOUND, 1))
        self.assertTrue(self.limits.goodbye_take())
        self.assertEqual(self._seconds_until_stop(SOUND, LENGTH_S),
                         ("call.too_long", GOODBYE_S))


if __name__ == "__main__":
    unittest.main()
