"""Tests for the tones of the telephone keypad."""

import unittest

import numpy as np

from voice_agent.keypad import GAP_S, TAIL_S, TONE_S, keys_audio


class KeypadTest(unittest.TestCase):
    """Each key is the tone of its row plus the tone of its column."""

    def test_key_5_is_770_and_1336_hertz(self) -> None:
        rate = 8000
        audio = keys_audio("5", rate)
        self.assertEqual(len(audio), int(TONE_S * rate) + int(GAP_S * rate)
                         + int(TAIL_S * rate))
        # The tail is quiet noise, well below the tones.
        tail = audio[-int(TAIL_S * rate):]
        self.assertTrue(0 < float(np.sqrt(np.mean(tail ** 2))) < 0.05)
        tone = audio[:int(TONE_S * rate)]
        spectrum = np.abs(np.fft.rfft(tone))
        frequencies = np.fft.rfftfreq(len(tone), 1 / rate)
        peaks = sorted(frequencies[np.argsort(spectrum)[-2:]])
        self.assertAlmostEqual(peaks[0], 770, delta=10)
        self.assertAlmostEqual(peaks[1], 1336, delta=10)
        self.assertLessEqual(float(np.abs(audio).max()), 1.0)


if __name__ == "__main__":
    unittest.main()
