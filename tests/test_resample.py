"""Tests for resampling audio that arrives in pieces."""

import unittest

import numpy as np

from voice_agent.resample import StreamResampler


def _tone(rate: int, seconds: float) -> np.ndarray:
    times = np.arange(int(rate * seconds)) / rate
    return (0.5 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)


class StreamResamplerTest(unittest.TestCase):
    """Pieces come out as the whole signal would."""

    def _check(self, up: int, down: int, rate: int, piece: int) -> None:
        tone = _tone(rate, 1.0)
        whole = StreamResampler(up, down).push(tone)
        resampler = StreamResampler(up, down)
        pieces = np.concatenate([resampler.push(tone[start:start + piece])
                                 for start in range(0, len(tone), piece)])
        np.testing.assert_allclose(pieces, whole, atol=1e-6)
        self.assertEqual(len(whole), len(tone) * up // down)
        # The tone keeps its level, away from the start-up of the filter.
        self.assertAlmostEqual(float(np.abs(whole[len(whole) // 2:]).max()),
                               0.5, delta=0.01)

    def test_8_khz_packets_up_to_16_khz(self) -> None:
        self._check(2, 1, 8000, 160)

    def test_24_khz_chunks_down_to_8_khz(self) -> None:
        self._check(1, 3, 24000, 10801)

    def test_24_khz_chunks_down_to_16_khz(self) -> None:
        self._check(2, 3, 24000, 997)
