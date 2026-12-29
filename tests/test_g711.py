"""Tests for the G.711 coders, against the audioop module of Python 3.12."""

import unittest
import warnings

import numpy as np

from voice_agent import g711

with warnings.catch_warnings():
    # audioop is deprecated, and serves here only as the reference.
    warnings.simplefilter("ignore", DeprecationWarning)
    import audioop  # pylint: disable=deprecated-module

PCM = np.arange(-32768, 32768, dtype=np.int16)
EVERY_BYTE = bytes(range(256))


class G711Test(unittest.TestCase):
    """Every 16-bit sample and every byte, both laws."""

    def _check(self, encode, decode, reference_encode, reference_decode):
        encoded = encode(PCM.astype(np.float64) / 32767)
        self.assertEqual(encoded, reference_encode(PCM.tobytes(), 2))
        decoded = np.round(decode(EVERY_BYTE) * 32768).astype(np.int16)
        self.assertEqual(decoded.tobytes(),
                         reference_decode(EVERY_BYTE, 2))

    def test_ulaw_matches_audioop(self) -> None:
        self._check(g711.ulaw_encode, g711.ulaw_decode, audioop.lin2ulaw,
                    audioop.ulaw2lin)

    def test_alaw_matches_audioop(self) -> None:
        self._check(g711.alaw_encode, g711.alaw_decode, audioop.lin2alaw,
                    audioop.alaw2lin)

    def test_one_byte_per_sample(self) -> None:
        self.assertEqual(len(g711.ulaw_encode(np.zeros(160))), 160)
