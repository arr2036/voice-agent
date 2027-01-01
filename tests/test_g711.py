"""Tests for the G.711 coders, against reference data from the audioop module.

`audioop` left the standard library in Python 3.13. The files in
`data/g711/` hold the output of `audioop` on Python 3.12, once for each law:
`<law>_encoded.bin` is the encoding of every 16-bit sample from -32768 to
32767, one byte per sample, and `<law>_decoded.bin` is the decoding of every
byte from 0 to 255, as little-endian 16-bit samples.
"""

import unittest
from pathlib import Path

import numpy as np

from voice_agent import g711

_DATA = Path(__file__).parent / "data" / "g711"
PCM = np.arange(-32768, 32768, dtype=np.int16)
EVERY_BYTE = bytes(range(256))


class G711Test(unittest.TestCase):
    """Every 16-bit sample and every byte, both laws."""

    def _check(self, law: str, encode, decode) -> None:
        encoded = np.frombuffer(encode(PCM.astype(np.float64) / 32767),
                                np.uint8)
        expected = np.fromfile(_DATA / f"{law}_encoded.bin", np.uint8)
        self._same(encoded, expected, PCM, "sample")
        decoded = np.round(decode(EVERY_BYTE) * 32768).astype(np.int16)
        expected = np.fromfile(_DATA / f"{law}_decoded.bin", "<i2")
        self._same(decoded, expected, np.arange(256), "byte")

    def _same(self, actual: np.ndarray, expected: np.ndarray,
              inputs: np.ndarray, name: str) -> None:
        """Fail on the first input whose output differs from the reference."""
        self.assertEqual(len(actual), len(expected))
        wrong = np.flatnonzero(actual != expected)
        if len(wrong):
            first = wrong[0]
            self.fail(f"{len(wrong)} outputs differ; the first is for {name} "
                      f"{inputs[first]}: {actual[first]}, expected "
                      f"{expected[first]}")

    def test_ulaw_matches_the_reference(self) -> None:
        self._check("ulaw", g711.ulaw_encode, g711.ulaw_decode)

    def test_alaw_matches_the_reference(self) -> None:
        self._check("alaw", g711.alaw_encode, g711.alaw_decode)

    def test_one_byte_per_sample(self) -> None:
        self.assertEqual(len(g711.ulaw_encode(np.zeros(160))), 160)
