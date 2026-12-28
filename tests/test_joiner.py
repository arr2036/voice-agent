"""Tests for the crossfade between chunks of streamed speech."""

import unittest

import numpy as np

from voice_agent.joiner import ChunkJoiner

FADE = 8


def join(chunks: list[np.ndarray]) -> np.ndarray:
    joiner = ChunkJoiner(FADE)
    parts = [joiner.push(chunk.astype(np.float32)) for chunk in chunks]
    return np.concatenate(parts + [joiner.flush()])


class ChunkJoinerTest(unittest.TestCase):
    """The joined audio."""

    def test_keeps_a_steady_signal_steady(self) -> None:
        out = join([np.full(50, 0.5), np.full(50, 0.5), np.full(50, 0.5)])
        np.testing.assert_allclose(out, 0.5, atol=1e-6)

    def test_overlaps_each_join(self) -> None:
        out = join([np.ones(50), np.ones(40), np.ones(30)])
        self.assertEqual(out.size, 50 + 40 + 30 - 2 * FADE)

    def test_smooths_a_jump_between_chunks(self) -> None:
        out = join([np.zeros(50), np.ones(50)])
        self.assertLess(np.abs(np.diff(out)).max(), 0.5)
        self.assertAlmostEqual(float(out[0]), 0.0)
        self.assertAlmostEqual(float(out[-1]), 1.0)

    def test_a_single_chunk_passes_through(self) -> None:
        chunk = np.arange(30, dtype=np.float32)
        np.testing.assert_array_equal(join([chunk]), chunk)

    def test_no_fade_passes_chunks_through_whole(self) -> None:
        joiner = ChunkJoiner(0)
        parts = [joiner.push(np.full(10, value, np.float32))
                 for value in (0.1, 0.9)] + [joiner.flush()]
        np.testing.assert_allclose(np.concatenate(parts),
                                   [0.1] * 10 + [0.9] * 10, rtol=1e-6)

    def test_handles_a_chunk_shorter_than_the_fade(self) -> None:
        out = join([np.ones(50), np.ones(3), np.ones(50)])
        np.testing.assert_allclose(out, 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
