"""Tests for the behaviour that every kind of line shares."""

import unittest
from collections.abc import AsyncIterator

import numpy as np

from voice_agent.line import AbstractLine


class ListLine(AbstractLine):
    """Delivers a fixed list of frames, and plays nothing."""

    def __init__(self, frames: list[np.ndarray], is_audio_kept: bool) -> None:
        self._list = frames
        super().__init__(is_audio_kept)

    async def __aenter__(self) -> "ListLine":
        return self

    async def __aexit__(self, *exc) -> None:
        pass

    async def _frames(self) -> AsyncIterator[np.ndarray]:
        for frame in self._list:
            yield frame

    @property
    def names(self) -> tuple[str, str]:
        return ("list", "nowhere")

    @property
    def is_playing(self) -> bool:
        return False

    @property
    def underflows(self) -> int:
        return 0

    def write(self, chunk: np.ndarray) -> None:
        pass

    def clear(self) -> None:
        pass


class AbstractLineTest(unittest.IsolatedAsyncioTestCase):
    """`frames()` keeps the audio of the other person only on request."""

    async def _all(self, line: AbstractLine) -> list[np.ndarray]:
        return [frame async for frame in line.frames()]

    async def test_kept_audio_holds_every_frame_in_order(self) -> None:
        frames = [np.full(4, n, dtype=np.float32) for n in range(3)]
        line = ListLine(frames, is_audio_kept=True)
        self.assertEqual(len(await self._all(line)), 3)
        np.testing.assert_array_equal(np.concatenate(line.heard),
                                      np.concatenate(frames))

    async def test_without_kept_audio_nothing_is_kept(self) -> None:
        line = ListLine([np.zeros(4, dtype=np.float32)], is_audio_kept=False)
        self.assertEqual(len(await self._all(line)), 1)
        self.assertIsNone(line.heard)
