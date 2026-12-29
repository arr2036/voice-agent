"""Tests for the audio of this computer, through the callback of the stream."""

import asyncio
import unittest
from types import SimpleNamespace

import numpy as np

from voice_agent.audio import DuplexAudio, LevelMeter

FRAME = 512
_STATUS = SimpleNamespace(output_underflow=False)


class DuplexAudioTest(unittest.IsolatedAsyncioTestCase):
    """The speaker waits for its cushion of audio before playing."""

    async def asyncSetUp(self) -> None:
        self.duplex = DuplexAudio(lambda: None, LevelMeter(),
                                  prebuffer_samples=2 * FRAME)
        # The stream is not opened. The test calls the callback in place of
        # the audio driver.
        self.duplex._loop = asyncio.get_running_loop()
        self.duplex._queue = asyncio.Queue()

    def _play(self) -> np.ndarray:
        out = np.ones((FRAME, 1), dtype=np.float32)
        self.duplex._callback(np.zeros((FRAME, 1), dtype=np.float32), out,
                              FRAME, None, _STATUS)
        return out[:, 0]

    async def test_playback_waits_for_the_cushion(self) -> None:
        first = np.full(FRAME, 0.1, dtype=np.float32)
        second = np.full(FRAME, 0.2, dtype=np.float32)
        self.duplex.hearing_write(first)
        np.testing.assert_array_equal(self._play(), 0)
        self.duplex.hearing_write(second)
        np.testing.assert_array_equal(self._play(), first)
        np.testing.assert_array_equal(self._play(), second)

    async def test_running_dry_waits_for_the_cushion_again(self) -> None:
        self.duplex.hearing_write(np.full(2 * FRAME, 0.1, dtype=np.float32))
        self._play()
        self._play()
        # One late frame alone does not start the speaker again.
        self.duplex.hearing_write(np.full(FRAME, 0.3, dtype=np.float32))
        np.testing.assert_array_equal(self._play(), 0)


if __name__ == "__main__":
    unittest.main()
