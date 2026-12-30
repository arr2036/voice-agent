"""Tests for the audio of this computer, through the callback of the stream."""

import asyncio
import unittest
import unittest.mock
from types import SimpleNamespace

import numpy as np

from voice_agent.audio import DuplexAudio, LevelMeter
from voice_agent.operator_audio import duplex_create
from voice_agent.settings import AudioSettings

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


class DevicesRefreshTest(unittest.TestCase):
    """The audio of a call starts from the devices of the moment."""

    def test_the_headset_reads_the_devices_again(self) -> None:
        # The order of the calls matters: the devices are read again before
        # any device is looked up.
        calls = []
        with unittest.mock.patch("sounddevice._terminate",
                                 lambda: calls.append("terminate")), \
                unittest.mock.patch("sounddevice._initialize",
                                    lambda: calls.append("initialize")), \
                unittest.mock.patch("voice_agent.operator_audio.device_find",
                                    lambda name, kind: calls.append(kind)):
            duplex_create(AudioSettings())
        self.assertEqual(calls, ["terminate", "initialize", "input", "output"])


if __name__ == "__main__":
    unittest.main()
