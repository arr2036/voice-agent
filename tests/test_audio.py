"""Tests for the audio of this computer, through the callback of the stream.

No test opens a device: each test calls the callback in the place of the
audio driver, or replaces the device classes.
"""

import asyncio
import io
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import soundfile

from voice_agent import headset
from voice_agent.audio import DuplexAudio, PlayQueue
from voice_agent.headset import (Headset, HeadsetError, RecordingPlayer,
                                 _limit)
from voice_agent.headsetsettings import (HeadsetSettings,
                                         headset_settings_load,
                                         headset_settings_save)

FRAME = 512
LOUD = np.full(FRAME, 0.3, dtype=np.float32)
QUIET = np.zeros(FRAME, dtype=np.float32)
NO_AGENT = np.zeros(768, dtype=np.float32)


async def _callbacks_run() -> None:
    """Return once every callback that the event loop holds now has run."""
    done = asyncio.Event()
    asyncio.get_running_loop().call_soon(done.set)
    await done.wait()


class FakeDevice:
    """Stands for the microphone and the speaker: the test fills the speaker,
    and speaks into the microphone."""

    rate = 16000
    opened: "FakeDevice | None" = None

    def __init__(self, queue: PlayQueue, *_devices) -> None:
        self.queue = queue
        self.latency_s = 0.01
        self.is_open = False
        self._spoken: asyncio.Queue = asyncio.Queue()
        FakeDevice.opened = self

    async def __aenter__(self) -> "FakeDevice":
        self.is_open = True
        return self

    async def __aexit__(self, *exc) -> None:
        self.is_open = False

    def play(self, samples: int = FRAME) -> np.ndarray:
        """Take audio as the audio driver does."""
        out = np.ones(samples, dtype=np.float32)
        self.queue.fill(out)
        return out

    def speak(self, frame: np.ndarray) -> None:
        """Speak one frame into the microphone."""
        self._spoken.put_nowait(frame)

    async def frames(self):
        """Yield what the test spoke."""
        while True:
            yield await self._spoken.get()


class PlayQueueTest(unittest.IsolatedAsyncioTestCase):
    """The speaker waits for its cushion of audio before playing."""

    async def asyncSetUp(self) -> None:
        self.levels: list = []
        self.queue = PlayQueue(self.levels.append,
                               prebuffer_samples=2 * FRAME,
                               limit_samples=4 * FRAME)
        # The stream is not opened. The test calls the callback in place of
        # the audio driver.
        self.duplex = DuplexAudio(self.queue)
        self.duplex._loop = asyncio.get_running_loop()

    def _play(self) -> np.ndarray:
        out = np.ones((FRAME, 1), dtype=np.float32)
        self.duplex._callback(np.zeros((FRAME, 1), dtype=np.float32), out,
                              FRAME, None, None)
        return out[:, 0]

    async def test_playback_waits_for_the_cushion(self) -> None:
        first = np.full(FRAME, 0.1, dtype=np.float32)
        second = np.full(FRAME, 0.2, dtype=np.float32)
        self.queue.write(first)
        np.testing.assert_array_equal(self._play(), 0)
        self.queue.write(second)
        np.testing.assert_array_equal(self._play(), first)
        np.testing.assert_array_equal(self._play(), second)

    async def test_running_dry_waits_for_the_cushion_again(self) -> None:
        self.queue.write(np.full(2 * FRAME, 0.1, dtype=np.float32))
        self._play()
        self._play()
        # One late frame alone does not start the speaker again.
        self.queue.write(np.full(FRAME, 0.3, dtype=np.float32))
        np.testing.assert_array_equal(self._play(), 0)

    async def test_audio_that_fell_behind_is_dropped(self) -> None:
        for number in range(1, 6):
            self.queue.write(np.full(FRAME, number / 10, dtype=np.float32))
        # The fifth frame passed the limit of four, and the newest two stay.
        np.testing.assert_allclose(self._play(), 0.4)
        np.testing.assert_allclose(self._play(), 0.5)
        np.testing.assert_array_equal(self._play(), 0)

    async def test_the_levels_follow_what_plays(self) -> None:
        self.queue.write(LOUD, (0.3, 0.0))
        self.queue.write(LOUD, (0.1, 0.2))
        await _callbacks_run()
        self.assertEqual(self.levels, [])
        self._play()
        await _callbacks_run()
        self.assertEqual(self.levels, [(0.3, 0.0)])
        self._play()
        await _callbacks_run()
        # The queue ran dry, and the meters fall.
        self.assertEqual(self.levels[1:], [(0.1, 0.2), (0.0, 0.0)])

    async def test_the_microphone_delivers_each_frame(self) -> None:
        self._play()
        frame = await asyncio.wait_for(anext(self.duplex.frames()), 5)
        self.assertEqual(len(frame), FRAME)


class HeadsetTest(unittest.IsolatedAsyncioTestCase):
    """The mix of the two voices, and the microphone."""

    async def asyncSetUp(self) -> None:
        for name, value in (("DuplexAudio", FakeDevice),
                            ("Speaker", FakeDevice),
                            ("devices_refresh", lambda: None),
                            ("device_find", lambda _name, _kind: None)):
            patch = unittest.mock.patch.object(headset, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.levels: list = []

    async def _open(self, gain_db: float = 0.0, **settings) -> Headset:
        opened = Headset(HeadsetSettings(**settings), gain_db,
                         self.levels.append)
        await opened.__aenter__()
        self.addAsyncCleanup(opened.__aexit__, None, None, None)
        return opened

    async def test_the_headset_gain_raises_the_other_person(self) -> None:
        opened = await self._open(gain_db=12.0)
        quiet = np.full(FRAME, 0.05, dtype=np.float32)
        for _ in range(4):
            opened.play(quiet, NO_AGENT)
        # 12 dB is about 3.98 times the level.
        self.assertAlmostEqual(float(np.median(FakeDevice.opened.play())),
                               0.05 * 10 ** (12 / 20), places=2)

    async def test_both_voices_play_at_once(self) -> None:
        opened = await self._open()
        for _ in range(4):
            opened.play(LOUD, np.full(768, 0.2, dtype=np.float32))
        FakeDevice.opened.play()
        np.testing.assert_allclose(FakeDevice.opened.play(), 0.5, atol=0.01)
        await _callbacks_run()
        # The levels are those of each voice, without the mix or the gain.
        np.testing.assert_allclose(self.levels[0], (0.3, 0.2), atol=1e-6)

    def test_the_limiter_keeps_loud_audio_under_full_scale(self) -> None:
        samples = np.array([-4.0, -0.5, 0.0, 0.5, 0.8, 4.0], dtype=np.float32)
        limited = _limit(samples)
        # Below the knee the limiter leaves the audio alone.
        np.testing.assert_allclose(limited[1:4], samples[1:4])
        self.assertTrue(np.all(np.abs(limited) <= 1.0))
        self.assertGreater(limited[4], 0.7)
        self.assertLess(limited[4], 0.8)

    async def test_the_microphone_is_silent_while_the_speaker_plays(
            self) -> None:
        opened = await self._open(mute_while_speaking=True)
        frames = opened.frames()
        FakeDevice.opened.speak(LOUD)
        np.testing.assert_array_equal(await anext(frames), LOUD)
        for _ in range(3):
            opened.play(LOUD, NO_AGENT)
        FakeDevice.opened.play()
        # The levels of the playing frame reach the event loop, and mute the
        # microphone.
        await _callbacks_run()
        FakeDevice.opened.speak(LOUD)
        np.testing.assert_array_equal(await anext(frames), QUIET)

    async def test_a_device_that_does_not_open_says_why(self) -> None:
        def find(_name, kind: str) -> int:
            raise LookupError(f"no {kind} device matches")

        with unittest.mock.patch.object(headset, "device_find", find):
            with self.assertRaisesRegex(HeadsetError, "no input device"):
                await self._open(input_device="Nowhere")

    async def test_a_recording_plays_to_the_end(self) -> None:
        # Half a second at the rate of the other person.
        file = io.BytesIO()
        soundfile.write(file, np.full(8000, 0.25), 16000, format="FLAC",
                        subtype="PCM_16")
        levels: list[float] = []
        async with RecordingPlayer(HeadsetSettings(), levels.append) as player:
            playing = asyncio.create_task(player.play(file.getvalue()))
            await _callbacks_run()
            # 12000 samples at the rate of the speaker, then the silence that
            # covers the delay of the speaker.
            played = FakeDevice.opened.play(12000)
            self.assertAlmostEqual(float(np.median(played)), 0.25, places=2)
            self.assertFalse(playing.done())
            FakeDevice.opened.play(FRAME)
            await asyncio.wait_for(playing, 5)
        self.assertAlmostEqual(max(levels), 0.25, places=1)
        self.assertEqual(levels[-1], 0.0)
        self.assertFalse(FakeDevice.opened.is_open)


    async def test_a_damaged_recording_says_so(self) -> None:
        async with RecordingPlayer(HeadsetSettings(),
                                   lambda _level: None) as player:
            with self.assertRaisesRegex(HeadsetError, "is damaged"):
                await player.play(b"fLaC and nothing else")


class DevicesRefreshTest(unittest.IsolatedAsyncioTestCase):
    """The headset starts from the devices of the moment."""

    async def test_the_headset_reads_the_devices_again(self) -> None:
        # The order of the calls matters: the devices are read again before
        # any device is looked up.
        calls = []
        with unittest.mock.patch("sounddevice._terminate",
                                 lambda: calls.append("terminate")), \
                unittest.mock.patch("sounddevice._initialize",
                                    lambda: calls.append("initialize")), \
                unittest.mock.patch.object(
                    headset, "device_find",
                    lambda name, kind: calls.append(kind)), \
                unittest.mock.patch.object(headset, "DuplexAudio",
                                           FakeDevice):
            async with Headset(HeadsetSettings(), 0.0, lambda _levels: None):
                pass
        self.assertEqual(calls, ["terminate", "initialize", "input", "output"])


class HeadsetSettingsTest(unittest.TestCase):
    """The file of the settings."""

    def test_the_settings_come_back_as_saved(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "attach.ini"
            self.assertEqual(headset_settings_load(path), HeadsetSettings())
            # A percent sign is plain text in the name of a device.
            settings = HeadsetSettings("Desk 100% mic", None, True, False)
            headset_settings_save(path, settings)
            self.assertEqual(headset_settings_load(path), settings)


if __name__ == "__main__":
    unittest.main()
