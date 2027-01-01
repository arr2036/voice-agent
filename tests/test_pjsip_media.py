"""Tests for the audio queues between PJSIP and the event loop. Each test
calls `received()` and `requested()` in place of the media thread."""

import asyncio
import unittest

import numpy as np

from voice_agent.meter import LevelMeter
from voice_agent.pjsip_media import (COMFORT_NOISE_DB, FRAME_SAMPLES,
                                     MediaEvents, PjsipMedia)
from voice_agent.pcm import (HEARING_FRAME_SAMPLES, HEARING_RATE,
                             SPEAKING_RATE)

from sip_peer import tone

SPEECH_FRAME = SPEAKING_RATE // 50


def _samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2") / 32767


class PjsipMediaTest(unittest.IsolatedAsyncioTestCase):
    """The queues of one call."""

    def setUp(self) -> None:
        self.reports: list = []
        self.meter = LevelMeter()

    def _media(self, is_audio_kept: bool = False) -> PjsipMedia:
        return PjsipMedia(MediaEvents(
            lambda: self.reports.append("drained"),
            lambda *spreads: self.reports.append(spreads),
            lambda key: self.reports.append(key)), self.meter, is_audio_kept)

    async def _loop_run(self) -> None:
        """Run everything that `call_soon_threadsafe` has queued so far."""
        done = asyncio.Event()
        asyncio.get_running_loop().call_soon(done.set)
        await done.wait()

    async def test_received_audio_becomes_hearing_frames(self) -> None:
        media = self._media()
        line = tone(8000, 8000)
        for start in range(0, 8000, FRAME_SAMPLES):
            media.received((line[start:start + FRAME_SAMPLES] * 32767)
                           .astype("<i2").tobytes())
        await self._loop_run()
        media.close()
        frames = [frame async for frame in media.frames()]
        self.assertEqual({len(frame) for frame in frames},
                         {HEARING_FRAME_SAMPLES})
        self.assertEqual(len(frames), HEARING_RATE // HEARING_FRAME_SAMPLES)
        heard = np.concatenate(frames)
        spectrum = np.abs(np.fft.rfft(heard))
        self.assertAlmostEqual(
            np.argmax(spectrum) * HEARING_RATE / len(heard), 440, delta=2)
        self.assertAlmostEqual(float(heard[4000:].max()), 0.5, delta=0.02)

    async def test_an_empty_frame_is_silence(self) -> None:
        media = self._media()
        for _ in range(2):
            media.received(b"")
        await self._loop_run()
        media.close()
        frames = [frame async for frame in media.frames()]
        self.assertEqual(len(frames), 1)
        self.assertEqual(float(np.abs(frames[0]).max()), 0)

    async def test_drained_once_the_queue_empties(self) -> None:
        media = self._media()
        media.write(tone(SPEECH_FRAME * 2, SPEAKING_RATE))
        self.assertTrue(media.is_playing)
        media.requested()
        await self._loop_run()
        self.assertEqual(self.reports, [])
        media.requested()
        self.assertFalse(media.is_playing)
        media.requested()
        await self._loop_run()
        self.assertEqual(self.reports, ["drained"])

    async def test_clear_drops_the_speech(self) -> None:
        media = self._media()
        media.write(tone(SPEECH_FRAME * 5, SPEAKING_RATE))
        media.clear()
        self.assertFalse(media.is_playing)
        self.assertLess(np.abs(_samples(media.requested())).max(), 0.02)
        await self._loop_run()
        self.assertEqual(self.reports, [])

    async def test_silence_carries_the_noise_floor(self) -> None:
        media = self._media()
        sent = np.concatenate([_samples(media.requested())
                               for _ in range(50)])
        level = 20 * np.log10(np.sqrt(np.mean(sent ** 2)))
        self.assertAlmostEqual(level, COMFORT_NOISE_DB, delta=1)

    async def test_speech_waits_for_the_keys(self) -> None:
        media = self._media()
        media.write(tone(SPEECH_FRAME * 3, SPEAKING_RATE))
        media.keys_send("1#")
        # Each key takes 7 frames and 5 frames of silence.
        for number in range(24):
            self.assertLess(np.abs(_samples(media.requested())).max(), 0.02)
            self.assertEqual(self.reports, ["1"] if number < 12
                             else ["1", "#"])
        self.assertGreater(np.abs(_samples(media.requested())).max(), 0.4)

    async def test_private_audio_goes_out_and_is_not_kept(self) -> None:
        media = self._media(is_audio_kept=True)
        media.write(np.full(4800, 0.5, dtype=np.float32))
        media.is_private = True
        self.assertGreater(np.abs(_samples(media.requested())).max(), 0.1)
        media.is_private = False
        media.requested()
        self.assertEqual(np.abs(media.sent[0]).max(), 0)
        self.assertGreater(np.abs(media.sent[1]).max(), 0.1)

    async def test_sent_audio_is_kept(self) -> None:
        media = self._media(is_audio_kept=True)
        media.write(tone(SPEECH_FRAME * 2, SPEAKING_RATE))
        sent = [_samples(media.requested()) for _ in range(3)]
        np.testing.assert_allclose(np.concatenate(media.sent),
                                   np.concatenate(sent), atol=1 / 32767)
        self.assertIsNone(self._media().sent)

    async def test_the_meter_gets_both_sides(self) -> None:
        media = self._media()
        media.write(tone(SPEECH_FRAME, SPEAKING_RATE))
        media.requested()
        for _ in range(2):
            media.received((tone(160, 8000, 0.25) * 32767).astype("<i2")
                           .tobytes())
        await self._loop_run()
        from_line, to_line = self.meter.read()
        self.assertAlmostEqual(from_line, 0.25, delta=0.03)
        self.assertAlmostEqual(to_line, 0.5, delta=0.05)

    async def test_each_second_of_audio_gives_one_report(self) -> None:
        media = self._media()
        for _ in range(101):
            media.received(b"")
        await self._loop_run()
        self.assertEqual(len(self.reports), 2)
        handoff, frame_late = self.reports[0]
        self.assertLessEqual(handoff.median, handoff.max)
        # The frames came faster than every 20 ms, so no frame was late.
        self.assertEqual(frame_late.max, 0)


if __name__ == "__main__":
    unittest.main()
