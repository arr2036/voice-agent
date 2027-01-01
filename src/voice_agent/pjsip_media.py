"""The audio of one SIP call, between the media thread of PJSIP and the event
loop.

PJSIP calls `received()` and `requested()` on the media thread every 20 ms,
with and for one frame of 16-bit samples at `LINE_RATE`. Every other function
belongs to the event loop. The media thread must not wait, so `requested()`
takes the speech that is queued, or sends silence. `received()` hands each
frame to the event loop, which resamples the frame.

The module does not import pjsua2, so a test can call both functions in place
of PJSIP.
"""

import asyncio
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import numpy as np

from .meter import LevelMeter
from .pcm import (HEARING_FRAME_SAMPLES, HEARING_RATE, SPEAKING_RATE,
                  PcmFramer, SampleQueue, pcm_from)
from .resample import StreamResampler

LINE_RATE = 8000
FRAME_S = 0.02
FRAME_SAMPLES = int(LINE_RATE * FRAME_S)

# PJSIP sends one key as 7 packets of 20 ms: 5 packets for the 100 ms of
# PJMEDIA_DTMF_DURATION_MSEC in packaging/pjsua2/config_site.h, and the last
# packet twice more. The silence after the key lets a keypad decoder tell two
# presses of one key apart, and absorbs the time that the command thread takes
# to start the key.
_KEY_FRAMES = 7
_KEY_GAP_FRAMES = 5

# The level of the noise floor under everything that the line sends, in dB
# below full scale. A mobile network stops sending during exact digital
# silence, and stretches the first word after the silence. A real caller
# always has room noise, at about this level.
COMFORT_NOISE_DB = -55

_SILENCE = pcm_from(np.zeros(FRAME_SAMPLES, dtype=np.float32))

# The number of received frames in one second of audio.
_SECOND_FRAMES = round(1 / FRAME_S)


@dataclass(frozen=True)
class Spread:
    """The middle and the slow end of a second of measurements, in
    milliseconds."""

    median: float
    p99: float
    max: float

    @classmethod
    def of(cls, seconds: list[float]) -> "Spread":
        """Return the spread of measurements in seconds."""
        values = np.array(seconds) * 1000
        return cls(*(round(float(value), 2) for value in
                     (np.median(values), np.percentile(values, 99),
                      values.max())))


@dataclass(frozen=True)
class MediaEvents:
    """What the audio of a call reports.

    `on_drained` and `on_second` run on the event loop. `on_second` gets the
    delay from the media thread to the event loop, and how late the frames
    came, for each second of received audio. `on_key` runs on the media
    thread when a key starts, and must not wait.
    """

    on_drained: Callable[[], None]
    on_second: Callable[[Spread, Spread], None]
    on_key: Callable[[str], None]


class PjsipMedia:
    """The queues of audio from and to the other person on one call.

    With `is_audio_kept`, `sent` keeps every sample that the line sent, at
    `LINE_RATE`, with silence while `is_private` is true. Make the object on
    the event loop.
    """

    def __init__(self, events: MediaEvents, meter: LevelMeter,
                 is_audio_kept: bool) -> None:
        self._events = events
        self._meter = meter
        self.sent: list[np.ndarray] | None = [] if is_audio_kept else None
        # While true, `sent` gets silence. The event loop writes the flag, and
        # the media thread reads the flag.
        self.is_private = False

        self._loop = asyncio.get_running_loop()
        # Audio from the other person. Only the event loop uses these.
        self._frames: asyncio.Queue = asyncio.Queue()
        self._framer = PcmFramer(FRAME_SAMPLES)
        self._heard = np.zeros(0, dtype=np.float32)
        self._upsampler = StreamResampler(HEARING_RATE // LINE_RATE, 1)
        self._received_at: float | None = None
        self._handoffs: list[float] = []
        self._latenesses: list[float] = []
        # Audio to the other person. The lock guards the speech and the keys,
        # which the media thread takes.
        self._downsampler = StreamResampler(1, SPEAKING_RATE // LINE_RATE)
        self._lock = threading.Lock()
        self._speech = SampleQueue()
        # One entry for each frame that the keys take: the key in the frame
        # that starts the key, and None in every other frame.
        self._key_frames: deque[str | None] = deque()
        self._noise = np.random.default_rng()

    def received(self, pcm: bytes) -> None:
        """Take one frame from the other person. An empty frame is a frame of
        silence. Runs on the media thread."""
        self._loop.call_soon_threadsafe(self._frame_take, pcm,
                                        time.monotonic())

    def _frame_take(self, pcm: bytes, received_at: float) -> None:
        self._time_take(received_at)
        for samples in self._framer.push(pcm or _SILENCE):
            self._heard = np.concatenate([self._heard,
                                          self._upsampler.push(samples)])
        while len(self._heard) >= HEARING_FRAME_SAMPLES:
            frame = self._heard[:HEARING_FRAME_SAMPLES]
            self._heard = self._heard[HEARING_FRAME_SAMPLES:]
            self._meter.update(float(np.abs(frame).max()), None)
            self._frames.put_nowait(frame)

    def _time_take(self, received_at: float) -> None:
        self._handoffs.append(time.monotonic() - received_at)
        if self._received_at is not None:
            self._latenesses.append(
                max(received_at - self._received_at - FRAME_S, 0))
        self._received_at = received_at
        if len(self._latenesses) < _SECOND_FRAMES:
            return
        self._events.on_second(Spread.of(self._handoffs),
                               Spread.of(self._latenesses))
        self._handoffs.clear()
        self._latenesses.clear()

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield the audio of the other person at `HEARING_RATE`, one frame at
        a time, until the line closes."""
        while (frame := await self._frames.get()) is not None:
            yield frame

    def close(self) -> None:
        """End `frames()`."""
        self._frames.put_nowait(None)

    @property
    def is_playing(self) -> bool:
        """Whether speech is queued for the other person."""
        return bool(self._speech)

    def write(self, chunk: np.ndarray) -> None:
        """Queue speech at `SPEAKING_RATE` for the other person."""
        samples = self._downsampler.push(chunk)
        with self._lock:
            self._speech.push(samples)

    def clear(self) -> None:
        """Drop the queued speech. Queued keys still go out."""
        with self._lock:
            self._speech.clear()
        # The next speech starts a new stream, without the tail of the
        # speech that was cut off.
        self._downsampler.reset()

    def keys_send(self, keys: str) -> None:
        """Queue keypad events. The keys go out ahead of queued speech, which
        waits until the silence after the last key has gone out."""
        with self._lock:
            for key in keys:
                self._key_frames.append(key)
                self._key_frames.extend(
                    [None] * (_KEY_FRAMES + _KEY_GAP_FRAMES - 1))

    def requested(self) -> bytes:
        """Return the next frame for the other person. Runs on the media
        thread."""
        key = None
        samples = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        is_drained = False
        with self._lock:
            if self._key_frames:
                key = self._key_frames.popleft()
            else:
                is_playing = bool(self._speech)
                samples = self._speech.take(FRAME_SAMPLES)
                is_drained = is_playing and not self._speech
        if key is not None:
            self._events.on_key(key)
        samples += self._noise.normal(
            0, 10 ** (COMFORT_NOISE_DB / 20), FRAME_SAMPLES).astype(np.float32)
        if self.sent is not None:
            self.sent.append(np.zeros_like(samples) if self.is_private
                             else samples)
        self._loop.call_soon_threadsafe(self._meter.update, None,
                                        float(np.abs(samples).max()))
        if is_drained:
            self._loop.call_soon_threadsafe(self._events.on_drained)
        return pcm_from(samples)
