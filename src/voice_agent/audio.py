"""Microphone input and speaker output.

The audio driver calls these classes from a thread of its own, at the pace of
the hardware. The classes hand audio to the event loop with
`call_soon_threadsafe`, so nothing polls.

`DuplexAudio` opens the microphone and the speaker as one stream. A Bluetooth
headset switches to the call profile when a program opens the microphone of
the headset. With two separate streams, the switch happens while the speaker
plays, and garbles the sound. One stream switches the headset once, before any
sound plays.
"""

import asyncio
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable

import numpy as np
import sounddevice
from scipy.signal import resample_poly

from .speech import HEARING_RATE, SPEAKING_RATE, VAD_FRAME_SAMPLES


def device_find(name: str | None, kind: str) -> int | None:
    """Return the index of the first device whose name contains `name`.

    `kind` is "input" or "output". With no name, the result is None, which
    means the system default. A name that matches no device is an error.
    """
    if name is None:
        return None
    for index, device in enumerate(sounddevice.query_devices()):
        channels = device[f"max_{kind}_channels"]
        if channels > 0 and name.lower() in device["name"].lower():
            return index
    names = [device["name"] for device in sounddevice.query_devices()
             if device[f"max_{kind}_channels"] > 0]
    raise SystemExit(f'Exiting, no {kind} device matches "{name}". '
                     f"Choose one of: {', '.join(names)}")


class Microphone:
    """Delivers microphone audio in frames of `VAD_FRAME_SAMPLES` samples."""

    def __init__(self, device: int | None = None) -> None:
        self._device = device
        self._queue: asyncio.Queue = None
        self._loop: asyncio.AbstractEventLoop = None
        self._stream: sounddevice.InputStream = None

    async def __aenter__(self) -> "Microphone":
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        self._stream = sounddevice.InputStream(
            device=self._device,
            samplerate=HEARING_RATE, channels=1, dtype="float32",
            blocksize=VAD_FRAME_SAMPLES, callback=self._callback)
        self._stream.start()
        return self

    async def __aexit__(self, *exc) -> None:
        self._stream.close()

    def _callback(self, indata, _frames, _time, _status) -> None:
        self._loop.call_soon_threadsafe(self._queue.put_nowait,
                                        indata[:, 0].copy())

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield each frame as the audio driver delivers the frame."""
        while True:
            yield await self._queue.get()


class Speaker:
    """Plays queued audio. Calls `on_drained` when the queue runs empty."""

    def __init__(self, on_drained: Callable[[], None],
                 device: int | None = None) -> None:
        self._on_drained = on_drained
        self._device = device
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._is_playing = False
        self.underflows = 0
        self._loop: asyncio.AbstractEventLoop = None
        self._stream: sounddevice.OutputStream = None

    async def __aenter__(self) -> "Speaker":
        self._loop = asyncio.get_running_loop()
        # A buffer of about 100 ms ("high" latency) rides out a pause of the
        # interpreter while a model runs. The default buffer is about 10 ms,
        # and a longer pause empties the buffer, which sounds like a crackle.
        self._stream = sounddevice.OutputStream(
            device=self._device,
            samplerate=SPEAKING_RATE, channels=1, dtype="float32",
            latency="high", callback=self._callback)
        self._stream.start()
        return self

    async def __aexit__(self, *exc) -> None:
        self._stream.close()

    @property
    def is_playing(self) -> bool:
        """Whether audio is queued or playing."""
        return self._is_playing

    def write(self, chunk: np.ndarray) -> None:
        """Queue audio at `SPEAKING_RATE` behind any audio already queued."""
        with self._lock:
            self._chunks.append(chunk)
            self._is_playing = True

    def clear(self) -> None:
        """Stop playing, and drop every queued chunk."""
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._is_playing = False

    def _callback(self, outdata, frames, _time, status) -> None:
        if status.output_underflow:
            self.underflows += 1
        written = 0
        with self._lock:
            while written < frames and self._chunks:
                chunk = self._chunks[0]
                count = min(frames - written, len(chunk) - self._offset)
                outdata[written:written + count, 0] = \
                    chunk[self._offset:self._offset + count]
                written += count
                self._offset += count
                if self._offset == len(chunk):
                    self._chunks.popleft()
                    self._offset = 0
            has_drained = self._is_playing and not self._chunks
            if has_drained:
                self._is_playing = False
        outdata[written:, 0] = 0
        if has_drained:
            self._loop.call_soon_threadsafe(self._on_drained)


class DuplexAudio:
    """Microphone and speaker as one stream at `HEARING_RATE`.

    Offers `frames()` as `Microphone` does, and `write()`, `clear()`, and
    `is_playing` as `Speaker` does. The speaker side converts speech from
    `SPEAKING_RATE` down to `HEARING_RATE`, which a headset in the call
    profile plays anyway.
    """

    def __init__(self, on_drained: Callable[[], None],
                 input_device: int | None = None,
                 output_device: int | None = None) -> None:
        self._on_drained = on_drained
        self._devices = (input_device, output_device)
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._is_playing = False
        self.underflows = 0
        self._queue: asyncio.Queue = None
        self._loop: asyncio.AbstractEventLoop = None
        self._stream: sounddevice.Stream = None

    async def __aenter__(self) -> "DuplexAudio":
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        self._stream = sounddevice.Stream(
            device=self._devices, samplerate=HEARING_RATE, channels=1,
            dtype="float32", blocksize=VAD_FRAME_SAMPLES, latency="high",
            callback=self._callback)
        self._stream.start()
        return self

    async def __aexit__(self, *exc) -> None:
        self._stream.close()

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield each microphone frame as the audio driver delivers it."""
        while True:
            yield await self._queue.get()

    @property
    def is_playing(self) -> bool:
        """Whether speech is queued or playing."""
        return self._is_playing

    def write(self, chunk: np.ndarray) -> None:
        """Queue speech at `SPEAKING_RATE` behind any speech already queued."""
        converted = resample_poly(chunk, 2, 3).astype(np.float32)
        with self._lock:
            self._chunks.append(converted)
            self._is_playing = True

    def clear(self) -> None:
        """Stop playing, and drop every queued chunk."""
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._is_playing = False

    def _callback(self, indata, outdata, frames, _time, status) -> None:
        self._loop.call_soon_threadsafe(self._queue.put_nowait,
                                        indata[:, 0].copy())
        if status.output_underflow:
            self.underflows += 1
        written = 0
        with self._lock:
            while written < frames and self._chunks:
                chunk = self._chunks[0]
                count = min(frames - written, len(chunk) - self._offset)
                outdata[written:written + count, 0] = \
                    chunk[self._offset:self._offset + count]
                written += count
                self._offset += count
                if self._offset == len(chunk):
                    self._chunks.popleft()
                    self._offset = 0
            has_drained = self._is_playing and not self._chunks
            if has_drained:
                self._is_playing = False
        outdata[written:, 0] = 0
        if has_drained:
            self._loop.call_soon_threadsafe(self._on_drained)
