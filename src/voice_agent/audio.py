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

from .resample import StreamResampler
from .speech import HEARING_RATE, SPEAKING_RATE, VAD_FRAME_SAMPLES


def devices_refresh() -> None:
    """Read the audio devices of this computer, and the system defaults, again.

    `sounddevice` starts PortAudio once, when Python imports `sounddevice`,
    and PortAudio keeps the devices and the defaults of that moment. A
    headset that connects later is unknown to PortAudio, and the default
    output stays the device that was the default when the daemon started.
    Starting PortAudio again closes every open stream of this process, so
    call `devices_refresh()` only while no stream is open. The daemon lets
    one call at a time hold the audio of this computer.
    """
    # pylint: disable=protected-access
    sounddevice._terminate()
    sounddevice._initialize()


def device_find(name: str | None, kind: str) -> int | None:
    """Return the index of the first device whose name contains `name`.

    `kind` is "input" or "output". With no name, the result is None, which
    means the system default. A name that matches no device raises
    `LookupError`, whose message lists the devices of the kind.
    """
    if name is None:
        return None
    for index, device in enumerate(sounddevice.query_devices()):
        channels = device[f"max_{kind}_channels"]
        if channels > 0 and name.lower() in device["name"].lower():
            return index
    names = [device["name"] for device in sounddevice.query_devices()
             if device[f"max_{kind}_channels"] > 0]
    raise LookupError(f'no {kind} device matches "{name}", choose one of: '
                      f"{', '.join(names)}")


def device_name(device: int | None, kind: str) -> str:
    """Return the name of a device from `device_find`.

    `None` names the system default for `kind`, "input" or "output".
    """
    if device is None:
        return sounddevice.query_devices(kind=kind)["name"] + " (default)"
    return sounddevice.query_devices(device)["name"]


class LevelMeter:
    """Loudest sample of the microphone and of the speaker since the last read.

    The audio callbacks report each block to `update()` on the event loop.
    `on_change`, when set, runs after each report.
    """

    def __init__(self) -> None:
        self.on_change: Callable[[], None] | None = None
        self._input = 0.0
        self._output = 0.0

    def update(self, input_peak: float | None,
               output_peak: float | None) -> None:
        """Record the peaks of one block. `None` marks a side not in it."""
        if input_peak is not None:
            self._input = max(self._input, input_peak)
        if output_peak is not None:
            self._output = max(self._output, output_peak)
        if self.on_change:
            self.on_change()

    def read(self) -> tuple[float, float]:
        """Return the input and output peaks, and start new ones."""
        peaks = (self._input, self._output)
        self._input = 0.0
        self._output = 0.0
        return peaks


class Microphone:
    """Delivers microphone audio in frames of `VAD_FRAME_SAMPLES` samples."""

    def __init__(self, meter: LevelMeter,
                 device: int | None = None) -> None:
        self._meter = meter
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
        self._loop.call_soon_threadsafe(self._meter.update,
                                        float(np.abs(indata).max()), None)
        self._loop.call_soon_threadsafe(self._queue.put_nowait,
                                        indata[:, 0].copy())

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield each frame as the audio driver delivers the frame."""
        while True:
            yield await self._queue.get()


class Speaker:
    """Plays queued audio. Calls `on_drained` when the queue runs empty."""

    def __init__(self, on_drained: Callable[[], None], meter: LevelMeter,
                 device: int | None = None) -> None:
        self._on_drained = on_drained
        self._meter = meter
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
        input_peak = None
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
        self._loop.call_soon_threadsafe(self._meter.update, input_peak,
                                        float(np.abs(outdata).max()))
        if has_drained:
            self._loop.call_soon_threadsafe(self._on_drained)


class DuplexAudio:
    """Microphone and speaker as one stream at `HEARING_RATE`.

    Offers `frames()` as `Microphone` does, and `write()`, `clear()`, and
    `is_playing` as `Speaker` does. The speaker side converts speech from
    `SPEAKING_RATE` down to `HEARING_RATE`, which a headset in the call
    profile plays anyway.
    """

    def __init__(self, on_drained: Callable[[], None], meter: LevelMeter,
                 input_device: int | None = None,
                 output_device: int | None = None,
                 prebuffer_samples: int = 0) -> None:
        self._resampler = StreamResampler(2, 3)
        # Audio that arrives a frame at a time from the network arrives
        # unevenly. The speaker waits until this much audio is queued, at the
        # start and after running dry, so that a late frame does not leave a
        # gap.
        self._prebuffer_samples = prebuffer_samples
        self._on_drained = on_drained
        self._meter = meter
        self._devices = (input_device, output_device)
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._queued = 0
        self._is_primed = False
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
        self.hearing_write(self._resampler.push(chunk))

    def hearing_write(self, samples: np.ndarray) -> None:
        """Queue audio at `HEARING_RATE`, the rate of the stream, behind any
        audio already queued."""
        with self._lock:
            self._chunks.append(samples)
            self._queued += len(samples)
            self._is_playing = True

    def clear(self) -> None:
        """Stop playing, and drop every queued chunk."""
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._queued = 0
            self._is_primed = False
            self._is_playing = False
        self._resampler.reset()

    def _callback(self, indata, outdata, frames, _time, status) -> None:
        input_peak = float(np.abs(indata).max())
        self._loop.call_soon_threadsafe(self._queue.put_nowait,
                                        indata[:, 0].copy())
        if status.output_underflow:
            self.underflows += 1
        written = 0
        with self._lock:
            if self._chunks and self._queued >= self._prebuffer_samples:
                self._is_primed = True
            while self._is_primed and written < frames and self._chunks:
                chunk = self._chunks[0]
                count = min(frames - written, len(chunk) - self._offset)
                outdata[written:written + count, 0] = \
                    chunk[self._offset:self._offset + count]
                written += count
                self._offset += count
                self._queued -= count
                if self._offset == len(chunk):
                    self._chunks.popleft()
                    self._offset = 0
            if not self._chunks:
                self._is_primed = False
            has_drained = self._is_playing and not self._chunks
            if has_drained:
                self._is_playing = False
        outdata[written:, 0] = 0
        self._loop.call_soon_threadsafe(self._meter.update, input_peak,
                                        float(np.abs(outdata).max()))
        if has_drained:
            self._loop.call_soon_threadsafe(self._on_drained)
