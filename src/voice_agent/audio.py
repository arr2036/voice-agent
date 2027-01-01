"""The microphone and the speaker of this computer, for the clients.

The audio driver calls these classes from a thread of its own, at the pace of
the hardware. The classes hand audio to the event loop with
`call_soon_threadsafe`, so nothing polls. The daemon does not import this
module.

`DuplexAudio` opens the microphone and the speaker as one stream. A Bluetooth
headset switches to the call profile when a program opens the microphone of
the headset. With two separate streams, the switch happens while the speaker
plays, and garbles the sound. One stream switches the headset once, before any
sound plays.
"""

import asyncio
import contextlib
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable

import numpy as np
import sounddevice

from .pcm import HEARING_FRAME_SAMPLES, HEARING_RATE, SPEAKING_RATE

# The loudest sample of the other person and of the agent in one piece of
# audio.
Levels = tuple[float, float]
_SILENCE: Levels = (0.0, 0.0)


def devices_refresh() -> None:
    """Read the audio devices of this computer, and the system defaults, again.

    `sounddevice` starts PortAudio once, when Python imports `sounddevice`,
    and PortAudio keeps the devices and the defaults of that moment. A
    headset that connects later is unknown to PortAudio. Starting PortAudio
    again closes every open stream of this process, so call
    `devices_refresh()` only while no stream is open.
    """
    # pylint: disable=protected-access
    sounddevice._terminate()
    sounddevice._initialize()


def device_names(kind: str) -> list[str]:
    """Return the names of the audio devices of `kind`, "input" or
    "output"."""
    return [device["name"] for device in sounddevice.query_devices()
            if device[f"max_{kind}_channels"] > 0]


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
    raise LookupError(f'no {kind} device matches "{name}", choose one of: '
                      f"{', '.join(device_names(kind))}")


class PlayQueue:
    """The audio that waits for the speaker.

    The event loop writes, and the thread of the audio driver reads. Audio
    that arrives a frame at a time over a connection arrives unevenly, so the
    speaker waits until `prebuffer_samples` are queued, at the start and
    after running dry. A late frame then does not leave a gap.

    `on_played` receives the levels of each piece as the piece starts to
    play, and silence when the queue runs dry. `on_drained` runs when the
    queue runs dry. Both run on the event loop.
    """

    def __init__(self, on_played: Callable[[Levels], None],
                 on_drained: Callable[[], None] | None = None,
                 prebuffer_samples: int = 0,
                 limit_samples: int | None = None) -> None:
        self._on_played = on_played
        self._on_drained = on_drained
        self._prebuffer_samples = prebuffer_samples
        self._limit_samples = limit_samples

        self._loop = asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._pieces: deque[tuple[np.ndarray, Levels]] = deque()
        self._offset = 0
        self._queued = 0
        self._is_primed = False

    def write(self, samples: np.ndarray, levels: Levels = _SILENCE) -> None:
        """Queue a piece of audio behind the audio already queued.

        Above `limit_samples`, the oldest pieces go, down to the cushion. The
        audio of a live call would otherwise stay late after a stall of the
        connection, or while the clock of the speaker runs slower than the
        clock of the call.
        """
        with self._lock:
            self._pieces.append((samples, levels))
            self._queued += len(samples)
            if self._limit_samples is None \
                    or self._queued <= self._limit_samples:
                return
            while self._queued > self._prebuffer_samples \
                    and len(self._pieces) > 1:
                dropped, _ = self._pieces.popleft()
                self._queued -= len(dropped) - self._offset
                self._offset = 0

    def fill(self, out: np.ndarray) -> None:
        """Fill `out` with queued audio, then silence, on the thread of the
        audio driver."""
        written = 0
        started: list[Levels] = []
        with self._lock:
            was_primed = self._is_primed
            if self._pieces and self._queued >= self._prebuffer_samples:
                self._is_primed = True
            while self._is_primed and written < len(out) and self._pieces:
                samples, levels = self._pieces[0]
                if self._offset == 0:
                    started.append(levels)
                count = min(len(out) - written, len(samples) - self._offset)
                out[written:written + count] = \
                    samples[self._offset:self._offset + count]
                written += count
                self._offset += count
                self._queued -= count
                if self._offset == len(samples):
                    self._pieces.popleft()
                    self._offset = 0
            if not self._pieces:
                self._is_primed = False
            has_drained = (was_primed or written > 0) and not self._is_primed
        out[written:] = 0
        for levels in started:
            self._loop.call_soon_threadsafe(self._on_played, levels)
        if has_drained:
            self._loop.call_soon_threadsafe(self._drained)

    def _drained(self) -> None:
        self._on_played(_SILENCE)
        if self._on_drained is not None:
            self._on_drained()


class Microphone:
    """Delivers the microphone in frames of `HEARING_FRAME_SAMPLES`
    samples."""

    def __init__(self, device: int | None = None) -> None:
        self._device = device

        self._loop: asyncio.AbstractEventLoop = None
        self._queue: asyncio.Queue = asyncio.Queue()
        self._stream: sounddevice.InputStream = None

    async def __aenter__(self) -> "Microphone":
        self._loop = asyncio.get_running_loop()
        self._stream = sounddevice.InputStream(
            device=self._device, samplerate=HEARING_RATE, channels=1,
            dtype="float32", blocksize=HEARING_FRAME_SAMPLES,
            callback=self._callback)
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
    """Plays a `PlayQueue` at `SPEAKING_RATE`."""

    def __init__(self, queue: PlayQueue, device: int | None = None) -> None:
        self._queue = queue
        self._device = device

        self._stream: sounddevice.OutputStream = None

    async def __aenter__(self) -> "Speaker":
        # A buffer of about 100 ms ("high" latency) rides out a pause of the
        # interpreter. The default buffer is about 10 ms, and a longer pause
        # empties the buffer, which sounds like a crackle.
        self._stream = sounddevice.OutputStream(
            device=self._device, samplerate=SPEAKING_RATE, channels=1,
            dtype="float32", latency="high", callback=self._callback)
        self._stream.start()
        return self

    async def __aexit__(self, *exc) -> None:
        self._stream.close()

    @property
    def latency_s(self) -> float:
        """How long audio takes from the queue to the loudspeaker."""
        return self._stream.latency

    def _callback(self, outdata, _frames, _time, _status) -> None:
        self._queue.fill(outdata[:, 0])


class DuplexAudio:
    """The microphone and the speaker as one stream at `HEARING_RATE`, which a
    headset in the call profile plays anyway."""

    rate = HEARING_RATE

    def __init__(self, queue: PlayQueue, input_device: int | None = None,
                 output_device: int | None = None) -> None:
        self._play_queue = queue
        self._devices = (input_device, output_device)

        self._loop: asyncio.AbstractEventLoop = None
        self._frame_queue: asyncio.Queue = asyncio.Queue()
        self._stream: sounddevice.Stream = None

    async def __aenter__(self) -> "DuplexAudio":
        self._loop = asyncio.get_running_loop()
        self._stream = sounddevice.Stream(
            device=self._devices, samplerate=HEARING_RATE, channels=1,
            dtype="float32", blocksize=HEARING_FRAME_SAMPLES, latency="high",
            callback=self._callback)
        self._stream.start()
        return self

    async def __aexit__(self, *exc) -> None:
        self._stream.close()

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield each microphone frame as the audio driver delivers the
        frame."""
        while True:
            yield await self._frame_queue.get()

    def _callback(self, indata, outdata, _frames, _time, _status) -> None:
        self._loop.call_soon_threadsafe(self._frame_queue.put_nowait,
                                        indata[:, 0].copy())
        self._play_queue.fill(outdata[:, 0])


class SeparateAudio:
    """The microphone and the speaker as two streams, which keeps the speaker
    at full quality, for a microphone on another device."""

    rate = SPEAKING_RATE

    def __init__(self, queue: PlayQueue, input_device: int | None = None,
                 output_device: int | None = None) -> None:
        self._microphone = Microphone(input_device)
        self._speaker = Speaker(queue, output_device)

        self._stack = contextlib.AsyncExitStack()

    async def __aenter__(self) -> "SeparateAudio":
        async with contextlib.AsyncExitStack() as stack:
            await stack.enter_async_context(self._microphone)
            await stack.enter_async_context(self._speaker)
            # Both devices are open, so leaving this block keeps them open.
            self._stack = stack.pop_all()
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield each microphone frame as the audio driver delivers the
        frame."""
        return self._microphone.frames()
