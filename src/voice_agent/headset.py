"""The headset of a client on a call, and the player of recordings.

`Headset` mixes the two voices of a call, applies the gain of the user to the
voice of the other person, and plays the mix. The microphone of the headset
delivers the voice of the user.

The user needs headphones to talk on a call: without headphones, the
microphone hears the other person on the speaker and sends the voice back to
the other person. `mute_while_speaking` in the settings silences the
microphone while the speaker plays a voice instead.
"""

import asyncio
import contextlib
import io
from collections.abc import AsyncIterator, Callable

import numpy as np
import sounddevice
import soundfile

from .audio import (DuplexAudio, Levels, PlayQueue, SeparateAudio, Speaker,
                    device_find, devices_refresh)
from .headsetsettings import HeadsetSettings
from .pcm import (HEARING_FRAME_SAMPLES, HEARING_RATE, SPEAKING_FRAME_SAMPLES,
                  SPEAKING_RATE)
from .resample import StreamResampler

# The headset waits for this many frames of the call before playing, at the
# start and after running dry, so that a frame that arrives late does not
# leave a gap. The cost is the same delay in what the user hears.
_PREBUFFER_FRAMES = 3
# More queued frames than this mean that the audio has fallen behind the call.
_LIMIT_FRAMES = 10
# A gain above 0 dB can push a loud burst of the other person past full
# scale. `_limit()` leaves a sample with a magnitude up to `_LIMIT_KNEE`
# unchanged, and compresses a larger sample smoothly towards full scale, so
# that the voice of the other person alone never reaches full scale.
_LIMIT_KNEE = 0.7
# A voice louder than this, about -40 dB, mutes the microphone of a user
# without headphones, until this long after the voice has left the queue. The
# time covers the buffer of the speaker and the echo of the room.
_MUTE_LEVEL = 0.01
_MUTE_TAIL_S = 0.3


class HeadsetError(Exception):
    """A microphone or a speaker that does not open, or a recording that does
    not play. The message is the cause."""


@contextlib.contextmanager
def _device_errors():
    """Raise `HeadsetError` for a failure of the audio driver, or for a name
    that matches no device."""
    try:
        yield
    except (LookupError, sounddevice.PortAudioError) as error:
        raise HeadsetError(str(error)) from error


def _limit(samples: np.ndarray) -> np.ndarray:
    """Return a copy of `samples`, with each sample whose magnitude exceeds
    `_LIMIT_KNEE` compressed smoothly towards 1 by tanh, keeping the sign."""
    size = np.abs(samples)
    over = size > _LIMIT_KNEE
    room = 1.0 - _LIMIT_KNEE
    size[over] = _LIMIT_KNEE + room * np.tanh((size[over] - _LIMIT_KNEE)
                                              / room)
    return np.copysign(size, samples).astype(np.float32)


def _peak(samples: np.ndarray) -> float:
    return float(np.abs(samples).max(initial=0.0))


class Headset:
    """The microphone and the speaker of this computer, open for one call.

    `on_played` receives the levels of the other person and of the agent, as
    the headset plays the voices, before the gain.
    """

    def __init__(self, settings: HeadsetSettings, gain_db: float,
                 on_played: Callable[[Levels], None]) -> None:
        self._settings = settings
        self._on_played = on_played

        self._stack = contextlib.AsyncExitStack()
        self._queue: PlayQueue = None
        self._device: DuplexAudio | SeparateAudio = None
        self._gain = 1.0
        self._muted_until = -float("inf")
        # The stream of the other person goes up to the rate of the speaker,
        # or the stream of the agent goes down.
        self._agent_down = StreamResampler(2, 3)
        self._other_up = StreamResampler(3, 2)
        self.gain_set(gain_db)

    async def __aenter__(self) -> "Headset":
        settings = self._settings
        device_class = SeparateAudio if settings.separate_streams \
            else DuplexAudio
        frame_samples = HEARING_FRAME_SAMPLES * device_class.rate \
            // HEARING_RATE
        self._queue = PlayQueue(
            self._played, prebuffer_samples=_PREBUFFER_FRAMES * frame_samples,
            limit_samples=_LIMIT_FRAMES * frame_samples)
        with _device_errors():
            # A headset that connected since this program started is the new
            # default.
            devices_refresh()
            self._device = await self._stack.enter_async_context(device_class(
                self._queue, device_find(settings.input_device, "input"),
                device_find(settings.output_device, "output")))
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    def gain_set(self, gain_db: float) -> None:
        """Set the gain, in decibels, on the voice of the other person. The
        voice of the agent does not take the gain."""
        self._gain = 10 ** (gain_db / 20)

    def play(self, other: np.ndarray, agent: np.ndarray) -> None:
        """Queue one frame of each voice: the other person at `HEARING_RATE`,
        and the agent, for the same time, at `SPEAKING_RATE`."""
        levels = (_peak(other), _peak(agent))
        if self._device.rate == HEARING_RATE:
            agent = self._agent_down.push(agent)
        else:
            other = self._other_up.push(other)
        self._queue.write(
            np.clip(_limit(other * self._gain) + agent, -1.0, 1.0)
            .astype(np.float32), levels)

    def _played(self, levels: Levels) -> None:
        if max(levels) > _MUTE_LEVEL:
            self._muted_until = asyncio.get_running_loop().time() \
                + _MUTE_TAIL_S
        self._on_played(levels)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield each frame of the microphone at `HEARING_RATE`."""
        loop = asyncio.get_running_loop()
        async for frame in self._device.frames():
            # The daemon needs every frame, because the frames set the pace
            # of a `local:` call, so a muted microphone sends silence.
            if self._settings.mute_while_speaking \
                    and loop.time() < self._muted_until:
                frame = np.zeros_like(frame)
            yield frame


class RecordingPlayer:
    """Plays recordings on the speaker of the settings.

    The player opens the speaker alone. Opening the microphone would switch a
    Bluetooth headset to the lower quality of the call profile. `on_played`
    receives the level of the recording as the recording plays.
    """

    def __init__(self, settings: HeadsetSettings,
                 on_played: Callable[[float], None]) -> None:
        self._settings = settings
        self._on_played = on_played

        self._drained = asyncio.Event()
        self._stack = contextlib.AsyncExitStack()
        self._queue: PlayQueue = None
        self._speaker: Speaker = None

    async def __aenter__(self) -> "RecordingPlayer":
        self._queue = PlayQueue(lambda levels: self._on_played(levels[0]),
                                self._drained.set)
        with _device_errors():
            self._speaker = await self._stack.enter_async_context(Speaker(
                self._queue, device_find(self._settings.output_device,
                                         "output")))
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def play(self, recording: bytes) -> None:
        """Play a FLAC file, and return once the file has played."""
        try:
            samples, rate = soundfile.read(io.BytesIO(recording),
                                           dtype="float32")
        except soundfile.LibsndfileError as error:
            raise HeadsetError(f"the recording is damaged: {error}") \
                from error
        if rate == HEARING_RATE:
            samples = StreamResampler(3, 2).push(samples)
        self._drained.clear()
        for start in range(0, len(samples), SPEAKING_FRAME_SAMPLES):
            piece = samples[start:start + SPEAKING_FRAME_SAMPLES]
            self._queue.write(piece, (_peak(piece), 0.0))
        # The queue runs dry before the loudspeaker has played the last
        # samples, so silence follows the recording for that time.
        self._queue.write(np.zeros(
            max(1, int(self._speaker.latency_s * SPEAKING_RATE)),
            dtype=np.float32))
        await self._drained.wait()
