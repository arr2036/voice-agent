"""The audio path between the agent and the other person on a call.

`Conversation` reads the audio of the other person from `frames()`, and
plays the speech of the agent with `write()` and `clear()`. The line calls
the `on_drained` callback that the line was given when the speech queued by
`write()` has all played. Each kind of line implements the same interface:

- `LocalLine`: the microphone and speaker of this computer.
- `SimulatedLine`: a scripted caller with a test voice, at the pace of a
  real line.

`line_create()` makes the line that the scheme of a `to` URI names, such as
`local:`, and configures the line from the audio settings of the call.
"""

import asyncio
import contextlib
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import numpy as np

from .audio import (DuplexAudio, LevelMeter, Microphone, Speaker,
                    device_find, device_name)
from .events import EventBus
from .settings import AudioSettings, RequestError
from .simulate import CallerLine, SimulatedSpeaker
from .speech import SpeechEngine


class AbstractLine(ABC):
    """One call's audio, in frames from the other person, and speech to them.

    With `is_audio_kept`, `frames()` keeps a copy of each frame in `heard`,
    so that the audio of the other person can be saved after the call.
    """

    def __init__(self, is_audio_kept: bool) -> None:
        self.heard: list[np.ndarray] | None = [] if is_audio_kept else None

    @abstractmethod
    async def __aenter__(self) -> "AbstractLine":
        raise NotImplementedError()

    @abstractmethod
    async def __aexit__(self, *exc) -> None:
        raise NotImplementedError()

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield the audio of the other person, one frame at a time."""
        async for frame in self._frames():
            if self.heard is not None:
                self.heard.append(frame)
            yield frame

    @abstractmethod
    def _frames(self) -> AsyncIterator[np.ndarray]:
        raise NotImplementedError()

    async def hang_up_wait(self) -> None:
        """Return when the other person hangs up.

        A line that cannot tell when the other person leaves, such as the
        local microphone and speaker, never returns.
        """
        await asyncio.get_running_loop().create_future()

    @property
    @abstractmethod
    def names(self) -> tuple[str, str]:
        """Names of the input and of the output, for display."""
        raise NotImplementedError()

    @property
    @abstractmethod
    def is_playing(self) -> bool:
        """Whether speech is queued or playing."""
        raise NotImplementedError()

    @property
    @abstractmethod
    def underflows(self) -> int:
        """How many times the output ran out of audio while playing."""
        raise NotImplementedError()

    @abstractmethod
    def write(self, chunk: np.ndarray) -> None:
        """Queue speech at `SPEAKING_RATE` behind any speech already queued."""
        raise NotImplementedError()

    @abstractmethod
    def clear(self) -> None:
        """Stop playing, and drop the queued speech."""
        raise NotImplementedError()


class LocalLine(AbstractLine):
    """The microphone and speaker of this computer.

    By default the microphone and speaker open as one stream, so that a
    Bluetooth headset switches to the call profile once, before any sound
    plays. `separate_streams` in the audio settings opens two streams
    instead, which keeps the speaker at full quality, for a microphone on
    another device.
    """

    def __init__(self, on_drained: Callable[[], None], meter: LevelMeter,
                 audio: AudioSettings, is_audio_kept: bool) -> None:
        self._on_drained = on_drained
        self._meter = meter
        # A device name that matches nothing raises LookupError here, before
        # any audio opens.
        self._devices = (device_find(audio.input_device, "input"),
                         device_find(audio.output_device, "output"))
        self._is_separate = audio.separate_streams

        self._stack = contextlib.AsyncExitStack()
        self._input: Microphone | DuplexAudio = None
        self._output: Speaker | DuplexAudio = None
        super().__init__(is_audio_kept)

    async def __aenter__(self) -> "LocalLine":
        microphone_device, speaker_device = self._devices
        if self._is_separate:
            self._input = await self._stack.enter_async_context(
                Microphone(self._meter, microphone_device))
            self._output = await self._stack.enter_async_context(
                Speaker(self._on_drained, self._meter, speaker_device))
        else:
            self._input = self._output = await self._stack.enter_async_context(
                DuplexAudio(self._on_drained, self._meter, microphone_device,
                            speaker_device))
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    def _frames(self) -> AsyncIterator[np.ndarray]:
        return self._input.frames()

    @property
    def names(self) -> tuple[str, str]:
        return (device_name(self._devices[0], "input"),
                device_name(self._devices[1], "output"))

    @property
    def is_playing(self) -> bool:
        return self._output.is_playing

    @property
    def underflows(self) -> int:
        return self._output.underflows

    def write(self, chunk: np.ndarray) -> None:
        self._output.write(chunk)

    def clear(self) -> None:
        self._output.clear()


class SimulatedLine(AbstractLine):
    """A scripted caller with a test voice, for a call without a microphone.

    The caller hangs up after the last turn of the script.
    """

    def __init__(self, on_drained: Callable[[], None], speech: SpeechEngine,
                 events: EventBus, is_audio_kept: bool) -> None:
        self._caller = CallerLine(speech, events)
        self._speaker = SimulatedSpeaker(on_drained)
        super().__init__(is_audio_kept)

    async def __aenter__(self) -> "SimulatedLine":
        return self

    async def __aexit__(self, *exc) -> None:
        self._speaker.clear()

    def _frames(self) -> AsyncIterator[np.ndarray]:
        return self._caller.frames()

    @property
    def names(self) -> tuple[str, str]:
        return ("simulated caller", "simulated speaker")

    async def hang_up_wait(self) -> None:
        """Play every turn of the caller's script, then return."""
        await self._caller.play()

    @property
    def is_playing(self) -> bool:
        return self._speaker.is_playing

    @property
    def underflows(self) -> int:
        # The simulated speaker plays nothing, so the speaker never runs out.
        return 0

    def write(self, chunk: np.ndarray) -> None:
        self._speaker.write(chunk)

    def clear(self) -> None:
        self._speaker.clear()


@dataclass(frozen=True)
class LineContext:
    """What a line takes from the call that the line belongs to.

    `on_drained` runs when the queued speech has all played. With
    `is_audio_kept`, the line keeps the audio of the other person.
    """

    on_drained: Callable[[], None]
    meter: LevelMeter
    speech: SpeechEngine
    events: EventBus
    audio: AudioSettings
    is_audio_kept: bool


def _local_create(context: LineContext) -> AbstractLine:
    return LocalLine(context.on_drained, context.meter, context.audio,
                     context.is_audio_kept)


def _simulated_create(context: LineContext) -> AbstractLine:
    return SimulatedLine(context.on_drained, context.speech, context.events,
                         context.is_audio_kept)


def _sip_create(_context: LineContext) -> AbstractLine:
    raise RequestError("SIP calls are not supported yet")


_LINE_CREATE = {"tel": _sip_create, "sip": _sip_create, "sips": _sip_create,
                "local": _local_create, "simulated": _simulated_create}


def line_scheme_check(to: str) -> str:
    """Return the scheme of the URI `to`, or raise `RequestError` for a
    scheme that no line handles."""
    scheme, colon, _ = to.partition(":")
    if not colon or scheme not in _LINE_CREATE:
        raise RequestError(f'unknown scheme "{scheme}", choose one of: '
                           f"{', '.join(_LINE_CREATE)}")
    if _LINE_CREATE[scheme] is _sip_create:
        raise RequestError("SIP calls are not supported yet")
    return scheme


def line_create(to: str, context: LineContext) -> AbstractLine:
    """Return the line that the scheme of the URI `to` names.

    A scheme that `line_scheme_check` refuses raises `RequestError`, and so
    does a device name that matches no device.
    """
    scheme = line_scheme_check(to)
    try:
        return _LINE_CREATE[scheme](context)
    except LookupError as error:
        raise RequestError(str(error)) from error
