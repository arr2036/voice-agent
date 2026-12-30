"""The audio path between the agent and the other person on a call.

`Conversation` reads the audio of the other person from `frames()`, and
plays the speech of the agent with `write()` and `clear()`. The line calls
the `on_drained` callback that the line was given when the speech queued by
`write()` has all played. Each kind of line implements the same interface:

- `LocalLine`: the microphone and speaker of this computer.
- `SimulatedLine`: a scripted caller with a test voice, at the pace of a
  real line.
- `SipLine`: a phone call through the SIP trunk.

A line that rings, the SIP line, places the call in `answer_wait()`, which
returns when the other person answers, or raises `LineFailure`.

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
                    device_find, device_name, devices_refresh)
from .config import ConfigError, SipSettings, sip_password_read
from .events import EventBus
from .keypad import keys_audio, keys_tail
from .rtp import (LINE_RATE, MediaAddress, RtpSession, sdp_answer_parse,
                  sdp_offer)
from .settings import AudioSettings, ErrorCode, RequestError
from .simulate import CallerLine, SimulatedSpeaker
from .sip import SipAccount, SipCall, SipConnection, SipError
from .speech import SPEAKING_RATE, SpeechEngine

# The `call.stopped` codes of a call that never connects that blame the
# other side. Every other code blames the daemon. A `client.requested` from
# the line follows the `call.stop` of a client, which has already ended the
# call.
_FAILURE_PARTIES = {"call.busy": "other", "call.no_answer": "other",
                    "call.rejected": "other"}


class LineFailure(Exception):
    """A call that the line could not connect.

    `code` is the `call.stopped` code, and `by` the party that the failure blames.
    """

    def __init__(self, code: str, reason: str) -> None:
        self.code = code
        self.by = _FAILURE_PARTIES.get(code, "daemon")
        super().__init__(reason)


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

    @property
    def rings(self) -> bool:
        """Whether the line rings the other person before the call starts."""
        return False

    @property
    def sent(self) -> tuple[int, list[np.ndarray]] | None:
        """The rate and the audio that the line sent to the other person, for
        a line that keeps the audio and codes the audio on the way out."""
        return None

    async def answer_wait(self) -> None:
        """Return when the other person answers, or raise `LineFailure`.

        A line that does not ring has its other person from the start.
        """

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

    def keys_press(self, keys: str) -> None:
        """Press `keys` as the tones of the keys followed by quiet noise,
        queued behind any speech already queued."""
        self.write(keys_audio(keys, SPEAKING_RATE))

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
        # A headset connected since the daemon started is the new default.
        devices_refresh()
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


class SipLine(AbstractLine):
    """A phone call through the SIP trunk.

    Opening the line connects to the proxy, opens the RTP socket, and asks
    STUN for the public address of the socket. `answer_wait()` places the
    call. Closing the line sends BYE to an answered call, or CANCEL to a
    call that still rings.
    """

    def __init__(self, on_drained: Callable[[], None], meter: LevelMeter,
                 to: str, settings: SipSettings,
                 is_audio_kept: bool) -> None:
        self._to = to
        self._settings = settings

        self._connection = SipConnection(settings.proxy, settings.port)
        self._rtp = RtpSession(on_drained, meter, is_audio_kept)
        self._stack = contextlib.AsyncExitStack()
        self._call: SipCall | None = None
        self._media: MediaAddress | None = None
        self._is_answered = False
        super().__init__(is_audio_kept)

    async def __aenter__(self) -> "SipLine":
        try:
            await self._stack.enter_async_context(self._connection)
        except OSError as error:
            raise RequestError(f"the SIP proxy {self._settings.proxy} is "
                               f"unreachable: {error}",
                               ErrorCode.LINE_UNAVAILABLE) from error
        _, local_port = await self._rtp.open()
        self._stack.callback(self._rtp.close)
        public = await self._rtp.public_address_find(
            (self._settings.stun_server, self._settings.stun_port), 3)
        # Without STUN, the address of the SIP connection is the best guess
        # at an address that the other side can reach.
        self._media = MediaAddress(*(public or (
            self._connection.local_address[0], local_port)))
        return self

    async def __aexit__(self, *exc) -> None:
        if self._call is not None:
            if self._is_answered and not self._call.hung_up.is_set():
                self._call.bye()
            elif not self._is_answered:
                await self._call.cancel()
        await self._stack.aclose()

    @property
    def rings(self) -> bool:
        return True

    @property
    def sent(self) -> tuple[int, list[np.ndarray]] | None:
        return None if self._rtp.sent is None else (LINE_RATE, self._rtp.sent)

    async def answer_wait(self) -> None:
        settings = self._settings
        try:
            password = await sip_password_read(settings)
        except ConfigError as error:
            raise LineFailure("call.dropped", str(error)) from error
        account = SipAccount(settings.proxy, settings.port, settings.domain,
                             settings.username, password)
        self._call = SipCall(self._connection, account,
                             sip_target(self._to, settings.domain))
        try:
            answer = await self._call.invite(sdp_offer(self._media),
                                             settings.ring_timeout_s)
            remote = sdp_answer_parse(answer)
        except SipError as error:
            raise LineFailure(error.code, str(error)) from error
        except ValueError as error:
            self._call.bye()
            raise LineFailure("call.dropped", str(error)) from error
        self._is_answered = True
        self._rtp.start(remote)

    async def hang_up_wait(self) -> None:
        closed = asyncio.create_task(self._connection.closed.wait())
        hung_up = asyncio.create_task(self._call.hung_up.wait())
        try:
            await asyncio.wait({closed, hung_up},
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            closed.cancel()
            hung_up.cancel()

    def _frames(self) -> AsyncIterator[np.ndarray]:
        return self._rtp.frames()

    @property
    def names(self) -> tuple[str, str]:
        return (self._to, f"SIP via {self._settings.proxy}")

    @property
    def is_playing(self) -> bool:
        return self._rtp.is_playing

    @property
    def underflows(self) -> int:
        return self._rtp.underflows

    def write(self, chunk: np.ndarray) -> None:
        self._rtp.write(chunk)

    def keys_press(self, keys: str) -> None:
        # Because no codec can distort an RFC 4733 event, the line sends the
        # keys as events when the other side takes keypad events. The line
        # plays the tones of the keys in the audio when `keys_as_tones` is
        # set, or when the other side does not take keypad events.
        if self._settings.keys_as_tones or not self._rtp.keys_send(keys):
            super().keys_press(keys)
            return
        # Because the sender holds queued speech until every key event has
        # gone out, the quiet noise follows the last key event when no speech
        # is queued. The tones of the keys end with the same noise.
        self.write(keys_tail(SPEAKING_RATE))

    def clear(self) -> None:
        self._rtp.clear()


def sip_target(to: str, domain: str) -> str:
    """Return the SIP URI that the INVITE goes to.

    Worked example: tel:+18005550100 with domain sip.example.com gives
    sip:18005550100@sip.example.com. A sip: URI goes unchanged.
    """
    scheme, _, rest = to.partition(":")
    if scheme == "tel":
        return f"sip:{rest.lstrip('+')}@{domain}"
    return to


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
    to: str
    sip: SipSettings | None


def _local_create(context: LineContext) -> AbstractLine:
    return LocalLine(context.on_drained, context.meter, context.audio,
                     context.is_audio_kept)


def _simulated_create(context: LineContext) -> AbstractLine:
    return SimulatedLine(context.on_drained, context.speech, context.events,
                         context.is_audio_kept)


def _sip_create(context: LineContext) -> AbstractLine:
    return SipLine(context.on_drained, context.meter, context.to,
                   context.sip, context.is_audio_kept)


_LINE_CREATE = {"tel": _sip_create, "sip": _sip_create,
                "local": _local_create, "simulated": _simulated_create}


def line_scheme_check(to: str, sip: SipSettings | None) -> str:
    """Return the scheme of the URI `to`, or raise `RequestError` for a
    scheme that no line handles, or for a SIP call without a SIP trunk.

    sips: needs TLS, and the trunk offers none, so no line handles sips:.
    """
    scheme, colon, _ = to.partition(":")
    if not colon or scheme not in _LINE_CREATE:
        raise RequestError(f'unknown scheme "{scheme}", choose one of: '
                           f"{', '.join(_LINE_CREATE)}")
    if _LINE_CREATE[scheme] is _sip_create and sip is None:
        raise RequestError("SIP is not configured, add a [sip] section to "
                           "~/.config/voice-agent/config.ini",
                           ErrorCode.LINE_UNAVAILABLE)
    return scheme


def line_create(to: str, context: LineContext) -> AbstractLine:
    """Return the line that the scheme of the URI `to` names.

    A scheme that `line_scheme_check` refuses raises `RequestError`, and so
    does a device name that matches no device.
    """
    scheme = line_scheme_check(to, context.sip)
    try:
        return _LINE_CREATE[scheme](context)
    except LookupError as error:
        raise RequestError(str(error)) from error
