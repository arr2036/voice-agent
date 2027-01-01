"""The audio path between the agent and the other person on a call.

`Conversation` reads the audio of the other person from `frames()`, and
plays the speech of the agent with `write()` and `clear()`. The line calls
the `on_drained` callback that the line was given when the speech queued by
`write()` has all played. Each kind of line implements the same interface:

- `LocalLine`: the microphone and speaker of a client, whose user is the
  other person.
- `SimulatedLine`: a scripted caller with a test voice, at the pace of a
  real line.
- `SipLine`: a phone call through the SIP trunk.

A line that rings, the SIP line or the local line, waits for the other person
in `answer_wait()`, which returns when the other person answers, or raises
`LineFailure`.

`line_create()` makes the line that the scheme of a `to` URI names, such as
`local:`.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import numpy as np

from .abstract_line import AbstractLine, LineFailure
from .audio_session import AudioSession
from .config import ConfigError, SipSettings, sip_password_read
from .events import EventBus
from .keypad import keys_tail
from .meter import LevelMeter
from .pcm import HEARING_RATE, SPEAKING_RATE, SampleQueue
from .rtp import (LINE_RATE, MediaAddress, RtpSession, sdp_answer_parse,
                  sdp_offer)
from .settings import ErrorCode, RequestError
from .simulate import CallerLine, SimulatedSpeaker
from .sip import SipAccount, SipCall, SipConnection, SipError
from .speech import SpeechEngine

# How long a local: call waits for a client to answer.
_LOCAL_RING_S = 60


class LocalLine(AbstractLine):
    """The microphone and speaker of a client, whose user is the other
    person.

    The line rings until a client opens the microphone of an audio session,
    and the client that opens the first session answers the call. The
    microphone of the client sets the pace of the call: each microphone frame
    that arrives takes the same length of the speech of the agent to the
    client. The speech then plays as fast as the headset of the client
    records, and the line needs no timer.
    """

    def __init__(self, on_drained: Callable[[], None], meter: LevelMeter,
                 is_audio_kept: bool) -> None:
        self._on_drained = on_drained
        self._meter = meter

        self._session: AudioSession | None = None
        self._speech = SampleQueue()
        self._frame_queue: asyncio.Queue = asyncio.Queue()
        self._microphone: asyncio.Task | None = None
        self._answered = asyncio.Event()
        super().__init__(is_audio_kept)

    async def __aenter__(self) -> "LocalLine":
        return self

    async def __aexit__(self, *exc) -> None:
        if self._session is not None:
            self._session.close()
            await self._microphone

    @property
    def session(self) -> AudioSession | None:
        """The audio session of the other person, or None before a client
        answers."""
        return self._session

    def answer(self) -> AudioSession:
        """Start the audio session of the client that answers the call."""
        self._session = AudioSession()
        self._microphone = asyncio.create_task(self._microphone_run())
        return self._session

    @property
    def rings(self) -> bool:
        return True

    async def answer_wait(self) -> None:
        try:
            async with asyncio.timeout(_LOCAL_RING_S):
                await self._answered.wait()
        except TimeoutError as error:
            raise LineFailure(
                "call.no_answer", "no client answered the call within "
                                  f"{_LOCAL_RING_S} s") from error

    async def hang_up_wait(self) -> None:
        # The microphone stream ends when the client leaves.
        await asyncio.wait({self._microphone})

    async def _microphone_run(self) -> None:
        if not await self._session.microphone_wait():
            # The client left before the client answered, and another client
            # can still answer.
            self._session = None
            return
        self._answered.set()
        async for frame in self._session.microphone_frames():
            is_playing = bool(self._speech)
            speech = self._speech.take(len(frame) * SPEAKING_RATE
                                       // HEARING_RATE)
            # The client records the other person, so the stream of the
            # other person holds silence.
            self._session.send(np.zeros(len(frame), dtype=np.float32), speech)
            self._meter.update(float(np.abs(frame).max()),
                               float(np.abs(speech).max()))
            if is_playing and not self._speech:
                self._on_drained()
            self._frame_queue.put_nowait(frame)

    async def _frames_read(self) -> AsyncIterator[np.ndarray]:
        while True:
            yield await self._frame_queue.get()

    def _frames(self) -> AsyncIterator[np.ndarray]:
        return self._frames_read()

    @property
    def names(self) -> tuple[str, str]:
        return ("microphone of a client", "speaker of a client")

    @property
    def is_playing(self) -> bool:
        return bool(self._speech)

    @property
    def underflows(self) -> int:
        # The headset of the client plays the speech, so the daemon cannot
        # see the speaker run out.
        return 0

    def write(self, chunk: np.ndarray) -> None:
        self._speech.push(chunk)

    def clear(self) -> None:
        self._speech.clear()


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

    `on_drained` runs when the queued speech has all played.
    `debug_publish` publishes a debug event while the call has `debug` on.
    With `is_audio_kept`, the line keeps the audio of the other person.
    """

    on_drained: Callable[[], None]
    debug_publish: Callable[..., int | None]
    meter: LevelMeter
    speech: SpeechEngine
    events: EventBus
    is_audio_kept: bool
    to: str
    sip: SipSettings | None


def _local_create(context: LineContext) -> AbstractLine:
    return LocalLine(context.on_drained, context.meter,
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

    A scheme that `line_scheme_check` refuses raises `RequestError`.
    """
    return _LINE_CREATE[line_scheme_check(to, context.sip)](context)
