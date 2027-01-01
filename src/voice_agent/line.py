"""The audio path between the agent and the other person on a call.

`Conversation` reads the audio of the other person from `frames()`, and
plays the speech of the agent with `write()` and `clear()`. The line calls
the `on_drained` callback that the line was given when the speech queued by
`write()` has all played. Each kind of line implements the same interface:

- `LocalLine`: the microphone and speaker of a client, whose user is the
  other person.
- `SimulatedLine`: a scripted caller with a test voice, at the pace of a
  real line.
- `PjsipLine`, in `pjsip_line.py`: a phone call through the SIP trunk.

A line that rings, the SIP line or the local line, waits for the other person
in `answer_wait()`, which returns when the other person answers, or raises
`LineFailure`.

`line_create()` makes the line that the scheme of a `to` URI names, such as
`local:`.
"""

import asyncio
from collections.abc import AsyncIterator, Callable

import numpy as np

from .abstract_line import AbstractLine, LineContext, LineFailure
from .audio_session import AudioSession
from .events import EventBus
from .meter import LevelMeter
from .pcm import HEARING_RATE, SPEAKING_RATE, SampleQueue
from .pjsip_endpoint import PjsipEndpoint
from .pjsip_line import PjsipLine
from .settings import ErrorCode, RequestError
from .simulate import CallerLine, SimulatedSpeaker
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


def _local_create(context: LineContext) -> AbstractLine:
    return LocalLine(context.on_drained, context.meter,
                     context.is_audio_kept)


def _simulated_create(context: LineContext) -> AbstractLine:
    return SimulatedLine(context.on_drained, context.speech, context.events,
                         context.is_audio_kept)


_LINE_CREATE = {"tel": PjsipLine, "sip": PjsipLine,
                "local": _local_create, "simulated": _simulated_create}


def line_scheme_check(to: str, sip: PjsipEndpoint | None) -> str:
    """Return the scheme of the URI `to`, or raise `RequestError` for a
    scheme that no line handles, or for a SIP call without a SIP trunk.

    sips: needs TLS, and the trunk offers none, so no line handles sips:.
    """
    scheme, colon, _ = to.partition(":")
    if not colon or scheme not in _LINE_CREATE:
        raise RequestError(f'unknown scheme "{scheme}", choose one of: '
                           f"{', '.join(_LINE_CREATE)}")
    if _LINE_CREATE[scheme] is PjsipLine and sip is None:
        raise RequestError("SIP is not configured, add a [sip] section to "
                           "~/.config/voice-agent/config.ini",
                           ErrorCode.LINE_UNAVAILABLE)
    return scheme


def line_create(to: str, context: LineContext) -> AbstractLine:
    """Return the line that the scheme of the URI `to` names.

    A scheme that `line_scheme_check` refuses raises `RequestError`.
    """
    return _LINE_CREATE[line_scheme_check(to, context.sip)](context)
