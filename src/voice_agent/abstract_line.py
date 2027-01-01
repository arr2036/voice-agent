"""The interface that every kind of line implements.

A line is the audio path between the agent and the other person on a call.
`line.py` describes the kinds of line, and picks the line of a call.
"""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import numpy as np

from .events import EventBus
from .keypad import keys_audio
from .meter import LevelMeter
from .pjsip_endpoint import PjsipEndpoint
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


@dataclass(frozen=True)
class LineContext:
    """What a line takes from the call that the line belongs to.

    `on_drained` runs when the queued speech has all played.
    `debug_publish` publishes a debug event while the call has `debug` on.
    With `is_audio_kept`, the line keeps the audio of the other person.
    `sip` is None without a `[sip]` section in the configuration.
    """

    on_drained: Callable[[], None]
    debug_publish: Callable[..., int | None]
    meter: LevelMeter
    speech: SpeechEngine
    events: EventBus
    is_audio_kept: bool
    to: str
    sip: PjsipEndpoint | None
