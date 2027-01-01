"""A simulated phone line, for testing a whole call without a microphone.

A test voice reads the other person's lines. `CallerLine` delivers the audio
in frames at the pace of a real line, and `SimulatedSpeaker` takes the agent's
speech at the pace of a real speaker. A timer drives both, as the audio
hardware drives the real classes.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from .events import EventBus
from .pcm import HEARING_RATE, SPEAKING_RATE
from .speech import VAD_FRAME_SAMPLES, SpeechEngine
from .synthesis import silence_trim

# The caller speaks with a voice of its own, so that the voice of the caller
# differs from the voice of the agent, "leo" by default.
CALLER_VOICE = "tara"
FRAME_S = VAD_FRAME_SAMPLES / HEARING_RATE
# Silence between the end of the agent's reply and the caller's next line.
TURN_GAP_S = 0.8
# How long after the agent starts talking the caller interrupts.
INTERRUPT_AFTER_S = 1.5
REPLY_TIMEOUT_S = 25


@dataclass(frozen=True)
class CallerTurn:
    """What the caller says. The caller says `text`, waits `pause_s` seconds,
    and says `more`. Without `more`, the turn ends after `text`. The caller
    says any `interruption` while the agent speaks the reply to the turn."""

    text: str
    pause_s: float = 0.0
    more: str = ""
    interruption: str = ""


SCRIPT = (
    CallerTurn("Hello, Acme Recovery, this is Denise speaking."),
    CallerTurn("Okay,", 0.6, "and which number is that?"),
    CallerTurn("Sorry, am I talking to a real person?",
               interruption="Sorry, can I stop you there? I need to check "
                            "something."),
    CallerTurn("Right, I've removed that number. Is there anything else?"),
    CallerTurn("You're welcome. Bye now."),
)


def _delay(seconds: float) -> asyncio.Future:
    """Return a future that a timer completes, to act out a person's timing.

    The delay stands for how long a person takes to react, so a timer is the
    event. Nothing here waits for a condition to become true.
    """
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    timer = loop.call_later(seconds, future.set_result, None)
    # A stopped call cancels the future. Cancelling the timer when the future
    # is done stops the timer from setting a result on a cancelled future.
    future.add_done_callback(lambda _future: timer.cancel())
    return future


class SimulatedSpeaker:
    """Takes audio as fast as a speaker plays the audio, and plays nothing."""

    def __init__(self, on_drained: Callable[[], None]) -> None:
        self._on_drained = on_drained
        self._ends_at: float = None
        self._timer: asyncio.TimerHandle = None

    @property
    def is_playing(self) -> bool:
        """Whether audio is queued or playing."""
        return self._timer is not None

    def write(self, chunk: np.ndarray) -> None:
        """Queue audio at `SPEAKING_RATE` behind any audio already queued."""
        loop = asyncio.get_running_loop()
        start = max(loop.time(), self._ends_at or 0.0)
        self._ends_at = start + len(chunk) / SPEAKING_RATE
        if self._timer is not None:
            self._timer.cancel()
        self._timer = loop.call_at(self._ends_at, self._drain)

    def clear(self) -> None:
        """Stop playing, and drop every queued chunk."""
        if self._timer is not None:
            self._timer.cancel()
        self._timer = None
        self._ends_at = None

    def _drain(self) -> None:
        self._timer = None
        self._ends_at = None
        self._on_drained()


class CallerLine:
    """Plays a script of caller turns, waiting for each reply of the agent."""

    def __init__(self, speech: SpeechEngine, events: EventBus) -> None:
        self._speech = speech
        self._events = events
        # The `call.state` events, and the value of the latest event read.
        self._states: asyncio.Queue = None
        self._state = ""
        self._queue: asyncio.Queue = asyncio.Queue()
        self._audio = np.zeros(0, dtype=np.float32)
        self._audio_done = asyncio.Event()
        self._next_at = 0.0

    def _tick(self) -> None:
        # One frame of caller audio, or silence, every frame period.
        frame = self._audio[:VAD_FRAME_SAMPLES]
        self._audio = self._audio[VAD_FRAME_SAMPLES:]
        if len(frame) < VAD_FRAME_SAMPLES:
            frame = np.pad(frame, (0, VAD_FRAME_SAMPLES - len(frame)))
            self._audio_done.set()
        self._queue.put_nowait(frame)
        self._next_at += FRAME_S
        asyncio.get_running_loop().call_at(self._next_at, self._tick)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield caller audio, or silence, at the pace of a phone line."""
        loop = asyncio.get_running_loop()
        self._next_at = loop.time() + FRAME_S
        loop.call_at(self._next_at, self._tick)
        while True:
            yield await self._queue.get()

    async def _caller_speak(self, text: str) -> np.ndarray:
        audio = await self._speech.caller_speak(text, CALLER_VOICE)
        # Down to the 8 kHz of a phone line, then up to the hearing rate.
        phone = resample_poly(silence_trim(audio), 1, 3)
        return resample_poly(phone, 2, 1).astype(np.float32)

    async def _turn_audio(self, turn: CallerTurn) -> np.ndarray:
        parts = [await self._caller_speak(turn.text)]
        if turn.more:
            parts += [np.zeros(int(turn.pause_s * HEARING_RATE), np.float32),
                      await self._caller_speak(turn.more)]
        return np.concatenate(parts)

    async def _say(self, audio: np.ndarray) -> None:
        """Play `audio` to the agent, and return once the audio has played."""
        self._audio_done.clear()
        self._audio = audio
        await self._audio_done.wait()
        # The agent can start a reply in a pause of the turn, and stop when
        # the caller carries on. Because such a reply does not answer the
        # turn, the loop reads the queued states and keeps only the latest.
        while not self._states.empty():
            self._state_note(self._states.get_nowait())

    def _state_note(self, event: dict) -> None:
        if event["type"] == "call.state":
            self._state = event["state"]

    async def _event_read(self) -> dict:
        event = await self._states.get()
        self._state_note(event)
        return event

    async def _reply_start_wait(self) -> bool:
        """Wait until the agent speaks, or until the user, who has taken the
        call over, has said something. Return false if the call ends first."""
        async with asyncio.timeout(REPLY_TIMEOUT_S):
            while self._state not in ("speaking", "ended"):
                if self._is_user_turn(await self._event_read()):
                    break
        return self._state != "ended"

    async def _reply_wait(self) -> bool:
        """Wait for the whole reply of the agent, or for a turn of the user.
        Return false if the call ends first."""
        has_spoken = self._state == "speaking"
        async with asyncio.timeout(REPLY_TIMEOUT_S):
            while self._state != "ended":
                if self._is_user_turn(await self._event_read()):
                    return True
                if self._state == "speaking":
                    has_spoken = True
                elif self._state == "listening.user":
                    # A take-over cuts the agent off, and the user replies.
                    has_spoken = False
                elif has_spoken and self._state.startswith("listening"):
                    return True
        return False

    @staticmethod
    def _is_user_turn(event: dict) -> bool:
        return event["type"] == "line.said" and event["by"] == "user"

    async def _turn_play(self, turn: CallerTurn) -> bool:
        """Say one turn, and any interruption of the turn. Return true once
        the agent, or the user after a take-over, has replied. Return false if
        the call ends first. Raise `TimeoutError` when nobody starts or
        finishes a reply within `REPLY_TIMEOUT_S`."""
        # The voice model renders the interruption before the caller says the
        # turn, because the reply to the turn could end during the rendering.
        audio = await self._turn_audio(turn)
        interruption = await self._caller_speak(turn.interruption) \
            if turn.interruption else None
        await self._say(audio)
        if interruption is not None:
            if not await self._reply_start_wait():
                return False
            await _delay(INTERRUPT_AFTER_S)
            await self._say(interruption)
        return await self._reply_wait()

    async def play(self, script: tuple[CallerTurn, ...] = SCRIPT) -> None:
        """Play every turn of the script, then return."""
        self._states = self._events.subscribe()
        for turn in script:
            try:
                if not await self._turn_play(turn):
                    break
            except TimeoutError:
                self._events.publish(
                    "call.error", code="simulated.no_reply",
                    reason="Moving to the next turn, nobody replied within "
                           f"{REPLY_TIMEOUT_S} s")
            await _delay(TURN_GAP_S)
        self._events.unsubscribe(self._states)
