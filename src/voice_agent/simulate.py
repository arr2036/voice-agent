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
from .speech import (HEARING_RATE, ORPHEUS, SPEAKING_RATE, VAD_FRAME_SAMPLES,
                     SpeechEngine, silence_trim)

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
    """What the caller says. A pause in seconds splits `text` from `more`."""

    text: str
    pause_s: float = 0.0
    more: str = ""
    interrupts: bool = False


SCRIPT = (
    CallerTurn("Hello, Acme Recovery, this is Denise speaking."),
    CallerTurn("Okay,", 0.6, "and which number is that?"),
    CallerTurn("Sorry, am I talking to a real person?"),
    CallerTurn("Sorry, can I stop you there? I need to check something.",
               interrupts=True),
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
        self._queue: asyncio.Queue = asyncio.Queue()
        self._audio = np.zeros(0, dtype=np.float32)
        self._audio_done = asyncio.Event()
        self._voice = None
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

    def _caller_speak(self, text: str) -> np.ndarray:
        # pylint: disable=import-outside-toplevel
        from .orpheus import chunks_generate
        if self._voice is None:
            from mlx_audio.tts.utils import load_model
            self._voice = load_model(ORPHEUS)
        audio = np.concatenate([np.asarray(chunk, np.float32).reshape(-1)
                                for chunk, _ in chunks_generate(
                                    self._voice, text, CALLER_VOICE)])
        # Down to the 8 kHz of a phone line, then up to the hearing rate.
        phone = resample_poly(silence_trim(audio), 1, 3)
        return resample_poly(phone, 2, 1).astype(np.float32)

    async def _turn_audio(self, turn: CallerTurn) -> np.ndarray:
        parts = [await self._speech.run(self._caller_speak, turn.text)]
        if turn.more:
            parts += [np.zeros(int(turn.pause_s * HEARING_RATE), np.float32),
                      await self._speech.run(self._caller_speak, turn.more)]
        return np.concatenate(parts)

    async def _say(self, audio: np.ndarray) -> None:
        self._audio_done.clear()
        self._audio = audio
        await self._audio_done.wait()

    async def _state_wait(self, events: asyncio.Queue, state: str) -> bool:
        """Wait for a state, or for any state that starts with `state`, such
        as `listening.speech` for `listening`. Return false if the call ends
        first."""
        while (event := await events.get())["type"] != "call.state" \
                or not (event["state"].startswith(state)
                        or event["state"] == "ended"):
            pass
        return event["state"].startswith(state)

    async def play(self, script: tuple[CallerTurn, ...] = SCRIPT) -> None:
        """Play every turn of the script, then return."""
        events = self._events.subscribe()
        for turn in script:
            audio = await self._turn_audio(turn)
            if turn.interrupts:
                await self._state_wait(events, "speaking")
                await _delay(INTERRUPT_AFTER_S)
            await self._say(audio)
            try:
                if not await asyncio.wait_for(
                        self._state_wait(events, "speaking"), REPLY_TIMEOUT_S):
                    break
                if not await asyncio.wait_for(
                        self._state_wait(events, "listening"), REPLY_TIMEOUT_S):
                    break
            except TimeoutError:
                self._events.publish(
                    "call.error", code="simulated.no_reply",
                    reason=f"Moving to the next turn, the agent did not reply "
                         f"within {REPLY_TIMEOUT_S} s")
            await _delay(TURN_GAP_S)
        self._events.unsubscribe(events)
