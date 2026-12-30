"""The user on a call, through the microphone and speaker of this computer.

While an audio mode of a call includes the user, `OperatorAudio` opens the
audio of this computer, and:

1. With `user` in the input mode, plays the audio of the other person on
   the speaker, so that the user listens in.
2. With `user` as the output mode, sends the microphone to the line in the
   place of the agent, so that the user takes over. A speech detector of
   its own finds the turns of the user, which the call transcribes as `said`
   events with `by` set to `user`, and passes to the agent, so that the
   agent knows what the user said when the call comes back.

The user needs headphones: without headphones, the microphone hears the
other person on the speaker and sends the voice back to the other person.
"""

import asyncio
import contextlib
from collections import deque
from collections.abc import Callable

import numpy as np

from .audio import DuplexAudio, LevelMeter, device_find, devices_refresh
from .line import AbstractLine
from .resample import StreamResampler
from .settings import AudioSettings
from .speech import HEARING_RATE, VAD_FRAME_SAMPLES, SpeechEngine
from .turn import PauseDetector

# A turn of the user ends after this much quiet, as a turn of the other
# person does.
_TURN_END_MS = 600
_SPEECH_THRESHOLD = 0.5
# The headset waits for this many frames of the call before playing, at the
# start and after running dry, so that a frame that arrives late does not
# leave a gap. The cost is the same delay in what the user hears.
_PREBUFFER_FRAMES = 3
# A gain above 0 dB can push a loud burst of the other person past full
# scale. `_limit()` leaves a sample with a magnitude up to `_LIMIT_KNEE`
# unchanged, and compresses a larger sample smoothly towards full scale, so
# that the voice of the other person alone never reaches full scale.
_LIMIT_KNEE = 0.7


def _limit(samples: np.ndarray) -> np.ndarray:
    """Return a copy of `samples`, with each sample whose magnitude exceeds
    `_LIMIT_KNEE` compressed smoothly towards 1 by tanh, keeping the sign."""
    size = np.abs(samples)
    over = size > _LIMIT_KNEE
    room = 1.0 - _LIMIT_KNEE
    size[over] = _LIMIT_KNEE + room * np.tanh((size[over] - _LIMIT_KNEE)
                                              / room)
    return np.copysign(size, samples).astype(np.float32)


class OperatorAudio:
    """The microphone and speaker of this computer, joined to one call.

    `duplex` is the audio of this computer, opened by the user audio: an
    object with `frames()` and `write()`, such as `DuplexAudio`, which
    `duplex_create()` makes. `on_said` receives the text of each turn of the
    user.
    """

    def __init__(self, line: AbstractLine, speech: SpeechEngine,
                 audio: AudioSettings, duplex,
                 on_said: Callable[[str, np.ndarray], None]) -> None:
        self._line = line
        self._speech = speech
        self._audio = audio
        self._duplex = duplex
        self._on_said = on_said

        self._stack = contextlib.AsyncExitStack()
        self._task: asyncio.Task | None = None
        self._transcriptions: set[asyncio.Task] = set()
        # Frames arrive at the hearing rate, 16 kHz. The line takes the
        # speaking rate, 24 kHz, and the headset plays the hearing rate.
        self._to_line = StreamResampler(3, 2)
        # The speech of the agent, at the hearing rate, waiting to be mixed
        # into the frames of the other person that the user hears.
        self._agent: deque[float] = deque()
        self._agent_to_hearing = StreamResampler(2, 3)
        self._gain = 1.0
        self.gain_set(audio.headset_gain_db)

    async def __aenter__(self) -> "OperatorAudio":
        await self._stack.enter_async_context(self._duplex)
        self._task = asyncio.create_task(self._microphone_run())
        return self

    async def __aexit__(self, *exc) -> None:
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        # A turn that is still being transcribed still reaches the call.
        if self._transcriptions:
            await asyncio.wait(self._transcriptions)
        await self._stack.aclose()

    @property
    def audio(self) -> AudioSettings:
        """The audio modes that the user takes part in."""
        return self._audio

    @audio.setter
    def audio(self, audio: AudioSettings) -> None:
        self._audio = audio

    def gain_set(self, gain_db: float) -> None:
        """Set the gain, in decibels, on the voice of the other person in the
        headset of the user.

        The speech of the agent in the headset does not take the gain.
        Because setting `audio` does not change the gain, a caller that
        changes `headset_gain_db` must call `gain_set()`.
        """
        self._gain = 10 ** (gain_db / 20)

    def agent_hear(self, chunk: np.ndarray) -> None:
        """Take speech of the agent at `SPEAKING_RATE`, as the line takes the
        speech, for the user to hear while the user listens in."""
        if "user" in self._audio.input_mode:
            self._agent.extend(self._agent_to_hearing.push(chunk).tolist())

    def agent_clear(self) -> None:
        """Drop the speech of the agent that the line dropped."""
        self._agent.clear()
        self._agent_to_hearing.reset()

    def other_hear(self, frame: np.ndarray) -> None:
        """Play a frame of the other person, when the user listens in.

        The line plays the speech of the agent at the pace of the call, and
        the frames of the other person arrive at the same pace. So each frame
        takes the same length of the speech of the agent, and the user hears
        both sides of the call at once.
        """
        if "user" not in self._audio.input_mode:
            return
        count = min(len(frame), len(self._agent))
        agent = np.zeros(len(frame), dtype=np.float32)
        for index in range(count):
            agent[index] = self._agent.popleft()
        self._duplex.hearing_write(
            np.clip(_limit(frame * self._gain) + agent, -1.0, 1.0))

    async def _microphone_run(self) -> None:
        # The turns of the user: speech, then a pause of `_TURN_END_MS`.
        detector = self._speech.detector_create(_SPEECH_THRESHOLD)
        pauses = PauseDetector(1000 * VAD_FRAME_SAMPLES / HEARING_RATE,
                               _SPEECH_THRESHOLD)
        turn: list[np.ndarray] = []
        async for frame in self._duplex.frames():
            if self._audio.output_mode != "user":
                turn = []
                continue
            self._line.write(self._to_line.push(frame))
            await detector.push(frame)
            pauses.push(1.0 if detector.is_speech else 0.0)
            # A turn starts with speech, so quiet before the turn is not
            # kept.
            if detector.is_speech or turn:
                turn.append(frame)
            if turn and pauses.silence_ms >= _TURN_END_MS:
                # The transcription runs beside the microphone, so that the
                # voice of the user reaches the line without a delay.
                task = asyncio.create_task(
                    self._turn_transcribe(np.concatenate(turn)))
                self._transcriptions.add(task)
                task.add_done_callback(self._transcriptions.discard)
                turn = []
                pauses.reset()

    async def _turn_transcribe(self, audio: np.ndarray) -> None:
        text = await self._speech.transcribe(audio)
        if text:
            self._on_said(text, audio)


def duplex_create(audio: AudioSettings) -> DuplexAudio:
    """Return the audio of this computer, on the devices of `audio`."""
    # A headset connected since the daemon started is the new default.
    devices_refresh()
    return DuplexAudio(_nothing, LevelMeter(),
                       device_find(audio.input_device, "input"),
                       device_find(audio.output_device, "output"),
                       _PREBUFFER_FRAMES * VAD_FRAME_SAMPLES)


def _nothing() -> None:
    """The user's speaker needs no drained callback."""
