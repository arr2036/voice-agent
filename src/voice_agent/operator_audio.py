"""The user on a call: listening in, and taking the call over.

`OperatorAudio` joins the audio sessions of the clients to the call:

1. Every session receives the voice of the other person and the voice of the
   agent.
2. While a client has taken the call over, the microphone of that client goes
   to the line in the place of the agent. A speech detector finds the turns
   of the user, which the call transcribes as `line.said` events with `by`
   set to `user`, and passes to the agent, so that the agent knows what the
   user said when the call comes back.

The daemon does not open an audio device. Each client plays the voices and
records the microphone on the headset of the client.
"""

import asyncio
from collections.abc import Callable, Hashable

import numpy as np

from .audio_session import AudioSession
from .pcm import HEARING_RATE, SPEAKING_RATE, SampleQueue
from .resample import StreamResampler
from .speech import VAD_FRAME_SAMPLES, SpeechEngine
from .turn import PauseDetector

# A turn of the user ends after this much quiet, as a turn of the other
# person does.
_TURN_END_MS = 600
_SPEECH_THRESHOLD = 0.5


class OperatorAudio:
    """The audio sessions of one call.

    A client is any object that stands for one connection. `line_write`
    sends speech at `SPEAKING_RATE` to the other person. `on_said` receives
    the text and the audio of each turn of the user.
    """

    def __init__(self, speech: SpeechEngine,
                 line_write: Callable[[np.ndarray], None],
                 on_said: Callable[[str, np.ndarray], None]) -> None:
        self._speech = speech
        self._line_write = line_write
        self._on_said = on_said

        self._sessions: dict[Hashable, AudioSession] = {}
        # The client whose microphone the other person hears, or None.
        self.talker: Hashable | None = None
        self._tasks: set[asyncio.Task] = set()
        # The speech of the agent that the line has taken and not yet played.
        # The queue fills while nobody listens, so that a client that joins
        # in the middle of a sentence hears the rest of the sentence.
        self._agent = SampleQueue()

    def session_open(self, client: Hashable) -> None:
        """Start the audio session of a client. A client that has a session
        keeps the session."""
        if client in self._sessions:
            return
        session = AudioSession()
        self._sessions[client] = session
        self._task_start(self._microphone_run(client, session))

    def session(self, client: Hashable) -> AudioSession | None:
        """Return the audio session of a client, or None."""
        return self._sessions.get(client)

    def session_close(self, client: Hashable) -> bool:
        """End the audio session of a client, and return whether the client
        had a session."""
        session = self._sessions.pop(client, None)
        if session is not None:
            session.close()
        return session is not None

    def sessions_close(self) -> None:
        """End every audio session."""
        for client in list(self._sessions):
            self.session_close(client)

    @property
    def is_heard(self) -> bool:
        """Whether any client listens."""
        return bool(self._sessions)

    async def close(self) -> None:
        """End every session. A turn of the user that is still being
        transcribed still reaches the call."""
        self.sessions_close()
        if self._tasks:
            await asyncio.wait(self._tasks)

    def _task_start(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def agent_hear(self, chunk: np.ndarray) -> None:
        """Take speech of the agent at `SPEAKING_RATE`, as the line takes the
        speech."""
        self._agent.push(chunk)

    def agent_clear(self) -> None:
        """Drop the speech of the agent that the line dropped."""
        self._agent.clear()

    def other_hear(self, frame: np.ndarray) -> None:
        """Send a frame of the other person to every client, with the speech
        of the agent for the same time.

        The line plays the speech of the agent at the pace of the call, and
        the frames of the other person arrive at the same pace. Each frame
        takes the same length of the speech of the agent, so nothing here
        needs a timer.
        """
        agent = self._agent.take(len(frame) * SPEAKING_RATE // HEARING_RATE)
        for session in self._sessions.values():
            session.send(frame, agent)

    async def _microphone_run(self, client: Hashable,
                              session: AudioSession) -> None:
        # The turns of the user: speech, then a pause of `_TURN_END_MS`.
        detector = self._speech.detector_create(_SPEECH_THRESHOLD)
        pauses = PauseDetector(1000 * VAD_FRAME_SAMPLES / HEARING_RATE,
                               _SPEECH_THRESHOLD)
        to_line = StreamResampler(3, 2)
        turn: list[np.ndarray] = []
        async for frame in session.microphone_frames():
            if self.talker is not client:
                turn = []
                continue
            self._line_write(to_line.push(frame))
            await detector.push(frame)
            pauses.push(1.0 if detector.is_speech else 0.0)
            # A turn starts with speech, so quiet before the turn is not
            # kept.
            if detector.is_speech or turn:
                turn.append(frame)
            if turn and pauses.silence_ms >= _TURN_END_MS:
                # The transcription runs beside the microphone, so that the
                # voice of the user reaches the line without a delay.
                self._task_start(self._turn_transcribe(np.concatenate(turn)))
                turn = []
                pauses.reset()

    async def _turn_transcribe(self, audio: np.ndarray) -> None:
        text = await self._speech.transcribe(audio)
        if text:
            self._on_said(text, audio)
