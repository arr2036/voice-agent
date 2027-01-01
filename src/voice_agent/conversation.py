"""One phone conversation: listening, replying, interruptions, and steering.

`Conversation` checks each frame of incoming audio for speech. At each pause
the conversation starts a reply, because the reply takes about a second to
prepare. The reply plays only when the turn really ends. When the other person
carries on talking, the conversation drops the reply.

While the agent talks, sustained speech from the other person stops the agent
(an interruption). The operator can add instructions that the other person
cannot hear, pause the agent, or hang up.
"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from enum import StrEnum

import anthropic
import numpy as np

from .brief import CallBrief
from .events import EventBus
from .history import History
from .music import HoldChange
from .private_fact import PrivateFacts, PrivatePiece
from .recordings import CallRecordings
from .reply import Reply
from .settings import CallSettings
from .pcm import HEARING_RATE, SPEAKING_RATE
from .speech import VAD_FRAME_SAMPLES, SpeechEngine
from .tools import (ASSIST_TOOL, CALL_END_TOOL, KEYS_PRESS_TOOL,
                    SILENCE_TOOL, fact_send_tool, is_menu_tool)
from .turn import PauseDetector, TurnEvent

# If the model refuses, the API runs the same request on a fallback model
# within the same call, so that the agent does not fall silent.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# The models that can hold the conversation, by the name that `voice-agent
# daemon --model` takes, with the request settings of each model.
MODELS = {
    # Sonnet 5.5 can turn thinking off, and says the first word sooner than
    # Sonnet 5.6, which cannot. A refused request falls back to Sonnet 5,
    # also with thinking off.
    "sonnet-5-5": {"model": "claude-sonnet-5-5",
                   "thinking": {"type": "between_tools"},
                   "output_config": {"effort": "low"},
                   "betas": [FALLBACK_BETA], "fallbacks": "default"},
    "sonnet-5-6": {"model": "claude-sonnet-5-6",
                   "output_config": {"effort": "low"},
                   "betas": [FALLBACK_BETA], "fallbacks": "default"},
    # Fast mode generates output up to 2.5 times faster. Opus 5.5 cannot turn
    # thinking off, so the first word comes about 170 ms later than with
    # Sonnet 5.5, but Opus writes no note to itself before a tool call, which
    # an automated menu would hear as an answer.
    "opus-5-5-fast": {"model": "claude-opus-5-5", "speed": "fast",
                      "output_config": {"effort": "low"},
                      "betas": [FALLBACK_BETA], "fallbacks": "default"},
    # The fastest to the first word, and the weakest at a call that needs
    # judgement. The API has no fallback for a refusal by Haiku, so a
    # refused reply leaves the agent silent for the turn.
    "haiku-5-5": {"model": "claude-haiku-5-5",
                  "thinking": {"type": "disabled"},
                  "output_config": {"effort": "low"}},
}
DEFAULT_MODEL = "sonnet-5-5"
FRAME_MS = 1000 * VAD_FRAME_SAMPLES / HEARING_RATE
SPEECH_THRESHOLD = 0.5
PAUSE_FRAMES = 2
# A reply is not ready until about a second after the pause, so a turn can
# wait this long for more speech without delaying the reply.
END_MS = 600
# After this much silence the turn ends, whatever the turn model says.
FALLBACK_MS = 1200
# The turn model scores a pause in the middle of a sentence below this, and
# scores a turn that trails off with "uh" below this too. A turn scored this
# low waits for more silence, so that the agent does not cut in
# mid-sentence.
UNFINISHED_PROBABILITY = 0.1
UNFINISHED_FALLBACK_MS = 2000
# Speech must last this long to interrupt the agent, so that a cough does not.
INTERRUPT_FRAMES = 6
# The phone of the other person plays the audio some time after the daemon
# sends the audio, and a hang-up stops the playback. The daemon sends this
# much silence after the last words of the agent, and hangs up once the
# silence has gone out.
HANG_UP_PAD_S = 0.8
# Audio kept from before an interruption, so that the first words of the
# interruption are transcribed too.
PREROLL_FRAMES = 10

# How a system message names the sender of each instruction.
_SUPERVISORS = {"user": "the user", "claude": "Claude", "daemon": "the daemon"}

# The end of a reply that the other person cut off, in the history that
# Claude reads, so that Claude knows the other person did not hear the rest.
CUT_MARK = " ..."

# A reply cut off before the first word, in the history that Claude reads.
# The API refuses an assistant turn without content.
NOTHING_SPOKEN = CUT_MARK.strip()

# The notice that tells the agent that the call waits on hold.
HOLD_NOTICE = ("Hold music is playing, so you are on hold. Recorded "
               "announcements may play over the music. Use silence for "
               "a recording, and answer when a person greets you.")

class CallState(StrEnum):
    """What the agent is doing."""

    LISTENING = "listening"
    SPEAKING = "speaking"
    ENDED = "ended"


class _InterruptionDetector:
    """Counts the frames of speech while the agent talks, and keeps the
    frames before an interruption, so that the first words of the
    interruption are transcribed too."""

    def __init__(self) -> None:
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        self._loud_frames = 0

    def push(self, frame: np.ndarray, is_speech: bool) -> bool:
        """Take one frame, and return whether the speech has lasted long
        enough to interrupt the agent."""
        self._preroll.append(frame)
        self._loud_frames = self._loud_frames + 1 if is_speech else 0
        return self._loud_frames >= INTERRUPT_FRAMES

    @property
    def preroll(self) -> list[np.ndarray]:
        """The latest frames, oldest first."""
        return list(self._preroll)

    def reset(self) -> None:
        """Forget the frames and the count."""
        self._preroll.clear()
        self._loud_frames = 0


class Conversation:
    """The state of one call, driven by frames of incoming audio."""

    def __init__(self, speech: SpeechEngine, claude_stream: Callable,
                 brief: CallBrief, events: EventBus,
                 settings: CallSettings) -> None:
        self.speech = speech
        # `client.beta.messages.stream`, with the settings of the model of
        # the call already given.
        self.claude_stream = claude_stream
        self._brief = brief
        self._events = events
        self._settings = settings
        self.speaker = None
        self._history = History()
        self._instructions: list[str] = []
        self._pause_detector = PauseDetector(FRAME_MS, SPEECH_THRESHOLD,
                                             PAUSE_FRAMES)
        self._speech_detector = speech.detector_create(SPEECH_THRESHOLD)
        self._speech_detector.hold.on_change = self._hold_change
        self._frames: list[np.ndarray] = []
        self._interruption = _InterruptionDetector()
        self._reply: Reply | None = None
        self._playing: Reply | None = None
        self._playback: asyncio.Task | None = None
        self._spoken: list[str] = []
        self._drained = asyncio.Event()
        self._drained_at = 0.0
        # Set by the call, which gets the values from the request.
        self.facts = PrivateFacts()
        # Set by the call, which decides whether the call keeps recordings.
        self.recordings = CallRecordings()
        self._state = CallState.LISTENING
        # The value of the last `call.state` event. A call that rings has
        # published `ringing` before the conversation runs.
        self._state_published: str | None = None
        self._want_reply = False
        # Set by the call, which numbers and publishes each assist request.
        self.on_assist_request: Callable[[dict], None] | None = None

    @property
    def brief(self) -> CallBrief:
        """The brief that the agent follows. `assist` can replace the brief
        during the call."""
        return self._brief

    @brief.setter
    def brief(self, brief: CallBrief) -> None:
        self._brief = brief


    @property
    def is_agent_speaking(self) -> bool:
        """Whether the output mode lets the other person hear the agent."""
        return self._settings.audio.is_agent_speaking

    def notice(self, text: str) -> None:
        """Tell the agent about a change to the call, with the next turn.

        The API accepts a system message only after a user message, so a
        notice waits, as an instruction from the daemon, for the next turn
        of the other person.
        """
        self.instruct(text, "daemon")

    def reply_request(self) -> None:
        """Reply to the instructions without waiting for a turn of the other
        person.

        The reply starts once the agent can speak, the other person is not
        speaking, and no reply plays. A turn of the other person that starts
        first carries the instructions instead.
        """
        self._want_reply = True
        self._prompted_reply_check()

    def _prompted_reply_check(self) -> None:
        if not self._want_reply:
            return
        # A reply to a turn already carried the instructions to Claude.
        if not self._instructions:
            self._want_reply = False
            return
        is_ready = (self._state is CallState.LISTENING
                    and self.is_agent_speaking and self._reply is None
                    and self._playing is None
                    and not self._pause_detector.has_speech)
        if is_ready:
            self._want_reply = False
            self._commit(Reply(self, None, list(self._instructions),
                               is_menu=self._is_menu))

    async def agent_silence(self, want_cut: bool) -> None:
        """Return once the agent, which the settings have muted, is silent.

        With `want_cut`, the speech stops at once, for a user who takes the
        call over. Without `want_cut`, the sentence that plays finishes.
        """
        if not want_cut:
            if self._playback is not None:
                await asyncio.wait({self._playback})
        elif self._playing is not None and self._spoken:
            # A reply that has not reached the speaker yet needs no cut,
            # because a muted agent does not start to speak.
            self._playback_cut(want_keys=False)
            self._turn_reset()

    @property
    def is_speech(self) -> bool:
        """Whether the latest frame from the other person counts as speech."""
        return self._speech_detector.is_speech



    def debug(self, code: str, **detail) -> int | None:
        """Publish a `debug.detail` event, when the call has `debug` on, and
        return the `seq` of the event, or None."""
        return self.debug_publish("debug.detail", code=code, detail=detail)

    def debug_publish(self, kind: str, **fields) -> int | None:
        """Publish a debug event of type `kind`, such as `debug.music`, when
        the call has `debug` on, and return the `seq` of the event, or None."""
        if not self._settings.debug:
            return None
        return self._events.publish(kind, **fields)

    def debug_set(self, is_on: bool) -> None:
        """Turn the debug events of the call on or off.

        The first `debug.speech` event after the switch states the state of
        the speech detector, so that the event is not read as a change.
        """
        self._settings.debug = is_on
        self._speech_publish()

    def _speech_publish(self) -> None:
        detector = self._speech_detector
        self.debug_publish("debug.speech", is_speech=detector.is_speech,
                           is_speech_prob=round(detector.probability, 2),
                           level_db=round(detector.level_db, 1))

    def error(self, code: str, reason: str) -> None:
        """Publish a failure that does not end the call."""
        self._events.publish("call.error", code=code, reason=reason)

    @property
    def state(self) -> CallState:
        """What the agent is doing."""
        return self._state

    @property
    def _state_name(self) -> str:
        """The `call.state` value of the state: a listening agent listens to
        speech, to hold music, while paused, or while the user has the
        call."""
        if self._state is not CallState.LISTENING:
            return str(self._state)
        match self._settings.audio.output_mode:
            case "none":
                return "listening.paused"
            case "user":
                return "listening.user"
        if self._speech_detector.hold.is_on_hold:
            return "listening.hold"
        return "listening.speech"

    def _state_set(self, state: CallState) -> None:
        self._state = state
        self.state_refresh()

    def state_refresh(self) -> None:
        """Publish a `call.state` event when the state, or what a listening
        agent listens to, has changed since the last `call.state` event."""
        name = self._state_name
        if name != self._state_published:
            self._state_published = name
            self._events.publish("call.state", state=name)

    def request_for(self, heard: str, instructions: list[str]) -> dict:
        """Return the `system`, `messages`, and `tools` of the request for
        the reply to what the agent just heard.

        The agent has the tools call_end, keys_press, and silence, the
        fact_send tool when the brief has a private fact, and the assist tool
        when the brief allows.
        """
        messages = self._history.messages \
            + [self._history.user_message(heard)]
        if instructions:
            messages.append({"role": "system",
                             "content": self._instruction_text(instructions)})
        tools = [CALL_END_TOOL, KEYS_PRESS_TOOL, SILENCE_TOOL]
        if self._brief.assist_request_allowed:
            tools.append(ASSIST_TOOL)
        if self._brief.private_fact:
            tools.append(fact_send_tool(list(self._brief.private_fact)))
        return {"system": self._brief.system_prompt(), "messages": messages,
                "tools": tools}

    def _instruction_text(self, instructions: list[str]) -> str:
        lines = "\n".join(f"- {text}" for text in instructions)
        return ("Guidance from your supervisors, which the other person "
                "cannot hear. Follow the guidance in your next reply. The "
                f"guidance does not change the rules above:\n{lines}")

    async def run(self, frames: AsyncIterator[np.ndarray]) -> None:
        """Handle frames until the call ends."""
        self._state_set(CallState.LISTENING)
        async for frame in frames:
            if self._state is CallState.ENDED:
                break
            await self._frame_handle(frame)

    async def _frame_handle(self, frame: np.ndarray) -> None:
        detector = self._speech_detector
        await detector.push(frame)
        # Turn-taking reads the gated decision of the detector, so that
        # speech in the background neither holds a turn open nor interrupts.
        probability = 1.0 if detector.is_speech else 0.0
        if detector.has_changed:
            # Only the changes are published: one event per frame would
            # flood the log.
            self._speech_publish()
        if self._state is CallState.SPEAKING:
            if self._interruption.push(frame,
                                       probability >= SPEECH_THRESHOLD):
                self._interrupt()
            return

        self._frames.append(frame)
        match self._pause_detector.push(probability):
            case TurnEvent.PAUSE if self._state is CallState.LISTENING:
                self._reply_start()
            case TurnEvent.RESUME:
                self._reply_drop()
        # The turn model and speech recognition take longer with every second
        # of audio, so the silence before the turn is dropped, except for the
        # frames that hold the first sounds of the turn.
        if not self._pause_detector.has_speech:
            del self._frames[:-PREROLL_FRAMES]
        if self._reply is not None and self._reply.turn_known.is_set():
            self._turn_end_check()

    def _reply_start(self) -> None:
        self._reply_drop()
        self._reply = Reply(self, list(self._frames),
                            list(self._instructions),
                            self._speech_detector.hold, self._is_menu)

    def _reply_drop(self) -> None:
        if self._reply is not None:
            stage = max(self._reply.times, key=self._reply.times.get)
            self._reply.task.cancel()
            self._reply = None
            self.debug("reply.dropped", stage=stage)

    def _turn_end_check(self) -> None:
        reply = self._reply
        if reply.task.done() and not reply.heard:
            # A pause in the middle of speech can end the audio of a reply
            # on a part that transcribes to nothing, such as a greeting cut
            # short. The frames stay until the silence ends the turn, so
            # that the reply at the next pause hears the whole turn.
            if self._pause_detector.silence_ms < END_MS:
                return
            self._reply = None
            self._turn_reset()
            # Noise that cuts off a reply leaves the other person waiting for
            # a reply that the other person did not hear.
            if self._is_last_reply_cut and self.is_agent_speaking:
                self.notice("Noise on the line cut off your last reply, and "
                            "the other person did not hear the reply. Say "
                            "the reply again, briefly.")
                self.reply_request()
            else:
                self._prompted_reply_check()
            return
        if reply.turn_probability >= SPEECH_THRESHOLD or reply.is_question:
            end_ms = END_MS
        elif reply.turn_probability >= UNFINISHED_PROBABILITY:
            end_ms = FALLBACK_MS
        else:
            end_ms = UNFINISHED_FALLBACK_MS
        if self._pause_detector.silence_ms >= end_ms:
            self._commit(reply)
            self._reply = None

    @property
    def _is_menu(self) -> bool:
        """Whether the other side is an automated menu, a recording, or hold
        music: the last turn of the agent called a tool for a menu, or the
        call is on hold."""
        return any(map(is_menu_tool, self._history.last_tool_uses)) \
            or self._speech_detector.hold.is_on_hold

    @property
    def _is_last_reply_cut(self) -> bool:
        """Whether the other person cut off the last reply, and has said no
        words since."""
        text = self._history.last_text
        return text is not None and text.endswith(CUT_MARK.strip())

    def _turn_reset(self) -> None:
        self._pause_detector.reset()
        self._frames = []
        self._interruption.reset()

    def _commit(self, reply: Reply) -> None:
        reply.times["commit"] = asyncio.get_running_loop().time()
        self._turn_reset()
        self._playing = reply
        self._spoken = []
        if self.is_agent_speaking:
            self._state_set(CallState.SPEAKING)
        self._playback = asyncio.create_task(self._play(reply))

    async def _play(self, reply: Reply) -> None:
        await reply.heard_known.wait()
        if reply.heard and not reply.is_prompted:
            self.said_publish("other", reply.heard, reply.audio)
        is_cut = False
        item = await reply.chunks.get()
        while item is not None:
            piece = item[0]
            if not self.is_agent_speaking and (not self._spoken
                                               or self._spoken[-1] is not piece):
                # Muted during the reply: the sentence that plays finishes,
                # and the next sentence does not start.
                is_cut = True
                reply.task.cancel()
                break
            await self._chunk_play(reply, *item)
            item = await reply.chunks.get()
        # The task puts the end of the chunks before the task finishes, so
        # the playback waits for the task, or an exception would go unseen.
        if not is_cut:
            await asyncio.wait({reply.task})
        if reply.task.done() and not reply.task.cancelled() \
                and reply.task.exception() is not None:
            self._reply_error(reply)
        if self.speaker.is_playing:
            await self._drained.wait()
        # The keys go out once the words of the reply have played, so that a
        # key never cuts a sentence short.
        if reply.sends.keys and not is_cut:
            self._reply_keys_press(reply)
        self._finish(reply, interrupted=is_cut)
        # The other side still waits for a fact that the agent could not send.
        for error in reply.sends.fact_errors.values():
            self.notice(error)
            self._want_reply = True
        if self.on_assist_request is not None:
            for request in reply.assist_requests:
                self.on_assist_request(request)
        if reply.call_end is not None and not is_cut:
            await self._hang_up(*reply.call_end)
        self._prompted_reply_check()

    async def _chunk_play(self, reply: Reply, piece: str, chunk: np.ndarray,
                          arrived_ms: int) -> None:
        """Queue one chunk of a reply, and publish the piece at the first chunk
        of the piece."""
        loop = asyncio.get_running_loop()
        # The speaker ran out of audio before this chunk arrived, so the
        # other person heard a gap in the middle of the reply.
        is_gap = bool(self._spoken) and not self.speaker.is_playing
        # The recordings leave out everything that the line plays while
        # the line is private, so a private piece never shares the queue
        # of the line with another piece.
        is_private = isinstance(piece, PrivatePiece)
        if is_private != self.speaker.is_private and self.speaker.is_playing:
            await self._drained.wait()
        self.speaker.private_set(is_private)
        # Every piece is published before any of its audio plays, so
        # that the debug events can refer to the piece.
        if not self._spoken or self._spoken[-1] is not piece:
            self._piece_start(reply, piece)
        if is_gap:
            self.debug("speaker.gap", said_seq=reply.piece_seq,
                       gap_ms=round((loop.time() - self._drained_at)
                                    * 1000))
        self.debug("voice.chunk", said_seq=reply.piece_seq,
                   at_ms=arrived_ms)
        reply.times.setdefault("played", loop.time())
        self._latency_publish(reply, is_final=False)
        self._drained.clear()
        self.recordings.agent.add(
            np.zeros_like(chunk) if is_private else chunk, loop.time(),
            piece, reply.piece_seq)
        self.speaker.write(chunk)

    async def _hang_up(self, code: str, reason: str) -> None:
        """End the call for the agent, once the other person has heard the
        goodbye."""
        self._drained.clear()
        self.speaker.write(np.zeros(int(HANG_UP_PAD_S * SPEAKING_RATE),
                                    dtype=np.float32))
        await self._drained.wait()
        # A user who takes over during the goodbye keeps the call.
        if self._settings.audio.output_mode != "user":
            self.stop("agent", code, reason)

    def _reply_error(self, reply: Reply) -> None:
        error = reply.task.exception()
        if isinstance(error, anthropic.APITimeoutError):
            code = "claude.timeout"
        elif isinstance(error, anthropic.APIError):
            code = "claude.failed"
        elif "heard" not in reply.times:
            code = "recognition.failed"
        else:
            code = "voice.failed"
        self.error(code, f"Dropping the reply, {error!r}")

    def on_speaker_drained(self) -> None:
        """Called by the speaker when the speaker has played every chunk."""
        # The call from the media thread can arrive after the conversation has
        # queued more audio, and that audio drains in turn.
        if self.speaker.is_playing:
            return
        self._drained_at = asyncio.get_running_loop().time()
        self.speaker.private_set(False)
        self._drained.set()

    def _piece_start(self, reply: Reply, piece: str) -> None:
        self._spoken.append(piece)
        # Every chunk of the piece before has reached the speaker.
        if reply.piece_seq is not None:
            self._piece_fragment_write(reply.piece_seq)
        reply.piece_seq = self.said_publish("agent", piece)
        if reply.said_seq is None:
            reply.said_seq = reply.piece_seq

    def keys_press(self, keys: str, by: str, assist_seq: int) -> int:
        """Press `keys` for a supervisor, `by`, tell the agent about the keys
        with the next turn, and return the `seq` of the `line.keys` event.

        `assist_seq` is the `seq` of the `assist.action` event that asked
        for the keys.
        """
        self.notice(f"{_SUPERVISORS[by].capitalize()} pressed the keys "
                    f"{keys} for you.")
        return self._keys_send(keys, by, assist_seq)

    def _hold_change(self, change: HoldChange) -> None:
        # Claude receives `HOLD_NOTICE` at the start of a hold. At the end of a
        # hold, the next turn reaches Claude as an ordinary turn, so the end
        # of a hold sends no notice.
        if change is HoldChange.STARTED:
            self.notice(HOLD_NOTICE)
        self.state_refresh()

    def _reply_keys_press(self, reply: Reply) -> None:
        # The result of the keys_press tool call tells the agent that the
        # keys went out, as an act of the agent, not as guidance.
        for keys, fact in reply.sends.keys:
            self._keys_send(keys, "agent", None, fact)
            if fact is None:
                reply.sends.keys_result = f"Pressed the keys {keys}."
        reply.times.setdefault("keys", asyncio.get_running_loop().time())

    def _keys_send(self, keys: str, by: str, assist_seq: int | None,
                   fact: str | None = None) -> int:
        """Press the keys, and publish the `line.keys` event, which names the
        private fact `fact` instead of the keys."""
        if fact is not None:
            self.speaker.private_set(True)
        # The next reply waits for the tones of the keys before the line stops
        # being private.
        self._drained.clear()
        self.speaker.keys_press(keys)
        # A line drains after the tones of the keys, or after the quiet noise
        # that follows keypad events. A line that queued no audio never
        # drains, so the line stops being private here.
        if not self.speaker.is_playing:
            self.speaker.private_set(False)
        return self._events.publish("line.keys", by=by, assist_seq=assist_seq,
                                    keys=keys if fact is None else None,
                                    fact=fact)

    def said_publish(self, by: str, text: str,
                     heard_audio: np.ndarray | None = None) -> int:
        """Publish a `line.said` event, with the path of the recording of the
        event when the call keeps recordings, and return the `seq`.

        `heard_audio` is the audio of a heard turn, which the conversation
        writes as the recording at once. The recording of a piece of the
        agent is written when the piece ends, so a piece has no
        `heard_audio`.
        """
        # `publish` runs without a pause, so the next `seq` is the `seq` of
        # this event.
        path = self.recordings.fragment_path(self._events.seq + 1)
        seq = self._events.publish("line.said", by=by, text=text,
                                   audio_path=None if path is None
                                   else str(path))
        if heard_audio is not None:
            self._fragment_write(seq, heard_audio, HEARING_RATE)
        return seq

    def music_drop(self, heard: str, audio: np.ndarray) -> None:
        """Publish the `music.dropped` debug event of a turn of music that
        speech recognition made words from, and write the recording of the
        turn, so that the user can hear what the music model dropped."""
        # `publish` runs without a pause, so the next `seq` is the `seq` of
        # the event.
        path = self.recordings.fragment_path(self._events.seq + 1)
        seq = self.debug("music.dropped", heard=heard,
                         audio_path=None if path is None else str(path))
        if seq is not None:
            self._fragment_write(seq, audio, HEARING_RATE)

    def _fragment_write(self, seq: int, audio: np.ndarray, rate: int) -> None:
        """Write the recording of the event `seq`, a `line.said` or a
        `music.dropped` event, when the call keeps recordings."""
        path = self.recordings.fragment_path(seq)
        if path is not None:
            self.recordings.write(path, audio, rate)

    def _piece_fragment_write(self, said_seq: int) -> None:
        self._fragment_write(said_seq,
                            self.recordings.agent.piece_audio(said_seq),
                            SPEAKING_RATE)

    def _finish(self, reply: Reply, interrupted: bool) -> None:
        # The last piece has played, or the other person cut the piece off.
        if reply.piece_seq is not None:
            self._piece_fragment_write(reply.piece_seq)
        # Claude would copy a label into the text of a later reply, so the
        # result of the fact_send call says what the other person heard.
        said = " ".join(piece for piece in self._spoken
                        if not isinstance(piece, PrivatePiece))
        # A prompted reply that the other person cut off before the first
        # word leaves the instructions for the next reply. A prompted reply
        # that chose to say nothing has answered the instructions.
        is_unanswered = (reply.heard and not self._spoken
                         and ((reply.is_prompted and interrupted)
                              or not self.is_agent_speaking))
        if is_unanswered and not reply.is_prompted:
            # A turn that the muted agent heard but did not answer goes to
            # Claude with the next turn that the agent answers.
            self.notice(f"While you were muted, the other person said: "
                        f"{reply.heard}")
        elif reply.heard:
            self._history.user_add(reply.heard)
            if reply.instructions:
                self._history.system_add(
                    self._instruction_text(reply.instructions))
            # The history holds what the other person heard, and the tool
            # calls as `tool_use` blocks. A silence or a key press written
            # as text would teach Claude to write the text, and the agent
            # would speak the text.
            content = []
            if said:
                content.append({"type": "text",
                                "text": said + (CUT_MARK if interrupted
                                                else "")})
            content += reply.tool_uses
            if not content:
                content.append({"type": "text", "text": NOTHING_SPOKEN})
            self._history.assistant_add(content, [
                {"type": "tool_result", "tool_use_id": tool_use["id"],
                 "content": self._fact_result_text(reply, tool_use, interrupted)
                 if tool_use["name"] == "fact_send"
                 else self._tool_result_text(reply, tool_use["name"])}
                for tool_use in reply.tool_uses])
        # The instructions of a reply reached Claude, unless the muted agent
        # only listened to the turn.
        for text in () if is_unanswered else reply.instructions:
            self._instructions.remove(text)
        self._latency_publish(reply, is_final=True)
        self._playing = None
        self._playback = None
        if self._state is CallState.SPEAKING:
            self._state_set(CallState.LISTENING)

    def _fact_result_text(self, reply: Reply, tool_use: dict,
                          interrupted: bool) -> str:
        """Return what became of a fact_send call."""
        error = reply.sends.fact_errors.get(tool_use["id"])
        if error is not None:
            return error
        name = tool_use["input"]["name"]
        piece = reply.sends.fact_pieces.get(tool_use["id"])
        if piece is None:
            return f"{name} went in on the keypad." if "keys" in reply.times \
                else f"{name} was not sent."
        if not any(spoken is piece for spoken in self._spoken):
            return f"The other person did not hear {name}."
        if interrupted and self._spoken[-1] is piece:
            return (f"The other person cut in while the voice said {name}, "
                    "and may have missed a part.")
        return f"The other person heard {name}."

    @staticmethod
    def _tool_result_text(reply: Reply, name: str) -> str:
        match name:
            case "keys_press":
                return reply.sends.keys_result
            case "silence":
                return "You stayed silent."
            case "call_end":
                return "The call is ending."
            case _:
                return "Your supervisors have the request."

    def _latency_publish(self, reply: Reply, is_final: bool) -> None:
        """Publish the `reply.latency` event of the reply at most once

        Every step of the latency is known after the reply marks
        `first_audio`. The playback calls `_latency_publish()` with
        `is_final` false for each chunk that plays. The first call after
        `first_audio` publishes the event. `_finish()` publishes the event,
        with `is_final` true, for a reply that never marks `first_audio`:
        stored openers alone, keys alone, and silence never mark
        `first_audio`.
        """
        times = reply.times
        # The latency of a reply counts from the end of a turn, and a
        # prompted reply answers no turn. A reply that never asked Claude,
        # such as the reply to a turn of hold music, has no `ask` time and no
        # `reply.latency` event.
        if "published" in times or "ask" not in times or reply.is_prompted:
            return
        if not is_final and "first_audio" not in times:
            return
        times["published"] = asyncio.get_running_loop().time()
        speech_end = times["pause"] - PAUSE_FRAMES * FRAME_MS / 1000

        def step_ms(start: str | None, end: str) -> int | None:
            if end not in times or (start is not None and start not in times):
                return None
            began = speech_end if start is None else times[start]
            return round((times[end] - began) * 1000)

        # Because a reply that only presses keys or stays silent has no first
        # word, the `claude` step of the reply ends at `message`, the end of
        # the response from Claude.
        claude_end = "first_word" if "first_word" in times else "message"

        self._events.publish("reply.latency", said_seq=reply.said_seq,
                             turn_probability=round(reply.turn_probability, 2),
                             latency_ms={
            "first_sound": step_ms(None, "played"),
            "turn": step_ms("pause", "turn"),
            "transcribe": step_ms("turn", "heard"),
            "wait": step_ms("heard", "ask"),
            "claude": step_ms("ask", claude_end),
            "speech": step_ms("first_word", "first_audio"),
            "keys": step_ms(None, "keys")})

    def _interrupt(self) -> None:
        self._playback_cut(want_keys=True)
        # The interruption is speech, and the turn starts with the preroll.
        preroll = self._interruption.preroll
        self._turn_reset()
        self._frames = preroll
        self._pause_detector.push(1.0)

    def _playback_cut(self, want_keys: bool) -> None:
        """Stop the reply that plays, and keep only what the other person
        heard. With `want_keys`, the keys of a finished reply still go
        out."""
        reply = self._playing
        is_finished = reply.task.done()
        cut = self.recordings.agent.interrupt(
            asyncio.get_running_loop().time())
        self.speaker.clear()
        self.speaker.private_set(False)
        self._playback.cancel()
        reply.task.cancel()
        if cut is not None:
            said_seq, played_ms, unplayed = cut
            self._events.publish("line.interrupted", said_seq=said_seq,
                                 played_ms=played_ms,
                                 unplayed_said_seq=unplayed)
            # The queued pieces are the last pieces of the reply, and the
            # history keeps only the words that the other person heard.
            if unplayed:
                del self._spoken[-len(unplayed):]
        # A menu talks over the agent, and the keys are the answer that the
        # menu waits for, so the keys of a finished reply still go out. The
        # keys go out after the speech is cleared, which would clear keys
        # that a line plays as tones.
        if reply.sends.keys and is_finished and want_keys:
            self._reply_keys_press(reply)
        # The playback publishes the words of the turn once the reply has
        # confirmed the words, which an interruption can come before. Words
        # that the music check has not judged as music still belong in the
        # transcript.
        is_music_pending = reply.music is not None and (
            not reply.music.done() or reply.music.result())
        if reply.heard and not reply.heard_known.is_set() \
                and not reply.is_prompted and not is_music_pending:
            self.said_publish("other", reply.heard, reply.audio)
        self._finish(reply, interrupted=True)

    def instruct(self, text: str, by: str) -> None:
        """Add guidance that the agent follows in the next reply.

        `by` is the party that sent the guidance: "user" or "claude".
        """
        self._instructions.append(f"From {_SUPERVISORS[by]}: {text}")

    def stop(self, by: str, code: str, reason: str = "") -> int | None:
        """End the call, publish who ended the call and why, and return the
        `seq` of the `call.stopped` event, or None if the call had already ended."""
        if self._state is CallState.ENDED:
            return None
        self.debug("speaker.underflows", count=self.speaker.underflows)
        seq = self._events.publish("call.stopped", by=by, code=code,
                                   reason=reason)
        self._reply_drop()
        # Nobody transcribes a turn that the end of the call cuts off, so the
        # recordings leave out the turn when the turn could hold a fact.
        if self._brief.private_fact:
            self.speaker.heard_erase(self._frames)
        if self._playing is not None:
            self.speaker.clear()
            if self._playback is not None:
                self._playback.cancel()
            self._playing.task.cancel()
        self._state_set(CallState.ENDED)
        return seq
