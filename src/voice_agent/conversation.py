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
from .chunker import SpeechChunker, pause_after
from .events import EventBus
from .history import History
from .music import HoldChange, HoldTracker, is_music
from .pronunciation import pronunciation_fix
from .recordings import CallRecordings
from .settings import CallSettings
from .speech import HEARING_RATE, SPEAKING_RATE, VAD_FRAME_SAMPLES, SpeechEngine
from .tools import (ASSIST_MODES, ASSIST_TOOL, CALL_END_CODES, CALL_END_TOOL,
                    MENU_TOOLS, KEYS_PRESS_TOOL, SILENCE_TOOL,
                    keys_check)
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

# The user message of a prompted reply, which answers no turn of the other
# person.
NOTHING_SAID = "(The other person has said nothing since your last reply.)"

# Orpheus delivers the second chunk of a piece up to about 100 ms after the
# first chunk would finish playing. After an opener, this much extra silence
# before the first chunk covers that lateness, with a margin for a busy GPU.
OPENER_GUARD_MS = 150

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

async def _single(chunk: np.ndarray) -> AsyncIterator[np.ndarray]:
    yield chunk


class CallState(StrEnum):
    """What the agent is doing."""

    LISTENING = "listening"
    SPEAKING = "speaking"
    ENDED = "ended"


class Reply:
    """A reply that starts at a pause, and plays only once the turn ends.

    The reply puts `(piece, chunk)` pairs on `chunks` as the speech model
    renders each chunk, then `None` when the reply ends or fails.

    A prompted reply answers no turn of the other person. The reply gets no
    audio, and `heard` holds `NOTHING_SAID`, the user message that the API
    needs before the instructions.
    """

    def __init__(self, conversation: "Conversation",
                 audio: np.ndarray | None, instructions: list[str],
                 hold: HoldTracker | None = None,
                 is_menu: bool = False) -> None:
        self._conversation = conversation
        self._hold = hold
        self._loop = asyncio.get_running_loop()
        self.instructions = instructions
        # The turn of the other person, for the recording of the turn.
        self.audio = audio
        self.is_prompted = audio is None
        self.times = {"pause": self._loop.time()}
        self.turn_probability: float | None = None
        self.heard: str | None = NOTHING_SAID if self.is_prompted else None
        self.text = ""
        self.call_end: tuple[str, str] | None = None
        # The tool calls of the reply, as `tool_use` blocks for the history.
        self.tool_uses: list[dict] = []
        self.assist_requests: list[dict] = []
        # The keys that the agent presses after the words of the reply, and
        # whether the keys went out.
        self.keys: str | None = None
        self.is_keys_pressed = False
        self.said_seq: int | None = None
        self.piece_seq: int | None = None
        self._previous_piece: str | None = None
        self.chunks: asyncio.Queue = asyncio.Queue()
        # Whether the last seconds before the pause were music, and not a
        # turn. A prompted reply has no turn to check.
        self.music: asyncio.Task | None = None if hold is None \
            else asyncio.create_task(self._music_check(hold.window()))
        self.turn_known = asyncio.Event()
        self.heard_known = asyncio.Event()
        self.task = asyncio.create_task(self._run(audio, is_menu))

    @property
    def is_question(self) -> bool:
        """A question needs an answer, so a question ends the turn."""
        return self.heard is not None and self.heard.rstrip().endswith("?")

    def _mark(self, name: str) -> None:
        self.times.setdefault(name, self._loop.time())

    async def _run(self, audio: np.ndarray, is_menu: bool) -> None:
        conversation = self._conversation
        try:
            # 1. Ask the turn model whether the speaker sounds finished. A
            # prompted reply has no turn, and skips steps 1 and 2.
            if not self.is_prompted:
                self.turn_probability = \
                    await conversation.speech.turn_probability(audio)
            self._mark("turn")
            self.turn_known.set()

            # 2. Transcribe. Noise transcribes to nothing, and needs no reply.
            if not self.is_prompted:
                self.heard = await conversation.speech.transcribe(audio)
            self._mark("heard")
            if not self.heard:
                conversation.debug("heard_nothing", audio_ms=round(
                    len(audio) * 1000 / HEARING_RATE))
                return

            # 3. A muted agent follows the call without replying, so the
            # turn ends with the words. Hold music is not a turn. On hold,
            # the reply waits for the music model before asking Claude, so
            # that music costs no request. Off hold, music is rare, and the
            # music model runs while Claude writes the reply.
            if not await self._turn_check():
                return

            # 4. Ask Claude at once, whether or not the speaker sounds
            # finished, so that Claude thinks while the agent waits for the
            # end of the turn. Only the playback waits for the end of the
            # turn, and a speaker who carries on drops the reply.
            self._mark("ask")

            # 5. Stream the reply, and render each piece as the piece arrives.
            message = await self._stream(is_menu)
            if message is None:
                return
            match message.stop_reason:
                case "tool_use":
                    self._tools_find(message)
                case "refusal":
                    conversation.error(
                        "claude_refusal",
                        "Dropping the reply, Claude declined to reply, "
                        f"{message.stop_details}")
        finally:
            # A failed transcription leaves nothing to publish, and the
            # playback stops waiting for the words.
            self.heard_known.set()
            conversation.speech.turn_end(self)
            self.chunks.put_nowait(None)

    async def _stream(self, is_menu: bool):
        """Stream the reply from Claude, render the speech, and return the
        final message, or None for a turn that was music.

        A menu hears any words as an answer, and Claude can write a note to
        itself before a tool call, such as "None of the options match, so".
        In a menu, the pieces wait for the whole reply, and a reply that
        calls a tool of `MENU_TOOLS` says nothing.
        """
        conversation = self._conversation
        chunker = SpeechChunker(openers=conversation.speech.opener_words)
        held: list[str] = []
        async with conversation.claude_stream(
                max_tokens=1024, system=conversation.system,
                messages=conversation.messages_for(self.heard,
                                                   self.instructions),
                tools=conversation.tools) as stream:
            async for text in stream.text_stream:
                self._mark("first_word")
                if not await self._heard_confirm():
                    return None
                conversation.debug("claude_text", text=text,
                                   at=self._elapsed())
                self.text += text
                for piece in chunker.push(text):
                    if is_menu:
                        held.append(piece)
                    else:
                        await self._speak(piece)
            message = await stream.get_final_message()
            self._mark("message")
        if not await self._heard_confirm():
            return None
        pieces = held + list(chunker.flush())
        if is_menu and any(block.type == "tool_use"
                           and block.name in MENU_TOOLS
                           for block in message.content):
            if self.text:
                conversation.debug("menu_text_dropped", text=self.text)
            pieces = []
        for piece in pieces:
            await self._speak(piece)
        return message

    async def _music_check(self, window: np.ndarray) -> bool:
        conversation = self._conversation
        music, speech = await conversation.speech.music_score(window)
        conversation.debug("music", music=round(music, 2),
                           speech=round(speech, 2))
        self._hold.note(music, speech)
        return is_music(music, speech)

    async def _turn_check(self) -> bool:
        """Return whether the reply goes on to ask Claude."""
        if not self._conversation.is_agent_speaking:
            await self._heard_confirm()
            return False
        if self._hold is not None and self._hold.is_on_hold:
            return await self._heard_confirm()
        return True

    async def _heard_confirm(self) -> bool:
        """Wait for the music model, and return whether the turn is a turn.

        Music empties `heard`, so the conversation treats the music as noise,
        and the playback publishes nothing. `heard_known` waits for this
        check, so that the transcript never shows music as words.
        """
        if self.music is not None and await self.music:
            if self.heard:
                self._conversation.debug("music_dropped", heard=self.heard)
            self.heard = ""
            return False
        self.heard_known.set()
        return True

    def _tools_find(self, message) -> None:
        # With eager input streaming the API does not validate the input, so
        # the fields are checked here. An call_end code outside the enum
        # cannot claim success, and an assist request with a bad mode asks
        # in text.
        for block in message.content:
            if block.type != "tool_use":
                continue
            fields = block.input if isinstance(block.input, dict) else {}
            self.tool_uses.append({"type": "tool_use", "id": block.id,
                                   "name": block.name, "input": fields})
            reason = fields.get("reason")
            reason = reason if isinstance(reason, str) else ""
            match block.name:
                case "call_end":
                    code = fields.get("code")
                    self.call_end = (
                        code if code in CALL_END_CODES
                        else "goal_result.not_completed",
                        reason)
                case "keys_press":
                    keys = fields.get("keys")
                    if keys_check(keys):
                        self.keys = keys
                case "assist_request":
                    mode = fields.get("mode")
                    needed = fields.get("needed")
                    self.assist_requests.append({
                        "mode": mode if mode in ASSIST_MODES else "text",
                        "reason": reason,
                        "needed": [item for item in needed
                                   if isinstance(item, str)]
                        if isinstance(needed, list) else []})

    def _elapsed(self) -> int:
        return round((self._loop.time() - self.times["pause"]) * 1000)

    async def _speak(self, piece: str) -> None:
        speech = self._conversation.speech
        self._conversation.debug("piece_start", text=piece, at=self._elapsed())
        # The pause goes before a piece, not after the piece, so that the last
        # piece of a reply ends without a silence that delays listening.
        opener = speech.opener_audio(piece)
        chunks = (_single(opener) if opener is not None
                  else speech.speak_stream(pronunciation_fix(piece), self))
        # The second chunk of a streamed piece can arrive after the first has
        # played, and the gap, even 20 ms, sounds like a piece of a word went
        # missing. So the first chunk of a piece waits until the first chunk
        # outlasts the time to the second chunk, or until the second chunk
        # arrives. After an opener, the wait would lengthen the silence that
        # follows the opener, so the first chunk plays at once, behind a
        # longer pause that covers the late arrival of the second chunk.
        is_after_opener = self._previous_piece is not None \
            and speech.opener_audio(self._previous_piece) is not None
        stream = aiter(chunks)
        chunk = await anext(stream, None)
        # The voice model renders a stored opener when the daemon starts.
        # Only a chunk that the voice model renders for the reply marks
        # `first_audio` for the `speech` step.
        if chunk is not None and opener is None:
            self._mark("first_audio")
        if chunk is not None:
            if self._previous_piece is not None:
                pause_ms = pause_after(self._previous_piece) \
                    + (OPENER_GUARD_MS if is_after_opener else 0)
                chunk = np.concatenate([
                    np.zeros(pause_ms * SPEAKING_RATE // 1000, np.float32),
                    chunk])
            second = None if is_after_opener \
                else await self._second_chunk_wait(stream, chunk)
            if second is not None:
                try:
                    await self._chunk_put(piece, chunk)
                    chunk = await second
                finally:
                    # A reply cancelled during the wait renders no more.
                    second.cancel()
                if chunk is not None:
                    await self._chunk_put(piece, chunk)
            else:
                await self._chunk_put(piece, chunk)
        async for chunk in stream:
            await self._chunk_put(piece, chunk)
        self._previous_piece = piece

    async def _second_chunk_wait(self, stream,
                                 first: np.ndarray) -> asyncio.Future:
        """Start to fetch the second chunk of `stream`, and return once the
        first chunk can play: when `first` outlasts the time to the second
        chunk, or when the second chunk arrives. Return the fetch, whose
        result is the second chunk, or None at the end of the stream."""
        # The fetch runs on a task of its own, because a timeout that
        # cancelled the fetch would close the stream.
        hold_s = self._conversation.speech.first_chunk_hold_s(
            len(first) / SPEAKING_RATE)
        second = asyncio.ensure_future(anext(stream, None))
        await asyncio.wait({second}, timeout=hold_s)
        return second

    async def _chunk_put(self, piece: str, chunk: np.ndarray) -> None:
        # The said event of the piece does not exist until the piece plays,
        # so the arrival time travels with the chunk.
        await self.chunks.put((piece, chunk, self._elapsed()))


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
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        self._loud_frames = 0
        self._reply: Reply | None = None
        self._playing: Reply | None = None
        self._playback: asyncio.Task | None = None
        self._spoken: list[str] = []
        self._drained = asyncio.Event()
        self._drained_at = 0.0
        # Set by the call, which decides whether the call keeps recordings.
        self.recordings = CallRecordings()
        self._state = CallState.LISTENING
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
    def tools(self) -> list[dict]:
        """The tools that the agent has: call_end, keys_press, silence,
        and the assist tool when the brief allows."""
        tools = [CALL_END_TOOL, KEYS_PRESS_TOOL, SILENCE_TOOL]
        if self._brief.assist_request_allowed:
            tools.append(ASSIST_TOOL)
        return tools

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

    async def playback_wait(self) -> None:
        """Return when no reply plays."""
        if self._playback is not None:
            await asyncio.wait({self._playback})

    @property
    def is_speech(self) -> bool:
        """Whether the latest frame from the other person counts as speech."""
        return self._speech_detector.is_speech

    @property
    def speech_probability(self) -> float:
        """The speech probability of the latest frame from the other
        person."""
        return self._speech_detector.probability

    @property
    def system(self) -> str:
        """The system prompt for the conversation model."""
        return self._brief.system_prompt()

    def debug(self, code: str, **detail) -> None:
        """Publish a diagnostic detail, when the call has `debug` on."""
        if self._settings.debug:
            self._events.publish("debug", code=code, detail=detail)

    def error(self, code: str, text: str) -> None:
        """Publish a failure that does not end the call."""
        self._events.publish("error", code=code, text=text)

    @property
    def state(self) -> CallState:
        """What the agent is doing."""
        return self._state

    def _state_set(self, state: CallState) -> None:
        self._state = state
        self._events.publish("state", state=str(state))

    def messages_for(self, heard: str, instructions: list[str]) -> list[dict]:
        """Return the messages for the reply to what the agent just heard."""
        messages = self._history.messages \
            + [self._history.user_message(heard)]
        if instructions:
            messages.append({"role": "system",
                             "content": self._instruction_text(instructions)})
        return messages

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
        # Without headphones the microphone hears the agent, so the agent
        # stops listening while the agent talks.
        if self._settings.audio.mute_while_speaking \
                and self.speaker.is_playing:
            return
        detector = self._speech_detector
        await detector.push(frame)
        # Turn-taking reads the gated decision of the detector, so that
        # speech in the background neither holds a turn open nor interrupts.
        probability = 1.0 if detector.is_speech else 0.0
        if detector.has_changed and self._settings.debug:
            # Only the changes are published: one event per frame would
            # flood the log.
            self._events.publish("speech",
                                 is_speech=detector.is_speech,
                                 probability=round(detector.probability, 2),
                                 level_db=round(detector.level_db, 1))
        if self._state is CallState.SPEAKING:
            self._interruption_check(frame, probability)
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

    def _interruption_check(self, frame: np.ndarray, probability: float) -> None:
        self._preroll.append(frame)
        is_speech = probability >= SPEECH_THRESHOLD
        self._loud_frames = self._loud_frames + 1 if is_speech else 0
        if self._loud_frames >= INTERRUPT_FRAMES:
            self._interrupt()

    def _reply_start(self) -> None:
        self._reply_drop()
        self._reply = Reply(self, np.concatenate(self._frames),
                            list(self._instructions),
                            self._speech_detector.hold, self._is_menu)

    def _reply_drop(self) -> None:
        if self._reply is not None:
            stage = max(self._reply.times, key=self._reply.times.get)
            self._reply.task.cancel()
            self._reply = None
            self.debug("reply_dropped", stage=stage)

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
            if self._is_last_reply_cut:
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
        music: the last turn of the agent called a tool of `MENU_TOOLS`, or
        the call is on hold."""
        return bool(self._history.last_tool_names & set(MENU_TOOLS)) \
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
        self._preroll.clear()
        self._loud_frames = 0

    def _commit(self, reply: Reply) -> None:
        reply.times["commit"] = asyncio.get_running_loop().time()
        self._turn_reset()
        self._playing = reply
        self._spoken = []
        if self.is_agent_speaking:
            self._state_set(CallState.SPEAKING)
        self._playback = asyncio.create_task(self._play(reply))

    async def _play(self, reply: Reply) -> None:
        loop = asyncio.get_running_loop()
        await reply.heard_known.wait()
        if reply.heard and not reply.is_prompted:
            seq = self.said_publish("other", reply.heard)
            self.fragment_write(seq, reply.audio, HEARING_RATE)
        is_cut = False
        item = await reply.chunks.get()
        while item is not None:
            piece, chunk, arrived_ms = item
            if not self.is_agent_speaking and (not self._spoken
                                               or self._spoken[-1] is not piece):
                # Muted during the reply: the sentence that plays finishes,
                # and the next sentence does not start.
                is_cut = True
                reply.task.cancel()
                break
            # The speaker ran out of audio before this chunk arrived, so the
            # other person heard a gap in the middle of the reply.
            is_gap = bool(self._spoken) and not self.speaker.is_playing
            # Every piece is published before any of its audio plays, so
            # that the debug events can refer to the piece.
            if not self._spoken or self._spoken[-1] is not piece:
                self._piece_start(reply, piece)
            if is_gap:
                self.debug("gap", said_seq=reply.piece_seq, gap_ms=round(
                    (loop.time() - self._drained_at) * 1000))
            self.debug("audio_chunk", said_seq=reply.piece_seq,
                       elapsed_ms=arrived_ms)
            reply.times.setdefault("played", loop.time())
            self._latency_publish(reply, is_final=False)
            self._drained.clear()
            self.recordings.agent.add(chunk, loop.time(), piece,
                                      reply.piece_seq)
            self.speaker.write(chunk)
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
        if reply.keys is not None and not is_cut:
            self._reply_keys_press(reply)
        self._finish(reply, interrupted=is_cut)
        if self.on_assist_request is not None:
            for request in reply.assist_requests:
                self.on_assist_request(request)
        if reply.call_end is not None and not is_cut:
            code, reason = reply.call_end
            self._drained.clear()
            self.speaker.write(np.zeros(int(HANG_UP_PAD_S * SPEAKING_RATE),
                                        dtype=np.float32))
            await self._drained.wait()
            self.stop("agent", code, reason)
        self._prompted_reply_check()

    def _reply_error(self, reply: Reply) -> None:
        error = reply.task.exception()
        if isinstance(error, anthropic.APITimeoutError):
            code = "claude_timeout"
        elif isinstance(error, anthropic.APIError):
            code = "claude_failed"
        elif "heard" not in reply.times:
            code = "transcribe_failed"
        else:
            code = "speech_failed"
        self.error(code, f"Dropping the reply, {error!r}")

    def on_speaker_drained(self) -> None:
        """Called by the speaker when the speaker has played every chunk."""
        self._drained_at = asyncio.get_running_loop().time()
        self._drained.set()

    def _piece_start(self, reply: Reply, piece: str) -> None:
        self._spoken.append(piece)
        # Every chunk of the piece before has reached the speaker.
        if reply.piece_seq is not None:
            self._piece_fragment_write(reply.piece_seq)
        reply.piece_seq = self.said_publish("agent", piece)
        if reply.said_seq is None:
            reply.said_seq = reply.piece_seq

    def keys_press(self, keys: str, by: str) -> int:
        """Press `keys` for a supervisor, `by`, tell the agent about the keys
        with the next turn, and return the `seq` of the `keys` event."""
        self.notice(f"{_SUPERVISORS[by].capitalize()} pressed the keys "
                    f"{keys} for you.")
        return self._keys_send(keys, by)

    def _hold_change(self, change: HoldChange) -> None:
        # Claude receives `HOLD_NOTICE` at the start of a hold. At the end of a
        # hold, the next turn reaches Claude as an ordinary turn, so the end
        # of a hold sends no notice.
        if change is HoldChange.STARTED:
            self.notice(HOLD_NOTICE)
        self._events.publish("hold", state=change.value)

    def _reply_keys_press(self, reply: Reply) -> None:
        # The result of the keys_press tool call tells the agent that the
        # keys went out, as an act of the agent, not as guidance.
        self._keys_send(reply.keys, "agent")
        reply.is_keys_pressed = True
        reply.times.setdefault("keys", asyncio.get_running_loop().time())

    def _keys_send(self, keys: str, by: str) -> int:
        self.speaker.keys_press(keys)
        return self._events.publish("keys", by=by, keys=keys)

    def said_publish(self, by: str, text: str) -> int:
        """Publish a `said` event, with the path of the recording of the
        event when the call keeps recordings, and return the `seq`.

        Write the recording with `fragment_write`.
        """
        # `publish` runs without a pause, so the next `seq` is the `seq` of
        # this event.
        path = self.recordings.fragment_path(self._events.seq + 1)
        return self._events.publish("said", by=by, text=text,
                                    audio_path=None if path is None
                                    else str(path))

    def fragment_write(self, seq: int, audio: np.ndarray, rate: int) -> None:
        """Write the recording of the `said` event `seq`, when the call keeps
        recordings."""
        path = self.recordings.fragment_path(seq)
        if path is not None:
            self.recordings.write(path, audio, rate)

    def _piece_fragment_write(self, said_seq: int) -> None:
        self.fragment_write(said_seq,
                            self.recordings.agent.piece_audio(said_seq),
                            SPEAKING_RATE)

    def _finish(self, reply: Reply, interrupted: bool) -> None:
        # The last piece has played, or the other person cut the piece off.
        if reply.piece_seq is not None:
            self._piece_fragment_write(reply.piece_seq)
        said = " ".join(self._spoken)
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
                 "content": self._tool_result_text(reply, tool_use["name"])}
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

    @staticmethod
    def _tool_result_text(reply: Reply, name: str) -> str:
        match name:
            case "keys_press":
                return f"Pressed the keys {reply.keys}." \
                    if reply.is_keys_pressed else "The keys were not pressed."
            case "silence":
                return "You stayed silent."
            case "call_end":
                return "The call is ending."
            case _:
                return "Your supervisors have the request."

    def _latency_publish(self, reply: Reply, is_final: bool) -> None:
        """Publish the `latency` event of the reply at most once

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
        # `latency` event.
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

        self._events.publish("latency", said_seq=reply.said_seq,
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
        reply = self._playing
        is_finished = reply.task.done()
        cut = self.recordings.agent.interrupt(
            asyncio.get_running_loop().time())
        self.speaker.clear()
        self._playback.cancel()
        reply.task.cancel()
        if cut is not None:
            said_seq, played_ms = cut
            self._events.publish("interrupt", said_seq=said_seq,
                                 played_ms=played_ms)
        # A menu talks over the agent, and the keys are the answer that the
        # menu waits for, so the keys of a finished reply still go out. The
        # keys go out after the speech is cleared, which would clear keys
        # that a line plays as tones.
        if reply.keys is not None and is_finished:
            self._reply_keys_press(reply)
        self._finish(reply, interrupted=True)
        # The interruption is speech, and the turn starts with the preroll.
        preroll = list(self._preroll)
        self._turn_reset()
        self._frames = preroll
        self._pause_detector.push(1.0)

    def instruct(self, text: str, by: str) -> None:
        """Add guidance that the agent follows in the next reply.

        `by` is the party that sent the guidance: "user" or "claude".
        """
        self._instructions.append(f"From {_SUPERVISORS[by]}: {text}")

    def stop(self, by: str, code: str, reason: str = "") -> int | None:
        """End the call, publish who ended the call and why, and return the
        `seq` of the `stop` event, or None if the call had already ended."""
        if self._state is CallState.ENDED:
            return None
        self.debug("speaker_underflows", count=self.speaker.underflows)
        seq = self._events.publish("stop", by=by, code=code, reason=reason)
        self._reply_drop()
        if self._playing is not None:
            self.speaker.clear()
            if self._playback is not None:
                self._playback.cancel()
            self._playing.task.cancel()
        self._state_set(CallState.ENDED)
        return seq
