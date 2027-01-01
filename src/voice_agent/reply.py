"""A reply of the agent: from the pause that starts the reply, through
Claude and the voice, to the chunks of speech that the playback plays.

`Conversation` starts a `Reply` at each pause, and plays the reply only once
the turn really ends.
"""

import asyncio
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import resample_poly

from .chunker import SpeechChunker, pause_after
from .music import HoldTracker, is_music
from .private_fact import PrivatePiece
from .pronunciation import pronunciation_fix
from .pcm import HEARING_RATE, SPEAKING_RATE
from .tools import (ASSIST_MODES, CALL_END_CODES, KEYS_MAX, is_menu_tool,
                    keys_check)

# The user message of a prompted reply, which answers no turn of the other
# person.
NOTHING_SAID = "(The other person has said nothing since your last reply.)"

# Orpheus delivers the second chunk of a piece up to about 100 ms after the
# first chunk would finish playing. After an opener, this much extra silence
# before the first chunk covers that lateness, with a margin for a busy GPU.
OPENER_GUARD_MS = 150

# How often the voice says a private fact before the last try plays anyway.
_FACT_ATTEMPTS = 4
_RATE_STEP = math.gcd(HEARING_RATE, SPEAKING_RATE)

# The end of a reply that the other person cut off, in the history that
# Claude reads, so that Claude knows the other person did not hear the rest.
CUT_MARK = " ..."

# A reply cut off before the first word, in the history that Claude reads.
# The API refuses an assistant turn without content.
NOTHING_SPOKEN = CUT_MARK.strip()


async def _single(chunk: np.ndarray) -> AsyncIterator[np.ndarray]:
    yield chunk


@dataclass
class ReplySends:
    """What a reply sends besides words: keys and private facts."""

    # The keys that the agent presses after the words of the reply, in order,
    # each with the private fact that the keys enter, or None. A menu can ask
    # for a fact and then a key, such as the pound key.
    keys: list[tuple[str, str | None]] = field(default_factory=list)
    # The result of the keys_press call, for the history.
    keys_result: str = "The keys were not pressed."
    # The piece that says each private fact, by the ID of the fact_send call,
    # and why a fact_send call failed.
    fact_pieces: dict[str, PrivatePiece] = field(default_factory=dict)
    fact_errors: dict[str, str] = field(default_factory=dict)


class Reply:
    """A reply that starts at a pause, and plays only once the turn ends.

    `frames` is the turn of the other person. The reply puts `(piece, chunk)`
    pairs on `chunks` as the speech model renders each chunk, then `None` when
    the reply ends or fails.

    A prompted reply answers no turn of the other person. The reply gets no
    audio, and `heard` holds `NOTHING_SAID`, the user message that the API
    needs before the instructions.
    """

    def __init__(self, conversation: "Conversation",
                 frames: list[np.ndarray] | None, instructions: list[str],
                 hold: HoldTracker | None = None,
                 is_menu: bool = False) -> None:
        self._conversation = conversation
        self._hold = hold
        self._loop = asyncio.get_running_loop()
        self.instructions = instructions
        # The turn of the other person, for the recording of the turn.
        self._frames = frames
        self.audio = None if frames is None else np.concatenate(frames)
        self.times = {"pause": self._loop.time()}
        self.turn_probability: float | None = None
        self.heard: str | None = NOTHING_SAID if self.is_prompted else None
        self.text = ""
        self.call_end: tuple[str, str] | None = None
        # The tool calls of the reply, as `tool_use` blocks for the history.
        self.tool_uses: list[dict] = []
        self.assist_requests: list[dict] = []
        self.sends = ReplySends()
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
        self.task = asyncio.create_task(self._run(self.audio, is_menu))

    @property
    def is_prompted(self) -> bool:
        """A prompted reply answers no turn of the other person."""
        return self.audio is None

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
                self.heard = self._private_hide(
                    await conversation.speech.transcribe(audio))
            self._mark("heard")
            if not self.heard:
                conversation.debug("recognition.heard_nothing", audio_ms=round(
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
                    await self._facts_speak()
                case "refusal":
                    conversation.error(
                        "claude.refusal",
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
        calls a tool for a menu says nothing.
        """
        conversation = self._conversation
        chunker = SpeechChunker(openers=conversation.speech.opener_words)
        held: list[str] = []
        async with conversation.claude_stream(
                max_tokens=1024,
                **conversation.request_for(self.heard,
                                           self.instructions)) as stream:
            async for text in stream.text_stream:
                self._mark("first_word")
                if not await self._heard_confirm():
                    return None
                conversation.debug("claude.text", text=text,
                                   at_ms=self._elapsed())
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
                           and is_menu_tool({"name": block.name,
                                             "input": block.input})
                           for block in message.content):
            if self.text:
                conversation.debug("menu.text_dropped", text=self.text)
            pieces = []
        for piece in pieces:
            await self._speak(piece)
        return message

    def _private_hide(self, heard: str) -> str:
        """Return the words of the turn with a label in place of each private
        fact. A turn with a private fact leaves silence in the recordings."""
        conversation = self._conversation
        masked = conversation.facts.mask(heard)
        if masked != heard:
            self.audio = np.zeros_like(self.audio)
            conversation.speaker.heard_erase(self._frames)
        return masked

    async def _music_check(self, window: np.ndarray) -> bool:
        conversation = self._conversation
        music, speech = await conversation.speech.music_score(window)
        conversation.debug_publish("debug.music",
                                   is_music=is_music(music, speech),
                                   is_music_prob=round(music, 2),
                                   is_speech_prob=round(speech, 2))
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
                self._conversation.music_drop(self.heard, self.audio)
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
            self._conversation.debug("claude.tool", name=block.name,
                                     input=fields, at_ms=self._elapsed())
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
                        self.sends.keys.append((keys, None))
                    else:
                        self.sends.keys_result = (
                            f"The keys {keys} were not pressed: press at "
                            f"most {KEYS_MAX} keys at a time, each a digit, "
                            "*, #, or A to D.")
                case "fact_send":
                    self._fact_send(block.id, fields)
                case "assist_request":
                    mode = fields.get("mode")
                    needed = fields.get("needed")
                    timeout_s = fields.get("timeout_s")
                    self.assist_requests.append({
                        "mode": mode if mode in ASSIST_MODES else "text",
                        "reason": reason,
                        "needed": [item for item in needed
                                   if isinstance(item, str)]
                        if isinstance(needed, list) else [],
                        "timeout_s": timeout_s
                        if isinstance(timeout_s, int) and timeout_s > 0
                        and mode != "listen_in"
                        else None})

    def _fact_send(self, tool_id: str, fields: dict) -> None:
        facts = self._conversation.facts
        name = fields.get("name")
        if name not in self._conversation.brief.private_fact:
            self.sends.fact_errors[tool_id] = f"You have no private fact {name}."
        elif fields.get("by") != "keys":
            self.sends.fact_pieces[tool_id] = PrivatePiece(f"[{name}]")
        elif (keys := facts.keys(name)) is None:
            self.sends.fact_errors[tool_id] = (
                f"{name} was not sent, because the fact is not a number that "
                "a keypad can enter.")
        else:
            self.sends.keys.append((keys, name))

    async def _facts_speak(self) -> None:
        """Render the value of each private fact, behind the words of the
        reply.

        The voice sometimes says a wrong digit. Speech recognition checks each
        value before the value plays, and the voice says a wrong value again.
        """
        speech = self._conversation.speech
        facts = self._conversation.facts
        for piece in self.sends.fact_pieces.values():
            # The label is the name of the fact in square brackets.
            name = piece[1:-1]
            for attempt in range(1, _FACT_ATTEMPTS + 1):
                audio = await speech.speak(
                    pronunciation_fix(facts.spoken(name)))
                heard = await speech.transcribe(resample_poly(
                    audio, HEARING_RATE // _RATE_STEP,
                    SPEAKING_RATE // _RATE_STEP).astype(np.float32))
                is_right = facts.is_said(name, heard)
                self._conversation.debug("voice.fact_check", name=name,
                                         attempt=attempt, is_right=is_right)
                if is_right:
                    break
            await self._speak(piece, audio)

    def _elapsed(self) -> int:
        return round((self._loop.time() - self.times["pause"]) * 1000)

    async def _speak(self, piece: str,
                     audio: np.ndarray | None = None) -> None:
        """Render `piece`, or play the `audio` that `piece` stands for."""
        speech = self._conversation.speech
        self._conversation.debug("voice.piece_start", text=piece,
                                 at_ms=self._elapsed())
        # The pause goes before a piece, not after the piece, so that the last
        # piece of a reply ends without a silence that delays listening.
        opener = speech.opener_audio(piece) if audio is None else audio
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

    def turn(self, said: str, spoken: list[str],
             is_cut: bool) -> tuple[list[dict], list[dict]]:
        """Return the assistant turn of the reply for the history, and the
        results of the tool calls of the turn.

        `said` is the text that the other person heard, without the private
        facts. `spoken` holds the pieces that played, with the private facts.
        When `is_cut` is true, `CUT_MARK` follows `said`. A turn without words
        and without tool calls holds `NOTHING_SPOKEN`.

        The turn holds the tool calls as `tool_use` blocks. If the history
        described a silence or a key press as text, Claude would copy the
        description into a later reply, and the agent would speak the
        description.
        """
        content = []
        if said:
            content.append({"type": "text",
                            "text": said + (CUT_MARK if is_cut else "")})
        content += self.tool_uses
        if not content:
            content.append({"type": "text", "text": NOTHING_SPOKEN})
        return content, [
            {"type": "tool_result", "tool_use_id": tool_use["id"],
             "content": self._tool_result(tool_use, spoken, is_cut)}
            for tool_use in self.tool_uses]

    def _tool_result(self, tool_use: dict, spoken: list[str],
                     is_cut: bool) -> str:
        match tool_use["name"]:
            case "fact_send":
                return self._fact_result(tool_use, spoken, is_cut)
            case "keys_press":
                return self.sends.keys_result
            case "silence":
                return "You stayed silent."
            case "call_end":
                return "The call is ending."
            case _:
                return "Your supervisors have the request."

    def _fact_result(self, tool_use: dict, spoken: list[str],
                     is_cut: bool) -> str:
        """Return what became of a fact_send call."""
        error = self.sends.fact_errors.get(tool_use["id"])
        if error is not None:
            return error
        name = tool_use["input"]["name"]
        piece = self.sends.fact_pieces.get(tool_use["id"])
        if piece is None:
            return f"{name} went in on the keypad." if "keys" in self.times \
                else f"{name} was not sent."
        if not any(played is piece for played in spoken):
            return f"The other person did not hear {name}."
        if is_cut and spoken[-1] is piece:
            return (f"The other person cut in while the voice said {name}, "
                    "and may have missed a part.")
        return f"The other person heard {name}."

    def latency_take(self, speech_end: float, is_final: bool) -> dict | None:
        """Return the fields of the `reply.latency` event, or None when the
        caller has no event to publish.

        The function returns the fields at most once for each reply. A
        prompted reply, and a reply that never asked Claude, always get None.

        `speech_end` is the time when the other person stopped speaking. The
        playback passes `is_final` false for each chunk that plays, and gets
        None until the reply marks `first_audio`. The playback passes
        `is_final` true at the end of the reply, for a reply that never marks
        `first_audio`: stored openers alone, keys alone, or silence.

        The keys go out after the words. In a reply that marks `first_audio`,
        the `keys` step is None, because the function returns the fields
        before the keys go out.
        """
        times = self.times
        # The latency of a reply counts from the end of a turn, and a
        # prompted reply answers no turn. A reply that never asked Claude,
        # such as the reply to a turn of hold music, has no `ask` time and no
        # `reply.latency` event.
        if "published" in times or "ask" not in times or self.is_prompted:
            return None
        if not is_final and "first_audio" not in times:
            return None
        self._mark("published")

        def step_ms(start: str | None, end: str) -> int | None:
            if end not in times or (start is not None and start not in times):
                return None
            began = speech_end if start is None else times[start]
            return round((times[end] - began) * 1000)

        # Because a reply that only presses keys or stays silent has no first
        # word, the `claude` step of the reply ends at `message`, the end of
        # the response from Claude.
        claude_end = "first_word" if "first_word" in times else "message"
        return {"said_seq": self.said_seq,
                "turn_probability": round(self.turn_probability, 2),
                "latency_ms": {
                    "first_sound": step_ms(None, "played"),
                    "turn": step_ms("pause", "turn"),
                    "transcribe": step_ms("turn", "heard"),
                    "wait": step_ms("heard", "ask"),
                    "claude": step_ms("ask", claude_end),
                    "speech": step_ms("first_word", "first_audio"),
                    "keys": step_ms(None, "keys")}}
