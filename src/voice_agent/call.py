"""One call: the line to the other person, the agent, and the record of both.

A `Call` owns everything that belongs to one call and nothing that calls
share. `CallResources` holds what calls share, and the owner of the calls
makes one `CallResources` for every call. A call runs in three steps:

1. `async with call:` opens the log, publishes the `call` event, makes the
   conversation, and opens the line. A line that cannot open raises before
   the call starts.
2. `await call.run()` runs the call until the agent or the other person
   hangs up.
3. Leaving the `async with` block hangs up a call that is still running,
   saves the recordings when the call saves audio, and closes the line and
   the log.
"""

import asyncio
import contextlib
import dataclasses
import functools
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import LevelMeter
from .brief import CallBrief
from .conversation import DEFAULT_MODEL, MODELS, CallState, Conversation
from .events import EventBus
from .keypad import KEYS
from .config import SipSettings
from .line import AbstractLine, LineContext, LineFailure, line_create
from .operator_audio import OperatorAudio, duplex_create
from .paths import call_log_path
from .recordings import CallRecordings
from .settings import (AudioSettings, CallSettings, ErrorCode, RequestError,
                       audio_settings_update, brief_update, fields_check)
from .speech import HEARING_RATE, SPEAKING_RATE, SpeechEngine
from .tools import KEYS_MAX, keys_check


def _local_audio_free(_call: "Call", _modes: tuple[str, str]) -> None:
    """Allow the audio of this computer: a call outside a registry has no
    other call to share the audio with."""


@dataclass(frozen=True)
class CallResources:
    """What every call shares.

    `calls_path` is the folder that holds the log and recordings of each
    call.
    """

    speech: SpeechEngine
    client: object
    calls_path: Path
    sip: SipSettings | None = None
    # A name in `MODELS`.
    model: str = DEFAULT_MODEL


@dataclass
class CallStart:
    """What a `start` command asked for.

    `to` is the URI of the other person, whose scheme picks the line. `by` is
    the party that started the call. `assist` can change `brief` and
    `settings` during the call.
    """

    to: str
    brief: CallBrief
    settings: CallSettings
    by: str


class Call:
    """One call, from opening the line to saving the recordings.

    `call_id` names the folder of the call, which holds the log and the
    recordings, as `paths.py` lays out. With `audio.save` in the settings,
    the call records each `said` event, and saves both sides of the whole
    call when the call ends.
    """

    def __init__(self, call_id: str, start: CallStart,
                 resources: CallResources) -> None:
        self.call_id = call_id
        self.start = start
        self._resources = resources
        self.events = EventBus(call_log_path(resources.calls_path, call_id))

        self.meter = LevelMeter()
        # Set once the call has saved the recordings and closed the log.
        self.closed = asyncio.Event()
        self.conversation: Conversation = None
        self.line: AbstractLine = None
        self._answer: asyncio.Task | None = None
        self._audio_task: asyncio.Task | None = None
        self._operator: OperatorAudio | None = None
        self._operator_stack = contextlib.AsyncExitStack()
        # The registry of the daemon replaces the check with one that refuses
        # the audio of this computer while another call holds the audio.
        self.local_audio_check: Callable[[Call, tuple[str, str]], None] = \
            _local_audio_free
        self._stack = contextlib.AsyncExitStack()
        self._recordings = CallRecordings(self.events.log_path.parent,
                                          self.start.settings)

    async def __aenter__(self) -> "Call":
        self._stack.enter_context(self.events)
        try:
            start = self.start
            self.events.publish(
                "call.started", by=start.by, to=start.to,
                brief=dataclasses.asdict(start.brief),
                audio=dataclasses.asdict(start.settings.audio),
                debug=start.settings.debug)
            self.conversation = Conversation(
                self._resources.speech, functools.partial(
                    self._resources.client.beta.messages.stream,
                    **MODELS[self._resources.model]),
                start.brief, self.events, start.settings)
            self.conversation.recordings = self._recordings
            self.conversation.on_assist_request = self._assist_request
            self.line = line_create(start.to, LineContext(
                self.conversation.on_speaker_drained, self.meter,
                self._resources.speech, self.events, start.settings.audio,
                start.settings.audio.save, start.to, self._resources.sip))
            await self._stack.enter_async_context(self.line)
            self.meter.on_change = self._levels_publish
        except BaseException:
            await self._stack.aclose()
            raise
        self.conversation.speaker = _CallSpeaker(self)
        return self

    async def __aexit__(self, *exc) -> None:
        try:
            await self._operator_stack.aclose()
            if self.conversation.state is not CallState.ENDED:
                self.conversation.stop("daemon", "daemon.shutdown")
            if self._recordings.is_kept:
                self._recording_save()
            await self._recordings.wait()
        finally:
            await self._stack.aclose()
            self.closed.set()

    async def run(self) -> None:
        """Run the call until the agent or the other person hangs up.

        A line that rings is `ringing` until the other person answers. A
        call that never connects stops with the code of the failure, and a
        `stop` while the line rings cancels the ringing.
        """
        if self.line.rings:
            self.events.publish("call.state", state="ringing")
            self._answer = asyncio.create_task(self.line.answer_wait())
            try:
                await self._answer
            except LineFailure as failure:
                self.conversation.stop(failure.by, failure.code, str(failure))
                return
            except asyncio.CancelledError:
                if self.is_ended:
                    # A stop while the line rang: the call is over.
                    return
                raise
        agent = asyncio.create_task(self.conversation.run(self._frames()))
        other = asyncio.create_task(self.line.hang_up_wait())
        try:
            done, _ = await asyncio.wait({agent, other},
                                         return_when=asyncio.FIRST_COMPLETED)
            if other in done:
                self.conversation.stop("other", "call.hung_up")
                # The agent sees the end of the call at the next frame, and
                # no frame arrives once the other person has hung up.
                agent.cancel()
                await asyncio.wait({agent})
            else:
                await agent
        finally:
            agent.cancel()
            other.cancel()

    async def _frames(self) -> AsyncIterator[np.ndarray]:
        """Yield the frames of the other person, which the user also hears
        while the user listens in."""
        async for frame in self.line.frames():
            if self._operator is not None:
                self._operator.other_hear(frame)
            yield frame

    async def _operator_update(self, audio: AudioSettings) -> None:
        """Join the user to the call, or part the user from the call, as the
        modes now need."""
        is_needed = "user" in audio.input_mode or "user" in audio.output_mode
        if is_needed and self._operator is None:
            self._operator = await self._operator_stack.enter_async_context(
                OperatorAudio(self.line, self._resources.speech, audio,
                              duplex_create(audio), self._user_said))
            # A gain that changed while the modes waited is newer than the
            # gain of `audio`.
            self._operator.gain_set(self.start.settings.audio.headset_gain_db)
        elif is_needed:
            self._operator.audio = audio
        elif self._operator is not None:
            self._operator = None
            await self._operator_stack.aclose()

    def _user_said(self, text: str, audio: np.ndarray) -> None:
        seq = self.conversation.said_publish("user", text)
        self.conversation.fragment_write(seq, audio, HEARING_RATE)
        self.conversation.notice(f"The user said to the other person: {text}")

    def _levels_publish(self) -> None:
        # Each audio block reports the peaks of the block. Every subscriber
        # combines the peaks at the resolution and rate that the subscriber
        # asked for, so the peaks go out unchanged.
        from_line_peak, to_line_peak = self.meter.read()
        self.events.publish_transient(
            "audio.levels", from_line=round(from_line_peak, 4),
            to_line=round(to_line_peak, 4),
            is_speech=self.conversation.is_speech)

    def assist(self, by: str, request: dict) -> int:
        """Apply an `assist` command, and return the `seq` of the `assist`
        event.

        `request` holds the fields of the command after `call_id`. Every
        field is checked before any change, so a refused command changes
        nothing.
        """
        fields_check(request, ("assist_id", "text", "brief", "audio",
                               "debug", "keys"))
        assist_id = request.get("assist_id")
        text = request.get("text")
        keys = request.get("keys")
        if not any(request.get(name) is not None
                   for name in ("text", "brief", "audio", "debug", "keys")):
            raise RequestError("assist needs text, brief, audio, debug, or "
                               "keys")
        if keys is not None and not keys_check(keys):
            raise RequestError(f"keys must be 1 to {KEYS_MAX} of "
                               f"{KEYS}")
        if assist_id is not None:
            self._assist_id_check(assist_id)
        if text is not None and not isinstance(text, str):
            raise RequestError("text has the wrong type")
        if text == "":
            raise RequestError("text must not be empty")
        brief = brief_update(self.start.brief, request["brief"]) \
            if request.get("brief") is not None else None
        audio = audio_settings_update(self.start.settings.audio,
                                      request["audio"], is_running=True) \
            if request.get("audio") is not None else None
        debug = request.get("debug")
        if debug is not None and not isinstance(debug, bool):
            raise RequestError("debug has the wrong type")

        seq = self.events.publish(
            "assist.action", by=by, assist_id=assist_id, text=text,
            brief=request.get("brief"), audio=request.get("audio"),
            debug=debug, keys=keys)
        if brief is not None:
            self.start.brief = brief
            self.conversation.brief = brief
        if text:
            self.conversation.instruct(text, by)
        if keys is not None:
            self.conversation.keys_press(keys, by, seq)
        # The agent waits for the answer to an assist request, so the answer
        # gets a reply at once, after any change of the audio modes.
        want_reply = bool(text) and assist_id is not None
        if audio is not None:
            self._audio_set(audio, by, seq, want_reply)
        elif want_reply:
            self.conversation.reply_request()
        if debug is not None:
            self.conversation.debug_set(debug)
        return seq

    def _assist_id_check(self, assist_id) -> None:
        """Refuse an answer to an assist request that does not exist, or that
        has an answer already."""
        if not any(event["type"] == "assist.request"
                   and event["assist_id"] == assist_id
                   for event in self.events.backlog):
            raise RequestError(f'unknown assist "{assist_id}"',
                               ErrorCode.UNKNOWN_ASSIST)
        if any(event["type"] == "assist.action"
               and event["assist_id"] == assist_id
               for event in self.events.backlog):
            raise RequestError(f'assist "{assist_id}" is already answered',
                               ErrorCode.UNKNOWN_ASSIST)

    def _assist_request(self, request: dict) -> None:
        """Number and publish an assist request of the agent, and bring the
        user onto the call for `listen_in` and `take_over`.

        A request that needs the audio of this computer while another call
        holds the audio fails, and the agent learns why.
        """
        modes = {"listen_in": ("agent+user", "agent"),
                 "take_over": ("agent+user", "user")}.get(request["mode"])
        if modes is not None:
            try:
                self.local_audio_check(self, modes)
            except RequestError as error:
                self.conversation.notice(
                    f"Your request for help in mode {request['mode']} "
                    f"failed: {error}. Ask in mode text instead.")
                return
        assist_id = 1 + sum(event["type"] == "assist.request"
                            for event in self.events.backlog)
        self.events.publish("assist.request", assist_id=assist_id,
                            **request)
        self.conversation.notice(
            f"You asked for help, as assist request {assist_id}, in mode "
            f"{request['mode']}: {request['reason']}")
        if modes is not None:
            self._audio_set(dataclasses.replace(
                self.start.settings.audio, input_mode=modes[0],
                output_mode=modes[1]), "agent", None)

    def _audio_set(self, audio: AudioSettings, by: str,
                   assist_seq: int | None, want_reply: bool = False) -> None:
        before = self.start.settings.audio
        self.start.settings.audio = audio
        # Because only a change of mode waits for the sentence that plays, a
        # change of the headset gain takes effect at once, even beside a
        # change of mode.
        is_gain_changed = audio.headset_gain_db != before.headset_gain_db
        if is_gain_changed and self._operator is not None:
            self._operator.gain_set(audio.headset_gain_db)
        if (audio.input_mode, audio.output_mode) == (before.input_mode,
                                                     before.output_mode):
            # A change of mode that still waits publishes the `audio.modify`
            # event, with the settings in force by then.
            is_mode_pending = self._audio_task is not None \
                and not self._audio_task.done()
            is_changed = _audio_event(audio) != _audio_event(before)
            if is_changed and not is_mode_pending:
                self.events.publish("audio.modify", by=by,
                                    assist_seq=assist_seq,
                                    audio=_audio_event(audio))
            if want_reply:
                self.conversation.reply_request()
            return
        # A newer change replaces a change that has not taken effect yet.
        if self._audio_task is not None and not self._audio_task.done():
            self._audio_task.cancel()
        self._audio_task = asyncio.create_task(
            self._audio_apply(before, audio, by, assist_seq, want_reply))

    async def _audio_apply(self, before: AudioSettings, audio: AudioSettings,
                           by: str, assist_seq: int | None,
                           want_reply: bool) -> None:
        # The settings already stop the next sentence of a muted agent, so
        # the change takes effect when the sentence that plays has finished.
        if not audio.is_agent_speaking:
            await self.conversation.playback_wait()
        await self._operator_update(audio)
        self.events.publish("audio.modify", by=by, assist_seq=assist_seq,
                            audio=_audio_event(self.start.settings.audio))
        self.conversation.state_refresh()
        message = mode_message(before, audio)
        if message is not None:
            self.conversation.notice(message)
        # The agent that gets the call back speaks first, because the other
        # person may be waiting for the agent.
        is_handed_back = audio.is_agent_speaking \
            and not before.is_agent_speaking
        if want_reply or is_handed_back:
            self.conversation.reply_request()

    @property
    def operator(self) -> OperatorAudio | None:
        """The audio of the user while the user takes part in the call, or
        None."""
        return self._operator

    @property
    def is_ended(self) -> bool:
        """Whether the call has published `state` `ended`."""
        return self.conversation.state is CallState.ENDED

    @property
    def is_local_audio_used(self) -> bool:
        """Whether the call uses the audio of this computer."""
        audio = self.start.settings.audio
        return self.start.to.startswith("local:") \
            or "user" in audio.input_mode or "user" in audio.output_mode

    def stop(self, by: str, code: str, reason: str = "") -> int | None:
        """End the call, and return the `seq` of the `stop` event, or None
        if the call had already ended."""
        seq = self.conversation.stop(by, code, reason)
        if self._answer is not None and not self._answer.done():
            self._answer.cancel()
        return seq

    def _recording_save(self) -> None:
        """Save both sides of the whole call in the folder of the call.

        The agent's audio goes in `agent.flac`, and the pieces of the audio
        in `agent.json`. The audio of the other person, as the speech
        detector received the audio, goes in `them.flac`. A line that codes
        the agent's audio on the way out, such as SIP, also gives
        `line.flac`, the audio exactly as the line sent the audio.
        """
        recordings = self._recordings
        recording = recordings.agent
        heard = self.line.heard
        recordings.write(recordings.whole_path("agent"), recording.audio(),
                         SPEAKING_RATE)
        pieces_path = recordings.folder / "agent.json"
        pieces_path.write_text(json.dumps(recording.pieces(), indent=1))
        pieces_path.chmod(0o600)
        recordings.write(recordings.whole_path("them"),
                         np.concatenate(heard) if heard
                         else np.zeros(0, dtype=np.float32), HEARING_RATE)
        sent = self.line.sent
        if sent is not None:
            rate, chunks = sent
            recordings.write(recordings.whole_path("line"),
                             np.concatenate(chunks) if chunks
                             else np.zeros(0, dtype=np.float32), rate)


def _audio_event(audio: AudioSettings) -> dict:
    """Return the `audio` field of an `audio.modify` event: the settings
    that can change during a call."""
    return {"input_mode": audio.input_mode, "output_mode": audio.output_mode,
            "headset_gain_db": audio.headset_gain_db,
            "mute_while_speaking": audio.mute_while_speaking,
            "save": audio.save}


class _CallSpeaker:
    """The speaker of the agent: the line, and the headset of the user while
    the user listens in, so that the user hears the agent too."""

    def __init__(self, call: "Call") -> None:
        self._call = call

    @property
    def is_playing(self) -> bool:
        """Whether speech is queued for the other person."""
        return self._call.line.is_playing

    @property
    def underflows(self) -> int:
        """How often the line ran out of speech in the middle of speech."""
        return self._call.line.underflows

    def write(self, chunk: np.ndarray) -> None:
        """Queue speech of the agent for the line and the user."""
        self._call.line.write(chunk)
        if self._call.operator is not None:
            self._call.operator.agent_hear(chunk)

    def clear(self) -> None:
        """Drop the queued speech of the agent."""
        self._call.line.clear()
        if self._call.operator is not None:
            self._call.operator.agent_clear()

    def keys_press(self, keys: str) -> None:
        """Press keys on the keypad of the line."""
        self._call.line.keys_press(keys)


def mode_message(before: AudioSettings, after: AudioSettings) -> str | None:
    """Return what the daemon tells the agent about a change of the audio
    modes, or None for a change that the agent need not know about."""
    if not after.is_agent_speaking:
        if after.output_mode == "none":
            return ("The call is paused. You are muted, and nobody speaks to "
                    "the other person. Keep following the call, and do not "
                    "reply until the call resumes.")
        return ("The user has taken over the call. You are muted, and the "
                "other person hears only the user. Keep following the call, "
                "and do not reply until the call is handed back to you.")
    if not before.is_agent_speaking:
        return ("The call is yours again. Carry on from where the "
                "conversation stands now.")
    if "user" in after.input_mode and "user" not in before.input_mode:
        return "The user is now listening to the call. Carry on."
    if "user" in after.output_mode:
        return ("The user can now speak on the call with you. Leave room "
                "for the user.")
    return None
