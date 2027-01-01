"""One call: the line to the other person, the agent, and the record of both.

A `Call` owns everything that belongs to one call and nothing that calls
share. `CallResources` holds what calls share, and the owner of the calls
makes one `CallResources` for every call. A call runs in three steps:

1. `async with call:` opens the log, publishes the `call.started` event, makes the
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
from collections.abc import AsyncIterator, Hashable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio_session import AudioSession
from .brief import CallBrief
from .conversation import DEFAULT_MODEL, MODELS, CallState, Conversation
from .events import EventBus
from .limits import CallLimits
from .line import (AbstractLine, LineContext, LineFailure, LocalLine,
                   line_create)
from .meter import LevelMeter
from .operator_audio import OperatorAudio
from .paths import call_log_path
from .pjsip_endpoint import PjsipEndpoint
from .private_fact import PrivateFacts
from .recordings import CallRecordings
from .settings import (AudioSettings, CallSettings, ErrorCode, RequestError,
                       brief_update)
from .pcm import HEARING_RATE, SPEAKING_RATE
from .speech import SpeechEngine
from .summary import call_summary


@dataclass(frozen=True)
class CallResources:
    """What every call shares.

    `calls_path` is the folder that holds the log and recordings of each
    call.
    """

    speech: SpeechEngine
    client: object
    calls_path: Path
    sip: PjsipEndpoint | None = None
    # A name in `MODELS`.
    model: str = DEFAULT_MODEL


@dataclass
class CallStart:
    """What a `call.start` request asked for.

    `to` is the URI of the other person, whose scheme picks the line. `by` is
    the party that started the call. `assist` can change `brief` and
    `settings` during the call. `facts` holds the values of the private facts
    that `brief` names.
    """

    to: str
    brief: CallBrief
    settings: CallSettings
    by: str
    facts: PrivateFacts = field(default_factory=PrivateFacts)


class Call:
    """One call, from opening the line to saving the recordings.

    `call_id` names the folder of the call, which holds the log and the
    recordings, as `paths.py` lays out. With `audio.save` in the settings,
    the call records each `line.said` event, and saves both sides of the whole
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
        self._agent: asyncio.Task | None = None
        self._audio_task: asyncio.Task | None = None
        # The timers of the assist requests that have a time limit.
        self._assist_timers: list[asyncio.TimerHandle] = []
        self._limits = CallLimits()
        self.operator = OperatorAudio(resources.speech, self._user_speak,
                                      self._user_said)
        # The client that has taken the call over, and the client that is
        # the other person of a `local:` call. A client is the connection of
        # the client.
        self._talker: Hashable | None = None
        self._callee: Hashable | None = None
        # The modes that have taken effect. The modes of the settings are
        # ahead while a change waits for the sentence that plays.
        self._audio_applied = start.settings.audio
        # Whether the agent replies once the change that waits takes effect.
        self._want_reply = False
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
            self.conversation.facts = start.facts
            self.conversation.recordings = self._recordings
            self.conversation.on_assist_request = self._assist_request
            self.line = line_create(start.to, LineContext(
                self.conversation.on_speaker_drained,
                self.conversation.debug_publish, self.meter,
                self._resources.speech, self.events,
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
            await self.operator.close()
            if self.conversation.state is not CallState.ENDED:
                self.conversation.stop("daemon", "daemon.shutdown")
            if self._recordings.is_kept:
                self._recording_save()
            await self._recordings.wait()
        finally:
            for timer in self._assist_timers:
                timer.cancel()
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
        self._agent = agent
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
            elif not self.is_ended:
                await agent
        finally:
            agent.cancel()
            other.cancel()

    async def _frames(self) -> AsyncIterator[np.ndarray]:
        """Yield the frames of the other person, which every client that
        listens also hears."""
        async for frame in self.line.frames():
            self.operator.other_hear(frame)
            self._limits_check(frame)
            yield frame

    def _limits_check(self, frame: np.ndarray) -> None:
        """End a call that is stuck, and let the agent say goodbye before a
        call gets too long."""
        is_user_talking = self.start.settings.audio.output_mode == "user"
        stop = self._limits.push(frame, is_user_talking)
        if stop is not None:
            self.stop("daemon", stop.code, stop.reason)
        elif not is_user_talking and self._limits.goodbye_take():
            self.conversation.notice(
                "The call is almost at the longest time that a call can last, "
                "and ends in one minute. Say a short goodbye now, say that "
                "someone will call back if the goal is not done, and end the "
                "call.")
            self.conversation.reply_request()

    def _user_speak(self, chunk: np.ndarray) -> None:
        self.line.write(chunk)

    def _user_said(self, text: str, audio: np.ndarray) -> None:
        masked = self.start.facts.mask(text)
        if masked != text:
            text, audio = masked, np.zeros_like(audio)
        self.conversation.said_publish("user", text, audio)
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

    def audio_open(self, client: Hashable) -> None:
        """Start the audio session of a client.

        The client listens in, except on a `local:` call that nobody has
        answered. The first client to open a session on such a call is the
        other person.
        """
        if isinstance(self.line, LocalLine) and self.line.session is None:
            self._callee = client
            self.line.answer()
            return
        if self.audio_session(client) is not None:
            return
        self.operator.session_open(client)
        audio = self.start.settings.audio
        if "user" not in audio.input_mode:
            self._audio_set(dataclasses.replace(
                audio, input_mode="agent+user"), "user", None)

    def audio_session(self, client: Hashable) -> AudioSession | None:
        """Return the audio session of a client on the call, or None."""
        if client is self._callee and isinstance(self.line, LocalLine):
            return self.line.session
        return self.operator.session(client)

    def audio_close(self, client: Hashable, by: str = "user") -> None:
        """End the audio session of a client. When the last client stops
        listening, the input mode goes back to the agent alone."""
        if client is self._callee:
            self._callee = None
            if self.line.session is not None:
                self.line.session.close()
            return
        if self.operator.session_close(client) \
                and not self.operator.is_heard and not self.is_ended:
            self._audio_set(dataclasses.replace(
                self.start.settings.audio, input_mode="agent"), by, None)

    def client_leave(self, client: Hashable) -> None:
        """Part the call from a client whose connection closed.

        The other person would hear silence after the client that has taken
        the call over is gone, and the user muted the agent on purpose, so
        the call ends.
        """
        if client is self._talker:
            self.stop("daemon", "client.lost",
                      "the client that had taken over the call disconnected")
        self.audio_close(client, "daemon")

    def assist(self, by: str, request: dict,
               client: Hashable | None = None,
               fact_values: dict[str, str] | None = None) -> int:
        """Apply a `call.assist` request, and return the `seq` of the
        `assist.action` event.

        `request` holds the parameters after `call_id`, which match the
        schema of `call.assist`. The checks that a schema cannot make run
        before any change, so a refused request changes nothing. `client` is
        the connection of a client that can take the call over, or None for
        a client that cannot, such as Claude. `fact_values` holds the values
        of the private facts that the brief of the request adds.
        """
        assist_id = request.get("assist_id")
        text = request.get("text")
        if text:
            text = self.start.facts.mask(text)
        keys = request.get("keys")
        if not any(request.get(name) is not None
                   for name in ("text", "brief", "audio", "debug", "keys")):
            raise RequestError("assist needs text, brief, audio, debug, or "
                               "keys")
        if assist_id is not None:
            self._assist_id_check(assist_id)
        brief = brief_update(self.start.brief, request["brief"]) \
            if request.get("brief") is not None else None
        audio = self._audio_changed(request["audio"], client) \
            if request.get("audio") is not None else None
        debug = request.get("debug")

        seq = self.events.publish(
            "assist.action", by=by, assist_id=assist_id, text=text,
            brief=request.get("brief"), audio=request.get("audio"),
            debug=debug, keys=keys)
        if brief is not None:
            self.start.facts.update(fact_values or {})
            self.start.brief = brief
            self.conversation.brief = brief
        if text:
            self.conversation.instruct(text, by)
        if keys is not None:
            self.conversation.keys_press(keys, by, seq)
        # Guidance gets a reply at once, after any change of the audio
        # modes: the agent waits for the answer to an assist request, and
        # unprompted guidance, such as keys to press, is for now, not for the
        # next turn of the other person.
        want_reply = bool(text)
        if audio is not None:
            if request["audio"].get("input_mode") == "agent":
                self.operator.sessions_close()
            if request["audio"].get("output_mode") is not None \
                    and not (audio.output_mode == "user" and client is None):
                self._talker = client if audio.output_mode == "user" else None
            self._audio_set(audio, by, seq, want_reply)
        elif want_reply:
            self.conversation.reply_request()
        if debug is not None:
            self.conversation.debug_set(debug)
        return seq

    def _audio_changed(self, changes: dict, client: Hashable | None) \
            -> AudioSettings:
        """Return the audio settings after the `audio` of a `call.assist`
        request.

        Only a client can bring the user onto the call: a client that holds
        the user's microphone takes over, and `audio.open` starts to listen.
        From anyone else, a mode that includes the user asks the clients of
        the user to join, and changes nothing until a client joins.
        """
        changes = dict(changes)
        if changes.get("output_mode") == "user":
            if client is None:
                del changes["output_mode"]
            elif self._talker not in (None, client):
                raise RequestError("another client has taken over the call",
                                   ErrorCode.AUDIO_BUSY)
        if "user" in changes.get("input_mode", "") \
                and not self.operator.is_heard:
            del changes["input_mode"]
        return dataclasses.replace(self.start.settings.audio, **changes)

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
        if any(event["type"] == "assist.timeout"
               and event["assist_id"] == assist_id
               for event in self.events.backlog):
            raise RequestError(f'assist "{assist_id}" has timed out',
                               ErrorCode.UNKNOWN_ASSIST)

    def _assist_request(self, request: dict) -> None:
        """Number and publish an assist request of the agent.

        A request for the user to listen in or take over changes no mode.
        The user decides, and the agent carries on until a client joins.
        """
        assist_id = 1 + sum(event["type"] == "assist.request"
                            for event in self.events.backlog)
        self.events.publish("assist.request", assist_id=assist_id,
                            **request)
        notice = (f"You asked for help, as assist request {assist_id}, in "
                  f"mode {request['mode']}: {request['reason']}")
        if request["mode"] != "text":
            notice += (". The user has not joined the call yet. Carry on with "
                       "the call until guidance tells you that the user has "
                       "joined.")
        self.conversation.notice(notice)
        if request["timeout_s"] is not None:
            self._assist_timers.append(asyncio.get_running_loop().call_later(
                request["timeout_s"], self._assist_expire, assist_id))

    def _assist_expire(self, assist_id: int) -> None:
        """End an assist request that nobody has answered in time, and let
        the agent say so at once."""
        if not any(request["assist_id"] == assist_id for request
                   in call_summary(self.call_id, self.events.backlog)
                   ["assist_open"]):
            return
        self.events.publish("assist.timeout", assist_id=assist_id)
        self.conversation.notice(
            f"Nobody answered assist request {assist_id} in time, and the "
            "request is over. Carry on without the answer.")
        self.conversation.reply_request()

    def _audio_set(self, audio: AudioSettings, by: str,
                   assist_seq: int | None, want_reply: bool = False) -> None:
        before = self.start.settings.audio
        self.start.settings.audio = audio
        if (audio.input_mode, audio.output_mode) == (before.input_mode,
                                                     before.output_mode):
            # A change of mode that still waits publishes the `audio.modify`
            # event, with the settings in force by then.
            is_mode_pending = self._audio_task is not None \
                and not self._audio_task.done()
            if audio != before and not is_mode_pending:
                self.events.publish("audio.modify", by=by,
                                    assist_seq=assist_seq,
                                    audio=dataclasses.asdict(audio))
            if want_reply:
                self.conversation.reply_request()
            return
        # The agent that gets the call back speaks first, because the other
        # person may be waiting for the agent. A newer change can replace
        # the change before the change takes effect, so the call keeps the
        # wish for a reply.
        self._want_reply |= want_reply or (audio.is_agent_speaking
                                           and not before.is_agent_speaking)
        # A newer change replaces a change that has not taken effect yet.
        if self._audio_task is not None and not self._audio_task.done():
            self._audio_task.cancel()
        self._audio_task = asyncio.create_task(
            self._audio_apply(by, assist_seq))

    async def _audio_apply(self, by: str, assist_seq: int | None) -> None:
        # The settings already stop the next sentence of a muted agent. A
        # pause takes effect when the sentence that plays has finished, and a
        # take-over cuts the sentence off.
        audio = self.start.settings.audio
        if not audio.is_agent_speaking:
            await self.conversation.agent_silence(
                want_cut=audio.output_mode == "user")
        if self.is_ended:
            return
        before, audio = self._audio_applied, self.start.settings.audio
        self._audio_applied = audio
        self.operator.talker = self._talker
        self.events.publish("audio.modify", by=by, assist_seq=assist_seq,
                            audio=dataclasses.asdict(audio))
        self.conversation.state_refresh()
        message = mode_message(before, audio)
        if message is not None:
            self.conversation.notice(message)
        if self._want_reply:
            self._want_reply = False
            self.conversation.reply_request()

    @property
    def is_ended(self) -> bool:
        """Whether the call has published `state` `ended`."""
        return self.conversation.state is CallState.ENDED

    def stop(self, by: str, code: str, reason: str = "") -> int | None:
        """End the call, and return the `seq` of the `call.stopped` event, or None
        if the call had already ended."""
        seq = self.conversation.stop(by, code, reason)
        if self._answer is not None and not self._answer.done():
            self._answer.cancel()
        # The agent sees the end of the call at the next frame, and a line
        # whose other side sends no audio has no next frame.
        if self._agent is not None:
            self._agent.cancel()
        return seq

    def _recording_save(self) -> None:
        """Save both sides of the whole call in the folder of the call.

        The agent's audio goes in `agent.flac`, and the pieces of the audio
        in `agent.json`. The audio of the other person, as the speech
        detector received the audio, goes in `them.flac`. A line that codes
        the agent's audio on the way out, such as SIP, also gives
        `line.flac`, the audio as the line sent the audio. Each file holds
        silence in place of a private fact.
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


class _CallSpeaker:
    """The speaker of the agent: the line, and every client that listens, so
    that the user hears the agent too."""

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
        self._call.operator.agent_hear(chunk)

    def clear(self) -> None:
        """Drop the queued speech of the agent."""
        self._call.line.clear()
        self._call.operator.agent_clear()

    def keys_press(self, keys: str) -> None:
        """Press keys on the keypad of the line."""
        self._call.line.keys_press(keys)

    @property
    def is_private(self) -> bool:
        """Whether the recordings leave out what the line plays."""
        return self._call.line.is_private

    def private_set(self, is_private: bool) -> None:
        """Start or stop keeping what the line plays out of the recordings."""
        self._call.line.private_set(is_private)

    def heard_erase(self, frames: list[np.ndarray]) -> None:
        """Take frames of the other person out of the recordings."""
        self._call.line.heard_erase(frames)


def mode_message(before: AudioSettings, after: AudioSettings) -> str | None:
    """Return what the daemon tells the agent about a change of the audio
    modes, or None for a change that the agent need not know about."""
    if after.output_mode != before.output_mode:
        match after.output_mode:
            case "none":
                return ("The call is paused. You are muted, and nobody speaks "
                        "to the other person. Keep following the call, and "
                        "do not reply until the call resumes.")
            case "user":
                return ("The user has taken over the call. You are muted, and "
                        "the other person hears only the user. Keep "
                        "following the call, and do not reply until the call "
                        "is handed back to you.")
            case "agent":
                return ("The call is yours again. Carry on from where the "
                        "conversation stands now.")
    if after.is_agent_speaking and "user" in after.input_mode \
            and "user" not in before.input_mode:
        return "The user is now listening to the call. Carry on."
    return None
