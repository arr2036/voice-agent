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
from collections.abc import AsyncIterator, Hashable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .assists import AssistRequests
from .audio_modes import AudioModes
from .audio_session import AudioSession
from .brief import CallBrief
from .conversation import CallState, Conversation
from .events import EventBus
from .limits import CallLimits
from .line import (AbstractLine, LineContext, LineFailure, LocalLine,
                   line_create)
from .meter import LevelMeter
from .models import DEFAULT_MODEL, MODELS
from .operator_audio import OperatorAudio
from .paths import call_log_path
from .pjsip_endpoint import PjsipEndpoint
from .private_fact import PrivateFacts
from .recordings import CallRecordings
from .settings import CallSettings, RequestError, brief_update
from .speech import SpeechEngine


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
        self._modes: AudioModes = None
        self._assists: AssistRequests = None
        self._limits = CallLimits()
        self.operator = OperatorAudio(resources.speech, self._user_speak,
                                      self._user_said)
        # The client that is the other person of a `local:` call. A client is
        # the connection of the client.
        self._callee: Hashable | None = None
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
            self._conversation_set(Conversation(
                self._resources.speech, functools.partial(
                    self._resources.client.beta.messages.stream,
                    **MODELS[self._resources.model]),
                start.brief, self.events, start.settings))
            self.conversation.facts = start.facts
            self.conversation.recordings = self._recordings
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

    def _conversation_set(self, conversation: Conversation) -> None:
        """Set the conversation of the call, and create the `AudioModes` and
        the `AssistRequests` that act on the conversation."""
        self.conversation = conversation
        self._modes = AudioModes(self.start.settings, self.events,
                                 conversation, self.operator)
        self._assists = AssistRequests(self.call_id, self.events,
                                       conversation)
        conversation.on_assist_request = self._assists.request

    async def __aexit__(self, *exc) -> None:
        try:
            await self.operator.close()
            if self.conversation.state is not CallState.ENDED:
                self.conversation.stop("daemon", "daemon.shutdown")
            if self._recordings.is_kept:
                self._recordings.whole_save(self.line.heard, self.line.sent)
            await self._recordings.wait()
        finally:
            self._assists.close()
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
            self._modes.set(dataclasses.replace(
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
            self._modes.set(dataclasses.replace(
                self.start.settings.audio, input_mode="agent"), by, None)

    def client_leave(self, client: Hashable) -> None:
        """Part the call from a client whose connection closed.

        The other person would hear silence after the client that has taken
        the call over is gone, and the user muted the agent on purpose, so
        the call ends.
        """
        if client is self._modes.talker:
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
            self._assists.answer_check(assist_id)
        brief = brief_update(self.start.brief, request["brief"]) \
            if request.get("brief") is not None else None
        audio = self._modes.changed(request["audio"], client) \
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
                self._modes.talker = client if audio.output_mode == "user" else None
            self._modes.set(audio, by, seq, want_reply)
        elif want_reply:
            self.conversation.reply_request()
        if debug is not None:
            self.conversation.debug_set(debug)
        return seq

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
