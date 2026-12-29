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
from scipy.io import wavfile

from .audio import LevelMeter
from .brief import CallBrief
from .conversation import DEFAULT_MODEL, MODELS, CallState, Conversation
from .events import EventBus
from .config import SipSettings
from .line import AbstractLine, LineContext, LineFailure, line_create
from .operator_audio import OperatorAudio, duplex_create
from .settings import (AudioSettings, CallSettings, RequestError,
                       audio_settings_update, brief_update, fields_check)
from .speech import HEARING_RATE, SPEAKING_RATE, SpeechEngine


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

    `call_id` names the log, `<call_id>.jsonl` in the calls folder, and the
    recordings beside the log. With `audio.save` in the settings, the call
    saves both sides of the call as WAV files when the call ends.
    """

    def __init__(self, call_id: str, start: CallStart,
                 resources: CallResources) -> None:
        self.call_id = call_id
        self.start = start
        self._resources = resources
        self.events = EventBus(resources.calls_path / f"{call_id}.jsonl")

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

    async def __aenter__(self) -> "Call":
        self._stack.enter_context(self.events)
        try:
            start = self.start
            self.events.publish(
                "call", by=start.by, to=start.to,
                brief=dataclasses.asdict(start.brief),
                audio=dataclasses.asdict(start.settings.audio),
                debug=start.settings.debug)
            self.conversation = Conversation(
                self._resources.speech, functools.partial(
                    self._resources.client.beta.messages.stream,
                    **MODELS[self._resources.model]),
                start.brief, self.events, start.settings)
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
        self.conversation.speaker = self.line
        return self

    async def __aexit__(self, *exc) -> None:
        try:
            await self._operator_stack.aclose()
            if self.conversation.state is not CallState.ENDED:
                self.conversation.stop("daemon", "shutdown")
            if self.start.settings.audio.save:
                self._recording_save()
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
            self.events.publish("state", state="ringing")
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
                self.conversation.stop("other", "hung_up")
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
        elif is_needed:
            self._operator.audio = audio
        elif self._operator is not None:
            self._operator = None
            await self._operator_stack.aclose()

    def _user_said(self, text: str) -> None:
        self.events.publish("said", by="user", text=text)
        self.conversation.notice(f"The user said to the other person: {text}")

    def _levels_publish(self) -> None:
        # Each audio block reports the peaks of the block. Every subscriber
        # combines the peaks at the resolution and rate that the subscriber
        # asked for, so the peaks go out unchanged.
        input_peak, output_peak = self.meter.read()
        self.events.publish_transient(
            "levels", input=round(input_peak, 4), output=round(output_peak, 4),
            is_speech=self.conversation.is_speech)

    def assist(self, by: str, request: dict) -> int:
        """Apply an `assist` command, and return the `seq` of the `assist`
        event.

        `request` holds the fields of the command after `call_id`. Every
        field is checked before any change, so a refused command changes
        nothing.
        """
        fields_check(request, ("assist_id", "text", "brief", "audio",
                               "debug"))
        assist_id = request.get("assist_id")
        text = request.get("text")
        if not any(request.get(name) is not None
                   for name in ("text", "brief", "audio", "debug")):
            raise RequestError("assist needs text, brief, audio, or debug")
        if assist_id is not None and not any(
                event["type"] == "assist_request"
                and event["assist_id"] == assist_id
                for event in self.events.backlog):
            raise RequestError(f'unknown assist "{assist_id}"')
        if text is not None and not isinstance(text, str):
            raise RequestError("text has the wrong type")
        brief = brief_update(self.start.brief, request["brief"]) \
            if request.get("brief") is not None else None
        audio = audio_settings_update(self.start.settings.audio,
                                      request["audio"], is_running=True) \
            if request.get("audio") is not None else None
        debug = request.get("debug")
        if debug is not None and not isinstance(debug, bool):
            raise RequestError("debug has the wrong type")

        seq = self.events.publish(
            "assist", by=by, assist_id=assist_id, text=text,
            brief=request.get("brief"), audio=request.get("audio"),
            debug=debug)
        if brief is not None:
            self.start.brief = brief
            self.conversation.brief = brief
        if text:
            self.conversation.instruct(text, by)
        # The agent waits for the answer to an assist request, so the answer
        # gets a reply at once, after any change of the audio modes.
        want_reply = bool(text) and assist_id is not None
        if audio is not None:
            self._audio_set(audio, by, seq, want_reply)
        elif want_reply:
            self.conversation.reply_request()
        if debug is not None:
            self.start.settings.debug = debug
            if debug:
                # The first speech event after the switch states the
                # detector's state, so that the event is not read as a change.
                self.events.publish(
                    "speech", is_speech=self.conversation.is_speech,
                    probability=round(self.conversation.speech_probability, 2))
        return seq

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
        assist_id = 1 + sum(event["type"] == "assist_request"
                            for event in self.events.backlog)
        self.events.publish("assist_request", assist_id=assist_id,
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
        if (audio.input_mode, audio.output_mode) == (before.input_mode,
                                                     before.output_mode):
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
        self.events.publish("audio", by=by, assist_seq=assist_seq, audio={
            "input_mode": audio.input_mode, "output_mode": audio.output_mode})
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
        """Save both sides of the call beside the call log.

        The agent's audio and its pieces go in `.agent.wav` and
        `.agent.json`. The audio of the other person, as the speech detector
        received the audio, goes in `.them.wav`. A line that codes the
        agent's audio on the way out, such as SIP, also gives `.line.wav`,
        the audio exactly as the line sent the audio.
        """
        log_path = self.events.log_path
        recording = self.conversation.recording
        heard = self.line.heard
        paths = {suffix: log_path.with_suffix(suffix)
                 for suffix in (".agent.wav", ".agent.json", ".them.wav")}
        wavfile.write(paths[".agent.wav"], SPEAKING_RATE, recording.audio())
        paths[".agent.json"].write_text(
            json.dumps(recording.pieces(), indent=1))
        wavfile.write(paths[".them.wav"], HEARING_RATE,
                      np.concatenate(heard) if heard
                      else np.zeros(0, dtype=np.float32))
        sent = self.line.sent
        if sent is not None:
            rate, chunks = sent
            paths[".line.wav"] = log_path.with_suffix(".line.wav")
            wavfile.write(paths[".line.wav"], rate,
                          np.concatenate(chunks) if chunks
                          else np.zeros(0, dtype=np.float32))
        for path in paths.values():
            path.chmod(0o600)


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


def call_summary(call_id: str, events: list[dict]) -> dict:
    """Return the `list` entry of a call, from the events of the call.

    The same events give the entry of a running call, from the event bus,
    and of an ended call, from the log, so the two cannot disagree. A log
    from before the `call` event existed gives null for `to` and `goal`.
    """
    summary = {"call_id": call_id, "to": None, "state": "listening",
               "start_time": events[0]["time"] if events else None,
               "end_time": None, "goal": None,
               "audio": {"input_mode": "agent", "output_mode": "agent"},
               "assist_open": [], "last_said": None}
    assist_open: dict[int, dict] = {}
    for event in events:
        match event["type"]:
            case "call":
                summary["to"] = event["to"]
                summary["goal"] = event["brief"]["goal"]
                summary["audio"] = {name: event["audio"][name]
                                    for name in ("input_mode", "output_mode")}
            case "state":
                summary["state"] = event["state"]
                if event["state"] == "ended":
                    summary["end_time"] = event["time"]
            case "audio":
                summary["audio"] = dict(event["audio"])
            case "assist_request" if event["mode"] == "text":
                assist_open[event["assist_id"]] = {
                    name: event[name]
                    for name in ("assist_id", "mode", "reason", "needed")}
            case "assist" if event["assist_id"] is not None:
                assist_open.pop(event["assist_id"], None)
            case "said":
                summary["last_said"] = {"by": event["by"],
                                        "text": event["text"]}
    if summary["state"] != "ended":
        summary["assist_open"] = list(assist_open.values())
    return summary
