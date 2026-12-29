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
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .audio import LevelMeter
from .brief import CallBrief
from .conversation import CallState, Conversation
from .events import EventBus
from .line import AbstractLine, LineContext, line_create
from .settings import CallSettings
from .speech import HEARING_RATE, SPEAKING_RATE, SpeechEngine


@dataclass(frozen=True)
class CallResources:
    """What every call shares.

    `calls_path` is the folder that holds the log and recordings of each
    call.
    """

    speech: SpeechEngine
    client: object
    calls_path: Path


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
        self.conversation: Conversation = None
        self.line: AbstractLine = None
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
                self._resources.speech, self._resources.client, start.brief,
                self.events, start.settings)
            self.line = line_create(start.to, LineContext(
                self.conversation.on_speaker_drained, self.meter,
                self._resources.speech, self.events, start.settings.audio,
                start.settings.audio.save))
            await self._stack.enter_async_context(self.line)
        except BaseException:
            await self._stack.aclose()
            raise
        self.conversation.speaker = self.line
        return self

    async def __aexit__(self, *exc) -> None:
        try:
            if self.conversation.state is not CallState.ENDED:
                self.conversation.stop("daemon", "shutdown")
            if self.start.settings.audio.save:
                self._recording_save()
        finally:
            await self._stack.aclose()

    async def run(self) -> None:
        """Run the call until the agent or the other person hangs up."""
        agent = asyncio.create_task(self.conversation.run(self.line.frames()))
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

    def stop(self, by: str, code: str, reason: str = "") -> int | None:
        """End the call, and return the `seq` of the `stop` event, or None
        if the call had already ended."""
        return self.conversation.stop(by, code, reason)

    def _recording_save(self) -> None:
        """Save both sides of the call beside the call log.

        The agent's audio and its pieces go in `.agent.wav` and
        `.agent.json`. The audio of the other person, as the speech detector
        received the audio, goes in `.them.wav`.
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
        for path in paths.values():
            path.chmod(0o600)
