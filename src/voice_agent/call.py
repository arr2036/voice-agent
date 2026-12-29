"""One call: the line to the other person, the agent, and the record of both.

A `Call` owns everything that belongs to one call and nothing that calls
share. `CallResources` holds what calls share, and the owner of the calls
makes one `CallResources` for every call. A call runs in three steps:

1. `async with call:` opens the log, makes the conversation, and opens the
   line. A line that cannot open raises before the call starts.
2. `await call.run()` runs the call until the agent or the other person
   hangs up.
3. Leaving the `async with` block hangs up a call that is still running,
   saves the recordings when the call saves audio, and closes the line and
   the log.
"""

import asyncio
import contextlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .audio import LevelMeter
from .brief import CallBrief
from .conversation import CallState, Conversation
from .events import EventBus
from .line import AbstractLine, LineContext, LineSpec, line_create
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


class Call:
    """One call, from opening the line to saving the recordings.

    `call_id` names the log, `<call_id>.jsonl` in the calls folder, and the
    recordings beside the log. With `is_audio_saved`, the call saves both
    sides of the call as WAV files when the call ends.
    """

    def __init__(self, call_id: str, brief: CallBrief, spec: LineSpec,
                 resources: CallResources, is_audio_saved: bool) -> None:
        self.call_id = call_id
        self._brief = brief
        self._spec = spec
        self._resources = resources
        self._is_audio_saved = is_audio_saved
        self.events = EventBus(resources.calls_path / f"{call_id}.jsonl")

        self.meter = LevelMeter()
        self.conversation: Conversation = None
        self.line: AbstractLine = None
        self._stack = contextlib.AsyncExitStack()

    async def __aenter__(self) -> "Call":
        self._stack.enter_context(self.events)
        try:
            self.conversation = Conversation(
                self._resources.speech, self._resources.client, self._brief,
                self.events, half_duplex=self._spec.is_half_duplex)
            self.line = line_create(self._spec, LineContext(
                self.conversation.on_speaker_drained, self.meter,
                self._resources.speech, self.events, self._is_audio_saved))
            await self._stack.enter_async_context(self.line)
        except BaseException:
            await self._stack.aclose()
            raise
        self.conversation.speaker = self.line
        return self

    async def __aexit__(self, *exc) -> None:
        try:
            if self.conversation.state is not CallState.ENDED:
                self.conversation.hang_up()
            self.conversation.debug("speaker", underflows=self.line.underflows)
            if self._is_audio_saved:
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
                self.conversation.hang_up(by="other",
                                          reason="the other person hung up")
            await agent
        finally:
            agent.cancel()
            other.cancel()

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
