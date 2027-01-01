"""The audio modes of one call: who hears the call, and who speaks to the other
person.

A change of mode can take effect late, because a paused agent first finishes
the current sentence. `AudioModes` applies the change, and tells the agent
about a change that affects the agent.
"""

import asyncio
import dataclasses
from collections.abc import Hashable

from .conversation import CallState, Conversation
from .events import EventBus
from .operator_audio import OperatorAudio
from .settings import AudioSettings, CallSettings, ErrorCode, RequestError


class AudioModes:
    """Changes the audio settings of one call."""

    def __init__(self, settings: CallSettings, events: EventBus,
                 conversation: Conversation, operator: OperatorAudio) -> None:
        self._settings = settings
        self._events = events
        self._conversation = conversation
        self._operator = operator
        # The modes that have taken effect. The modes of the settings are
        # ahead while a change waits for the sentence that plays.
        self._applied = settings.audio

        # The client that has taken the call over. A client is the connection
        # of the client.
        self.talker: Hashable | None = None
        # Whether the agent replies once the change that waits takes effect.
        self._want_reply = False
        self._task: asyncio.Task | None = None

    def changed(self, changes: dict, client: Hashable | None) \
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
            elif self.talker not in (None, client):
                raise RequestError("another client has taken over the call",
                                   ErrorCode.AUDIO_BUSY)
        if "user" in changes.get("input_mode", "") \
                and not self._operator.is_heard:
            del changes["input_mode"]
        return dataclasses.replace(self._settings.audio, **changes)

    def set(self, audio: AudioSettings, by: str, assist_seq: int | None,
            want_reply: bool = False) -> None:
        """Change the audio settings. A change of mode can take effect after
        the function returns. Any other change takes effect at once.

        The agent replies when `want_reply` is true, and when the change gives
        the call back to the agent. After a change of mode, the reply waits
        until the change takes effect.
        """
        before = self._settings.audio
        self._settings.audio = audio
        if (audio.input_mode, audio.output_mode) == (before.input_mode,
                                                     before.output_mode):
            # A change of mode that still waits publishes the `audio.modify`
            # event, with the settings in force by then.
            is_mode_pending = self._task is not None and not self._task.done()
            if audio != before and not is_mode_pending:
                self._events.publish("audio.modify", by=by,
                                    assist_seq=assist_seq,
                                    audio=dataclasses.asdict(audio))
            if want_reply:
                self._conversation.reply_request()
            return
        # The agent that gets the call back speaks first, because the other
        # person may be waiting for the agent. A newer change can replace
        # the change before the change takes effect, so the call keeps the
        # wish for a reply.
        self._want_reply |= want_reply or (audio.is_agent_speaking
                                           and not before.is_agent_speaking)
        # A newer change replaces a change that has not taken effect yet.
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = asyncio.create_task(
            self._apply(by, assist_seq))

    async def _apply(self, by: str, assist_seq: int | None) -> None:
        # The settings already stop the next sentence of a muted agent. A
        # pause takes effect when the sentence that plays has finished, and a
        # take-over cuts the sentence off.
        audio = self._settings.audio
        if not audio.is_agent_speaking:
            await self._conversation.agent_silence(
                want_cut=audio.output_mode == "user")
        if self._conversation.state is CallState.ENDED:
            return
        before, audio = self._applied, self._settings.audio
        self._applied = audio
        self._operator.talker = self.talker
        self._events.publish("audio.modify", by=by, assist_seq=assist_seq,
                            audio=dataclasses.asdict(audio))
        self._conversation.state_refresh()
        message = mode_message(before, audio)
        if message is not None:
            self._conversation.notice(message)
        if self._want_reply:
            self._want_reply = False
            self._conversation.reply_request()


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
