"""The settings of one call, and the errors of the requests that set them.

The daemon checks every request against `openrpc/requests.json` before the
settings change, so the settings here hold only values that the schemas
allow.
"""

import dataclasses
from dataclasses import dataclass, field
from enum import IntEnum

from .brief import CallBrief

class ErrorCode(IntEnum):
    """The `code` of a JSON-RPC error, as `openrpc/requests.json` lists the
    codes."""

    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    PING_REQUIRED = -32001
    CLIENT_ALREADY_SET = -32002
    UNKNOWN_CALL = -32003
    CALL_RUNNING = -32004
    CALL_ENDED = -32005
    AUDIO_BUSY = -32006
    NOT_PERMITTED = -32007
    LINE_UNAVAILABLE = -32008
    ALREADY_SUBSCRIBED = -32009
    UNKNOWN_ASSIST = -32011


class RequestError(Exception):
    """A request that the daemon refuses. The message is the error text, and
    `code` the JSON-RPC error code."""

    def __init__(self, message: str,
                 code: ErrorCode = ErrorCode.INVALID_PARAMS) -> None:
        self.code = code
        super().__init__(message)


@dataclass
class AudioSettings:
    """How a call uses audio. The fields are those of `audio` in `start`."""

    input_device: str | None = None
    output_device: str | None = None
    separate_streams: bool = False
    mute_while_speaking: bool = False
    input_mode: str = "agent"
    output_mode: str = "agent"
    save: bool = False
    # The gain, in dB, on the voice of the other person in the headset of
    # the user.
    headset_gain_db: float = 0.0

    @property
    def is_agent_hearing(self) -> bool:
        """Whether the agent hears the other person."""
        return "agent" in self.input_mode

    @property
    def is_agent_speaking(self) -> bool:
        """Whether the other person may hear the agent."""
        return self.output_mode == "agent"


@dataclass
class CallSettings:
    """The settings of a call that `assist` can change during the call."""

    audio: AudioSettings = field(default_factory=AudioSettings)
    debug: bool = False


def brief_create(fields: dict) -> CallBrief:
    """Return the brief that `brief` in a `call.start` request describes."""
    return brief_update(CallBrief(goal=fields["goal"]), fields)


def brief_update(brief: CallBrief, fields: dict) -> CallBrief:
    """Return `brief` with the partial update of an `call.assist` request.

    `may_give_out` merges into the facts of the brief: a new key adds a fact,
    an existing key replaces the fact, and a key set to null withdraws the
    fact.
    """
    changes = dict(fields)
    if "may_give_out" in changes:
        facts = dict(brief.may_give_out)
        for description, value in changes["may_give_out"].items():
            if value is None:
                facts.pop(description, None)
            else:
                facts[description] = value
        changes["may_give_out"] = facts
    return dataclasses.replace(brief, **changes)
