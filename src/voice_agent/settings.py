"""The settings of one call, and the checks on the settings that a client sends.

`start` sends the whole settings, and `assist` sends a partial update. Both
go through the same checks here, so that a field means the same thing in
both commands. A setting that fails a check raises `RequestError`, whose
message is the error that the client receives.
"""

import dataclasses
from dataclasses import dataclass, field

from .brief import CallBrief

INPUT_MODES = ("agent", "user", "agent+user")
OUTPUT_MODES = ("agent", "user", "agent+user", "none")

# Fields that would reopen the audio of this computer during a call.
_AUDIO_FIXED = ("input_device", "output_device", "separate_streams")
# The range of `headset_gain_db`. A quiet line needs a gain of up to about
# 20 dB, and a loud line needs a gain below 0 dB.
HEADSET_GAIN_DB_MIN = -20.0
HEADSET_GAIN_DB_MAX = 30.0


class RequestError(Exception):
    """A request that the daemon refuses. The message is the error text."""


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
        return "agent" in self.output_mode.split("+")


@dataclass
class CallSettings:
    """The settings of a call that `assist` can change during the call."""

    audio: AudioSettings = field(default_factory=AudioSettings)
    debug: bool = False


def fields_check(fields: dict, allowed: tuple[str, ...], prefix: str = "") \
        -> None:
    """Refuse a field that is not in `allowed`.

    `prefix` names the enclosing object in the error, such as "audio.".
    """
    for name in fields:
        if name not in allowed:
            raise RequestError(f'unknown field "{prefix}{name}"')


def _type_check(name: str, value, kind: type | tuple[type, ...]) -> None:
    # bool is a subclass of int, so a boolean never passes as a number.
    if isinstance(value, bool) and bool not in (
            kind if isinstance(kind, tuple) else (kind,)):
        raise RequestError(f"{name} has the wrong type")
    if not isinstance(value, kind):
        raise RequestError(f"{name} has the wrong type")


def audio_settings_update(audio: AudioSettings, fields: dict,
                          is_running: bool) -> AudioSettings:
    """Return `audio` with the given fields changed.

    With `is_running`, the fields that would reopen the audio of this
    computer cannot change.
    """
    names = tuple(item.name for item in dataclasses.fields(AudioSettings))
    fields_check(fields, names, "audio.")
    for name, value in fields.items():
        expected = (str, type(None)) if name.endswith("_device") \
            else str if name.endswith("_mode") \
            else (int, float) if name.endswith("_db") else bool
        _type_check(f"audio.{name}", value, expected)
        if is_running and name in _AUDIO_FIXED \
                and value != getattr(audio, name):
            raise RequestError(f"audio.{name} cannot change during a call")
    if fields.get("input_mode", audio.input_mode) not in INPUT_MODES:
        raise RequestError("audio.input_mode must be one of: "
                           + ", ".join(INPUT_MODES))
    if fields.get("output_mode", audio.output_mode) not in OUTPUT_MODES:
        raise RequestError("audio.output_mode must be one of: "
                           + ", ".join(OUTPUT_MODES))
    gain_db = fields.get("headset_gain_db", audio.headset_gain_db)
    if not HEADSET_GAIN_DB_MIN <= gain_db <= HEADSET_GAIN_DB_MAX:
        raise RequestError(f"audio.headset_gain_db must be between "
                           f"{HEADSET_GAIN_DB_MIN:g} and "
                           f"{HEADSET_GAIN_DB_MAX:g}")
    if fields.get("output_mode") == "agent+user":
        # The line queues one voice, so two voices at once would need a
        # mixer, which the daemon does not have yet.
        raise RequestError("audio.output_mode agent+user is not supported "
                           "yet")
    return dataclasses.replace(audio, **fields)


def brief_create(fields: dict) -> CallBrief:
    """Return the brief that `brief` in a `start` request describes."""
    names = tuple(item.name for item in dataclasses.fields(CallBrief))
    fields_check(fields, names, "brief.")
    if not fields.get("goal"):
        raise RequestError("brief.goal is required")
    return brief_update(CallBrief(goal=fields["goal"]), fields)


def brief_update(brief: CallBrief, fields: dict) -> CallBrief:
    """Return `brief` with the partial update of an `assist` request.

    `may_give_out` merges into the facts of the brief: a new key adds a fact,
    an existing key replaces the fact, and a key set to null withdraws the
    fact.
    """
    names = tuple(item.name for item in dataclasses.fields(CallBrief))
    fields_check(fields, names, "brief.")
    changes = dict(fields)
    if "goal" in changes:
        _type_check("brief.goal", changes["goal"], str)
        if not changes["goal"]:
            raise RequestError("brief.goal is required")
    if "principal_name" in changes:
        _type_check("brief.principal_name", changes["principal_name"],
                    (str, type(None)))
    if "agent_request_user_assist" in changes:
        _type_check("brief.agent_request_user_assist",
                    changes["agent_request_user_assist"], bool)
    if "may_give_out" in changes:
        _type_check("brief.may_give_out", changes["may_give_out"], dict)
        facts = dict(brief.may_give_out)
        for description, value in changes["may_give_out"].items():
            _type_check(f'brief.may_give_out["{description}"]', value,
                        (str, type(None)))
            if value is None:
                facts.pop(description, None)
            else:
                facts[description] = value
        changes["may_give_out"] = facts
    return dataclasses.replace(brief, **changes)
