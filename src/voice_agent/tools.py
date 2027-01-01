"""The tools of the agent on a call, as the Claude API takes the tools."""

from .keypad import KEYS
from .validation import document

# The codes with which the agent can end a call: the `goal_result` codes of
# the `call.stopped` event.
CALL_END_CODES = tuple(
    code for code in document("events.json")["components"]["schemas"]
    ["StopCode"]["enum"] if code.startswith("goal_result."))

# The modes in which the agent can ask for help, as `assist.request` events
# report the modes.
ASSIST_MODES = tuple(document("requests.json")["components"]["schemas"]
                     ["AssistMode"]["enum"])

# The agent asks a person for help with this tool, when the brief allows.
# The tool needs no result: an answer arrives as guidance.
ASSIST_TOOL = {
    "name": "assist_request",
    "description": ("Ask a person for help during the call. Write what you "
                    "say to the other person first, in the same reply, "
                    "because the other person hears nothing of this tool and "
                    "waits for an answer, for example: \"Sure, one moment, "
                    "I'm getting them on the line.\" text: ask for facts or "
                    "a decision, and keep the other person on the line. "
                    "listen_in: a person listens while you carry on. "
                    "take_over: a person speaks instead of you, once that "
                    "person accepts."),
    "input_schema": {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": list(ASSIST_MODES)},
            "reason": {"type": "string",
                       "description": "Why you ask, for the person"},
            "needed": {"type": "array", "items": {"type": "string"},
                       "description": ("text mode: each fact you need, "
                                       "named as a short description")},
            "timeout_s": {"type": ["integer", "null"],
                          "description": ("How many seconds to wait for an "
                                          "answer. After that, the request "
                                          "ends and you are told that "
                                          "nobody answered. null: wait until "
                                          "the call ends. A listen_in "
                                          "request has no answer, so use "
                                          "null.")},
        },
        "required": ["mode", "reason", "needed", "timeout_s"],
        "additionalProperties": False,
    },
    "strict": True,
    "eager_input_streaming": True,
}

# The agent ends the call with this tool. The call ends when the reply that
# carries the tool call has finished playing, so that the goodbye is heard.
CALL_END_TOOL = {
    "name": "call_end",
    "description": ("Hang up the phone. Use in the same reply as your "
                     "goodbye, after the goal is done or the other person "
                     "says goodbye."),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "enum": list(CALL_END_CODES),
                     "description": ("goal_result.completed: the goal "
                                     "is met. goal_result.not_completed: the "
                                     "goal cannot be met. "
                                     "goal_result.voicemail: an answering "
                                     "machine or voicemail answered.")},
            "reason": {"type": "string",
                       "description": "Why the call is over"},
        },
        "required": ["code", "reason"],
        "additionalProperties": False,
    },
    "strict": True,
    "eager_input_streaming": True,
}


KEYS_PRESS_TOOL = {
    "name": "keys_press",
    "description": ("Press keys on the phone keypad to answer an automated "
                     "phone menu, such as 'press 1 for English', or to enter "
                     "a number that a menu asks for. Do not write text before "
                     "calling this tool. An automated menu takes any words "
                     "as an answer."),
    "input_schema": {
        "type": "object",
        "properties": {
            "keys": {"type": "string",
                     "description": ("The keys to press, in order: digits, "
                                     "*, #, and A to D, at most 32 keys")},
            "reason": {"type": "string",
                       "description": "What the keys choose"},
        },
        "required": ["keys", "reason"],
        "additionalProperties": False,
    },
    "strict": True,
    "eager_input_streaming": True,
}

SILENCE_TOOL = {
    "name": "silence",
    "description": ("Say nothing this turn. Use this tool when the other "
                     "side is an automated menu, a recording, or hold music, "
                     "and the other side asks for neither a key nor words. A "
                     "recording and hold music cannot hear you, and an "
                     "automated menu takes any words as an answer. Do not "
                     "write text before calling this tool."),
    "input_schema": {
        "type": "object",
        "properties": {
            "reason": {"type": "string",
                       "description": "What the other side is"},
        },
        "required": ["reason"],
        "additionalProperties": False,
    },
    "strict": True,
    "eager_input_streaming": True,
}



def fact_send_tool(names: list[str]) -> dict:
    """Return the tool that gives out a private fact, one of `names`."""
    return {
        "name": "fact_send",
        "description": ("Give the other side one of your private facts, which "
                        "you cannot see. voice: the voice says the fact right "
                        "after the words of this reply, so lead up to the "
                        "fact, for example: \"Sure, it's\". keys: the fact "
                        "goes in on the phone keypad, for an automated menu "
                        "that asks for the keys. Do not write text before "
                        "calling this tool with keys."),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": names},
                "by": {"type": "string", "enum": ["voice", "keys"]},
            },
            "required": ["name", "by"],
            "additionalProperties": False,
        },
        "strict": True,
        "eager_input_streaming": True,
    }


def is_menu_tool(tool_use: dict) -> bool:
    """Whether a `tool_use` block answers an automated menu, a recording, or
    hold music.

    The call is in a menu while the last turn of the agent called such a tool,
    or while the call is on hold (see `Conversation._is_menu`).
    """
    fields = tool_use["input"]
    return tool_use["name"] in ("keys_press", "silence") \
        or (tool_use["name"] == "fact_send" and isinstance(fields, dict)
            and fields.get("by") == "keys")


# The most keys that one `keys_press` call or one `call.assist` request presses.
KEYS_MAX = 32


def keys_check(keys) -> bool:
    """Whether `keys` is a string of 1 to `KEYS_MAX` characters, each in
    `KEYS`."""
    return isinstance(keys, str) and 0 < len(keys) <= KEYS_MAX \
        and all(key in KEYS for key in keys)
