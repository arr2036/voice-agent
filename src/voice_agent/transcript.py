"""How the terminal interface shows a call: transcript lines and level meters.

`log_text()` turns an event into one line of the transcript, after the time
since the call started, and returns None for an event that a person does not
follow the call by. `meter_text()` draws one level meter. The JSON log of
the call keeps every event, the debug events included.
"""

import math

from rich.text import Text

# The meters span FLOOR_DB to 0 dB full scale. Speech close to a microphone
# peaks around -20 dB to -6 dB.
FLOOR_DB = -60
METER_WIDTH = 40


def meter_text(label: str, peak: float, note: str,
               is_speech: bool = False) -> Text:
    """Return one meter line: label, bar, level in dB, and a note that says
    which way the audio goes.

    `is_speech` lights a marker after the level, for the side that the speech
    detector listens to.
    """
    db = 20 * math.log10(peak) if peak > 0 else -math.inf
    filled = round(min(max((db - FLOOR_DB) / -FLOOR_DB, 0), 1) * METER_WIDTH)
    colour = "red" if db > -1 else "yellow" if db > -6 else "green"
    level = f"{db:4.0f} dB" if db > FLOOR_DB else "  -- dB"
    return Text.assemble(
        (f"{label:<6}", "bold"), ("█" * filled, colour),
        ("·" * (METER_WIDTH - filled), "dim"), f" {level} ",
        ("●" if is_speech else " ", "bold green"), " ", (note, "dim"))


# The label and style of each party in the transcript.
_SPEAKERS = {"other": ("Them:  ", "bold cyan"),
             "agent": ("Agent: ", "bold magenta"),
             "user": ("You:   ", "bold green")}


def audio_text(audio: dict) -> str:
    """Return who has the call under the audio settings `audio`, in words,
    with the gain on the other person while the user hears the call."""
    is_user_hearing = "user" in audio["input_mode"]
    match audio["output_mode"]:
        case "none":
            text = "paused" + (", you listen in" if is_user_hearing else "")
        case "user":
            text = "you took over"
        case _:
            text = "you listen in" if is_user_hearing \
                else "the agent runs the call"
    gain_db = audio.get("headset_gain_db")
    if is_user_hearing and gain_db is not None:
        text += f", level {gain_db:+g} dB"
    return text


def event_text(event: dict) -> Text | None:
    """Return the log line for an event, or None for an event not shown."""
    line = None
    match event["type"]:
        case "line.said":
            label, style = _SPEAKERS[event["by"]]
            line = Text.assemble((label, style), event["text"])
        case "line.keys":
            # The keys take the colour of the party that pressed the keys.
            # Claude presses keys only through `call.assist`, as guidance
            # does.
            style = _SPEAKERS[event["by"]][1] if event["by"] in _SPEAKERS \
                else "bold yellow"
            line = Text(f"Keys pressed by {event['by']}: {event['keys']}",
                        style)
        case "line.interrupted":
            line = Text(f"(cut off after {event['played_ms']} ms)", "yellow")
        case "reply.latency":
            ms = {key: "-" if value is None else f"{value} ms"
                  for key, value in event["latency_ms"].items()}
            keys = f", keys {ms['keys']}" \
                if event["latency_ms"]["keys"] is not None else ""
            line = Text(f"  first sound {ms['first_sound']}: "
                        f"turn {ms['turn']}, "
                        f"transcribe {ms['transcribe']}, "
                        f"Claude {ms['claude']}, speech {ms['speech']}{keys}",
                        "dim")
        case "call.state" if event["state"] == "listening.hold":
            line = Text("On hold: hold music is playing", "bold magenta")
        case "assist.action":
            # An assist without guidance changes settings, so the line names
            # what changed.
            changed = ", ".join(name for name in ("brief", "audio", "debug",
                                                  "keys")
                                if event.get(name) is not None)
            line = Text(f"Assist from {event['by']}: "
                        f"{event['text'] or f'changes {changed}'}",
                        "bold yellow")
        case "audio.modify":
            line = Text(f"Audio: {audio_text(event['audio'])}",
                        "bold yellow")
        case "call.stopped":
            line = Text(f"Stopped by {event['by']} ({event['code']}): "
                        f"{event['reason']}", "bold")
        case "call.error":
            line = Text(f"Error ({event['code']}): {event['reason']}",
                        "bold red")
    return line


def elapsed_text(seconds: float) -> Text:
    """Return the time since the call started, as minutes, seconds and milliseconds."""
    minutes, seconds = divmod(round(seconds, 3), 60)
    return Text(f"{int(minutes):02d}:{seconds:06.3f} ", "dim")


def log_text(event: dict, seconds: float) -> Text | None:
    """Return the log line for an event, after the time since the call started.

    `Text.assemble` keeps the dim style of the time on the time. Adding two
    `Text` objects would give the whole line the style of the first.
    """
    line = event_text(event)
    return Text.assemble(elapsed_text(seconds), line) if line else None
