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


def event_text(event: dict) -> Text | None:
    """Return the log line for an event, or None for an event not shown."""
    line = None
    match event["type"]:
        case "said":
            label, style = _SPEAKERS[event["by"]]
            line = Text.assemble((label, style), event["text"])
        case "keys":
            # The keys take the colour of the party that pressed the keys.
            # Claude presses keys only through `assist`, as guidance does.
            style = _SPEAKERS[event["by"]][1] if event["by"] in _SPEAKERS \
                else "bold yellow"
            line = Text(f"Keys pressed by {event['by']}: {event['keys']}",
                        style)
        case "interrupt":
            line = Text(f"(cut off after {event['played_ms']} ms)", "yellow")
        case "latency":
            ms = {key: "-" if value is None else f"{value} ms"
                  for key, value in event["latency_ms"].items()}
            # An older daemon logged no `keys` step.
            keys = f", keys {ms['keys']}" if event["latency_ms"].get("keys") \
                is not None else ""
            line = Text(f"  first sound {ms['first_sound']}: "
                        f"turn {ms['turn']}, "
                        f"transcribe {ms['transcribe']}, "
                        f"Claude {ms['claude']}, speech {ms['speech']}{keys}",
                        "dim")
        case "hold":
            line = Text("On hold: hold music is playing"
                        if event["state"] == "started" else "Off hold",
                        "bold magenta")
        case "assist":
            # An assist without guidance changes settings, so the line names
            # what changed.
            changed = ", ".join(name for name in ("brief", "audio", "debug",
                                                  "keys")
                                if event.get(name) is not None)
            line = Text(f"Assist from {event['by']}: "
                        f"{event['text'] or f'changes {changed}'}",
                        "bold yellow")
        case "audio":
            modes = event["audio"]
            line = Text(f"Audio: in {modes['input_mode']}, "
                        f"out {modes['output_mode']}", "bold yellow")
        case "stop":
            line = Text(f"Stopped by {event['by']} ({event['code']}): "
                        f"{event['reason']}", "bold")
        case "error":
            line = Text(f"Error ({event['code']}): {event['text']}",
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
