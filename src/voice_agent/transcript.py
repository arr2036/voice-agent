"""How the terminal interface shows a call: transcript lines and level meters.

`log_text()` turns an event into one line of the transcript, after the time
since the call started, and returns None for an event that a person does not
follow the call by. `TranscriptLine` shows one such line on the call screen,
and plays the recording of the line. `meter_text()` draws one level meter.
The JSON log of the call keeps every event, the debug events included.
"""

import math

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Static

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


# The steps of a reply.latency line, in order, by the label of each step.
_LATENCY_STEPS = (("first sound", "first_sound"), ("turn", "turn"),
                  ("transcribe", "transcribe"),
                  ("Claude", "claude"), ("speech", "speech"),
                  ("keys", "keys"))


def _latency_text(latency_ms: dict) -> str:
    """Return the line of a reply.latency event: what the reply did, then
    the time of each step. A step that did not happen, such as speech in a
    reply that only presses keys, is left out."""
    steps = ", ".join(f"{label} {latency_ms[name]} ms"
                      for label, name in _LATENCY_STEPS
                      if latency_ms[name] is not None)
    if latency_ms["first_sound"] is not None:
        outcome = "spoke"
    elif latency_ms["keys"] is not None:
        outcome = "pressed keys"
    elif latency_ms["claude"] is not None:
        outcome = "stayed silent"
    else:
        outcome = "interrupted before Claude answered"
    return f"  {outcome}: {steps}"


def audio_text(audio: dict, gain_db: float | None = None) -> str:
    """Return who has the call under the audio settings `audio`, in words.

    `gain_db` is the gain on the other person in the headset of this client,
    or None while this client does not hear the call.
    """
    is_user_hearing = "user" in audio["input_mode"]
    match audio["output_mode"]:
        case "none":
            text = "the call is paused" + (", you are listening in"
                                           if is_user_hearing else "")
        case "user":
            text = "you have taken over"
        case _:
            text = "you are listening in" if is_user_hearing \
                else "the agent is running the call"
    if gain_db is not None:
        text += f", level {gain_db:+g} dB"
    return text


def _audio_mode(audio: dict) -> str:
    """Return who has the call: paused, take_over, listen_in, or agent."""
    if audio["output_mode"] == "none":
        return "paused"
    if audio["output_mode"] == "user":
        return "take_over"
    return "listen_in" if "user" in audio["input_mode"] else "agent"


# The line for each change of who has the call, by the modes before and
# after the change.
_AUDIO_CHANGES = {
    ("agent", "listen_in"): "User began listening",
    ("listen_in", "agent"): "User stopped listening",
    ("take_over", "listen_in"): "User handed the call back and kept "
                                "listening",
    ("take_over", "agent"): "User handed the call back",
}


def _audio_setting_text(before: dict, after: dict) -> str:
    """Return the line for a change of a setting that leaves the same party
    with the call."""
    if after["input_mode"] != before["input_mode"]:
        # The listening changed during a take-over or a pause.
        return "User began listening" if "user" in after["input_mode"] \
            else "User stopped listening"
    if after.get("save") != before.get("save"):
        return "Started recording" if after["save"] else "Stopped recording"
    return "Changed audio"


def audio_change_text(before: dict | None, after: dict) -> str:
    """Return the line for a change of the audio settings from `before`,
    or from the defaults when `before` is None, to `after`."""
    before = before or {"input_mode": "agent", "output_mode": "agent"}
    old, new = _audio_mode(before), _audio_mode(after)
    if new == old:
        return _audio_setting_text(before, after)
    if new == "paused":
        return "Call paused"
    if new == "take_over":
        return "User took over"
    if old == "paused":
        return "Call resumed" + (", user listening" if new == "listen_in"
                                 else "")
    return _AUDIO_CHANGES[(old, new)]


def event_text(event: dict, audio_before: dict | None = None,
               is_on_hold: bool = False) -> Text | None:
    """Return the log line for an event, or None for an event not shown.

    `audio_before` is the audio settings of the call before the event, which
    the line of an `audio.modify` event compares with the new settings.
    `is_on_hold` is whether the call was on hold before the event. The call
    stays on hold while the agent speaks during the hold, so only a change
    of hold gets a line.
    """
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
        case "debug.detail" if event["code"] == "music.dropped":
            line = Text(f"Dropped as music: {event['detail']['heard']}",
                        "dim magenta")
        case "line.interrupted":
            line = Text(f"(cut off after {event['played_ms']} ms)", "yellow")
        case "reply.latency":
            line = Text(_latency_text(event["latency_ms"]), "dim")
        case "call.state" if event["state"] == "listening.hold" \
                and not is_on_hold:
            line = Text("On hold: music started", "bold magenta")
        case "call.state" if is_on_hold \
                and event["state"] in ("listening.speech", "ended"):
            line = Text("Off hold", "bold magenta")
        case "assist.action":
            # An assist without guidance changes settings, so the line names
            # what changed.
            changed = ", ".join(name for name in ("brief", "audio", "debug",
                                                  "keys")
                                if event.get(name) is not None)
            line = Text(f"Assist from {event['by']}: "
                        f"{event['text'] or f'changed {changed}'}",
                        "bold yellow")
        case "audio.modify":
            line = Text(audio_change_text(audio_before, event["audio"]),
                        "bold yellow")
        case "call.stopped":
            line = Text(f"Stopped by {event['by']} ({event['code']}): "
                        f"{event['reason']}", "bold")
        case "call.error":
            line = Text(f"Error ({event['code']}): {event['reason']}",
                        "bold red")
    return line


def recorded_by(event: dict) -> str | None:
    """Return the party whose voice the recording of an event holds, or None
    for an event without a recording.

    A `line.said` event names the recording in `audio_path`, and a
    `music.dropped` debug event names the recording in `detail`. The path is
    a path of the computer that runs the daemon, so a client reads the
    recording from the daemon by the `seq` of the event.
    """
    if event["type"] == "debug.detail":
        return "other" if event["detail"].get("audio_path") else None
    return event["by"] if event.get("audio_path") else None


def elapsed_text(seconds: float) -> Text:
    """Return the time since the call started, as minutes, seconds and milliseconds."""
    minutes, seconds = divmod(round(seconds, 3), 60)
    return Text(f"{int(minutes):02d}:{seconds:06.3f} ", "dim")


def log_text(event: dict, seconds: float, audio_before: dict | None = None,
             is_on_hold: bool = False) -> Text | None:
    """Return the log line for an event, after the time since the call started.

    `Text.assemble` keeps the dim style of the time on the time. Adding two
    `Text` objects would give the whole line the style of the first.
    """
    line = event_text(event, audio_before, is_on_hold)
    return Text.assemble(elapsed_text(seconds), line) if line else None


class TranscriptLine(Horizontal):
    """One line of the transcript. A line of something said plays the
    recording of the line when clicked, and stops the recording when clicked
    again. A red stop sign shows while the recording plays."""

    # A Button draws three rows with a border, and crops the label on a line
    # one row high, so the stop sign is plain text, and the click on the
    # line stops the recording.
    DEFAULT_CSS = """
    TranscriptLine { height: auto; }
    TranscriptLine .text { width: 1fr; }
    TranscriptLine.-has-audio .text:hover { background: $boost; }
    TranscriptLine .stop { display: none; width: 3; color: $error;
                           text-style: bold; }
    TranscriptLine.-playing .stop { display: block; }
    TranscriptLine.-playing { background: $accent 30%; }
    """

    def __init__(self, text: Text, recorded: str | None = None,
                 seq: int | None = None) -> None:
        # The party whose voice the recording of the line holds, or None.
        self.recorded = recorded
        # The `seq` of the event that the line shows.
        self.seq = seq
        self._text = text
        super().__init__(classes="-has-audio" if recorded else "")

    def compose(self) -> ComposeResult:
        """Lays out the text and the stop sign."""
        yield Static(self._text, classes="text")
        yield Static(" ■", classes="stop")

    @property
    def text(self) -> str:
        """The plain text of the line."""
        return self._text.plain

    def on_click(self) -> None:
        """Plays the recording of the line, or stops the recording."""
        if self.recorded is not None:
            self.screen.playback_toggle(self)
