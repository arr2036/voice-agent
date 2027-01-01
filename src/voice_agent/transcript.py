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
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Static

# The meters span FLOOR_DB to 0 dB full scale. Speech close to a microphone
# peaks around -20 dB to -6 dB.
FLOOR_DB = -60
METER_WIDTH = 40

# The width of the time at the start of each line, as in "00:12.500 ".
_TIME_WIDTH = 10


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


# The start of the line of each request of the agent, by the mode.
_ASKS = {"text": "Agent asks for help",
         "listen_in": "Agent asks you to listen in",
         "take_over": "Agent asks you to take over"}


def take_over_is_asked(event: dict) -> bool:
    """Return whether the agent or Claude asks the user, in the event, to
    take the call over."""
    match event["type"]:
        case "assist.request":
            return event["mode"] == "take_over"
        case "assist.action":
            return event["by"] == "claude" \
                and (event["audio"] or {}).get("output_mode") == "user"
    return False


def _assist_text(event: dict) -> str:
    """Return the line of a request for help, of the end of a request, or of
    a `call.assist`."""
    if event["type"] == "assist.timeout":
        return "Nobody answered the agent in time"
    if event["type"] == "assist.request":
        wait = f" (waits {event['timeout_s']} s)" \
            if event["timeout_s"] is not None else ""
        return f"{_ASKS[event['mode']]}{wait}: {event['reason']}"
    if take_over_is_asked(event):
        return "Claude asks you to take over: " \
            + (event["text"] or "no reason given")
    # An assist without guidance changes settings, so the line names what
    # changed.
    changed = ", ".join(name for name in ("brief", "audio", "debug", "keys")
                        if event.get(name) is not None)
    return f"Assist from {event['by']}: " \
        + (event["text"] or f"changed {changed}")


# The words and the style of each outcome of a verdict.
_OUTCOMES = {"met": ("goal met", "bold green"),
             "partly_met": ("goal partly met", "bold yellow"),
             "not_met": ("goal not met", "bold red"),
             "voicemail": ("reached voicemail", "bold yellow"),
             "nobody_reached": ("nobody reached", "bold yellow")}


def _verdict_text(event: dict) -> Text:
    """Return the lines of a verdict: the outcome with the summary, each
    fact, and the next step. Each later line aligns with the text of the
    first line, to the right of the time."""
    outcome, style = _OUTCOMES[event["outcome"]]
    indent = "\n" + " " * _TIME_WIDTH
    text = Text.assemble((f"Verdict: {outcome}. ", style), event["summary"])
    for fact in event["fact"]:
        text.append(f"{indent}{fact['description']}: ", "bold")
        text.append(fact["value"])
    if event["next_step"] is not None:
        text.append(f"{indent}Next step: ", "bold")
        text.append(event["next_step"])
    return text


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
            # The event names a private fact instead of the keys.
            keys = event["keys"] if event["keys"] is not None \
                else f"[{event['fact']}]"
            line = Text(f"Keys pressed by {event['by']}: {keys}", style)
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
        case "assist.request" | "assist.timeout" | "assist.action":
            line = Text(_assist_text(event), "bold yellow")
        case "audio.modify":
            line = Text(audio_change_text(audio_before, event["audio"]),
                        "bold yellow")
        case "call.stopped":
            line = Text(f"Stopped by {event['by']} ({event['code']}): "
                        f"{event['reason']}", "bold")
        case "call.verdict":
            line = _verdict_text(event)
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
    TranscriptLine.-found { background: $warning 25%; }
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


class RequestLine(TranscriptLine):
    """The line of a request to take the call over, with a button for each
    answer until the request has an answer.

    The buttons never take the focus, so the text that the user types goes
    where the text went before.
    """

    DEFAULT_CSS = """
    RequestLine { layout: vertical; }
    RequestLine .answers { height: auto; margin: 0 0 0 10; }
    RequestLine .answers Button { margin-right: 2; }
    RequestLine.-answered .answers { display: none; }
    """

    def __init__(self, text: Text, event: dict) -> None:
        # The assist request that the answer goes to, or None for a request
        # from Claude, which takes no answer.
        self.assist_id: int | None = event["assist_id"]
        super().__init__(text, seq=event["seq"])

    def compose(self) -> ComposeResult:
        """Lays out the text, with the buttons below the text."""
        yield Static(self._text, classes="text")
        with Horizontal(classes="answers"):
            for label, name, variant, action in (
                    ("Take over ^T", "accept", "success",
                     "screen.audio('ctrl+t', 'take_over')"),
                    ("Decline ^F", "decline", "error",
                     "screen.request_decline")):
                button = Button(label, variant, classes=name, compact=True,
                                action=action)
                button.can_focus = False
                yield button

    def is_answered_by(self, event: dict) -> bool:
        """Return whether the event ends the request: an answer from any
        client, the time limit, a take-over, or the end of the call."""
        match event["type"]:
            case "assist.action" | "assist.timeout":
                return self.assist_id is not None \
                    and event["assist_id"] == self.assist_id
            case "audio.modify":
                return event["audio"]["output_mode"] == "user"
            case "call.state":
                return event["state"] == "ended"
        return False

    def close(self) -> None:
        """Hides the buttons, and keeps the text."""
        # The events of a call that opens can answer the request before the
        # line has its buttons, and a class also hides buttons that come
        # later.
        self.add_class("-answered")


class Transcript(VerticalScroll):
    """The lines of a call, oldest first.

    With `is_at_line`, the transcript stays where it is as lines join, until
    `line_show()` scrolls to the line that the user opened the call for.
    """

    def __init__(self, is_at_line: bool) -> None:
        self._is_at_line = is_at_line
        super().__init__(id="transcript")

    @property
    def lines(self) -> list[TranscriptLine]:
        """The lines, oldest first."""
        return list(self.query(TranscriptLine))

    def line_add(self, line: TranscriptLine) -> None:
        """Adds a line at the end."""
        # A reader who has scrolled up keeps the place, and a reader at the
        # end follows the new lines.
        is_at_end = self.scroll_y >= self.max_scroll_y \
            and not self._is_at_line
        self.mount(line)
        if is_at_end:
            self.call_after_refresh(self.scroll_end, animate=False)

    def line_show(self, seq: int) -> None:
        """Scrolls to the line of the event `seq`, or to the end when the
        event has no line, and marks the line."""
        found = [line for line in self.lines if line.seq == seq]
        for line in found:
            line.add_class("-found")
        # Before the lines are laid out, the top counts as the end, so the
        # transcript stays at the line until the scroll has happened.
        self.call_after_refresh(self._line_scroll, found)

    def _line_scroll(self, found: list[TranscriptLine]) -> None:
        self._is_at_line = False
        if found:
            found[0].scroll_visible(animate=False, immediate=True)
        else:
            self.scroll_end(animate=False)

    def lines_remove(self, seqs: list[int]) -> None:
        """Removes the lines of the events `seqs`."""
        for line in self.lines:
            if line.seq in seqs:
                line.remove()
