"""The form for a new call in the terminal interface.

The fields of the form follow the `call.start` request of docs/protocol.md. The
form can start empty, or filled from the `call.started` event of an earlier call,
to start the call again.
"""

import sounddevice
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (Button, Checkbox, Footer, Input, Label, Select,
                             TextArea)

from .protocol import ControlError


def device_names(kind: str) -> list[str]:
    """Return the names of the audio devices of `kind`, "input" or
    "output"."""
    return [device["name"] for device in sounddevice.query_devices()
            if device[f"max_{kind}_channels"] > 0]


def to_address(text: str) -> str:
    """Return the `to` of a `call.start` request for the text of the To box.

    Worked example: "+1 (613) 555-0142" -> "tel:+16135550142". An address
    with a scheme, such as "sip:alice@example.com", stays as it is.
    """
    text = text.strip()
    if ":" in text:
        return text
    return "tel:" + "".join(char for char in text
                            if char.isdigit() or char == "+")


def address_text(to: str | None) -> str:
    """Return the text of the To box for the `to` of a call, the reverse of
    `to_address`.

    Worked example: "tel:+16135550142" -> "+16135550142". Any other address,
    such as "sip:alice@example.com", stays as it is.
    """
    if to is None:
        return ""
    return to[len("tel:"):] if to.startswith("tel:") else to


class FactRow(Horizontal):
    """One fact that the agent may give out: what the fact is, and the
    value.

    `is_focused` puts the cursor in the first box once the row exists. `key`
    and `value` fill the row, for a call that starts again.
    """

    def __init__(self, is_focused: bool = False, key: str = "",
                 value: str = "") -> None:
        self._is_focused = is_focused
        self._key = key
        self._value = value
        super().__init__()

    def on_mount(self) -> None:
        """Puts the cursor in the first box, for a row that the user
        added."""
        if self._is_focused:
            self.query_one(".fact-key", Input).focus()

    def compose(self) -> ComposeResult:
        """Lays out the two boxes and the button that removes the row."""
        yield Input(self._key,
                    placeholder="What it is, such as account number",
                    classes="fact-key")
        yield Input(self._value, placeholder="Value", classes="fact-value")
        yield Button("✕", classes="fact-remove")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Removes the row."""
        event.stop()
        self.remove()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter moves from the description to the value, and from the
        value to the next row. The screen decides what follows the value
        of the last row."""
        if "fact-key" in event.input.classes:
            event.stop()
            self.query_one(".fact-value", Input).focus()

    @property
    def fact(self) -> tuple[str, str]:
        """The description and the value, without surrounding spaces."""
        return (self.query_one(".fact-key", Input).value.strip(),
                self.query_one(".fact-value", Input).value.strip())


# The fields of a `call.started` event that a new call starts from: the fields that
# the form for a new call shows.
_BRIEF_FIELDS = ("goal", "may_give_out", "principal_name",
                 "assist_request_allowed")
_AUDIO_FIELDS = ("input_device", "output_device", "mute_while_speaking",
                 "save")


def start_request(call: dict) -> dict:
    """Return the fields of a `call.start` request that starts the call of the
    `call.started` event again, with the fields that the form for a new call shows.

    A field that the event does not hold, as in the log of an older daemon,
    takes the default of the daemon.
    """
    return {"to": call["to"],
            "brief": {name: call["brief"][name] for name in _BRIEF_FIELDS
                      if name in call["brief"]},
            "audio": {name: call["audio"][name] for name in _AUDIO_FIELDS
                      if name in call["audio"]},
            "debug": call["debug"]}


def redial_request(call: dict, audio: dict) -> dict:
    """Return the fields of a `call.start` request that starts the call of the
    `call.started` event again, as `start_request()` does, in the modes of `audio`.

    `audio` is the `audio` field of the last `audio.modify` event of the call, or
    the modes of the `call.started` event. A user who listened in, or who took the
    call over, listens in to the new call. A call starts with the agent
    hearing and speaking, so the agent takes part in both modes.
    """
    request = start_request(call)
    request["audio"] |= {
        name: "agent+user" if "user" in audio[name].split("+") else "agent"
        for name in ("input_mode", "output_mode")}
    # A call that an older daemon logged has no headset gain.
    if audio.get("headset_gain_db") is not None:
        request["audio"]["headset_gain_db"] = audio["headset_gain_db"]
    return request


class NewCallScreen(Screen[str | None]):
    """The form for a new call. The fields follow the `call.start` request.

    `start` is the `call.started` event of an earlier call, which fills the form, so
    that the call can start again with a change or two. The form closes with
    the ID of the call that the form started, or None, and the screen that
    opened the form opens the call.
    """

    def __init__(self, start: dict | None = None) -> None:
        self._start = start or {}
        super().__init__()

    DEFAULT_CSS = """
    NewCallScreen VerticalScroll { padding: 0 1; }
    NewCallScreen Label { margin-top: 1; text-style: bold; }
    NewCallScreen #goal { height: 8; }
    NewCallScreen #facts { height: auto; }
    NewCallScreen FactRow { height: auto; }
    NewCallScreen .fact-key { width: 2fr; }
    NewCallScreen .fact-value { width: 3fr; }
    NewCallScreen .fact-remove { min-width: 5; width: 5; }
    """

    BINDINGS = [
        Binding("ctrl+s", "start", "Start the call", priority=True),
        Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        """Lays out the fields of the `call.start` request, filled from the call
        that starts again, if any."""
        brief = self._start.get("brief", {})
        audio = self._start.get("audio", {})
        facts = [FactRow(key=key, value=value) for key, value
                 in (brief.get("may_give_out") or {}).items()] \
            or [FactRow()]
        with VerticalScroll():
            yield Label("To")
            yield Input(address_text(self._start.get("to")),
                        placeholder="+16135550123, or a sip: address",
                        id="to")
            yield Label("Goal")
            yield TextArea(brief.get("goal") or "", id="goal")
            yield Label("May give out")
            # The rows grow the form, and the form scrolls, so that every
            # row stays in sight and the list takes no Tab stop of its own.
            yield Vertical(*facts, id="facts")
            yield Label("Calling for")
            yield Input(brief.get("principal_name") or "",
                        placeholder="Leave empty to keep your name private",
                        id="principal")
            yield Checkbox("The agent may ask for help",
                           brief.get("assist_request_allowed", True),
                           id="assist")
            for kind in ("input", "output"):
                names = device_names(kind)
                device = audio.get(f"{kind}_device")
                yield Label(f"{kind.capitalize()} device")
                # A device that is not connected now leaves the default.
                yield Select([(name, name) for name in names],
                             prompt="System default",
                             value=device if device in names else Select.NULL,
                             id=f"{kind}-device")
            yield Checkbox("Mute the microphone while the agent speaks",
                           audio.get("mute_while_speaking", False), id="mute")
            yield Checkbox("Save the recordings", audio.get("save", True),
                           id="save")
            yield Checkbox("Debug events", self._start.get("debug", False),
                           id="debug")
        yield Footer()

    def on_mount(self) -> None:
        """Puts the cursor in the To box."""
        self.query_one("#to", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter on the value of a fact moves to the next row. On the last
        row, Enter adds a row, or moves on to Calling for when the row is
        empty, so that Enter cannot pile up empty rows."""
        if "fact-value" not in event.input.classes:
            return
        rows = list(self.query(FactRow))
        row = event.input.parent
        index = rows.index(row)
        if index + 1 < len(rows):
            rows[index + 1].query_one(".fact-key", Input).focus()
        elif row.fact == ("", ""):
            self.query_one("#principal", Input).focus()
        else:
            self._fact_add()

    def _fact_add(self) -> None:
        """Adds an empty fact, and puts the cursor in the row."""
        row = FactRow(is_focused=True)
        self.query_one("#facts").mount(row)
        self.call_after_refresh(row.scroll_visible)

    def request(self) -> dict:
        """Return the fields of the `call.start` request that the form holds."""
        facts = dict(row.fact for row in self.query(FactRow)
                     if row.fact[0])
        principal = self.query_one("#principal", Input).value.strip()
        devices = {name: self.query_one(f"#{name.replace('_', '-')}",
                                        Select).value
                   for name in ("input_device", "output_device")}
        return {
            "to": to_address(self.query_one("#to", Input).value),
            "brief": {
                "goal": self.query_one("#goal", TextArea).text.strip(),
                "may_give_out": facts,
                "principal_name": principal or None,
                "assist_request_allowed":
                    self.query_one("#assist", Checkbox).value},
            "audio": {
                **{name: None if value is Select.NULL else value
                   for name, value in devices.items()},
                "mute_while_speaking": self.query_one("#mute",
                                                      Checkbox).value,
                "save": self.query_one("#save", Checkbox).value},
            "debug": self.query_one("#debug", Checkbox).value}

    async def action_start(self) -> None:
        """Starts the call, and closes the form with the ID of the call."""
        try:
            reply = await self.app.client.request("call.start",
                                                  **self.request())
        except ControlError as error:
            self.notify(str(error), severity="error")
            return
        self.dismiss(reply["call_id"])

    def action_cancel(self) -> None:
        """Closes the form without a call."""
        self.dismiss(None)
