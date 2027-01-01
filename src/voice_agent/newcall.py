"""The form for a new call in the terminal interface.

The fields of the form follow the `call.start` request of docs/protocol.md. The
form can start empty, or filled from the `call.started` event of an earlier call,
to start the call again.
"""

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (Button, Checkbox, Footer, Input, Label, Select,
                             TextArea)

from .protocol import ControlError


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
    """One fact that the agent may give out: what the fact is, whether the
    fact is private, and the value.

    The agent does not see the value of a private fact. The value of a private
    fact comes from a box that hides the value, or from the keychain item with
    the name of the fact, which needs no box.

    `is_focused` puts the cursor in the first box once the row exists. `key`,
    `value`, and `source` fill the row, for a call that starts again. `source`
    is the source of a private fact, or None for a public fact.
    """

    def __init__(self, is_focused: bool = False, key: str = "",
                 value: str = "", source: str | None = None) -> None:
        self._is_focused = is_focused
        self._key = key
        self._value = value
        self._source = source
        super().__init__()

    def on_mount(self) -> None:
        """Shows the parts that the row needs, and puts the cursor in the
        first box, for a row that the user added."""
        self._parts_show()
        if self._is_focused:
            self.query_one(".fact-key", Input).focus()

    def compose(self) -> ComposeResult:
        """Lays out the boxes, the choices, and the button that removes the
        row."""
        yield Input(self._key,
                    placeholder="What it is, such as account number",
                    classes="fact-key")
        yield Checkbox("Private", self._source is not None,
                       classes="fact-private")
        yield Select([("Text", "text"), ("Keychain", "keychain")],
                     value=self._source or "text", allow_blank=False,
                     classes="fact-source")
        yield Input(self._value, placeholder="Value", classes="fact-value")
        yield Button("✕", classes="fact-remove")

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        """Shows the source of a private fact."""
        event.stop()
        self._parts_show()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Shows the box for the value of a fact that the user types."""
        event.stop()
        self._parts_show()

    def _parts_show(self) -> None:
        value = self.query_one(".fact-value", Input)
        self.query_one(".fact-source").display = self.source is not None
        value.display = self.source != "keychain"
        value.password = self.source is not None

    @property
    def source(self) -> str | None:
        """The source of a private fact, or None for a public fact."""
        if not self.query_one(".fact-private", Checkbox).value:
            return None
        return self.query_one(".fact-source", Select).value

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Removes the row."""
        event.stop()
        self.remove()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter moves from the description to the value, and from the last
        box of the row to the next row. The screen decides what follows the
        last row."""
        if "fact-key" in event.input.classes and self.source != "keychain":
            event.stop()
            self.query_one(".fact-value", Input).focus()

    @property
    def fact(self) -> tuple[str, str]:
        """The description and the value, without surrounding spaces."""
        return (self.query_one(".fact-key", Input).value.strip(),
                self.query_one(".fact-value", Input).value.strip())


# The fields of a `call.started` event that a new call starts from: the fields that
# the form for a new call shows.
_BRIEF_FIELDS = ("goal", "may_give_out", "private_fact", "principal_name",
                 "assist_request_allowed")


def is_value_missing(call: dict) -> bool:
    """Whether the call of a `call.started` event used a private fact that the
    user typed, which the user has to type again, because no log holds the
    value."""
    return any(fact["source"] == "text" for fact
               in call["brief"].get("private_fact", {}).values())


def start_request(call: dict) -> dict:
    """Return the fields of a `call.start` request that starts the call of the
    `call.started` event again, with the fields that the form for a new call shows.
    """
    return {"to": call["to"],
            # A call of an older daemon has no `private_fact`.
            "brief": {name: call["brief"][name] for name in _BRIEF_FIELDS
                      if name in call["brief"]},
            "audio": {"save": call["audio"]["save"]},
            "debug": call["debug"]}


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
    NewCallScreen .fact-source { width: 16; }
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
            + [FactRow(key=key, source=fact["source"]) for key, fact
               in (brief.get("private_fact") or {}).items()] \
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
            yield Checkbox("Save the recordings", audio.get("save", True),
                           id="save")
            if self.app.client.is_debug:
                yield Checkbox("Debug events",
                               self._start.get("debug", False), id="debug")
        yield Footer()

    def on_mount(self) -> None:
        """Puts the cursor in the To box."""
        self.query_one("#to", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter on the last box of a fact moves to the next row. On the last
        row, Enter adds a row, or moves on to Calling for when the row is
        empty, so that Enter cannot pile up empty rows."""
        row = event.input.parent
        if not isinstance(row, FactRow):
            return
        rows = list(self.query(FactRow))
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
        facts = {}
        private_facts = {}
        for row in self.query(FactRow):
            name, value = row.fact
            if not name:
                continue
            match row.source:
                case None:
                    facts[name] = value
                case "text":
                    private_facts[name] = {"source": "text", "value": value}
                case "keychain":
                    private_facts[name] = {"source": "keychain"}
        principal = self.query_one("#principal", Input).value.strip()
        return {
            "to": to_address(self.query_one("#to", Input).value),
            "brief": {
                "goal": self.query_one("#goal", TextArea).text.strip(),
                "may_give_out": facts,
                "private_fact": private_facts,
                "principal_name": principal or None,
                "assist_request_allowed":
                    self.query_one("#assist", Checkbox).value},
            "audio": {"save": self.query_one("#save", Checkbox).value},
            "debug": any(box.value for box in self.query("#debug")
                         .results(Checkbox))}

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
