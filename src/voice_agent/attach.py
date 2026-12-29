"""The terminal interface: choose a call, follow the call, and steer the call.

`voice-agent attach` connects to the daemon as the "user" party, and lists
the calls. The list follows every call, so a new call joins the list, and
each row changes as the call changes. Enter on a call opens the call: the
transcript, the level meters, and a box for guidance to the agent. Leaving a
call only stops following the call, and the call carries on. An ended call
shows no guidance box, and no keys that stop or pause the call.

Keys on a call:

- Enter sends the guidance in the box to the agent, as an `assist`. A line
  that starts with `#keys`, such as `#keys 1`, presses keys on the phone
  keypad instead.
- Ctrl-L listens in: the user hears the call, and the agent talks.
- Ctrl-T takes the call over: the user talks on the headset, and the agent
  stays silent and follows the call.
- Ctrl-B hands the call back to the agent.
- Ctrl-P pauses the agent, and resumes the agent.
- Ctrl-C stops the call.
- Ctrl-R plays the recording of every line of the transcript in order, and
  Ctrl-R again stops the replay. A click on a line plays the line.
- Escape goes back to the list of calls.

Each key shows only while the key would change the call.

On the list of calls, Ctrl-N opens the form for a new call, as Enter does
on an empty list. Backspace or
Delete deletes the selected call with the transcript and the recordings of
the call, once confirmed, Ctrl-D deletes every ended call, once confirmed,
Ctrl-C stops the selected call, and Ctrl-Q quits. Ctrl-S on the form starts the
call and opens the call, and Escape goes back to the list.

`voice-agent attach <call_id>` opens the call directly.
"""

import argparse
import asyncio
import functools
from asyncio.subprocess import Process
from pathlib import Path

import sounddevice
import watchfiles
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (Button, Checkbox, DataTable, Footer, Input,
                             Label, Select, Static, TextArea)

from .summary import CallSummary
from .transcript import log_text, meter_text
from .events import time_parse
from .paths import SOCKET_PATH
from .protocol import ControlClient, ControlError


# The input and output modes that each audio key switches to.
_AUDIO_MODES = {"listen_in": ("agent+user", "agent"),
                "take_over": ("agent+user", "user"),
                "hand_back": ("agent", "agent")}

# The width at which the goal and the last words of a call wrap in the list
# of calls.
_WRAP_WIDTH = 80

# The calls that one request reads while Ctrl-D counts every ended call.
_DELETE_PAGE = 200

# The fewest calls that one page of the list loads, for a window that has
# not been measured yet.
_PAGE_MIN = 10

# The events that change a `list` entry, which the list follows.
_LIST_EVENTS = ["call", "state", "said", "audio", "assist_request", "assist"]


class CallSelectScreen(Screen):
    """The list of calls, running calls first, kept up to date as the calls
    change."""

    # Every shortcut takes Ctrl, because the call screen and the form for a
    # new call have a text box with the focus, where a plain letter types.
    BINDINGS = [Binding("ctrl+n", "call_new", "New call"),
                Binding("backspace,delete", "call_delete", "Delete call",
                        key_display="⌫"),
                Binding("ctrl+d", "calls_delete", "Delete all"),
                Binding("ctrl+c", "call_stop", "Stop call", priority=True),
                Binding("ctrl+q", "app.quit", "Quit"),
                # The table takes Enter to open a call, and an empty table
                # does nothing with Enter, so the screen sees Enter first.
                Binding("enter", "enter", "Open", key_display="⏎",
                        priority=True)]

    DEFAULT_CSS = """
    CallSelectScreen #calls { height: 1fr; }
    CallSelectScreen #count { dock: bottom; width: 100%; height: 1;
                              text-align: right; padding: 0 1; }
    """

    def __init__(self) -> None:
        self._summaries: dict[str, CallSummary] = {}
        self._client: ControlClient | None = None
        # Whether the daemon has older calls than the oldest row, and how
        # many calls the daemon has in all.
        self._is_more = False
        self._total = 0
        self._paging = asyncio.Lock()
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the title, the count, the table of calls, and the
        keys."""
        yield Static(id="count")
        yield DataTable(cursor_type="row", id="calls")
        yield Footer()

    def on_mount(self) -> None:
        """Sets up the table, and starts following the calls."""
        table = self.query_one(DataTable)
        for label in ("call", "state", "to"):
            table.add_column(label)
        table.add_column("goal", width=_WRAP_WIDTH)
        table.add_column("assist")
        table.add_column("last said", width=_WRAP_WIDTH)
        # Scrolling to the end of the table loads older calls.
        self.watch(table, "scroll_y", self._scroll_check, init=False)
        # The worker belongs to the screen, and keeps the list up to date
        # while a call screen covers the list.
        self.run_worker(self._follow(), exclusive=True)

    async def _follow(self) -> None:
        # A connection that follows every call cannot follow one call, so
        # the list has a connection of its own.
        async with ControlClient("user", self.app.socket_path) as client, \
                client.calls_follow(_LIST_EVENTS) as messages:
            self._client = client
            # 1. The first page goes out after the subscription, so no call
            # that starts in between is missed. An event that an entry
            # already holds changes nothing when applied again.
            await self._page_load()
            await self._fill()
            # 2. Each event updates the entry of the call, and a `call`
            # event adds a call that started after the list.
            async for message in messages:
                call_id = message["call_id"]
                if message.get("deleted"):
                    self._row_remove(call_id)
                    self._total -= 1
                    self._count_show()
                    await self._fill()
                    continue
                if "event" not in message:
                    continue
                is_new = call_id not in self._summaries
                if is_new:
                    self._summaries[call_id] = CallSummary(call_id)
                    self._total += 1
                    self._count_show()
                self._summaries[call_id].apply(message["event"])
                self._row_show(call_id)
                if is_new or message["event"]["type"] == "state":
                    self._rows_sort()

    async def _page_load(self) -> None:
        """Load the next page of older calls: as many rows as the table
        shows at once."""
        async with self._paging:
            table = self.query_one(DataTable)
            fields = {"limit": max(table.size.height, _PAGE_MIN)}
            if self._summaries:
                # Running calls come on the first page, so the oldest row
                # is the cursor for the ended calls older than every row.
                fields["before"] = min(self._summaries)
            reply = await self._client.request("list", **fields)
            for entry in reply["call"]:
                self._summaries[entry["call_id"]] = \
                    CallSummary.from_entry(entry)
                self._row_show(entry["call_id"])
            self._is_more = reply["more"]
            self._total = reply["total"]
            self._rows_sort()
            self._count_show()

    async def _fill(self) -> None:
        """Load older calls until the rows fill the table, or no older call
        is left."""
        table = self.query_one(DataTable)
        while self._is_more:
            # The table measures the height of new rows at the next refresh.
            await self.wait_for_refresh()
            if table.virtual_size.height > table.size.height:
                return
            await self._page_load()

    def _scroll_check(self) -> None:
        table = self.query_one(DataTable)
        if self._is_more and self._client is not None \
                and table.scroll_y >= table.max_scroll_y:
            self.run_worker(self._page_load(), group="paging")

    def on_resize(self) -> None:
        """Loads more calls when the window grows taller than the rows."""
        if self._client is not None:
            self.run_worker(self._fill(), group="paging")

    def on_data_table_row_highlighted(
            self, event: DataTable.RowHighlighted) -> None:
        """Shows the keys of the selected call, and loads older calls when
        the cursor reaches the last row."""
        self.refresh_bindings()
        table = self.query_one(DataTable)
        if self._is_more and self._client is not None \
                and event.cursor_row == table.row_count - 1:
            self.run_worker(self._page_load(), group="paging")

    def _count_show(self) -> None:
        self.query_one("#count", Static).update(
            f"Showing {self.query_one(DataTable).row_count} of "
            f"{self._total} calls")

    def _row_show(self, call_id: str) -> None:
        call = self._summaries[call_id].entry
        last_said = call["last_said"] or {"by": "", "text": ""}
        assist_count = len(call["assist_open"])
        cells = (call["call_id"], call["state"], call["to"] or "?",
                 Text(call["goal"] or "?"),
                 str(assist_count) if assist_count else "",
                 Text(f'{last_said["by"]}: {last_said["text"]}'
                      if last_said["text"] else ""))
        table = self.query_one(DataTable)
        if call_id not in table.rows:
            # The row takes the height of the goal or of the last words,
            # whichever wraps to more lines.
            table.add_row(*cells, key=call_id, height=None)
            return
        for column, value in zip(table.columns, cells):
            table.update_cell(call_id, column, value, update_width=False)

    def _row_remove(self, call_id: str) -> None:
        self._summaries.pop(call_id, None)
        table = self.query_one(DataTable)
        if call_id in table.rows:
            table.remove_row(call_id)
        self._count_show()

    def _rows_sort(self) -> None:
        # Running calls first, then the newest first. A call ID is the start
        # time, so the IDs sort by start time.
        table = self.query_one(DataTable)
        call_column, state_column = list(table.columns)[:2]
        table.sort(state_column, call_column,
                   key=lambda cells: (cells[0] != "ended", cells[1]),
                   reverse=True)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) \
            -> None:
        """Opens the call on the selected row."""
        self.app.push_screen(CallScreen(event.row_key.value))

    def action_enter(self) -> None:
        """Opens the selected call, or the form for a new call when the
        list is empty."""
        table = self.query_one(DataTable)
        if table.row_count == 0:
            self.action_call_new()
        else:
            table.action_select_cursor()

    def action_call_new(self) -> None:
        """Opens the form for a new call."""
        self.app.push_screen(NewCallScreen())

    def action_call_delete(self) -> None:
        """Asks before the selected call, its transcript, and its recordings
        are deleted."""
        call_id = self._selected()
        if call_id is None:
            return
        call = self._summaries[call_id].entry
        if call["state"] != "ended":
            self.notify("Stop the call before you delete the call",
                        severity="warning")
            return
        self.app.push_screen(
            DeleteScreen(f"Delete call {call_id} to {call['to'] or '?'}? "
                         "This erases the transcript and every recording of "
                         "the call, and cannot be undone."),
            functools.partial(self._calls_delete, [call_id]))

    def _selected(self) -> str | None:
        table = self.query_one(DataTable)
        if table.row_count == 0:
            return None
        return table.coordinate_to_cell_key(table.cursor_coordinate) \
            .row_key.value

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        """Shows the stop key only while the selected call runs."""
        if action == "call_stop":
            call_id = self._selected()
            return call_id is not None \
                and self._summaries[call_id].entry["state"] != "ended"
        return True

    async def action_call_stop(self) -> None:
        """Stops the selected call."""
        try:
            await self.app.client.request("stop", call_id=self._selected(),
                                          reason="stopped from the terminal")
        except ControlError as error:
            self.notify(str(error), severity="error")

    def action_calls_delete(self) -> None:
        """Asks before every ended call is deleted."""
        if self._client is not None:
            self.run_worker(self._calls_delete_ask(), group="delete-all")

    async def _calls_delete_ask(self) -> None:
        # The list holds only the calls that fit the window, so the IDs of
        # every ended call come from the daemon, page by page.
        call_ids: list[str] = []
        fields = {"limit": _DELETE_PAGE}
        while True:
            reply = await self._client.request("list", **fields)
            call_ids += [entry["call_id"] for entry in reply["call"]
                         if entry["state"] == "ended"]
            if not reply["more"]:
                break
            fields["before"] = reply["call"][-1]["call_id"]
        if not call_ids:
            self.notify("No ended call to delete")
            return
        self.app.push_screen(
            DeleteScreen(f"Delete all {len(call_ids)} ended calls, with "
                         "every transcript and every recording? Running "
                         "calls stay. This cannot be undone."),
            functools.partial(self._calls_delete, call_ids))

    async def _calls_delete(self, call_ids: list[str],
                            is_confirmed: bool) -> None:
        if not is_confirmed:
            return
        # Each row goes when the daemon reports the deletion to every list.
        for call_id in call_ids:
            try:
                await self.app.client.request("delete", call_id=call_id)
            except ControlError as error:
                self.notify(str(error), severity="error")


class DeleteScreen(ModalScreen[bool]):
    """Asks whether to delete calls. Delete has the focus, so that Delete
    and then Enter deletes the calls, and Escape cancels."""

    DEFAULT_CSS = """
    DeleteScreen { align: center middle; }
    DeleteScreen > Vertical { width: 64; height: auto; padding: 1 2;
                              border: thick $error; background: $surface; }
    DeleteScreen Horizontal { height: auto; margin-top: 1;
                              align: right middle; }
    DeleteScreen #question { width: 100%; }
    DeleteScreen Button { margin-left: 2; }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, question: str) -> None:
        self._question = question
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the question, and the two buttons."""
        with Vertical():
            # A Label takes the width of the text and crops a long
            # question, and a Static takes the width of the dialog and
            # wraps the question.
            yield Static(self._question, id="question")
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Delete", id="delete", variant="error")

    def on_mount(self) -> None:
        """Puts the focus on Delete."""
        self.query_one("#delete", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Answers with the button."""
        self.dismiss(event.button.id == "delete")

    def action_cancel(self) -> None:
        """Answers no."""
        self.dismiss(False)


def device_names(kind: str) -> list[str]:
    """Return the names of the audio devices of `kind`, "input" or
    "output"."""
    return [device["name"] for device in sounddevice.query_devices()
            if device[f"max_{kind}_channels"] > 0]


def to_address(text: str) -> str:
    """Return the `to` of a `start` request for the text of the To box.

    Worked example: "+1 (613) 555-0142" -> "tel:+16135550142". An address
    with a scheme, such as "sip:alice@example.com", stays as it is.
    """
    text = text.strip()
    if ":" in text:
        return text
    return "tel:" + "".join(char for char in text
                            if char.isdigit() or char == "+")


class FactRow(Horizontal):
    """One fact that the agent may give out: what the fact is, and the
    value.

    `is_focused` puts the cursor in the first box once the row exists.
    """

    def __init__(self, is_focused: bool = False) -> None:
        self._is_focused = is_focused
        super().__init__()

    def on_mount(self) -> None:
        """Puts the cursor in the first box, for a row that the user
        added."""
        if self._is_focused:
            self.query_one(".fact-key", Input).focus()

    def compose(self) -> ComposeResult:
        """Lays out the two boxes and the button that removes the row."""
        yield Input(placeholder="What it is, such as account number",
                    classes="fact-key")
        yield Input(placeholder="Value", classes="fact-value")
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


class NewCallScreen(Screen):
    """The form for a new call. The fields follow the `start` request."""

    DEFAULT_CSS = """
    NewCallScreen VerticalScroll { padding: 0 1; }
    NewCallScreen Label { margin-top: 1; text-style: bold; }
    NewCallScreen #goal { height: 5; }
    NewCallScreen #facts { height: auto; }
    NewCallScreen FactRow { height: auto; }
    NewCallScreen .fact-key { width: 2fr; }
    NewCallScreen .fact-value { width: 3fr; }
    NewCallScreen .fact-remove { min-width: 5; width: 5; }
    """

    BINDINGS = [
        Binding("ctrl+s", "start", "Start the call", priority=True),
        Binding("ctrl+a", "fact_add", "Add fact", priority=True),
        Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        """Lays out the fields of the `start` request."""
        with VerticalScroll():
            yield Label("To")
            yield Input(placeholder="+16135550123, or a sip: address",
                        id="to")
            yield Label("Goal")
            yield TextArea(id="goal")
            yield Label("May give out")
            # The rows grow the form, and the form scrolls, so that every
            # row stays in sight and the list takes no Tab stop of its own.
            yield Vertical(FactRow(), id="facts")
            yield Label("Calling for")
            yield Input(placeholder="Leave empty to keep your name private",
                        id="principal")
            yield Checkbox("The agent may ask for help", True, id="assist")
            yield Label("Input device")
            yield Select([(name, name) for name in device_names("input")],
                         prompt="System default", id="input-device")
            yield Label("Output device")
            yield Select([(name, name) for name in device_names("output")],
                         prompt="System default", id="output-device")
            yield Checkbox("Mute the microphone while the agent speaks",
                           id="mute")
            yield Checkbox("Save the recordings", True, id="save")
            yield Checkbox("Debug events", id="debug")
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
            self.action_fact_add()

    def action_fact_add(self) -> None:
        """Adds an empty fact, and puts the cursor in the row."""
        row = FactRow(is_focused=True)
        self.query_one("#facts").mount(row)
        self.call_after_refresh(row.scroll_visible)

    def request(self) -> dict:
        """Return the fields of the `start` request that the form holds."""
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
                "agent_request_user_assist":
                    self.query_one("#assist", Checkbox).value},
            "audio": {
                **{name: None if value is Select.NULL else value
                   for name, value in devices.items()},
                "mute_while_speaking": self.query_one("#mute",
                                                      Checkbox).value,
                "save": self.query_one("#save", Checkbox).value},
            "debug": self.query_one("#debug", Checkbox).value}

    async def action_start(self) -> None:
        """Starts the call, and opens the call in place of the form."""
        try:
            reply = await self.app.client.request("start", **self.request())
        except ControlError as error:
            self.notify(str(error), severity="error")
            return
        self.app.switch_screen(CallScreen(reply["call_id"]))

    def action_cancel(self) -> None:
        """Goes back to the list of calls without a call."""
        self.app.pop_screen()


# The program that plays a recording, on the default output of the Mac.
PLAYER = ("afplay",)


class TranscriptLine(Horizontal):
    """One line of the transcript. A line of something said plays the
    recording of the line when clicked, and shows a stop button while the
    recording plays."""

    DEFAULT_CSS = """
    TranscriptLine { height: auto; }
    TranscriptLine Static { width: 1fr; }
    TranscriptLine.-has-audio Static:hover { background: $boost; }
    TranscriptLine .stop { display: none; min-width: 5; width: 5;
                           height: 1; border: none; }
    TranscriptLine.-playing .stop { display: block; }
    """

    def __init__(self, text: Text, audio_path: str | None = None) -> None:
        self.audio_path = audio_path
        self._text = text
        super().__init__(classes="-has-audio" if audio_path else "")

    def compose(self) -> ComposeResult:
        """Lays out the text and the stop button."""
        yield Static(self._text)
        yield Button("■", classes="stop")

    @property
    def text(self) -> str:
        """The plain text of the line."""
        return self._text.plain

    def on_click(self) -> None:
        """Plays the recording of the line, or stops the recording."""
        if self.audio_path is not None:
            self.screen.playback_toggle(self)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Stops the recording."""
        event.stop()
        self.screen.playback_stop()


class CallScreen(Screen):
    """One call: the transcript, the meters, and the guidance box."""

    # The keys have priority over the guidance box, which takes the focus.
    BINDINGS = [
        Binding("ctrl+l", "audio('listen_in')", "Listen in", priority=True),
        Binding("ctrl+t", "audio('take_over')", "Take over", priority=True),
        Binding("ctrl+b", "audio('hand_back')", "Hand back", priority=True),
        Binding("ctrl+p", "pause", "Pause or resume", priority=True),
        Binding("ctrl+c", "stop", "Stop the call", priority=True),
        Binding("ctrl+r", "replay", "Replay", priority=True),
        Binding("escape", "back", "Calls")]

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id

        self._details: dict = {}
        self._state = "?"
        self._audio = {"input_mode": "agent", "output_mode": "agent"}
        self._started_at = None
        self._levels = {"input": 0.0, "output": 0.0, "is_speech": False}
        self._player: Process | None = None
        self._playing: TranscriptLine | None = None
        self._is_replaying = False
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the call details, the transcript, the meters, and the
        guidance box."""
        yield Static(id="header")
        yield VerticalScroll(id="transcript")
        yield Static(id="meters")
        yield Input(placeholder="Guidance for the agent, or #keys 1 to press "
                                "keys. Enter sends.")
        yield Footer()

    def on_mount(self) -> None:
        """Starts following the call."""
        self._header_show()
        self._meters_show()
        self.query_one(Input).focus()
        # The worker belongs to the screen, so leaving the screen cancels
        # the worker, and the subscription ends.
        self.run_worker(self._follow(), exclusive=True)

    async def _follow(self) -> None:
        async for event in self.app.client.subscribe(self.call_id,
                                                     levels={}):
            self._event_show(event)
        self._line_add(TranscriptLine(Text("The stream ended.", "dim")))

    def _event_show(self, event: dict) -> None:
        match event["type"]:
            case "levels":
                self._levels = event
                self._meters_show()
                return
            case "call":
                self._details = event
                self._audio = {name: event["audio"][name]
                               for name in ("input_mode", "output_mode")}
                self._started_at = time_parse(event["time"])
            case "state":
                self._state = event["state"]
                if self._state == "ended":
                    self._controls_hide()
                    # No `levels` event follows the end of a call, so the
                    # meters would hold the last reading.
                    self._levels = {"input": 0.0, "output": 0.0,
                                    "is_speech": False}
                    self._meters_show()
            case "audio":
                self._audio = event["audio"]
                self.refresh_bindings()
        self._header_show()
        if self._started_at is None:
            return
        seconds = (time_parse(event["time"]) - self._started_at) \
            .total_seconds()
        line = log_text(event, seconds)
        if line is not None:
            self._line_add(TranscriptLine(line, event.get("audio_path")))

    def _line_add(self, line: TranscriptLine) -> None:
        # A reader who has scrolled up keeps the place, and a reader at the
        # end follows the new lines.
        transcript = self.query_one("#transcript", VerticalScroll)
        is_at_end = transcript.scroll_y >= transcript.max_scroll_y
        transcript.mount(line)
        if is_at_end:
            transcript.call_after_refresh(transcript.scroll_end,
                                          animate=False)

    @property
    def lines(self) -> list[TranscriptLine]:
        """The lines of the transcript, oldest first."""
        return list(self.query(TranscriptLine))

    def playback_toggle(self, line: TranscriptLine) -> None:
        """Plays the recording of `line`, or stops the recording when
        `line` plays. Any other playback, a replay included, stops first."""
        is_playing = line is self._playing
        self.playback_stop()
        if is_playing:
            return
        # The recording of a piece of the agent exists once the piece has
        # played.
        if not Path(line.audio_path).exists():
            self.notify("The recording of the line is not written yet, the "
                        "line is still playing on the call")
            return
        self._playback_run(self._play(line))

    def action_replay(self) -> None:
        """Plays the recording of every line in order, or stops the
        replay."""
        if self._is_replaying:
            self.playback_stop()
            return
        self.playback_stop()
        self._playback_run(self._replay())

    def _playback_run(self, playback) -> None:
        # One playback runs at a time, so a new playback stops the one
        # before.
        self.run_worker(playback, group="playback", exclusive=True)

    async def _replay(self) -> None:
        self._is_replaying = True
        try:
            # A line whose recording does not exist yet, such as the piece
            # that plays on the call now, is left out.
            for line in self.lines:
                if line.audio_path is not None \
                        and Path(line.audio_path).exists():
                    line.scroll_visible()
                    await self._play(line)
        finally:
            self._is_replaying = False

    async def _play(self, line: TranscriptLine) -> None:
        self._playing = line
        line.add_class("-playing")
        try:
            self._player = await asyncio.create_subprocess_exec(
                *PLAYER, line.audio_path)
            await self._player.wait()
        finally:
            # A stop cancels the playback here, and the player still plays.
            if self._player is not None and self._player.returncode is None:
                self._player.terminate()
            line.remove_class("-playing")
            self._playing = None
            self._player = None

    def playback_stop(self) -> None:
        """Stops the recording that plays, and the replay, if any."""
        self.workers.cancel_group(self, "playback")

    def on_unmount(self) -> None:
        """Stops the recording when the screen closes."""
        self.playback_stop()

    def _controls_hide(self) -> None:
        # An ended call takes no guidance, and cannot stop or pause.
        self.query_one(Input).display = False
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        """Leaves out the keys that steer the call once the call has ended,
        and an audio key that would not change the modes."""
        if action in ("stop", "pause", "audio") and self._state == "ended":
            return False
        if action == "audio":
            modes = _AUDIO_MODES[parameters[0]]
            return modes != (self._audio["input_mode"],
                             self._audio["output_mode"])
        return True

    def _header_show(self) -> None:
        goal = self._details.get("brief", {}).get("goal", "")
        self.query_one("#header", Static).update(Text.assemble(
            (f"{self.call_id}  ", "bold"), (self._state, "bold yellow"),
            f"  to {self._details.get('to', '?')}  ",
            (f"in {self._audio['input_mode']}, "
             f"out {self._audio['output_mode']}", "dim"),
            f"\n{goal}"))

    def _meters_show(self) -> None:
        audio = self._details.get("audio", {})
        self.query_one("#meters", Static).update(Text("\n").join([
            meter_text("Them", self._levels["input"],
                       audio.get("input_device") or "default input",
                       self._levels["is_speech"]),
            meter_text("Agent", self._levels["output"],
                       audio.get("output_device") or "default output")]))

    async def _request(self, command: str, **fields) -> None:
        try:
            await self.app.client.request(command, call_id=self.call_id,
                                          **fields)
        except ControlError as error:
            self.notify(str(error), severity="error")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """Sends the guidance in the box to the agent. A line that starts
        with `#keys`, such as `#keys 1`, presses keys on the phone keypad."""
        text = event.value.strip()
        if text.startswith(_KEYS_PREFIX):
            await self._request("assist",
                                keys=text[len(_KEYS_PREFIX):].strip())
        elif text:
            await self._request("assist", text=text)
        event.input.clear()

    async def action_audio(self, name: str) -> None:
        """Switches the audio modes: listen in, take over, or hand back."""
        input_mode, output_mode = _AUDIO_MODES[name]
        await self._request("assist", audio={"input_mode": input_mode,
                                             "output_mode": output_mode})

    async def action_stop(self) -> None:
        """Stops the call."""
        await self._request("stop", reason="stopped from the terminal")

    async def action_pause(self) -> None:
        """Pauses the agent, or resumes a paused agent."""
        output_mode = "agent" if self._audio["output_mode"] == "none" \
            else "none"
        await self._request("assist", audio={"output_mode": output_mode})

    def action_back(self) -> None:
        """Goes back to the list of calls. The call carries on."""
        self.app.pop_screen()


class WaitScreen(Screen):
    """Shown while no daemon answers on the control socket."""

    BINDINGS = [Binding("ctrl+q", "app.quit", "Quit")]

    def __init__(self, reason: str) -> None:
        self._reason = reason
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the reason, and what the screen waits for."""
        yield Static(f"{self._reason}\n\nWaiting for the daemon on "
                     f"{self.app.socket_path}. Start the daemon with "
                     "voice-agent daemon, and the calls show here.",
                     id="wait")
        yield Footer()


class AttachApp(App):
    """Connects to the daemon as the user, and shows the calls. When no
    daemon answers, or the daemon goes away, the app waits for the daemon
    to create the control socket again, and then connects again."""

    TITLE = "voice-agent"
    # Ctrl-P pauses the agent, and the command palette would take Ctrl-P.
    ENABLE_COMMAND_PALETTE = False

    def __init__(self, call_id: str | None = None,
                 socket_path: Path = SOCKET_PATH) -> None:
        self._call_id = call_id
        self.socket_path = socket_path

        self.client: ControlClient = None
        super().__init__()

    def on_mount(self) -> None:
        """Starts connecting to the daemon."""
        self.run_worker(self._connect_run(), exclusive=True,
                        group="connection")

    async def _connect_run(self) -> None:
        # Each pass of the loop is one connection to the daemon.
        while True:
            try:
                async with ControlClient("user", self.socket_path) as client:
                    self.client = client
                    await self._screens_reset(CallSelectScreen())
                    if self._call_id is not None:
                        await self.push_screen(CallScreen(self._call_id))
                        self._call_id = None
                    await client.closed.wait()
                reason = "The daemon closed the connection."
            except ControlError as error:
                reason = f"No daemon answers: {error}."
            self.client = None
            await self._screens_reset(WaitScreen(reason))
            await self._socket_wait()

    async def _screens_reset(self, screen: Screen) -> None:
        # Every screen of the old connection goes, with the workers of the
        # screen, which followed the calls on the old connection.
        while len(self.screen_stack) > 1:
            await self.pop_screen()
        await self.push_screen(screen)

    async def _socket_wait(self) -> None:
        # The daemon creates the control socket once the daemon listens, so
        # a socket that appears, or a stale socket that the daemon replaces,
        # is the moment to connect again.
        # File events name the resolved path, such as /private/var for
        # /var on macOS, so both sides of the comparison are resolved.
        socket_path = self.socket_path.resolve()
        async for changes in watchfiles.awatch(self.socket_path.parent,
                                               debounce=100):
            if any(Path(path).resolve() == socket_path
                   and change in (watchfiles.Change.added,
                                  watchfiles.Change.modified)
                   for change, path in changes):
                return


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run the terminal interface."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("call_id", nargs="?",
                        help="open this call directly")
    args = parser.parse_args(argv)
    AttachApp(args.call_id).run()
