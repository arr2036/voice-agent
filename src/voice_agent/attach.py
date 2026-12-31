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
- Ctrl-L listens in: the user hears the call, and the agent talks. Ctrl-L
  again stops listening. On a call that the user has taken over, Ctrl-L
  hands the call back to the agent, and the user keeps listening.
- Ctrl-T takes the call over: the user talks on the headset, and the agent
  stays silent and follows the call. Ctrl-T again hands the call back to
  the agent.
- Ctrl-U makes the voice of the other person louder in the headset of the
  user, and Ctrl-D makes the voice of the other person quieter, by
  `GAIN_STEP_DB` for each press.
- Ctrl-P pauses the agent, and resumes a paused agent.
- Ctrl-C stops the call.
- Ctrl-R plays the recording of every line of the transcript in order, and
  Ctrl-R again stops the replay. A click on a line plays the line.
- Escape goes back to the list of calls.

Each key shows only while the key would change the call.

On the list of calls, Ctrl-N opens the form for a new call, as Enter does
on an empty list, and Ctrl-E opens the form filled from the selected call,
to start the call again. Ctrl-Y starts the selected call again at once,
with the same details. Ctrl-E and Ctrl-Y on a call do the same. Backspace or
Delete deletes the selected call with the transcript and the recordings of
the call, once confirmed, Ctrl-D deletes every ended call, once confirmed,
Ctrl-C stops the selected call, and Ctrl-Q quits. Ctrl-S on the form starts the
call and opens the call, and Escape goes back to the list.

On any screen, Ctrl-C twice within `QUIT_WINDOW_S` quits. The first Ctrl-C
still stops a running call.

`voice-agent attach <call_id>` opens the call directly.
"""

import argparse
import asyncio
import functools
import os
import sys
import time
from asyncio.subprocess import Process
from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Input, Static

from .summary import CallSummary
from .transcript import audio_text, log_text, meter_text
from .events import time_parse
from .folderwatch import FolderWatch
from .deletescreen import DeleteScreen
from .keypadwidget import Keypad
from .newcall import NewCallScreen, redial_request
from .validation import document
from .paths import SOCKET_PATH
from .protocol import (PROTOCOL_VERSION, ControlClient, ControlError,
                       DaemonAbsentError)


# The most seconds between two presses of Ctrl-C that quit the app.
QUIT_WINDOW_S = 1.0

# The change of the headset gain for each press of Ctrl-U or Ctrl-D.
GAIN_STEP_DB = 3.0

# The input and output modes of each audio mode of a call.
_AUDIO_MODES = {"agent": ("agent", "agent"),
                "listen_in": ("agent+user", "agent"),
                "take_over": ("agent+user", "user")}

# The audio modes that Ctrl-L and Ctrl-T switch to, from each audio mode.
_AUDIO_KEYS = {"agent": {"ctrl+l": "listen_in", "ctrl+t": "take_over"},
               "listen_in": {"ctrl+l": "agent", "ctrl+t": "take_over"},
               "take_over": {"ctrl+l": "listen_in", "ctrl+t": "agent"}}

# The width at which the goal and the last words of a call wrap in the list
# of calls.
_WRAP_WIDTH = 80

# The range of the headset gain, from the schema of `call.assist`.
_GAIN_SCHEMA = document("requests.json")["components"]["schemas"][
    "AudioUpdate"]["properties"]["headset_gain_db"]
HEADSET_GAIN_DB_MIN = _GAIN_SCHEMA["minimum"]
HEADSET_GAIN_DB_MAX = _GAIN_SCHEMA["maximum"]

# The most calls that one `call.list` returns: the size of a page of the
# list, and of each request while Ctrl-D counts every ended call.
_PAGE_MAX = 100

# The fewest calls that one page of the list loads, for a window that has
# not been measured yet.
_PAGE_MIN = 10

# The events that change a `list` entry, which the list follows.
_LIST_EVENTS = ["call.started", "call.state", "line.said", "audio.modify",
                "assist.request", "assist.action"]


class CallSelectScreen(Screen):
    """The list of calls, running calls first, kept up to date as the calls
    change."""

    # Every shortcut takes Ctrl, because the call screen and the form for a
    # new call have a text box with the focus, where a plain letter types.
    BINDINGS = [Binding("ctrl+n", "call_new", "New call"),
                Binding("backspace,delete", "call_delete", "Delete call",
                        key_display="⌫"),
                Binding("ctrl+d", "calls_delete", "Delete all"),
                Binding("ctrl+e", "call_retry", "Retry"),
                Binding("ctrl+y", "call_redial", "Redial"),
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
                if is_new or message["event"]["type"] == "call.state":
                    self._rows_sort()
                    # The keys follow the state of the selected call, such
                    # as Stop call, which goes when the call ends.
                    self.refresh_bindings()

    async def _page_load(self) -> None:
        """Load the next page of older calls: as many rows as the table
        shows at once."""
        async with self._paging:
            table = self.query_one(DataTable)
            fields = {"limit": min(max(table.size.height, _PAGE_MIN),
                                   _PAGE_MAX)}
            if self._summaries:
                # Running calls come on the first page, so the oldest row
                # is the cursor for the ended calls older than every row.
                fields["before"] = min(self._summaries)
            reply = await self._client.request("call.list", **fields)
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
        self.app.push_screen(NewCallScreen(), self.app.call_open)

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
        """Stops the selected call, or quits on a second Ctrl-C."""
        if self.app.interrupt_press():
            return
        try:
            await self.app.client.request("call.stop",
                                          call_id=self._selected(),
                                          reason="stopped from the terminal")
        except ControlError as error:
            self.notify(str(error), severity="error")

    async def action_call_retry(self) -> None:
        """Opens the form for a new call, filled from the selected call."""
        call, _ = await self._call_events()
        if call is not None:
            self.app.push_screen(NewCallScreen(call), self.app.call_open)

    async def action_call_redial(self) -> None:
        """Starts the selected call again, with the same details, in the
        audio modes that the call had last."""
        call, audio = await self._call_events()
        if call is not None:
            await self.app.call_redial(call, audio)

    async def _call_events(self) -> tuple[dict | None, dict | None]:
        """Return the `call.started` event of the selected call, and the
        audio settings of the call at the end, or None for each."""
        call_id = self._selected()
        if call_id is None:
            return None, None
        try:
            reply = await self.app.client.request(
                "call.get", call_id=call_id,
                event={"call.started": {}, "audio.modify": {}})
        except ControlError as error:
            self.notify(str(error), severity="error")
            return None, None
        events = reply["event"]
        if not events or events[0]["type"] != "call.started":
            self.notify("The call has no details to start again from",
                        severity="warning")
            return None, None
        return events[0], events[-1]["audio"]

    def action_calls_delete(self) -> None:
        """Asks before every ended call is deleted."""
        if self._client is not None:
            self.run_worker(self._calls_delete_ask(), group="delete-all")

    async def _calls_delete_ask(self) -> None:
        # The list holds only the calls that fit the window, so the IDs of
        # every ended call come from the daemon, page by page.
        call_ids: list[str] = []
        fields = {"limit": _PAGE_MAX}
        while True:
            reply = await self._client.request("call.list", **fields)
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
                await self.app.client.request("call.delete", call_id=call_id)
            except ControlError as error:
                self.notify(str(error), severity="error")


# A line of the guidance box that starts with this presses keys on the phone
# keypad, as in "#keys 1".
_KEYS_PREFIX = "#keys"

# The program that plays a recording, on the default output of the Mac.
PLAYER = ("afplay",)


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

    def __init__(self, text: Text, audio_path: str | None = None,
                 seq: int | None = None) -> None:
        self.audio_path = audio_path
        # The `seq` of the event that the line shows.
        self.seq = seq
        self._text = text
        super().__init__(classes="-has-audio" if audio_path else "")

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
        if self.audio_path is not None:
            self.screen.playback_toggle(self)


class CallScreen(Screen):
    """One call: the transcript, the meters, the keypad, and the guidance
    box."""

    DEFAULT_CSS = """
    CallScreen #bottom { height: auto; }
    CallScreen #meters { width: 1fr; }
    """

    # The keys have priority over the guidance box, which takes the focus.
    BINDINGS = [
        # One key, several labels: the screen shows the binding that fits
        # the audio mode of the call.
        Binding("ctrl+l", "audio('ctrl+l', 'listen_in')", "Listen in",
                priority=True),
        Binding("ctrl+l", "audio('ctrl+l', 'agent')", "Stop listening",
                priority=True),
        Binding("ctrl+t", "audio('ctrl+t', 'take_over')", "Take over",
                priority=True),
        Binding("ctrl+t", "audio('ctrl+t', 'agent')", "Hand back",
                priority=True),
        Binding("ctrl+u", f"gain({GAIN_STEP_DB})", "Louder", priority=True),
        Binding("ctrl+d", f"gain({-GAIN_STEP_DB})", "Quieter", priority=True),
        Binding("ctrl+c", "stop", "Stop the call", priority=True),
        # One key, two labels: the screen shows the binding that fits.
        Binding("ctrl+p", "pause('none')", "Pause", priority=True),
        Binding("ctrl+p", "pause('agent')", "Resume", priority=True),
        Binding("ctrl+r", "replay", "Replay", priority=True),
        Binding("ctrl+r", "replay_stop", "Stop replay", priority=True),
        Binding("ctrl+e", "retry", "Retry", priority=True),
        Binding("ctrl+y", "redial", "Redial", priority=True),
        Binding("escape", "back", "Calls")]

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id

        self._details: dict = {}
        self._state = "?"
        self._audio = {"input_mode": "agent", "output_mode": "agent"}
        self._started_at = None
        self._levels = {"from_line": 0.0, "to_line": 0.0, "is_speech": False}
        self._player: Process | None = None
        self._playing: TranscriptLine | None = None
        self._is_replaying = False
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the call details, the transcript, the meters, and the
        guidance box."""
        yield Static(id="header")
        yield VerticalScroll(id="transcript")
        # The keypad sits in the bottom right, beside the meters.
        with Horizontal(id="bottom"):
            yield Static(id="meters")
            yield Keypad()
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
        async for event in self.app.client.subscribe(self.call_id):
            self._event_show(event)
        self._line_add(TranscriptLine(Text("The stream ended.", "dim")))

    def _event_show(self, event: dict) -> None:
        # The line of an audio.modify event names the change from the
        # settings before the event.
        audio_before = self._audio
        match event["type"]:
            case "audio.levels":
                self._levels = event
                self._meters_show()
                return
            case "call.started":
                self._details = event
                self._audio = {name: event["audio"][name]
                               for name in ("input_mode", "output_mode",
                                            "headset_gain_db")}
                self._started_at = time_parse(event["time"])
            case "call.state":
                self._state = event["state"]
                if self._state == "ended":
                    self._controls_hide()
                    # No `audio.levels` event follows the end of a call, so the
                    # meters would hold the last reading.
                    self._levels = {"from_line": 0.0, "to_line": 0.0,
                                    "is_speech": False}
                    self._meters_show()
            case "audio.modify":
                self._audio = event["audio"]
                self.refresh_bindings()
            case "line.interrupted":
                # Nobody heard the queued pieces, so the transcript drops the
                # words of the pieces.
                for line in self.lines:
                    if line.seq in event["unplayed_said_seq"]:
                        line.remove()
        # While the agent has the call, the keypad collects keys for the
        # agent.
        self.query_one(Keypad).is_collecting = \
            self._audio["output_mode"] == "agent"
        self._header_show()
        if self._started_at is None:
            return
        seconds = (time_parse(event["time"]) - self._started_at) \
            .total_seconds()
        line = log_text(event, seconds, audio_before)
        if line is not None:
            self._line_add(TranscriptLine(line, event.get("audio_path"),
                                          event.get("seq")))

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
        """Plays the recording of every line in order."""
        self.playback_stop()
        self._playback_run(self._replay())

    def action_replay_stop(self) -> None:
        """Stops the replay."""
        self.playback_stop()

    def _playback_run(self, playback) -> None:
        # One playback runs at a time, so a new playback stops the one
        # before.
        self.run_worker(playback, group="playback", exclusive=True)

    async def _replay(self) -> None:
        self._is_replaying = True
        self.refresh_bindings()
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
            self.refresh_bindings()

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
        # An ended call takes no guidance or keys, and cannot stop or pause.
        self.query_one(Input).display = False
        self.query_one(Keypad).display = False
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        """Leaves out the keys that steer the call once the call has ended,
        and an audio key that would not change the modes."""
        if action in ("stop", "pause", "audio", "gain") \
                and self._state == "ended":
            return False
        match action:
            case "gain":
                return self._gain_is_allowed(parameters[0])
            case "replay" | "replay_stop":
                return self._is_replaying == (action == "replay_stop")
            case "pause":
                return self._is_paused == (parameters[0] == "agent")
            case "audio":
                key, target = parameters
                return _AUDIO_KEYS[self._audio_mode()][key] == target
        return True

    def _gain_is_allowed(self, step_db: float) -> bool:
        # A call that an older daemon logged has no headset gain to change.
        gain_db = self._audio.get("headset_gain_db")
        return gain_db is not None \
            and HEADSET_GAIN_DB_MIN <= gain_db + step_db <= HEADSET_GAIN_DB_MAX

    @property
    def _is_paused(self) -> bool:
        """Whether the agent is paused, with `output_mode` `none`, so that
        nobody speaks to the other person."""
        return self._audio["output_mode"] == "none"

    def _audio_mode(self) -> str:
        # The user talks only on a call that the user has taken over, and
        # hears every call that the user listens in on.
        if self._audio["output_mode"] == "user":
            return "take_over"
        if "user" in self._audio["input_mode"]:
            return "listen_in"
        return "agent"

    def _header_show(self) -> None:
        goal = self._details.get("brief", {}).get("goal", "")
        self.query_one("#header", Static).update(Text.assemble(
            (f"{self.call_id}  ", "bold"), (self._state, "bold yellow"),
            ("  PAUSED" if self._state == "listening.paused" else "",
             "bold red"),
            ("  ON HOLD" if self._state == "listening.hold" else "",
             "bold magenta"),
            f"  to {self._details.get('to', '?')}  ",
            (audio_text(self._audio), "dim"),
            f"\n{goal}"))

    def _meters_show(self) -> None:
        # During a take-over, the voice that goes to the line is the user's.
        speaker = "You" if self._audio["output_mode"] == "user" else "Agent"
        self.query_one("#meters", Static).update(Text("\n").join([
            meter_text("Them", self._levels["from_line"], "from the line",
                       self._levels["is_speech"]),
            meter_text(speaker, self._levels["to_line"], "to the line")]))

    async def _request(self, command: str, **fields) -> None:
        try:
            await self.app.client.request(command, call_id=self.call_id,
                                          **fields)
        except ControlError as error:
            self.notify(str(error), severity="error")

    def on_key(self, event) -> None:
        """Presses a key of the keypad typed while the guidance box does not
        have the focus."""
        if not isinstance(self.focused, Input) and event.character \
                and self.query_one(Keypad).press(event.character):
            event.stop()

    async def on_keypad_pressed(self, message: Keypad.Pressed) -> None:
        """Presses the clicked key on the call."""
        await self._request("call.assist", keys=message.key)

    async def on_keypad_entered(self, message: Keypad.Entered) -> None:
        """Passes the keys collected while the agent had the call to the
        agent, which presses the keys when the call asks for them."""
        await self._request("call.assist",
                            text=f"The user entered the keys {message.keys} "
                                 "on the keypad. Press the keys when the "
                                 "call asks for them.")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """Sends the guidance in the box to the agent. A line that starts
        with `#keys`, such as `#keys 1`, presses keys on the phone keypad."""
        text = event.value.strip()
        if text.startswith(_KEYS_PREFIX):
            await self._request("call.assist",
                                keys=text[len(_KEYS_PREFIX):].strip())
        elif text:
            await self._request("call.assist", text=text)
        event.input.clear()

    async def action_audio(self, _key: str, target: str) -> None:
        """Switches the audio mode: agent only, listen in, or take over.

        `_key` names the key of the binding, for `check_action`.
        """
        input_mode, output_mode = _AUDIO_MODES[target]
        await self._request("call.assist", audio={"input_mode": input_mode,
                                             "output_mode": output_mode})

    async def action_gain(self, step_db: float) -> None:
        """Raises or lowers the headset gain on the voice of the other person
        by `step_db`."""
        await self._request("call.assist", audio={
            "headset_gain_db": self._audio["headset_gain_db"] + step_db})

    async def action_redial(self) -> None:
        """Starts this call again, with the same details."""
        if self._details:
            await self.app.call_redial(self._details, self._audio)

    def action_retry(self) -> None:
        """Opens the form for a new call, filled from this call."""
        if self._details:
            self.app.push_screen(NewCallScreen(self._details),
                                 self.app.call_open)

    async def action_stop(self) -> None:
        """Stops the call, or quits on a second Ctrl-C."""
        if self.app.interrupt_press():
            return
        await self._request("call.stop", reason="stopped from the terminal")

    async def action_pause(self, output_mode: str) -> None:
        """Pauses the agent with `output_mode` `none`, or resumes the agent
        with `output_mode` `agent`."""
        await self._request("call.assist", audio={"output_mode": output_mode})

    def action_back(self) -> None:
        """Goes back to the list of calls. The call carries on."""
        self.app.pop_screen()


class _DaemonOldError(ControlError):
    """The daemon speaks an older protocol than attach."""


class WaitScreen(Screen):
    """Shown while no daemon answers on the control socket."""

    BINDINGS = [Binding("ctrl+q", "app.quit", "Quit")]

    def __init__(self, reason: str) -> None:
        self._reason = reason
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the reason, and what the screen waits for."""
        yield Static(f"{self._reason}\n\nWaiting for the daemon on "
                     f"`{self.app.socket_path}`. Start the daemon with "
                     "`voice-agent daemon`.",
                     id="wait", markup=False)
        yield Footer()


class AttachApp(App):
    """Connects to the daemon as the user, and shows the calls. When no
    daemon answers, or the daemon goes away, the app waits for the daemon
    to create the control socket again, and then connects again."""

    TITLE = "voice-agent"
    # Textual draws the "tall" border of a field with partial block
    # characters, which many terminal fonts draw narrower than a cell, so the
    # edge shows as a stray bar beside the field. A solid border uses box
    # line characters, which every font draws whole.
    CSS = """
    Input, TextArea, ToggleButton, SelectCurrent, SelectOverlay {
        border: solid $border-blurred;
    }
    Input:focus, TextArea:focus, ToggleButton:focus,
    Select:focus > SelectCurrent, SelectOverlay:focus {
        border: solid $border;
    }
    /* Scrollbars in greys of the text colour, which adds no colour of its
       own to the screen. */
    * {
        scrollbar-background: $surface;
        scrollbar-background-hover: $surface;
        scrollbar-background-active: $surface;
        scrollbar-color: $foreground 20%;
        scrollbar-color-hover: $foreground 35%;
        scrollbar-color-active: $foreground 50%;
        scrollbar-corner-color: $surface;
    }
    """
    # Ctrl-P pauses the agent, and the command palette would take Ctrl-P.
    ENABLE_COMMAND_PALETTE = False
    # A screen key on Ctrl-C, such as the stop key, goes first. Ctrl-C comes
    # here on a screen where Ctrl-C has nothing to stop.
    BINDINGS = [Binding("ctrl+c", "interrupt", "Quit", show=False)]

    def __init__(self, call_id: str | None = None,
                 socket_path: Path = SOCKET_PATH) -> None:
        self._call_id = call_id
        self.socket_path = socket_path

        self.client: ControlClient = None
        # Set when attach exits to run again as the newer code on disk.
        self.is_restart = False
        self._interrupted_at = -float("inf")
        super().__init__()

    def interrupt_press(self) -> bool:
        """Count a press of Ctrl-C, and quit on the second press within
        `QUIT_WINDOW_S`. Return whether the app quits."""
        now = time.monotonic()
        is_quit = now - self._interrupted_at <= QUIT_WINDOW_S
        self._interrupted_at = now
        if is_quit:
            self.exit()
        return is_quit

    def action_interrupt(self) -> None:
        """Quits on a second Ctrl-C, and says so on the first."""
        if not self.interrupt_press():
            self.notify("Press Ctrl-C again to quit")

    def on_mount(self) -> None:
        """Starts connecting to the daemon."""
        self.run_worker(self._connect_run(), exclusive=True,
                        group="connection")

    async def _connect_run(self) -> None:
        # The daemon creates the control socket once the daemon listens, so a
        # change to the folder of the socket is the moment to connect again.
        # The watch starts before each attempt to connect, so a daemon that
        # starts after a failed attempt is never missed.
        self.socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Each pass of the loop is one connection to the daemon.
        while True:
            with FolderWatch(self.socket_path.parent) as watch:
                try:
                    async with ControlClient("user",
                                             self.socket_path) as client:
                        # A daemon with newer messages needs the newer
                        # attach, which the code on disk holds.
                        if client.protocol > PROTOCOL_VERSION:
                            self.is_restart = True
                            self.exit()
                            return
                        if client.protocol < PROTOCOL_VERSION:
                            raise _DaemonOldError(
                                f"The daemon speaks protocol "
                                f"{client.protocol}, older than protocol "
                                f"{PROTOCOL_VERSION} of attach. Restart the "
                                "daemon.")
                        self.client = client
                        await self._screens_reset(CallSelectScreen())
                        if self._call_id is not None:
                            await self.push_screen(CallScreen(self._call_id))
                            self._call_id = None
                        await client.closed.wait()
                    reason = "The daemon closed the connection."
                except DaemonAbsentError:
                    reason = "No daemon answered."
                except _DaemonOldError as error:
                    reason = str(error)
                except ControlError as error:
                    reason = f"The daemon refused the connection: {error}."
                self.client = None
                await self._screens_reset(WaitScreen(reason))
                await watch.changed()

    async def call_redial(self, call: dict, audio: dict) -> None:
        """Starts the call of the `call.started` event again, in the modes of
        `audio`, and opens the new call."""
        try:
            reply = await self.client.request("call.start",
                                              **redial_request(call, audio))
        except ControlError as error:
            self.notify(str(error), severity="error")
            return
        self.call_open(reply["call_id"])

    def call_open(self, call_id: str | None) -> None:
        """Opens a call that the form for a new call started, if any."""
        if call_id is None:
            return
        # A call screen sits directly on the list of calls, so that Escape
        # goes back to the list. A call started from a call, as a retry
        # does, takes the place of that call.
        if isinstance(self.screen, CallScreen):
            self.switch_screen(CallScreen(call_id))
        else:
            self.push_screen(CallScreen(call_id))

    async def _screens_reset(self, screen: Screen) -> None:
        # Every screen of the old connection goes, with the workers of the
        # screen, which followed the calls on the old connection.
        while len(self.screen_stack) > 1:
            await self.pop_screen()
        await self.push_screen(screen)


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run the terminal interface."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("call_id", nargs="?",
                        help="open this call directly")
    args = parser.parse_args(argv)
    app = AttachApp(args.call_id)
    app.run()
    if app.is_restart:
        # Textual has restored the terminal, so the new process starts on a
        # clean screen.
        os.execv(sys.executable, [sys.executable, *sys.argv])
