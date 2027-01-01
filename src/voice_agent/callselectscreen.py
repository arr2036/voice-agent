"""The list of calls in the terminal interface."""

import asyncio
import functools

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Static

from .callscreen import CallScreen
from .deletescreen import DeleteScreen
from .newcall import NewCallScreen
from .protocol import ControlClient, ControlError
from .searchscreen import SearchScreen
from .summary import CallSummary

# The width at which the goal and the last words of a call wrap in the list
# of calls.
_WRAP_WIDTH = 80

# The most calls that one `call.list` returns: the size of a page of the
# list, and of each request while Ctrl-D counts every ended call.
_PAGE_MAX = 100

# The fewest calls that one page of the list loads, for a window that has
# not been measured yet.
_PAGE_MIN = 10

# The events that change a `list` entry, which the list follows.
_LIST_EVENTS = ["call.started", "call.state", "line.said", "audio.modify",
                "assist.request", "assist.action",
                "assist.timeout"]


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
                Binding("ctrl+f", "search", "Search"),
                Binding("ctrl+o", "app.headset_choose", "Headset"),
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
                self.app.call_event_take(call_id, message["event"])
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

    def action_search(self) -> None:
        """Opens the search of every transcript."""
        self.app.push_screen(SearchScreen())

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
        call = await self._call_started()
        if call is not None:
            self.app.push_screen(NewCallScreen(call), self.app.call_open)

    async def action_call_redial(self) -> None:
        """Starts the selected call again, with the same details, with the
        user listening as the user chose last."""
        call = await self._call_started()
        if call is not None:
            await self.app.call_redial(call)

    async def _call_started(self) -> dict | None:
        """Return the `call.started` event of the selected call, or None."""
        call_id = self._selected()
        if call_id is None:
            return None
        try:
            reply = await self.app.client.request(
                "call.get", call_id=call_id, event={"call.started": {}})
        except ControlError as error:
            self.notify(str(error), severity="error")
            return None
        if not reply["event"]:
            self.notify("The call has no details to start again from",
                        severity="warning")
            return None
        return reply["event"][0]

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
