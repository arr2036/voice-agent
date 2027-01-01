"""The search of every transcript in the terminal interface."""

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Input, Static

from .callscreen import CallScreen
from .protocol import ControlError

# The most matches that the table shows.
_LIMIT = 100

# The width at which a line that matches wraps.
_WRAP_WIDTH = 85

# Who or what holds the text of a match, by the type of the event.
_LABELS = {"call.started": "Goal", "assist.request": "Request",
           "assist.action": "Guidance", "call.stopped": "End",
           "call.verdict": "Verdict"}
_SPEAKERS = {"other": "Them", "agent": "Agent", "user": "You"}


def _label(match: dict) -> str:
    if match["type"] == "line.said":
        return _SPEAKERS[match["by"]]
    return _LABELS[match["type"]]


def _count(number: int, one: str, many: str) -> str:
    return f"{number} {one if number == 1 else many}"


class SearchScreen(Screen):
    """Searches while the user types, and opens a call at the line that
    matches. Escape on the call comes back to the matches."""

    DEFAULT_CSS = """
    SearchScreen #matches { height: 1fr; }
    SearchScreen #count { height: 1; padding: 0 1; color: $text-muted; }
    """

    # The box keeps the focus, so the keys that move through the matches go
    # to the table from here.
    BINDINGS = [
        Binding("enter", "open", "Open", key_display="⏎", priority=True),
        Binding("up", "move('up')", show=False, priority=True),
        Binding("down", "move('down')", show=False, priority=True),
        Binding("pageup", "move('pageup')", show=False, priority=True),
        Binding("pagedown", "move('pagedown')", show=False, priority=True),
        Binding("escape", "back", "Calls")]

    def __init__(self) -> None:
        self._matches: list[dict] = []
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the box, the count, and the matches."""
        yield Input(placeholder='Search every call, such as: refund '
                                '"reference number"', max_length=200)
        yield Static(id="count")
        yield DataTable(cursor_type="row", id="matches")
        yield Footer()

    def on_mount(self) -> None:
        """Sets up the table."""
        table = self.query_one(DataTable)
        table.can_focus = False
        table.add_column("call")
        table.add_column("who")
        table.add_column("text", width=_WRAP_WIDTH)
        self.query_one(Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Searches again. A newer text stops the search for an older one."""
        self.run_worker(self._find(event.value), group="search",
                        exclusive=True)

    async def _find(self, text: str) -> None:
        reply = {"match": [], "more": False}
        if text:
            try:
                reply = await self.app.client.request("call.search", text=text,
                                                      limit=_LIMIT)
            except ControlError as error:
                self.notify(str(error), severity="error")
        self._matches = reply["match"]
        table = self.query_one(DataTable)
        table.clear()
        for match in self._matches:
            line = Text(match["text"])
            for start, end in match["highlight"]:
                line.stylize("bold yellow", start, end)
            table.add_row(match["call_id"], _label(match), line, height=None)
        calls = len({match["call_id"] for match in self._matches})
        count = f"{'The first ' if reply['more'] else ''}" \
            f"{_count(len(self._matches), 'match', 'matches')} in " \
            f"{_count(calls, 'call', 'calls')}"
        self.query_one("#count", Static).update(count if text else "")

    def action_move(self, key: str) -> None:
        """Moves through the matches while the box keeps the focus."""
        table = self.query_one(DataTable)
        {"up": table.action_cursor_up, "down": table.action_cursor_down,
         "pageup": table.action_page_up,
         "pagedown": table.action_page_down}[key]()

    def action_open(self) -> None:
        """Opens the call of the selected match, at the line."""
        if self._matches:
            self._open(self.query_one(DataTable).cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) \
            -> None:
        """Opens the call of the match that the user clicks."""
        self._open(event.cursor_row)

    def _open(self, row: int) -> None:
        match = self._matches[row]
        self.app.push_screen(CallScreen(match["call_id"],
                                        show_seq=match["seq"]))

    def action_back(self) -> None:
        """Goes back to the list of calls."""
        self.app.pop_screen()
