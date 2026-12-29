"""The terminal interface: choose a call, follow the call, and steer the call.

`voice-agent attach` connects to the daemon as the "user" party, and lists
the calls. Enter on a call opens the call: the transcript, the level meters,
and a box for guidance to the agent. Leaving a call only stops following
the call, and the call carries on.

Keys on a call:

- Enter sends the guidance in the box to the agent, as an `assist`.
- Ctrl-P pauses the agent, and resumes the agent.
- Ctrl-C stops the call.
- Escape or Ctrl-L goes back to the list of calls.

`voice-agent attach <call_id>` opens the call directly.
"""

import argparse
import contextlib
from pathlib import Path

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Input, RichLog, Static

from .transcript import log_text, meter_text
from .events import time_parse
from .paths import SOCKET_PATH
from .protocol import ControlClient, ControlError


class CallSelectScreen(Screen):
    """The list of calls, running calls first."""

    BINDINGS = [Binding("r", "refresh", "Refresh"),
                Binding("q", "app.quit", "Quit")]

    def compose(self) -> ComposeResult:
        """Lays out the title, the table of calls, and the keys."""
        yield Static("Calls: Enter opens a call", id="title")
        yield DataTable(cursor_type="row", id="calls")
        yield Footer()

    async def on_mount(self) -> None:
        """Sets up the table, and lists the calls."""
        self.query_one(DataTable).add_columns(
            "call", "state", "to", "goal", "assist", "last said")
        await self.action_refresh()

    async def on_screen_resume(self) -> None:
        """Lists the calls again when a call screen closes."""
        await self.action_refresh()

    async def action_refresh(self) -> None:
        """Ask the daemon for the calls, and show the calls."""
        table = self.query_one(DataTable)
        calls = (await self.app.client.request("list"))["call"]
        table.clear()
        for call in calls:
            last_said = call["last_said"] or {"by": "", "text": ""}
            assist_count = len(call["assist_open"])
            table.add_row(
                call["call_id"], call["state"], call["to"] or "?",
                call["goal"] or "?", str(assist_count) if assist_count else "",
                f'{last_said["by"]}: {last_said["text"]}'
                if last_said["text"] else "",
                key=call["call_id"])

    def on_data_table_row_selected(self, event: DataTable.RowSelected) \
            -> None:
        """Opens the call on the selected row."""
        self.app.push_screen(CallScreen(event.row_key.value))


class CallScreen(Screen):
    """One call: the transcript, the meters, and the guidance box."""

    BINDINGS = [
        Binding("ctrl+c", "stop", "Stop the call", priority=True),
        Binding("ctrl+p", "pause", "Pause or resume", priority=True),
        Binding("escape", "back", "Calls"),
        Binding("ctrl+l", "back", "Calls", show=False, priority=True)]

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id

        self._details: dict = {}
        self._state = "?"
        self._audio = {"input_mode": "agent", "output_mode": "agent"}
        self._started_at = None
        self._levels = {"input": 0.0, "output": 0.0, "is_speech": False}
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the call details, the transcript, the meters, and the
        guidance box."""
        yield Static(id="header")
        yield RichLog(wrap=True, id="transcript")
        yield Static(id="meters")
        yield Input(placeholder="Guidance for the agent. Enter sends.")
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
        self.query_one(RichLog).write(Text("The stream ended.", "dim"))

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
            case "audio":
                self._audio = event["audio"]
        self._header_show()
        if self._started_at is None:
            return
        seconds = (time_parse(event["time"]) - self._started_at) \
            .total_seconds()
        line = log_text(event, seconds)
        if line is not None:
            self.query_one(RichLog).write(line)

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
        """Sends the guidance in the box to the agent."""
        if event.value.strip():
            await self._request("assist", text=event.value.strip())
        event.input.clear()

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


class AttachApp(App):
    """Connects to the daemon as the user, and shows the calls."""

    TITLE = "voice-agent"
    # Ctrl-P pauses the agent, and the command palette would take Ctrl-P.
    ENABLE_COMMAND_PALETTE = False

    def __init__(self, call_id: str | None = None,
                 socket_path: Path = SOCKET_PATH) -> None:
        self._call_id = call_id
        self._socket_path = socket_path

        self.client: ControlClient = None
        self._stack = contextlib.AsyncExitStack()
        super().__init__()

    async def on_mount(self) -> None:
        """Connects to the daemon, and shows the calls."""
        try:
            self.client = await self._stack.enter_async_context(
                ControlClient("user", self._socket_path))
        except ControlError as error:
            self.exit(message=f"Exiting, {error}")
            return
        await self.push_screen(CallSelectScreen())
        if self._call_id is not None:
            await self.push_screen(CallScreen(self._call_id))

    async def on_unmount(self) -> None:
        """Closes the connection to the daemon."""
        await self._stack.aclose()


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run the terminal interface."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("call_id", nargs="?",
                        help="open this call directly")
    args = parser.parse_args(argv)
    AttachApp(args.call_id).run()
