"""The prompt of the terminal interface that asks the user to take over a
call, for the agent or for Claude."""

from dataclasses import dataclass

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Static


@dataclass(frozen=True)
class TakeOverRequest:
    """A request for the user to take over a call.

    `by` is "agent" or "claude". `assist_id` names the assist request that
    the answer goes to, and is None for a request from Claude.
    """

    call_id: str
    by: str
    assist_id: int | None
    reason: str


class AssistPrompt(Horizontal):
    """Shows a request above the screen that is open.

    The prompt never takes the focus, so the text that the user types goes
    where the text went before. The user answers with a click, or with a key
    that types nothing.
    """

    DEFAULT_CSS = """
    AssistPrompt { dock: top; height: auto; padding: 0 1;
                   border: solid $warning; background: $surface; }
    AssistPrompt Static { width: 1fr; }
    AssistPrompt Button { margin-left: 1; }
    """

    def __init__(self, request: TakeOverRequest) -> None:
        self.request = request
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the reason, and the two answers."""
        by = "The agent" if self.request.by == "agent" else "Claude"
        yield Static(Text.assemble(
            (f"{by} asks you to take over call {self.request.call_id}.",
             "bold"), f"\n{self.request.reason}" if self.request.reason
            else ""))
        for label, name in (("Take over ^G", "accept"),
                            ("Decline ^F", "decline")):
            button = Button(label, id=f"assist-{name}",
                            action=f"app.assist_{name}")
            button.can_focus = False
            yield button
