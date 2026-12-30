"""The dialog of the terminal interface that asks before calls are
deleted."""

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static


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
