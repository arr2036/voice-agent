"""A phone keypad for the call screen of the terminal interface.

Each key is one line of text, so that the keypad takes four lines beside
the level meters, where buttons with borders would take twelve. A click on
a key posts `Keypad.Pressed`, and the call screen presses the key on the
call.
"""

from textual.app import ComposeResult
from textual.containers import Grid
from textual.message import Message
from textual.widgets import Static

# The keys of a phone keypad, row by row.
_ROWS = ("123", "456", "789", "*0#")


class _Key(Static):
    """One key of the keypad."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(key, classes="key")

    def on_click(self) -> None:
        """Presses the key."""
        self.post_message(Keypad.Pressed(self.key))


class Keypad(Grid):
    """Twelve keys in four rows. A click on a key posts `Keypad.Pressed`."""

    DEFAULT_CSS = """
    Keypad { grid-size: 3 4; grid-gutter: 0 1; width: 11; height: 4; }
    Keypad .key { width: 3; height: 1; content-align: center middle;
                  background: $boost; }
    Keypad .key:hover { background: $accent; }
    """

    class Pressed(Message):
        """A key of the keypad was clicked."""

        def __init__(self, key: str) -> None:
            self.key = key
            super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the keys."""
        for row in _ROWS:
            for key in row:
                yield _Key(key)
