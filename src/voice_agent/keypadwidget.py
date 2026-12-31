"""A phone keypad for the call screen of the terminal interface.

Each key is one line of text, so that the keypad takes nine lines beside
the level meters, where buttons with borders of their own would take
fifteen.

While the user has the call, a click on a key posts `Keypad.Pressed`, and
the call screen presses the key on the call at once. While the agent has
the call, the keypad collects the keys, shows the keys in the border, and
posts `Keypad.Entered` with every key once no key follows for
`KEYS_PAUSE_S`. The call screen then passes the keys to the agent, which
presses the keys when the call asks for them.
"""

from textual.app import ComposeResult
from textual.containers import Grid
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Static

# The pause after the last key that ends the keys for the agent.
KEYS_PAUSE_S = 2.0

# The keys of a phone keypad, row by row.
_ROWS = ("123", "456", "789", "*0#")


class _Key(Static):
    """One key of the keypad."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(key, classes="key")

    def on_click(self) -> None:
        """Presses the key."""
        self.parent.press(self.key)


class Keypad(Grid):
    """Twelve keys in four rows.

    `is_collecting` is set while the agent has the call: the keypad then
    collects the keys for `Keypad.Entered`, in place of `Keypad.Pressed`
    for each key.
    """

    # Four rows of keys, a line between the rows, and a border: nine lines
    # in all.
    DEFAULT_CSS = """
    Keypad { grid-size: 3 4; grid-gutter: 1 1; width: 21; height: 9;
             border: round $border; padding: 0 1; }
    Keypad .key { width: 5; height: 1; content-align: center middle;
                  background: $boost; text-style: bold; }
    Keypad .key:hover { background: $accent; }
    """

    class Pressed(Message):
        """A key of the keypad was clicked."""

        def __init__(self, key: str) -> None:
            self.key = key
            super().__init__()

    class Entered(Message):
        """The keys clicked while the agent had the call, after the pause
        that ends the keys."""

        def __init__(self, keys: str) -> None:
            self.keys = keys
            super().__init__()

    def __init__(self) -> None:
        self.is_collecting = False
        self._keys = ""
        self._timer: Timer | None = None
        super().__init__()

    def press(self, key: str) -> None:
        """Press `key` at once, or collect `key` while the agent has the
        call."""
        if not self.is_collecting:
            self.post_message(Keypad.Pressed(key))
            return
        self._keys += key
        self.border_title = self._keys
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.set_timer(KEYS_PAUSE_S, self._keys_end)

    def _keys_end(self) -> None:
        keys, self._keys = self._keys, ""
        self._timer = None
        self.border_title = None
        self.post_message(Keypad.Entered(keys))

    def compose(self) -> ComposeResult:
        """Lays out the keys."""
        for row in _ROWS:
            for key in row:
                yield _Key(key)
