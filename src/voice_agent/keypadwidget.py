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

import functools

from textual.app import ComposeResult
from textual.containers import Grid
from textual.message import Message
from textual.screen import Screen
from textual.timer import Timer
from textual.widgets import Input, Static

from .tools import KEYS_MAX

# The pause after the last key that ends the keys for the agent.
KEYS_PAUSE_S = 2.0

# The most keys that the border shows. Older keys scroll off to the left,
# behind an ellipsis.
_TITLE_KEYS_MAX = 14

# How long a key stays lit after a press.
_FLASH_S = 0.15

# The key of each letter on a phone keypad.
_LETTER_KEYS = {letter: key for key, letters in (
    ("2", "abc"), ("3", "def"), ("4", "ghi"), ("5", "jkl"), ("6", "mno"),
    ("7", "pqrs"), ("8", "tuv"), ("9", "wxyz")) for letter in letters}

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

    def flash(self) -> None:
        """Lights the key for a moment, to show the press."""
        self.add_class("-pressed")
        self.set_timer(_FLASH_S, functools.partial(self.remove_class,
                                                   "-pressed"))


class Keypad(Grid):
    """Twelve keys in four rows.

    `is_collecting` is set while the agent has the call: the keypad then
    collects the keys for `Keypad.Entered`, in place of `Keypad.Pressed`
    for each key. While the keypad has the focus, a typed digit, `*`, or `#`
    presses the key, and a typed letter presses the key of the letter, as
    on a phone.
    """

    can_focus = True

    # Four rows of keys, a line between the rows, and a border: nine lines
    # in all.
    DEFAULT_CSS = """
    Keypad { grid-size: 3 4; grid-gutter: 1 1; width: 21; height: 9;
             border: solid $foreground 30%; padding: 0 1; }
    Keypad:focus { border: solid $border; }
    Keypad .key { width: 5; height: 1; content-align: center middle;
                  background: $boost; text-style: bold; }
    Keypad .key:hover { background: $accent 50%; }
    Keypad .key.-pressed { background: $accent; }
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

    def press(self, key: str) -> bool:
        """Press `key` at once, or collect `key` while the agent has the
        call. Return whether the keypad took `key`: a hidden keypad, after
        the call ends, takes no key."""
        found = [child for child in self.query(_Key) if child.key == key]
        if not found or not self.display:
            return False
        found[0].flash()
        if not self.is_collecting:
            self.post_message(Keypad.Pressed(key))
            return True
        self._keys += key
        # One keys_press presses at most KEYS_MAX keys, so a full set of keys
        # goes to the agent at once, and the next key starts a new set.
        if len(self._keys) >= KEYS_MAX:
            if self._timer is not None:
                self._timer.stop()
            self._keys_end()
            return True
        self.border_title = self._keys if len(self._keys) <= _TITLE_KEYS_MAX \
            else "…" + self._keys[1 - _TITLE_KEYS_MAX:]
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.set_timer(KEYS_PAUSE_S, self._keys_end)
        return True

    def _keys_end(self) -> None:
        keys, self._keys = self._keys, ""
        self._timer = None
        self.border_title = None
        self.post_message(Keypad.Entered(keys))

    def on_key(self, event) -> None:
        """Presses the key of a typed digit, `*`, `#`, or letter."""
        character = (event.character or "").lower()
        if self.press(_LETTER_KEYS.get(character, character)):
            event.stop()

    def compose(self) -> ComposeResult:
        """Lays out the keys."""
        for row in _ROWS:
            for key in row:
                yield _Key(key)


class KeyRoutingScreen(Screen):
    """A screen with a guidance box and a keypad, neither of which has the
    focus at first.

    A digit, `*`, or `#` typed while neither has the focus goes to the
    keypad, and a letter to the guidance box. The widget then keeps the
    focus, and the typing that follows goes to the widget. A click anywhere
    else takes the focus from both.
    """

    def on_key(self, event) -> None:
        """Gives a key typed while neither the guidance box nor the keypad
        has the focus to one of them."""
        character = event.character or ""
        if isinstance(self.focused, (Input, Keypad)) or not character:
            return
        keypad = self.query_one(Keypad)
        if keypad.press(character):
            keypad.focus()
            event.stop()
        elif character.isalpha():
            box = self.query_one(Input)
            box.focus()
            box.insert_text_at_cursor(character)
            event.stop()

    def on_click(self, event) -> None:
        """Takes the focus from the guidance box and the keypad on a click
        anywhere else."""
        if not any(isinstance(node, (Input, Keypad))
                   for node in event.widget.ancestors_with_self):
            self.set_focus(None)
