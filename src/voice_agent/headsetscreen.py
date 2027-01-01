"""The form for the headset of the terminal interface."""

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Checkbox, Footer, Label, Select

from .audio import device_names
from .headsetsettings import HeadsetSettings


class HeadsetScreen(Screen[HeadsetSettings | None]):
    """Chooses the microphone and the speaker. The form closes with the new
    settings, or with None."""

    DEFAULT_CSS = """
    HeadsetScreen VerticalScroll { padding: 0 1; }
    HeadsetScreen Label { margin-top: 1; text-style: bold; }
    """

    BINDINGS = [
        Binding("ctrl+s", "save", "Save", priority=True),
        Binding("escape", "cancel", "Cancel")]

    def __init__(self, settings: HeadsetSettings) -> None:
        self._settings = settings
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the devices and the options."""
        with VerticalScroll():
            for kind, label in (("input", "Microphone"),
                                ("output", "Speaker")):
                names = device_names(kind)
                device = getattr(self._settings, f"{kind}_device")
                if device is not None and device not in names:
                    # A device that is not connected now stays the choice.
                    names.append(device)
                yield Label(label)
                yield Select([(name, name) for name in names],
                             prompt="System default",
                             value=Select.NULL if device is None else device,
                             id=f"{kind}-device")
            yield Checkbox("Open the microphone and the speaker as two "
                           "streams (not for a Bluetooth headset)",
                           self._settings.separate_streams, id="separate")
            yield Checkbox("No headphones: mute the microphone while the "
                           "speaker plays a voice",
                           self._settings.mute_while_speaking, id="mute")
        yield Footer()

    def _device(self, kind: str) -> str | None:
        value = self.query_one(f"#{kind}-device", Select).value
        return None if value is Select.NULL else value

    def action_save(self) -> None:
        """Closes the form with the settings of the form."""
        self.dismiss(HeadsetSettings(
            self._device("input"), self._device("output"),
            self.query_one("#separate", Checkbox).value,
            self.query_one("#mute", Checkbox).value))

    def action_cancel(self) -> None:
        """Closes the form without a change."""
        self.dismiss(None)
