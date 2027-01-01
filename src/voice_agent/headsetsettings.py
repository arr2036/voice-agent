"""The settings of the headset of a client.

The settings belong to the computer of the client, so `attach` keeps them in
a file of its own, and neither the daemon nor a call log holds them. The
listening and the level that the user chose are not settings: `attach` starts
without listening, at the default level.
"""

import configparser
from dataclasses import asdict, dataclass
from pathlib import Path

ATTACH_SETTINGS_PATH = Path.home() / ".config/voice-agent/attach.ini"

_SECTION = "headset"


@dataclass(frozen=True)
class HeadsetSettings:
    """The devices, and how the client opens the devices.

    `input_device` and `output_device` are part of the name of a device, or
    None for the system default. `separate_streams` opens the microphone and
    the speaker as two streams, which suits a microphone on another device.
    `mute_while_speaking` sends silence while the speaker plays a voice, for a
    user without headphones.
    """

    input_device: str | None = None
    output_device: str | None = None
    separate_streams: bool = False
    mute_while_speaking: bool = False


def headset_settings_load(path: Path) -> HeadsetSettings:
    """Return the settings in the file, or the defaults without a file."""
    defaults = HeadsetSettings()
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path, encoding="utf-8")
    if not parser.has_section(_SECTION):
        return defaults
    section = parser[_SECTION]
    return HeadsetSettings(
        section.get("input_device", defaults.input_device),
        section.get("output_device", defaults.output_device),
        section.getboolean("separate_streams", defaults.separate_streams),
        section.getboolean("mute_while_speaking",
                           defaults.mute_while_speaking))


def headset_settings_save(path: Path, settings: HeadsetSettings) -> None:
    """Write the settings to the file. A device of None, the system default,
    leaves no key."""
    parser = configparser.ConfigParser(interpolation=None)
    parser[_SECTION] = {
        name: str(value).lower() if isinstance(value, bool) else value
        for name, value in asdict(settings).items() if value is not None}
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        parser.write(file)
