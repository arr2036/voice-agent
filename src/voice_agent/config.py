"""The configuration of the voice agent, from `~/.config/voice-agent/config.ini`.

The `[sip]` section configures the SIP trunk for `tel:` and `sip:` calls.
Without the section, the daemon refuses SIP calls. The password of the trunk
lives in the macOS keychain, never in the file:

    [sip]
    proxy = sip.example.net
    port = 5060
    domain = sip.example.net
    username = 5551234567
    keychain_service = voice_agent_sip
    keys_as_tones = false

To store the password of the trunk: `security add-generic-password -s
voice_agent_sip -a <username> -w`, which prompts for the password.

The `[web]` section makes the daemon serve the web page. Without the section,
the daemon listens only on the control socket:

    [web]
    host = mac.example.net
    address = 127.0.0.1
    port = 8642
    certificate = ~/.config/voice-agent/web.crt
    key = ~/.config/voice-agent/web.key

The `[daemon]` section makes the clients, such as `voice-agent attach`, connect
to a daemon over TCP. Without the section, the clients connect to the control
socket of this computer. The macOS keychain holds the token:

    [daemon]
    host = server.example.net
    port = 8642
    keychain_service = voice_agent_daemon

To store the token: `security add-generic-password -s voice_agent_daemon -a
<host> -w`, which prompts for the token.
"""

import configparser
import dataclasses
from dataclasses import dataclass
from pathlib import Path

from .keychain import password_read

CONFIG_PATH = Path.home() / ".config/voice-agent/config.ini"


@dataclass(frozen=True)
class SipSettings:
    """The SIP trunk. The defaults here are the only defaults: the file only
    overrides the defaults."""

    proxy: str
    domain: str
    username: str
    port: int = 5060
    keychain_service: str = "voice_agent_sip"
    stun_server: str = "stun.l.google.com"
    stun_port: int = 19302
    ring_timeout_s: float = 60
    # When true, the line plays every key as tones in the audio, even when the
    # answer of the other side offers RFC 4733 keypad events. Set for a trunk
    # that offers keypad events but does not pass the events on to the phone
    # network.
    keys_as_tones: bool = False


class ConfigError(Exception):
    """The configuration cannot be used. The message says why."""


@dataclass(frozen=True)
class WebSettings:
    """The web page of the daemon. The defaults here are the only defaults.

    `host` is the host name in the address of the page. The certificate must
    name `host`. `address` is the address of this computer that the daemon
    listens on, and the default takes connections from this computer only.
    """

    host: str
    certificate: Path
    key: Path
    address: str = "127.0.0.1"
    port: int = 8642


@dataclass(frozen=True)
class DaemonSettings:
    """The daemon that the clients connect to. The defaults here are the only
    defaults.

    The name of the keychain item that holds the token is `keychain_service`,
    and the account of the item is `host`. `authority` is a file
    with the certificate of the authority that signed the certificate of the
    daemon. Set `authority` when the system does not trust the authority.
    """

    host: str
    port: int = 8642
    keychain_service: str = "voice_agent_daemon"
    authority: Path = None


def sip_settings_load(path: Path = CONFIG_PATH) -> SipSettings | None:
    """Return the SIP trunk from the configuration, or None without a
    `[sip]` section."""
    return _section_load(path, "sip", SipSettings)


def web_settings_load(path: Path = CONFIG_PATH) -> WebSettings | None:
    """Return the settings of the web page from the configuration, or None
    without a `[web]` section."""
    return _section_load(path, "web", WebSettings)


def daemon_settings_load(path: Path = CONFIG_PATH) -> DaemonSettings | None:
    """Return the daemon that the clients connect to, or None without a
    `[daemon]` section."""
    return _section_load(path, "daemon", DaemonSettings)


def _value_from(section: configparser.SectionProxy, item: dataclasses.Field):
    """Return a value of the file as the type of the field. `bool("false")` is
    True, so a bool takes the words of configparser: true or false, yes or no,
    on or off, 1 or 0. A path can start with `~`."""
    if item.type is bool:
        return section.getboolean(item.name)
    value = item.type(section[item.name])
    return value.expanduser() if isinstance(value, Path) else value


def _section_load(path: Path, name: str, settings_class):
    """Return a section of the configuration as a dataclass, or None without
    the section. A field without a default must be in the section."""
    parser = configparser.ConfigParser()
    parser.read(path)
    if not parser.has_section(name):
        return None
    section = parser[name]
    values = {}
    for item in dataclasses.fields(settings_class):
        if item.name not in section:
            continue
        try:
            values[item.name] = _value_from(section, item)
        except ValueError as error:
            raise ConfigError(f"{item.name} in [{name}] of {path} has the "
                              "wrong type") from error
    for item in dataclasses.fields(settings_class):
        if item.default is dataclasses.MISSING and item.name not in values:
            raise ConfigError(f"{item.name} is missing from [{name}] in "
                              f"{path}")
    return settings_class(**values)


async def sip_password_read(settings: SipSettings) -> str:
    """Return the password of the trunk from the macOS keychain."""
    password = await password_read(settings.keychain_service,
                                   settings.username)
    if password is None:
        raise ConfigError(
            f"no keychain item for service {settings.keychain_service} and "
            f"account {settings.username}, add the password with: security "
            f"add-generic-password -s {settings.keychain_service} -a "
            f"{settings.username} -w")
    return password
