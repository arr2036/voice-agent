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

To store the password: `security add-generic-password -s voice_agent_sip
-a <username> -w`, which prompts for the password.
"""

import asyncio
import configparser
import dataclasses
from dataclasses import dataclass
from pathlib import Path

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


def sip_settings_load(path: Path = CONFIG_PATH) -> SipSettings | None:
    """Return the SIP trunk from the configuration, or None without a
    `[sip]` section."""
    parser = configparser.ConfigParser()
    parser.read(path)
    if not parser.has_section("sip"):
        return None
    section = parser["sip"]
    values = {}
    for item in dataclasses.fields(SipSettings):
        if item.name not in section:
            continue
        try:
            # Each field's type converts the text of the file: str, int, or
            # float. bool("false") is True, so a bool takes the words of
            # configparser: true or false, yes or no, on or off, 1 or 0.
            values[item.name] = section.getboolean(item.name) \
                if item.type is bool else item.type(section[item.name])
        except ValueError as error:
            raise ConfigError(f"{item.name} in [sip] of {path} has the "
                              "wrong type") from error
    for name in ("proxy", "domain", "username"):
        if name not in values:
            raise ConfigError(f"{name} is missing from [sip] in {path}")
    return SipSettings(**values)


async def sip_password_read(settings: SipSettings) -> str:
    """Return the password of the trunk from the macOS keychain."""
    process = await asyncio.create_subprocess_exec(
        "security", "find-generic-password", "-s", settings.keychain_service,
        "-a", settings.username, "-w", stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    password, _ = await process.communicate()
    if process.returncode != 0:
        raise ConfigError(
            f"no keychain item for service {settings.keychain_service} and "
            f"account {settings.username}, add the password with: security "
            f"add-generic-password -s {settings.keychain_service} -a "
            f"{settings.username} -w")
    return password.decode().rstrip("\n")
