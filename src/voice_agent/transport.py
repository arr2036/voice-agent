"""How a client reaches the daemon: the control socket, or TLS over TCP.

`transport_load()` picks the transport from `config.ini`. After the connection
opens, a client sends the same requests on both transports. `TcpTransport` adds
the token to each request.
"""

import asyncio
import contextlib
import socket
import ssl
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from .config import ConfigError, DaemonSettings, daemon_settings_load
from .folderwatch import FolderWatch
from .http2 import Http2Connection
from .keychain import password_read
from .paths import SOCKET_PATH

# A network failure does not close a connection. After about 15 to 20 seconds
# without an answer, the system closes the connection, and the daemon then ends
# a call that the lost client has taken over.
_SILENT_LIMIT_S = 15
_PROBE_INTERVAL_S = 5
# The option for the longest wait for an answer to sent data. Python does not
# define `TCP_RXT_CONNDROPTIME`, so the value comes from `<netinet/tcp.h>`.
_TCP_RXT_CONNDROPTIME = 0x80

# How long a connection over TCP can take.
_CONNECT_LIMIT_S = 10


def silence_limit_set(connection: socket.socket) -> None:
    """Make the system close a TCP connection when the other side stops
    answering."""
    connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    # The name of the option for the time before the first probe depends on the
    # system.
    idle = socket.TCP_KEEPIDLE if hasattr(socket, "TCP_KEEPIDLE") \
        else socket.TCP_KEEPALIVE
    # The probes do not run while sent data waits for an answer.
    unanswered = (socket.TCP_USER_TIMEOUT, _SILENT_LIMIT_S * 1000) \
        if hasattr(socket, "TCP_USER_TIMEOUT") \
        else (_TCP_RXT_CONNDROPTIME, _SILENT_LIMIT_S)
    for option, value in ((idle, _PROBE_INTERVAL_S),
                          (socket.TCP_KEEPINTVL, _PROBE_INTERVAL_S),
                          (socket.TCP_KEEPCNT,
                           _SILENT_LIMIT_S // _PROBE_INTERVAL_S), unanswered):
        connection.setsockopt(socket.IPPROTO_TCP, option, value)


class TransportError(Exception):
    """The client cannot connect to the daemon. The message names the cause."""


class AbstractTransport(ABC):
    """One way to reach the daemon. `name` names the place for the user."""

    name: str

    @abstractmethod
    async def connect(self) -> Http2Connection:
        """Connect to the daemon, or raise `TransportError`."""
        raise NotImplementedError()

    @contextlib.contextmanager
    def watch(self) -> Iterator[asyncio.Event | FolderWatch]:
        """Watch for a daemon that starts, from now on. Each `wait()` of the
        watch returns when a daemon may have started. When a transport cannot
        detect that a daemon starts, `wait()` never returns."""
        yield asyncio.Event()


class UnixTransport(AbstractTransport):
    """The control socket of a daemon on this computer."""

    def __init__(self, path: Path = SOCKET_PATH) -> None:
        self._path = path
        self.name = str(path)

    async def connect(self) -> Http2Connection:
        try:
            streams = await asyncio.open_unix_connection(self._path)
        except (FileNotFoundError, ConnectionRefusedError) as error:
            raise TransportError(
                f"no daemon answers on {self._path}, start the daemon with "
                "voice-agent daemon") from error
        return Http2Connection(*streams)

    @contextlib.contextmanager
    def watch(self) -> Iterator[FolderWatch]:
        # The socket appears in the folder once the daemon listens.
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with FolderWatch(self._path.parent) as watch:
            yield watch


class TcpTransport(AbstractTransport):
    """The TLS port of a daemon, on this computer or on another."""

    def __init__(self, settings: DaemonSettings) -> None:
        self._settings = settings
        self.name = f"{settings.host} port {settings.port}"

    async def _token_read(self) -> str:
        settings = self._settings
        token = await password_read(settings.keychain_service, settings.host)
        if token is None:
            raise TransportError(
                "no keychain item for service "
                f"{settings.keychain_service} and account {settings.host}, "
                "add the token of the daemon with: security "
                f"add-generic-password -s {settings.keychain_service} -a "
                f"{settings.host} -w")
        return token

    async def connect(self) -> Http2Connection:
        settings = self._settings
        token = await self._token_read()
        try:
            tls = ssl.create_default_context(cafile=settings.authority)
            tls.set_alpn_protocols(["h2"])
            async with asyncio.timeout(_CONNECT_LIMIT_S):
                reader, writer = await asyncio.open_connection(
                    settings.host, settings.port, ssl=tls)
        except (OSError, TimeoutError) as error:
            raise TransportError(
                f"no daemon answers on {self.name}: "
                f"{error or 'the connection took too long'}") from error
        silence_limit_set(writer.get_extra_info("socket"))
        return Http2Connection(
            reader, writer, scheme="https",
            authority=f"{settings.host}:{settings.port}",
            fields={"authorization": f"Bearer {token}"})


def transport_load() -> AbstractTransport:
    """Return the transport that `config.ini` picks: TCP with a `[daemon]`
    section, or else the control socket."""
    try:
        settings = daemon_settings_load()
    except ConfigError as error:
        raise SystemExit(f"Exiting, {error}") from error
    return UnixTransport() if settings is None else TcpTransport(settings)
