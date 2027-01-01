"""The server side of the daemon protocol: HTTP/2, for programs and browsers.

`AbstractClientServer` serves every request of the protocol, and each
subclass adds one way to connect. `UnixServer` adds the control socket.
`TcpServer` adds the TLS port for browsers and for programs on other
computers, and also serves the files of the web page. Both servers take these
requests:

- `POST /session` opens a session. The `x-session` header of the response
  names the session, and the body carries the JSON-RPC messages from the
  daemon, one in each line. The session ends with the response.
- `POST /session/<id>/rpc` carries JSON-RPC requests, one in each line.
- `GET /session/<id>/audio/<call_id>/<name>` is the voice `other` or `agent`.
- `POST /session/<id>/microphone/<call_id>/<number>` is the microphone. The
  numbers count up from 0, and the audio of each request follows the audio of
  the request before.
- `GET /session/<id>/recording/<call_id>/<seq>` is a recording.

A program keeps one `rpc` request and one `microphone` request open, and
writes to the requests for as long as the session lasts. Because a browser
cannot send and receive on one request at the same time, a browser sends many
short requests. The daemon reads each request as the data arrives, and handles
long and short requests in the same way.

The sessions belong to the server, not to a connection, because a browser
decides which connection carries a request.
"""

import asyncio
import hmac
import logging
import os
import re
import secrets
import ssl
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from .http2 import Http2Connection, Http2Error, Http2Stream
from .microphone import Microphone
from .protocol import SESSION_HEADER, SESSION_PATH
from .session import ClientSession
from .transport import silence_limit_set

LOG = logging.getLogger("voice_agent.daemon")

# A request of a session: the name of the session, then the rest of the path.
_SESSION_REQUEST = re.compile(r"/session/([A-Za-z0-9_-]{22})(/.+)")
_MICROPHONE = re.compile(r"/microphone/([0-9TZ-]+)/([0-9]{1,9})")

_NOT_STORED = {"cache-control": "no-store"}


@dataclass(frozen=True)
class PageFile:
    """A file of the page, with the headers of the response."""

    content: bytes
    content_type: str
    fields: dict[str, str]


class _Session:
    """One client, and the microphones of the client."""

    def __init__(self, registry) -> None:
        self.client = ClientSession(registry)
        self._microphones: dict[str, Microphone] = {}

    def microphone_open(self, call_id: str, number: int,
                        stream: Http2Stream) -> bool:
        """Take request `number` of the microphone for a call. Return false
        when the client has no audio session on the call, or when the
        microphone refuses the number."""
        microphone = self._microphones.get(call_id)
        # The end of an audio session ends the microphone of the session.
        if microphone is None or microphone.is_ended:
            microphone = Microphone()
            if not self.client.microphone_open(call_id, microphone):
                return False
            self._microphones[call_id] = microphone
        return microphone.take(number, stream)


class AbstractClientServer(ABC):
    """Serves the clients that connect to one address of the daemon.

    `start()` listens, and `close()` ends every connection.
    """

    def __init__(self, registry) -> None:
        self._registry = registry

        self._server: asyncio.Server | None = None
        self._sessions: dict[str, _Session] = {}
        # The task of each connection, each session, and each `rpc` request.
        self._tasks: set[asyncio.Task] = set()

    async def start(self) -> None:
        """Listen for clients."""
        self._server = await self._listen()

    @abstractmethod
    async def _listen(self) -> asyncio.Server:
        """Listen on the address, and pass each connection to
        `_connection_run()`."""
        raise NotImplementedError()

    def stop(self) -> None:
        """Stop listening, and keep the connections, so that the clients
        receive the last events of each call."""
        self._server.close()

    async def close(self) -> None:
        """End every connection."""
        self.stop()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def _is_permitted(self, _stream: Http2Stream) -> bool:
        """Whether the client can send the request."""
        return True

    def _public_serve(self, _path: str, _stream: Http2Stream) -> bool:
        """Serve a `GET` request that anyone can send. Return false for a
        path that does not exist."""
        return False

    async def _connection_run(self, reader: asyncio.StreamReader,
                              writer: asyncio.StreamWriter) -> None:
        """Serve one connection until the client disconnects."""
        # asyncio calls the function in a task of its own.
        self._tasks.add(asyncio.current_task())
        asyncio.current_task().add_done_callback(self._tasks.discard)
        try:
            await Http2Connection(reader, writer, self._request_serve).run()
        except Http2Error as error:
            LOG.warning("Closing a connection, %s", error)
        except (ConnectionError, TimeoutError, ssl.SSLError):
            pass

    def _request_serve(self, stream: Http2Stream) -> None:
        """Serve one request of a client."""
        method, path = stream.headers[":method"], stream.headers[":path"]
        if method == "GET" and self._public_serve(path, stream):
            return
        if not self._is_permitted(stream):
            self._refuse(stream, 401)
        elif (method, path) == ("POST", SESSION_PATH):
            self._task_start(self._session_run(stream))
        elif not self._session_request_serve(method, path, stream):
            self._refuse(stream, 404)

    def _session_request_serve(self, method: str, path: str,
                               stream: Http2Stream) -> bool:
        """Serve a request of a session. Return false for a session or a path
        that does not exist."""
        match = _SESSION_REQUEST.fullmatch(path)
        session = self._sessions.get(match[1]) if match else None
        if session is None:
            return False
        path = match[2]
        if (method, path) == ("POST", "/rpc"):
            self._task_start(self._rpc_run(session, stream))
            return True
        if method == "POST" and (match := _MICROPHONE.fullmatch(path)):
            return session.microphone_open(match[1], int(match[2]), stream)
        return method == "GET" and session.client.stream_serve(path, stream)

    @staticmethod
    def _refuse(stream: Http2Stream, status: int) -> None:
        stream.discard()
        stream.respond(status, is_ended=True, fields=_NOT_STORED)

    def _task_start(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _session_run(self, stream: Http2Stream) -> None:
        """Open a session, and end the session with the response."""
        stream.discard()
        name = secrets.token_urlsafe(16)
        session = _Session(self._registry)
        self._sessions[name] = session
        stream.respond(200, "application/x-ndjson",
                       fields={SESSION_HEADER: name, **_NOT_STORED})
        # Safari reports a response only once the first byte of the body
        # arrives, and the page waits for the response. An empty line brings
        # the first byte.
        stream.write(b"\n")
        session.client.rpc_open(stream)
        try:
            await stream.gone.wait()
        finally:
            del self._sessions[name]
            session.client.close()

    @staticmethod
    async def _rpc_run(session: _Session, stream: Http2Stream) -> None:
        async for line in stream.lines():
            session.client.request_take(line)
        stream.respond(204, is_ended=True, fields=_NOT_STORED)


class UnixServer(AbstractClientServer):
    """Serves the programs of the user who runs the daemon, on the control
    socket. The mode of the folder and of the socket keeps every other user
    out."""

    def __init__(self, registry, path: Path) -> None:
        self._path = path
        super().__init__(registry)

    async def _listen(self) -> asyncio.Server:
        # A client connects as soon as the socket appears. The socket gets the
        # name that clients know only once the daemon listens, with the mode
        # set.
        part = self._path.with_name(f"{self._path.name}.new")
        part.unlink(missing_ok=True)
        server = await asyncio.start_unix_server(self._connection_run,
                                                 path=str(part))
        os.chmod(part, 0o600)
        part.rename(self._path)
        LOG.info("Listening on %s", self._path)
        return server

    async def close(self) -> None:
        """End every connection, and remove the socket."""
        await super().close()
        self._path.unlink(missing_ok=True)


class TcpServer(AbstractClientServer):
    """Serves the web page, and the sessions of browsers and programs, over
    TLS.

    `files` are the files of the page, by path, which anyone can read. Every
    other request must hold `token` in the `authorization` header.
    """

    def __init__(self, registry, address: tuple[str, int],
                 tls: ssl.SSLContext, token: str,
                 files: dict[str, PageFile]) -> None:
        self._address = address
        self._tls = tls
        self._authorization = f"Bearer {token}".encode()
        self._files = files
        super().__init__(registry)

    async def _listen(self) -> asyncio.Server:
        server = await asyncio.start_server(
            self._connection_run, *self._address, ssl=self._tls)
        LOG.info("Listening on %s port %d", *self._address)
        return server

    async def _connection_run(self, reader: asyncio.StreamReader,
                              writer: asyncio.StreamWriter) -> None:
        if writer.get_extra_info("ssl_object").selected_alpn_protocol() \
                != "h2":
            writer.close()
            return
        silence_limit_set(writer.get_extra_info("socket"))
        await super()._connection_run(reader, writer)

    def _is_permitted(self, stream: Http2Stream) -> bool:
        return hmac.compare_digest(
            stream.headers.get("authorization", "").encode(),
            self._authorization)

    def _public_serve(self, path: str, stream: Http2Stream) -> bool:
        if path not in self._files:
            return False
        file = self._files[path]
        stream.respond(200, file.content_type, fields=file.fields)
        stream.write(file.content)
        stream.end()
        return True
