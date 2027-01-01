"""HTTP/2 on an asyncio stream, for the daemon and for the clients.

The `h2` library turns bytes into HTTP/2 events and events into bytes, and
does no input or output. `Http2Connection` joins `h2` to an asyncio reader
and writer. On the control socket the connection is HTTP/2 without TLS and
without an upgrade request (h2c with prior knowledge). On the TCP port, the
reader and the writer belong to a TLS connection.

Each request is one `Http2Stream`, which carries data in both directions. A
stream that nobody reads stops the sender of that stream, and no other
stream, because the connection returns flow control credit only as
`Http2Stream.chunks()` yields the data.

Writing never waits. A stream queues what the credit of the peer does not
cover yet, and `Http2Stream.unsent_bytes` says how much waits, so that a
sender of live audio can drop audio instead of queueing audio.
"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable

import h2.config
import h2.connection
import h2.errors
import h2.events
import h2.exceptions
import h2.settings

# The bytes of one stream that may wait unread at the receiver.
_STREAM_WINDOW_BYTES = 1024 * 1024
# The bytes of every stream together that may wait unread at the receiver.
# A connection follows calls and holds one audio session for each call, so
# the connection window covers many stalled streams.
_CONNECTION_WINDOW_BYTES = 64 * _STREAM_WINDOW_BYTES
# The window that every connection starts with, from RFC 9113, 6.9.2.
_CONNECTION_WINDOW_START_BYTES = 65535
_READ_BYTES = 256 * 1024
# The header of a frame, from RFC 9113, 4.1: 3 bytes of length, then the type.
_FRAME_HEADER_BYTES = 9
_FRAME_TYPE_INDEX = 3
_FRAME_TYPE_SETTINGS = 4
# A program sends its requests as JSON lines. A line longer than this is not
# a request, and would fill the memory of the receiver.
LINE_LIMIT_BYTES = 64 * 1024 * 1024


class Http2Error(ConnectionError):
    """The peer does not speak HTTP/2, or broke the protocol."""


class Http2Stream:
    """One request and the response to the request.

    `headers` holds the headers of the request in the daemon. In a client,
    `response_wait()` returns the headers of the response.
    """

    def __init__(self, connection: "Http2Connection", stream_id: int,
                 headers: dict[str, str]) -> None:
        self._connection = connection
        self.stream_id = stream_id
        self.headers = headers

        self._received: deque[tuple[bytes, int]] = deque()
        self._is_received_all = False
        self._is_abandoned = False
        self._arrival = asyncio.Event()
        self._response: asyncio.Future = \
            asyncio.get_running_loop().create_future()
        self._unsent: deque[bytes] = deque()
        self._unsent_bytes = 0
        self._is_ending = False
        # Whether this side has sent the end of the stream, or the stream is
        # gone.
        self.is_sent_all = False
        # Set once the peer has dropped the stream, or the connection has
        # closed.
        self.gone = asyncio.Event()

    @property
    def unsent_bytes(self) -> int:
        """The bytes that this side has written and the socket has not
        taken."""
        return self._unsent_bytes + self._connection.unsent_bytes

    def respond(self, status: int, content_type: str | None = None,
                is_ended: bool = False,
                fields: dict[str, str] | None = None) -> None:
        """Send the response headers, and the end of the response with
        `is_ended`. `fields` holds more headers, with lower-case names."""
        headers = [(":status", str(status))]
        if content_type is not None:
            headers.append(("content-type", content_type))
        headers += (fields or {}).items()
        self._connection.headers_send(self, headers, is_ended)
        if is_ended:
            self.is_sent_all = True
            self._connection.stream_retire(self)

    async def response_wait(self) -> dict[str, str]:
        """Return the headers of the response. A connection that closes
        first raises `Http2Error`."""
        return await asyncio.shield(self._response)

    def write(self, data: bytes) -> None:
        """Queue data for the peer. Data for a stream that has ended is
        dropped, because the peer can end a stream at any time."""
        if self.is_sent_all or self._is_ending:
            return
        self._unsent.append(data)
        self._unsent_bytes += len(data)
        self._connection.stream_flush(self)

    def end(self) -> None:
        """End this side of the stream, after the queued data."""
        if self.is_sent_all or self._is_ending:
            return
        self._is_ending = True
        self._connection.stream_flush(self)

    def reset(self) -> None:
        """Drop the stream in both directions."""
        self._connection.stream_reset(self)

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield the data from the peer until the stream ends. Leaving the
        loop early drops the rest of the data."""
        try:
            while True:
                while self._received:
                    data, credit = self._received.popleft()
                    self._connection.credit_return(self, credit)
                    yield data
                if self._is_received_all:
                    return
                self._arrival.clear()
                await self._arrival.wait()
        finally:
            self.discard()

    def discard(self) -> None:
        """Drop the data that the peer has sent and the data that the peer
        still sends."""
        self._is_abandoned = True
        while self._received:
            _, credit = self._received.popleft()
            self._connection.credit_return(self, credit)

    async def lines(self) -> AsyncIterator[bytes]:
        """Yield each line from the peer, without the newline."""
        pending = bytearray()
        async for chunk in self.chunks():
            start = len(pending)
            pending += chunk
            while (end := pending.find(b"\n", start)) >= 0:
                yield bytes(pending[:end])
                del pending[:end + 1]
                start = 0
            if len(pending) > LINE_LIMIT_BYTES:
                raise Http2Error("the peer sent a line over the limit")

    # The methods below are for `Http2Connection`.

    def data_take(self, count: int) -> bytes:
        """Return and remove up to `count` queued bytes."""
        taken = bytearray()
        while self._unsent and len(taken) < count:
            data = self._unsent.popleft()
            room = count - len(taken)
            if len(data) > room:
                self._unsent.appendleft(data[room:])
                data = data[:room]
            taken += data
        self._unsent_bytes -= len(taken)
        return bytes(taken)

    @property
    def has_data(self) -> bool:
        """Whether queued data waits for credit."""
        return bool(self._unsent)

    @property
    def is_end_due(self) -> bool:
        """Whether the end of the stream is the next thing to send."""
        return self._is_ending and not self._unsent and not self.is_sent_all

    @property
    def is_done(self) -> bool:
        """Whether both sides have ended the stream."""
        return self._is_received_all and self.is_sent_all

    def headers_received(self, headers: dict[str, str]) -> None:
        """Pass the response headers to `response_wait()`."""
        if not self._response.done():
            self._response.set_result(headers)

    def data_received(self, data: bytes, credit: int) -> None:
        """Queue data from the peer for `chunks()`."""
        # The frame that ends a stream is often empty.
        if self._is_abandoned or not data:
            self._connection.credit_return(self, credit)
            return
        self._received.append((data, credit))
        self._arrival.set()

    def ended(self, is_gone: bool) -> None:
        """Note the end of the data from the peer. With `is_gone`, this side
        cannot send any more either."""
        self._is_received_all = True
        self._arrival.set()
        if is_gone:
            self.gone.set()
            self.is_sent_all = True
            self._unsent.clear()
            self._unsent_bytes = 0
            if not self._response.done():
                self._response.set_exception(
                    Http2Error("the peer closed the stream"))
                # A caller that never waits for the response must not cause
                # a warning about an unread exception.
                self._response.exception()


class Http2Connection:
    """One HTTP/2 connection on an asyncio reader and writer.

    `run()` reads the connection until the connection closes. In the daemon,
    `on_request` receives the stream of each request. In a client, every
    request names `scheme` and `authority`, and holds the headers `fields`.
    """

    # pylint: disable-next=too-many-arguments
    def __init__(self, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter,
                 on_request: Callable[[Http2Stream], None] | None = None, *,
                 scheme: str = "http", authority: str = "localhost",
                 fields: dict[str, str] | None = None) -> None:
        self._reader = reader
        self._writer = writer
        self._on_request = on_request
        self._request_headers = [(":scheme", scheme),
                                 (":authority", authority),
                                 *(fields or {}).items()]

        is_client = on_request is None
        self._h2 = h2.connection.H2Connection(h2.config.H2Configuration(
            client_side=is_client, header_encoding="utf-8"))
        # `h2` opens each stream with the window of the local settings, so
        # the setting goes in before the first stream.
        codes = h2.settings.SettingCodes
        self._h2.local_settings = h2.settings.Settings(
            client=is_client, initial_values={
                codes.INITIAL_WINDOW_SIZE: _STREAM_WINDOW_BYTES,
                codes.MAX_CONCURRENT_STREAMS: 1000})
        self._streams: dict[int, Http2Stream] = {}
        self._is_closed = False
        self._h2.initiate_connection()
        self._h2.increment_flow_control_window(
            _CONNECTION_WINDOW_BYTES - _CONNECTION_WINDOW_START_BYTES)
        self._flush()

    @property
    def unsent_bytes(self) -> int:
        """The bytes that wait for the socket."""
        return self._writer.transport.get_write_buffer_size()

    async def run(self) -> None:
        """Serve the connection until the peer closes the connection.

        A peer that breaks HTTP/2 raises `Http2Error`.
        """
        try:
            if self._on_request is None:
                await self._settings_check()
            while data := await self._reader.read(_READ_BYTES):
                try:
                    events = self._h2.receive_data(data)
                except h2.exceptions.ProtocolError as error:
                    self._flush()
                    raise Http2Error(f"the peer broke HTTP/2: "
                                     f"{error}") from error
                for event in events:
                    self._event_handle(event)
                self._flush()
        finally:
            self.close()

    async def _settings_check(self) -> None:
        """Check that the first frame from the server is a SETTINGS frame, as
        RFC 9113, 3.4 demands.

        `h2` reads the first bytes of any other protocol as the length of a
        frame, and waits for the rest of the frame without an error.
        """
        try:
            header = await self._reader.readexactly(_FRAME_HEADER_BYTES)
        except asyncio.IncompleteReadError:
            return
        if header[_FRAME_TYPE_INDEX] != _FRAME_TYPE_SETTINGS:
            raise Http2Error("the peer does not speak HTTP/2")
        self._h2.receive_data(header)

    def close(self) -> None:
        """Close the connection, and end every stream."""
        if self._is_closed:
            return
        self._is_closed = True
        for stream in list(self._streams.values()):
            stream.ended(is_gone=True)
        self._streams.clear()
        self._writer.close()

    def request(self, method: str, path: str,
                is_ended: bool = False) -> Http2Stream:
        """Send a request, and return the stream of the request. With
        `is_ended`, the request has no data."""
        if self._is_closed:
            raise Http2Error("the connection is closed")
        stream = Http2Stream(self, self._h2.get_next_available_stream_id(),
                             {})
        self._streams[stream.stream_id] = stream
        self.headers_send(stream, [(":method", method), (":path", path),
                                   *self._request_headers], is_ended)
        stream.is_sent_all = is_ended
        return stream

    # The methods below are for `Http2Stream`.

    def headers_send(self, stream: Http2Stream,
                     headers: list[tuple[str, str]], is_ended: bool) -> None:
        """Send the headers of a request or of a response."""
        if stream.is_sent_all or self._is_closed:
            return
        self._h2.send_headers(stream.stream_id, headers, end_stream=is_ended)
        self._flush()

    def stream_flush(self, stream: Http2Stream) -> None:
        """Send as much of the queued data of a stream as the credit of the
        peer covers."""
        if self._is_closed or stream.is_sent_all:
            return
        while stream.has_data:
            room = min(self._h2.local_flow_control_window(stream.stream_id),
                       self._h2.max_outbound_frame_size)
            if room <= 0:
                break
            self._h2.send_data(stream.stream_id, stream.data_take(room))
        if stream.is_end_due:
            self._h2.end_stream(stream.stream_id)
            stream.is_sent_all = True
            self.stream_retire(stream)
        self._flush()

    def stream_retire(self, stream: Http2Stream) -> None:
        """Forget a stream that both sides have ended."""
        if stream.is_done:
            self._streams.pop(stream.stream_id, None)

    def stream_reset(self, stream: Http2Stream) -> None:
        """Tell the peer that the stream is gone."""
        if self._streams.pop(stream.stream_id, None) is None:
            return
        try:
            self._h2.reset_stream(stream.stream_id,
                                  h2.errors.ErrorCodes.CANCEL)
        except h2.exceptions.StreamClosedError:
            # Both sides have ended the stream already.
            pass
        stream.ended(is_gone=True)
        self._flush()

    def credit_return(self, stream: Http2Stream, credit: int) -> None:
        """Let the peer send `credit` more bytes on a stream."""
        if self._is_closed or credit == 0:
            return
        self._h2.acknowledge_received_data(credit, stream.stream_id)
        self._flush()

    def _flush(self) -> None:
        if (data := self._h2.data_to_send()) and not self._writer.is_closing():
            self._writer.write(data)

    def _event_handle(self, event: h2.events.Event) -> None:
        """Pass one event of `h2` to the stream that the event belongs to."""
        match event:
            case h2.events.RequestReceived():
                stream = Http2Stream(self, event.stream_id,
                                     dict(event.headers))
                self._streams[event.stream_id] = stream
                self._on_request(stream)
            case h2.events.WindowUpdated() | \
                    h2.events.RemoteSettingsChanged():
                # New credit for the connection, or a new setting, can free
                # any stream.
                for stream in list(self._streams.values()):
                    if stream.has_data:
                        self.stream_flush(stream)
            case h2.events.ConnectionTerminated():
                self.close()
            case h2.events.DataReceived() \
                    if event.stream_id not in self._streams:
                # The data crossed the reset of the stream.
                self._h2.acknowledge_received_data(
                    event.flow_controlled_length, event.stream_id)
            case h2.events.ResponseReceived() | h2.events.DataReceived() | \
                    h2.events.StreamEnded() | h2.events.StreamReset() \
                    if event.stream_id in self._streams:
                self._stream_event_handle(self._streams[event.stream_id],
                                          event)

    def _stream_event_handle(self, stream: Http2Stream,
                             event: h2.events.Event) -> None:
        match event:
            case h2.events.ResponseReceived():
                stream.headers_received(dict(event.headers))
            case h2.events.DataReceived():
                stream.data_received(event.data, event.flow_controlled_length)
            case h2.events.StreamEnded():
                stream.ended(is_gone=False)
                self.stream_retire(stream)
            case h2.events.StreamReset():
                del self._streams[stream.stream_id]
                stream.ended(is_gone=True)
