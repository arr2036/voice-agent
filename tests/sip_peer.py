"""The other side of a SIP call, for the tests of the PJSIP line.

`SipPeer` is a SIP proxy on the loopback interface, which a test drives one
message at a time. `RtpPeer` receives the audio of the call, and answers each
packet with a packet of its own, so the 20 ms clock of PJSIP paces both
directions and no test needs a timer.
"""

import asyncio
import hashlib
import io
import re
import struct
from dataclasses import dataclass

import numpy as np
import soundfile

USERNAME = "5550100"
PASSWORD = "secret"
DOMAIN = "sip.example.net"
# How long a test waits for the next message or packet before the test fails.
LIMIT_S = 10


@dataclass
class SipMessage:
    """One SIP message. `headers` keeps the order and the names as sent."""

    start: str
    headers: list[tuple[str, str]]
    body: str

    def header(self, name: str) -> str | None:
        """Return the first value of a header, or None."""
        return next((value for header, value in self.headers
                     if header.lower() == name.lower()), None)

    @property
    def method(self) -> str:
        """The method of a request, or "SIP/2.0" for a response."""
        return self.start.split(" ", 1)[0]


def md5(text: str) -> str:
    """Return the MD5 hash that digest authentication uses."""
    return hashlib.md5(text.encode()).hexdigest()


def is_digest_right(authorization: str, method: str) -> bool:
    """Return whether an Authorization value proves `PASSWORD`, as RFC 2617
    section 3.2.2 describes for `qop=auth`."""
    fields = dict(re.findall(r'(\w+)="?([^",]+)"?', authorization))
    secret = md5(f"{USERNAME}:{fields['realm']}:{PASSWORD}")
    request = md5(f"{method}:{fields['uri']}")
    return fields["response"] == md5(
        f"{secret}:{fields['nonce']}:{fields['nc']}:{fields['cnonce']}:"
        f"{fields['qop']}:{request}")


class SipPeer:
    """A SIP proxy that one daemon connects to."""

    def __init__(self, host: str = "127.0.0.1") -> None:
        self._host = host
        self._messages: asyncio.Queue = asyncio.Queue()
        self._writer: asyncio.StreamWriter | None = None
        self._server: asyncio.Server | None = None
        self.port = 0
        # How many connections carried a SIP message.
        self.connection_count = 0

    async def __aenter__(self) -> "SipPeer":
        self._server = await asyncio.start_server(self._serve, self._host, 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc) -> None:
        self._server.close()
        if self._writer is not None:
            self._writer.close()

    async def _serve(self, reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter) -> None:
        is_counted = False
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode()
                if not head.strip():
                    continue
                if not is_counted:
                    is_counted = True
                    self.connection_count += 1
                    self._writer = writer
                lines = head.strip().split("\r\n")
                headers = [tuple(line.split(": ", 1)) if ": " in line
                           else (line.partition(":")[0],
                                 line.partition(":")[2].strip())
                           for line in lines[1:]]
                message = SipMessage(lines[0], headers, "")
                length = int(message.header("Content-Length") or 0)
                message.body = (await reader.readexactly(length)).decode()
                self._messages.put_nowait(message)
        except (asyncio.IncompleteReadError, ConnectionError):
            # A connection that the daemon opens to check the proxy closes
            # without a message.
            pass
        finally:
            writer.close()

    async def take(self, method: str) -> SipMessage:
        """Return the next message, which must have the method."""
        async with asyncio.timeout(LIMIT_S):
            message = await self._messages.get()
        assert message.method == method, message.start
        return message

    def respond(self, request: SipMessage, status: str, body: str = "",
                headers: tuple[tuple[str, str], ...] = ()) -> None:
        """Send a response to a request."""
        copied = []
        for name, value in request.headers:
            if name == "To" and ";tag=" not in value \
                    and not status.startswith("100"):
                value += ";tag=peer"
            if name in ("Via", "From", "To", "Call-ID", "CSeq"):
                copied.append((name, value))
        if body:
            copied.append(("Content-Type", "application/sdp"))
        self._send(f"SIP/2.0 {status}", [*copied, *headers], body)

    def _send(self, start: str, headers: list[tuple[str, str]],
              body: str) -> None:
        lines = [start, *(f"{name}: {value}" for name, value in headers),
                 f"Content-Length: {len(body)}", "", body]
        self._writer.write("\r\n".join(lines).encode())

    async def invite_take(self, challenge: int = 407) -> SipMessage:
        """Challenge the first INVITE, and return the INVITE that answers the
        challenge."""
        name, answer, phrase = {
            401: ("WWW-Authenticate", "Authorization", "Unauthorized"),
            407: ("Proxy-Authenticate", "Proxy-Authorization",
                  "Proxy Authentication Required")}[challenge]
        invite = await self.take("INVITE")
        self.respond(invite, f"{challenge} {phrase}", headers=((
            name, f'Digest realm="{DOMAIN}", nonce="n1", qop="auth"'),))
        await self.take("ACK")
        invite = await self.take("INVITE")
        assert is_digest_right(invite.header(answer), "INVITE")
        return invite

    async def answer(self, invite: SipMessage, sdp: str,
                     contact: str | None = None,
                     headers: tuple[tuple[str, str], ...] = ()) -> SipMessage:
        """Answer a call, and return the ACK."""
        contact = contact or f"<sip:peer@127.0.0.1:{self.port};transport=tcp>"
        self.respond(invite, "200 OK", sdp,
                     (("Contact", contact), *headers))
        return await self.take("ACK")

    def request(self, invite: SipMessage, method: str) -> None:
        """Send a request within the call that an INVITE started."""
        uri = re.search(r"<([^>]+)>", invite.header("Contact")).group(1)
        self._send(f"{method} {uri} SIP/2.0", [
            ("Via", f"SIP/2.0/TCP 127.0.0.1:{self.port}"
                    ";branch=z9hG4bKpeer1"),
            ("Max-Forwards", "70"),
            ("From", invite.header("To") + ";tag=peer"),
            ("To", invite.header("From")),
            ("Call-ID", invite.header("Call-ID")), ("CSeq", f"1 {method}")],
            "")

    def disconnect(self) -> None:
        """Close the connection that the call uses."""
        self._writer.close()


def sdp(port: int, payloads: str = "0 101", names: str | None = None) -> str:
    """Return a session description with audio at a loopback port."""
    names = names if names is not None \
        else "a=rtpmap:101 telephone-event/8000\r\na=fmtp:101 0-15\r\n"
    return ("v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\n"
            "c=IN IP4 127.0.0.1\r\nt=0 0\r\n"
            f"m=audio {port} RTP/AVP {payloads}\r\n{names}a=sendrecv\r\n")


@dataclass(frozen=True)
class RtpPacket:
    """One RTP packet from the daemon."""

    payload_type: int
    has_marker: bool
    timestamp: int
    payload: bytes


def tone(samples: int, rate: int, level: float = 0.5) -> np.ndarray:
    """Return a tone of 440 Hz."""
    return (level * np.sin(2 * np.pi * 440 * np.arange(samples) / rate)) \
        .astype(np.float32)


def _ulaw_encode(samples: np.ndarray) -> bytes:
    file = io.BytesIO()
    soundfile.write(file, samples, 8000, format="RAW", subtype="ULAW")
    return file.getvalue()


def ulaw_decode(payload: bytes) -> np.ndarray:
    """Return the samples of a PCMU payload."""
    return soundfile.read(io.BytesIO(payload), samplerate=8000, channels=1,
                          format="RAW", subtype="ULAW", dtype="float32")[0]


class RtpPeer(asyncio.DatagramProtocol):
    """The audio of the other side. Each packet from the daemon gets 20 ms of
    a tone back."""

    def __init__(self) -> None:
        self._packets: asyncio.Queue = asyncio.Queue()
        self._transport: asyncio.DatagramTransport = None
        self._count = 0
        self.port = 0

    async def __aenter__(self) -> "RtpPeer":
        self._transport, _ = await asyncio.get_running_loop() \
            .create_datagram_endpoint(lambda: self, ("127.0.0.1", 0))
        self.port = self._transport.get_extra_info("sockname")[1]
        return self

    async def __aexit__(self, *exc) -> None:
        self._transport.close()

    def datagram_received(self, data: bytes, addr) -> None:
        _, second, _, timestamp, _ = struct.unpack("!BBHII", data[:12])
        self._packets.put_nowait(RtpPacket(
            second & 0x7F, bool(second & 0x80), timestamp, data[12:]))
        self.send(addr)

    def send(self, addr: tuple[str, int]) -> None:
        """Send the next 20 ms of the tone."""
        whole = tone((self._count % 50 + 1) * 160, 8000)
        header = struct.pack("!BBHII", 0x80, 0, self._count % 2 ** 16,
                             self._count * 160, 1234)
        self._count += 1
        self._transport.sendto(header + _ulaw_encode(whole[-160:]), addr)

    async def take(self) -> RtpPacket:
        """Return the next packet from the daemon."""
        async with asyncio.timeout(LIMIT_S):
            return await self._packets.get()
