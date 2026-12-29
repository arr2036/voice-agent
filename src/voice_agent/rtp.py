"""RTP media for a SIP call: G.711 audio both ways, over UDP.

`RtpSession` is an asyncio datagram protocol on one UDP socket:

1. Before the call, `public_address_find()` asks a STUN server for the
   public address of the socket, because the session description must give
   an address that the other side can reach through the router of this
   computer.
2. Packets from the other side are decoded as the packets arrive, and
   upsampled from 8 kHz to the hearing rate, into frames of
   `VAD_FRAME_SAMPLES` samples. A late packet is dropped, and a lost packet
   becomes silence, so the session adds no buffering delay.
3. Speech for the other side is resampled from the speaking rate to 8 kHz,
   queued, and sent in packets of 20 ms. A `call_at` timer that advances by
   exactly 20 ms each time sends the packets, so the timing does not drift
   and nothing polls.
4. The session sends to the address that the packets of the other side come
   from (symmetric RTP), which reaches back through the router.

`sdp_offer()` and `sdp_answer_parse()` write and read the session
descriptions of the call.
"""

import asyncio
import os
import secrets
import socket
import struct
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import numpy as np

from . import g711
from .audio import LevelMeter
from .resample import StreamResampler
from .speech import HEARING_RATE, SPEAKING_RATE, VAD_FRAME_SAMPLES

LINE_RATE = 8000
PACKET_S = 0.02
PACKET_SAMPLES = int(LINE_RATE * PACKET_S)
# A gap of more packets than this is a new stream, not packet loss.
_LOSS_MAX_PACKETS = 50

# The payload types that the session offers, in order of preference.
PAYLOAD_PCMU = 0
PAYLOAD_PCMA = 8
_CODECS = {PAYLOAD_PCMU: (g711.ulaw_encode, g711.ulaw_decode, "PCMU"),
           PAYLOAD_PCMA: (g711.alaw_encode, g711.alaw_decode, "PCMA")}
_TELEPHONE_EVENT = 101

_STUN_MAGIC = 0x2112A442
_STUN_BINDING_REQUEST = 0x0001
_STUN_BINDING_SUCCESS = 0x0101
_STUN_XOR_MAPPED_ADDRESS = 0x0020


@dataclass(frozen=True)
class MediaAddress:
    """Where the media of one side of a call goes, and in which codec."""

    host: str
    port: int
    payload_type: int = PAYLOAD_PCMU


def sdp_offer(address: MediaAddress) -> bytes:
    """Return the session description that offers G.711 at `address`."""
    session = secrets.randbelow(2 ** 31)
    payloads = " ".join(str(payload) for payload in
                        (*_CODECS, _TELEPHONE_EVENT))
    lines = ["v=0", f"o=voice-agent {session} {session} IN IP4 {address.host}",
             "s=voice-agent", f"c=IN IP4 {address.host}", "t=0 0",
             f"m=audio {address.port} RTP/AVP {payloads}",
             *[f"a=rtpmap:{payload} {name}/8000"
               for payload, (_, _, name) in _CODECS.items()],
             f"a=rtpmap:{_TELEPHONE_EVENT} telephone-event/8000",
             f"a=fmtp:{_TELEPHONE_EVENT} 0-15", "a=ptime:20", "a=sendrecv"]
    return ("\r\n".join(lines) + "\r\n").encode()


def sdp_answer_parse(sdp: bytes) -> MediaAddress:
    """Return where to send media, from the session description of the
    answer. The codec is the first payload of the answer that the session
    offered."""
    # Worked example: "c=IN IP4 203.0.113.5" and "m=audio 16384 RTP/AVP 0 101"
    # give host 203.0.113.5, port 16384, and payload type 0.
    host, port, payloads = "", 0, []
    for line in sdp.decode("utf-8", "replace").splitlines():
        if line.startswith("c=IN IP4 "):
            host = line[len("c=IN IP4 "):].strip()
        elif line.startswith("m=audio "):
            fields = line.split()
            port = int(fields[1])
            payloads = [int(field) for field in fields[3:]
                        if field.isdigit()]
    payload_type = next((payload for payload in payloads
                         if payload in _CODECS), None)
    if not host or not port or payload_type is None:
        raise ValueError("the answer offers no G.711 audio")
    return MediaAddress(host, port, payload_type)


def stun_request() -> tuple[bytes, bytes]:
    """Return a STUN binding request and its transaction ID (RFC 5389)."""
    transaction = os.urandom(12)
    return struct.pack("!HHI", _STUN_BINDING_REQUEST, 0, _STUN_MAGIC) \
        + transaction, transaction


def stun_response_parse(data: bytes, transaction: bytes) \
        -> tuple[str, int] | None:
    """Return the public address in a STUN binding response, or None for a
    datagram that is not the response to `transaction`."""
    if len(data) < 20:
        return None
    kind, length, magic = struct.unpack("!HHI", data[:8])
    if kind != _STUN_BINDING_SUCCESS or magic != _STUN_MAGIC \
            or data[8:20] != transaction:
        return None
    position = 20
    while position + 4 <= 20 + length:
        attribute, size = struct.unpack("!HH", data[position:position + 4])
        value = data[position + 4:position + 4 + size]
        if attribute == _STUN_XOR_MAPPED_ADDRESS and value[1] == 0x01:
            port = struct.unpack("!H", value[2:4])[0] ^ (_STUN_MAGIC >> 16)
            address = struct.unpack("!I", value[4:8])[0] ^ _STUN_MAGIC
            return socket.inet_ntoa(struct.pack("!I", address)), port
        # Attributes pad to a multiple of 4 bytes.
        position += 4 + size + (-size % 4)
    return None


class RtpSession(asyncio.DatagramProtocol):
    """The media of one call on one UDP socket.

    The session implements the audio side of the line interface: `frames()`
    for the audio of the other side, and `write()`, `clear()`,
    `is_playing`, and `underflows` for speech to the other side. The session
    calls `on_drained` when the queued speech has all gone out. With
    `is_audio_kept`, `sent` keeps every sample that the session sent, at
    `LINE_RATE`.
    """

    def __init__(self, on_drained: Callable[[], None], meter: LevelMeter,
                 is_audio_kept: bool = False) -> None:
        self._on_drained = on_drained
        self._meter = meter
        self.sent: list[np.ndarray] | None = [] if is_audio_kept else None

        self._loop: asyncio.AbstractEventLoop = None
        self._transport: asyncio.DatagramTransport = None
        self._remote: tuple[str, int] | None = None
        self._is_remote_latched = False
        self._codec = _CODECS[PAYLOAD_PCMU]
        self._payload_type = PAYLOAD_PCMU
        self._stun: tuple[bytes, asyncio.Future] | None = None
        self._frames: asyncio.Queue = asyncio.Queue()
        self._heard = np.zeros(0, dtype=np.float32)
        self._upsampler = StreamResampler(HEARING_RATE // LINE_RATE, 1)
        self._downsampler = StreamResampler(1, SPEAKING_RATE // LINE_RATE)
        self._expected_seq: int | None = None
        self._outgoing: deque[float] = deque()
        self._is_playing = False
        self._timer: asyncio.TimerHandle | None = None
        self._next_at = 0.0
        self._header = {"seq": secrets.randbelow(2 ** 16),
                        "timestamp": secrets.randbelow(2 ** 32),
                        "ssrc": secrets.randbelow(2 ** 32)}
        # The send clock never waits for audio: a reply that runs dry sends
        # silence, which the conversation reports as a gap. So the session
        # has no underflow of its own to count.
        self.underflows = 0

    async def open(self) -> tuple[str, int]:
        """Open the UDP socket, and return the local address."""
        self._loop = asyncio.get_running_loop()
        self._transport, _ = await self._loop.create_datagram_endpoint(
            self._protocol_get, local_addr=("0.0.0.0", 0))
        return self._transport.get_extra_info("sockname")[:2]

    def _protocol_get(self) -> "RtpSession":
        return self

    def close(self) -> None:
        """Stop sending, and close the socket."""
        if self._timer is not None:
            self._timer.cancel()
        self._transport.close()
        self._frames.put_nowait(None)

    async def public_address_find(self, server: tuple[str, int],
                                  timeout_s: float) -> tuple[str, int] | None:
        """Return the public address of the socket from a STUN server, or
        None when the server does not answer in time."""
        infos = await self._loop.getaddrinfo(server[0], server[1],
                                             family=socket.AF_INET,
                                             type=socket.SOCK_DGRAM)
        request, transaction = stun_request()
        future = self._loop.create_future()
        self._stun = (transaction, future)
        self._transport.sendto(request, infos[0][4])
        try:
            return await asyncio.wait_for(future, timeout_s)
        except TimeoutError:
            return None
        finally:
            self._stun = None

    def start(self, remote: MediaAddress) -> None:
        """Start the media with the other side, and the 20 ms send clock."""
        self._remote = (remote.host, remote.port)
        self._payload_type = remote.payload_type
        self._codec = _CODECS[remote.payload_type]
        self._next_at = self._loop.time()
        self._tick()

    def datagram_received(self, data: bytes, addr) -> None:
        if self._stun is not None:
            address = stun_response_parse(data, self._stun[0])
            if address is not None and not self._stun[1].done():
                self._stun[1].set_result(address)
                return
        if len(data) < 12 or data[0] >> 6 != 2 or self._remote is None:
            return
        payload_type = data[1] & 0x7F
        if payload_type != self._payload_type:
            # Keypad events and comfort noise carry no audio to hear.
            return
        if not self._is_remote_latched:
            # Symmetric RTP: answer to where the media really comes from.
            self._remote = addr[:2]
            self._is_remote_latched = True
        seq = struct.unpack("!H", data[2:4])[0]
        self._packet_take(seq, self._codec[1](data[12 + 4 *
                                                   (data[0] & 0x0F):]))

    def _packet_take(self, seq: int, samples: np.ndarray) -> None:
        if self._expected_seq is not None:
            ahead = (seq - self._expected_seq) % 2 ** 16
            if ahead >= 2 ** 15:
                # A late packet: the audio after the packet is already out.
                return
            if 0 < ahead <= _LOSS_MAX_PACKETS:
                samples = np.concatenate(
                    [np.zeros(ahead * PACKET_SAMPLES, np.float32), samples])
        self._expected_seq = (seq + 1) % 2 ** 16
        self._heard = np.concatenate([self._heard,
                                      self._upsampler.push(samples)])
        while len(self._heard) >= VAD_FRAME_SAMPLES:
            frame = self._heard[:VAD_FRAME_SAMPLES]
            self._heard = self._heard[VAD_FRAME_SAMPLES:]
            self._meter.update(float(np.abs(frame).max()), None)
            self._frames.put_nowait(frame)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        """Yield the audio of the other side, one frame at a time, until the
        session closes."""
        while (frame := await self._frames.get()) is not None:
            yield frame

    @property
    def is_playing(self) -> bool:
        """Whether speech is queued for the other side."""
        return self._is_playing

    def write(self, chunk: np.ndarray) -> None:
        """Queue speech at `SPEAKING_RATE` for the other side."""
        self._outgoing.extend(self._downsampler.push(chunk).tolist())
        self._is_playing = True

    def clear(self) -> None:
        """Drop the queued speech."""
        self._outgoing.clear()
        # The next speech starts a new stream, without the tail of the
        # speech that was cut off.
        self._downsampler.reset()
        self._is_playing = False

    def _tick(self) -> None:
        # One packet every 20 ms: speech when speech is queued, else silence,
        # which keeps the stream and the router's mapping alive.
        count = min(PACKET_SAMPLES, len(self._outgoing))
        samples = np.zeros(PACKET_SAMPLES, dtype=np.float32)
        for index in range(count):
            samples[index] = self._outgoing.popleft()
        self._send(samples)
        if self.sent is not None:
            self.sent.append(samples)
        self._meter.update(None, float(np.abs(samples).max()))
        if self._is_playing and not self._outgoing:
            self._is_playing = False
            self._on_drained()
        self._next_at += PACKET_S
        self._timer = self._loop.call_at(self._next_at, self._tick)

    def _send(self, samples: np.ndarray) -> None:
        header = self._header
        packet = struct.pack("!BBHII", 0x80, self._payload_type,
                             header["seq"], header["timestamp"],
                             header["ssrc"]) + self._codec[0](samples)
        header["seq"] = (header["seq"] + 1) % 2 ** 16
        header["timestamp"] = (header["timestamp"] + PACKET_SAMPLES) % 2 ** 32
        self._transport.sendto(packet, self._remote)
