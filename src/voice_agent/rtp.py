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
   queued, and sent in packets of 20 ms by `RtpSender`, on a thread of its
   own at the highest priority that macOS gives a thread without real-time
   scheduling. A kernel timer wakes the thread every 20 ms. The event loop
   of the daemon can stall for tens of milliseconds while a reply starts,
   and a stall in the send clock would send the packets in a burst, which
   the jitter buffer at the other end turns into distortion.
4. The session sends to the address that the packets of the other side come
   from (symmetric RTP), which reaches back through the router.

`sdp_offer()` and `sdp_answer_parse()` write and read the session
descriptions of the call.
"""

import asyncio
import ctypes
import os
import secrets
import select
import socket
import struct
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import numpy as np

from . import g711
from .meter import LevelMeter
from .keypad import KEYS
from .resample import StreamResampler
from .pcm import HEARING_RATE, SPEAKING_RATE
from .speech import VAD_FRAME_SAMPLES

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

# Each key sounds for `_KEY_PACKETS` packets of 20 ms. The packet that ends
# the key goes out `_KEY_END_REPEATS` times, as RFC 4733 section 2.5.1.4
# recommends, so that one lost packet does not lose the end of the key. The
# next key follows after `_KEY_GAP_PACKETS` packets of silence.
_KEY_PACKETS = 5
_KEY_END_REPEATS = 3
_KEY_GAP_PACKETS = 5
# The volume field of a key event: the power level of the tone in dBm0, with
# the sign dropped (RFC 4733 section 2.3.4). A value of 10 means -10 dBm0.
_KEY_VOLUME = 10

# kqueue timer flag from <sys/event.h>: minimal timer coalescing, so the
# kernel fires the timer on time instead of batching the timer with others.
_NOTE_CRITICAL = 0x20
# From <sys/qos.h>: the highest quality of service for ordinary threads.
_QOS_CLASS_USER_INTERACTIVE = 0x21
# A send thread that wakes late sends at most this many packets at once.
_CATCH_UP_PACKETS = 3
# The level of the noise floor under everything that the session sends, in
# dB below full scale. A mobile network stops sending during exact digital
# silence, and stretched the first word after each silence on a test call.
# A real caller always has room noise, at about this level.
COMFORT_NOISE_DB = -55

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
    # The payload type of keypad events, or None when the other side does not
    # take keypad events.
    event_payload_type: int | None = None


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
    # "a=rtpmap:101 telephone-event/8000" gives the payload type of keypad
    # events, 101.
    host, port, payloads, event_payload_type = "", 0, [], None
    for line in sdp.decode("utf-8", "replace").splitlines():
        if line.startswith("c=IN IP4 "):
            host = line[len("c=IN IP4 "):].strip()
        elif line.startswith("m=audio "):
            fields = line.split()
            port = int(fields[1])
            payloads = [int(field) for field in fields[3:]
                        if field.isdigit()]
        elif line.startswith("a=rtpmap:") \
                and "telephone-event/8000" in line.lower():
            payload = line[len("a=rtpmap:"):].split()[0]
            if payload.isdigit():
                event_payload_type = int(payload)
    payload_type = next((payload for payload in payloads
                         if payload in _CODECS), None)
    if not host or not port or payload_type is None:
        raise ValueError("the answer offers no G.711 audio")
    if event_payload_type not in payloads:
        event_payload_type = None
    return MediaAddress(host, port, payload_type, event_payload_type)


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


def _thread_priority_raise() -> bool:
    """Ask macOS to run the calling thread as user-interactive work, and
    return whether the thread now has that quality of service."""
    libsystem = ctypes.CDLL(None)
    libsystem.pthread_self.restype = ctypes.c_void_p
    if libsystem.pthread_set_qos_class_self_np(
            _QOS_CLASS_USER_INTERACTIVE, 0) != 0:
        return False
    qos_class, priority = ctypes.c_uint(), ctypes.c_int()
    libsystem.pthread_get_qos_class_np(
        ctypes.c_void_p(libsystem.pthread_self()), ctypes.byref(qos_class),
        ctypes.byref(priority))
    return qos_class.value == _QOS_CLASS_USER_INTERACTIVE


class RtpSender:
    """Sends the speech for the other side, from a thread of its own.

    A kqueue timer fires every 20 ms, and the thread sends one packet for
    each time the timer fired: speech when speech is queued, else silence,
    which keeps the stream and the mapping of the router alive. Every packet
    carries a faint noise floor, `COMFORT_NOISE_DB`, so that the line is
    never exactly silent. `stop()`
    writes to a pipe that the same kqueue watches, so the thread waits on
    the kernel and never polls. The thread calls `on_drained` and the meter
    on the event loop, as the audio callbacks of the local line do.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, sock: socket.socket,
                 on_drained: Callable[[], None], meter: LevelMeter,
                 sent: list[np.ndarray] | None) -> None:
        self._loop = loop
        self._socket = sock
        self._on_drained = on_drained
        self._meter = meter
        self._sent = sent

        self._lock = threading.Lock()
        self._noise = np.random.default_rng()
        self._outgoing: deque[float] = deque()
        # The keypad event packets to send, one for each packet time: the
        # event code, whether the packet ends the key, and the duration so
        # far. None is a packet time of silence between two keys.
        self._key_packets: deque[tuple[int, bool, int] | None] = deque()
        self._is_playing = False
        self._encode = g711.ulaw_encode
        self._header = {"seq": secrets.randbelow(2 ** 16),
                        "timestamp": secrets.randbelow(2 ** 32),
                        "ssrc": secrets.randbelow(2 ** 32)}
        self._payload_type = PAYLOAD_PCMU
        self._event_payload_type: int | None = None
        self._key_timestamp = 0
        self._wake_read, self._wake_write = os.pipe()
        self._thread = threading.Thread(target=self._run, name="rtp-send",
                                        daemon=True)
        self.remote: tuple[str, int] | None = None
        self.is_priority_raised = False

    def start(self, remote: MediaAddress) -> None:
        """Start sending to `remote`, in the codec of `remote`."""
        self.remote = (remote.host, remote.port)
        self._payload_type = remote.payload_type
        self._event_payload_type = remote.event_payload_type
        self._encode = _CODECS[remote.payload_type][0]
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread, and wait for the thread to end."""
        if self._thread.is_alive():
            os.write(self._wake_write, b"x")
            self._thread.join()
        os.close(self._wake_read)
        os.close(self._wake_write)

    @property
    def is_playing(self) -> bool:
        """Whether speech is queued for the other side."""
        return self._is_playing

    def write(self, samples: np.ndarray) -> None:
        """Queue speech at `LINE_RATE`."""
        with self._lock:
            self._outgoing.extend(samples.tolist())
            self._is_playing = True

    def clear(self) -> None:
        """Drop the queued speech."""
        with self._lock:
            self._outgoing.clear()
            self._is_playing = False

    @property
    def is_keys_taken(self) -> bool:
        """Whether the answer of the other side offers keypad events."""
        return self._event_payload_type is not None

    def keys_send(self, keys: str) -> None:
        """Queue an RFC 4733 event for each key of `keys`. Every key must be
        in `KEYS`, and the other side must take keypad events. Queued key
        events go out ahead of queued speech."""
        packets: list[tuple[int, bool, int] | None] = []
        for key in keys:
            event = KEYS.index(key)
            packets += [(event, False, count * PACKET_SAMPLES)
                        for count in range(1, _KEY_PACKETS + 1)]
            packets += [(event, True, _KEY_PACKETS * PACKET_SAMPLES)] \
                * _KEY_END_REPEATS
            packets += [None] * _KEY_GAP_PACKETS
        with self._lock:
            self._key_packets.extend(packets)

    def _run(self) -> None:
        self.is_priority_raised = _thread_priority_raise()
        kqueue = select.kqueue()
        try:
            kqueue.control([
                select.kevent(1, select.KQ_FILTER_TIMER, select.KQ_EV_ADD,
                              _NOTE_CRITICAL, int(PACKET_S * 1000)),
                select.kevent(self._wake_read, select.KQ_FILTER_READ,
                              select.KQ_EV_ADD)], 0)
            while True:
                for event in kqueue.control(None, 2):
                    if event.filter == select.KQ_FILTER_READ:
                        return
                    # `data` counts the times that the timer fired since
                    # the last wake. After a long delay, the thread sends a
                    # few packets at once and skips the rest.
                    for _ in range(min(event.data, _CATCH_UP_PACKETS)):
                        self._packet_send()
        finally:
            kqueue.close()

    def _packet_send(self) -> None:
        # While keys are queued, each packet time carries the next key packet,
        # or silence between two keys, and the queued speech waits.
        samples = np.zeros(PACKET_SAMPLES, dtype=np.float32)
        is_drained = False
        with self._lock:
            is_key = bool(self._key_packets)
            key = self._key_packets.popleft() if is_key else None
            if not is_key:
                count = min(PACKET_SAMPLES, len(self._outgoing))
                for index in range(count):
                    samples[index] = self._outgoing.popleft()
                is_drained = self._is_playing and not self._outgoing
                if is_drained:
                    self._is_playing = False
        header = self._header
        if key is not None:
            packet = self._key_packet(*key)
        else:
            samples += self._noise.normal(
                0, 10 ** (COMFORT_NOISE_DB / 20),
                PACKET_SAMPLES).astype(np.float32)
            packet = struct.pack("!BBHII", 0x80, self._payload_type,
                                 header["seq"], header["timestamp"],
                                 header["ssrc"]) + self._encode(samples)
        header["seq"] = (header["seq"] + 1) % 2 ** 16
        header["timestamp"] = (header["timestamp"] + PACKET_SAMPLES) % 2 ** 32
        try:
            self._socket.sendto(packet, self.remote)
        except BlockingIOError:
            # A full socket buffer loses this packet, as the network would.
            pass
        if self._sent is not None:
            self._sent.append(samples)
        self._loop.call_soon_threadsafe(self._meter.update, None,
                                        float(np.abs(samples).max()))
        if is_drained:
            self._loop.call_soon_threadsafe(self._on_drained)

    def _key_packet(self, event: int, is_end: bool, duration: int) -> bytes:
        """Return one RFC 4733 packet of a key. Every packet of one key
        carries the timestamp of the first packet of the key, and the first
        packet sets the marker bit."""
        header = self._header
        is_first = duration == PACKET_SAMPLES and not is_end
        if is_first:
            self._key_timestamp = header["timestamp"]
        return struct.pack(
            "!BBHII", 0x80, (0x80 if is_first else 0)
            | self._event_payload_type, header["seq"],
            self._key_timestamp, header["ssrc"]) \
            + struct.pack("!BBH", event, (0x80 if is_end else 0)
                          | _KEY_VOLUME, duration)


def rtp_payload(packet: bytes) -> bytes | None:
    """Return the payload of an RTP packet, or None for a malformed packet.

    RFC 3550 section 5.1 orders a packet as the fixed 12-octet header, the
    CSRC list, the header extension when X is set, the payload, then the
    padding when P is set. The extension starts with 16 bits for the profile
    and a 16-bit count of the 32-bit words after those 4 octets (section
    5.3.1). The last octet of the padding counts the padding octets,
    including the last octet itself.
    """
    start = 12 + 4 * (packet[0] & 0x0F)
    if packet[0] & 0x10:
        if len(packet) < start + 4:
            return None
        words = struct.unpack("!H", packet[start + 2:start + 4])[0]
        start += 4 + 4 * words
    end = len(packet)
    if packet[0] & 0x20:
        # A count of 0 cannot be right: the count includes the last octet.
        if packet[-1] == 0:
            return None
        end -= packet[-1]
    if start > end:
        return None
    return packet[start:end]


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
        self._sender: RtpSender = None
        # The send clock never waits for audio: a reply that runs dry sends
        # silence, which the conversation reports as a gap. So the session
        # has no underflow of its own to count.
        self.underflows = 0

    async def open(self) -> tuple[str, int]:
        """Open the UDP socket, and return the local address."""
        self._loop = asyncio.get_running_loop()
        # The session makes the socket itself, so that the send thread can
        # send on the socket that the event loop receives on. One socket
        # keeps one port for the session description and the router.
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", 0))
        sock.setblocking(False)
        self._transport, _ = await self._loop.create_datagram_endpoint(
            self._protocol_get, sock=sock)
        self._sender = RtpSender(self._loop, sock, self._on_drained,
                                 self._meter, self.sent)
        return sock.getsockname()[:2]

    def _protocol_get(self) -> "RtpSession":
        return self

    def close(self) -> None:
        """Stop sending, and close the socket."""
        self._sender.stop()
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
        self._sender.start(remote)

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
            self._sender.remote = self._remote
            self._is_remote_latched = True
        payload = rtp_payload(data)
        if payload is None:
            return
        seq = struct.unpack("!H", data[2:4])[0]
        self._packet_take(seq, self._codec[1](payload))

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
        return self._sender.is_playing

    @property
    def is_priority_raised(self) -> bool:
        """Whether the send thread runs at user-interactive priority."""
        return self._sender.is_priority_raised

    def write(self, chunk: np.ndarray) -> None:
        """Queue speech at `SPEAKING_RATE` for the other side."""
        self._sender.write(self._downsampler.push(chunk))

    def keys_send(self, keys: str) -> bool:
        """When the other side takes keypad events, queue `keys` as RFC 4733
        events and return True. Otherwise, send nothing and return False."""
        if not self._sender.is_keys_taken:
            return False
        self._sender.keys_send(keys)
        return True

    def clear(self) -> None:
        """Drop the queued speech."""
        self._sender.clear()
        # The next speech starts a new stream, without the tail of the
        # speech that was cut off.
        self._downsampler.reset()
