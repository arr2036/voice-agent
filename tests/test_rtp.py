"""Tests for the session descriptions, STUN, and the RTP media of a call."""

import asyncio
import socket
import struct
import unittest

import numpy as np

from voice_agent.audio import LevelMeter
from voice_agent.rtp import (PAYLOAD_PCMA, MediaAddress, RtpSession,
                             rtp_payload,
                             sdp_answer_parse, sdp_offer, stun_request,
                             stun_response_parse)
from voice_agent.speech import SPEAKING_RATE


class RtpPayloadTest(unittest.TestCase):
    """The payload of a packet, after the CSRC list, the header extension,
    and before the padding."""

    @staticmethod
    def _header(first: int) -> bytes:
        return struct.pack("!BBHII", first, 0, 1, 160, 1234)

    def test_a_plain_packet(self) -> None:
        self.assertEqual(rtp_payload(self._header(0x80) + b"audio"), b"audio")

    def test_a_csrc_list_and_a_header_extension_are_skipped(self) -> None:
        # One CSRC, then an extension of 2 words after the extension header.
        packet = (self._header(0x80 | 0x10 | 1) + b"CSRC"
                  + struct.pack("!HH", 0xBEDE, 2) + b"8 octets" + b"audio")
        self.assertEqual(rtp_payload(packet), b"audio")

    def test_padding_is_dropped(self) -> None:
        packet = self._header(0x80 | 0x20) + b"audio" + b"\0\0\3"
        self.assertEqual(rtp_payload(packet), b"audio")

    def test_a_malformed_packet_has_no_payload(self) -> None:
        cases = {
            "extension past the end": self._header(0x90) + b"\0\0",
            "extension length past the end":
                self._header(0x90) + struct.pack("!HH", 0, 9),
            "padding count of 0": self._header(0xA0) + b"audio\0",
            "padding past the payload": self._header(0xA0) + b"\x40",
        }
        for name, packet in cases.items():
            with self.subTest(name):
                self.assertIsNone(rtp_payload(packet))


class SdpTest(unittest.TestCase):
    """The offer, and reading the answer."""

    def test_the_offer_carries_the_address_and_both_laws(self) -> None:
        offer = sdp_offer(MediaAddress("203.0.113.5", 40000)).decode()
        self.assertIn("c=IN IP4 203.0.113.5", offer)
        self.assertIn("m=audio 40000 RTP/AVP 0 8 101", offer)

    def test_the_answer_picks_the_first_offered_codec(self) -> None:
        answer = (b"v=0\r\nc=IN IP4 198.51.100.7\r\n"
                  b"m=audio 16384 RTP/AVP 8 0 101\r\n")
        self.assertEqual(sdp_answer_parse(answer),
                         MediaAddress("198.51.100.7", 16384, PAYLOAD_PCMA))

    def test_the_answer_names_the_payload_of_keypad_events(self) -> None:
        answer = (b"c=IN IP4 198.51.100.7\r\nm=audio 16384 RTP/AVP 0 96\r\n"
                  b"a=rtpmap:96 telephone-event/8000\r\n")
        self.assertEqual(sdp_answer_parse(answer).event_payload_type, 96)
        answer = b"c=IN IP4 198.51.100.7\r\nm=audio 16384 RTP/AVP 0\r\n"
        self.assertIsNone(sdp_answer_parse(answer).event_payload_type)

    def test_an_answer_without_g711_fails(self) -> None:
        with self.assertRaises(ValueError):
            sdp_answer_parse(b"c=IN IP4 1.2.3.4\r\nm=audio 5 RTP/AVP 9\r\n")


class StunTest(unittest.TestCase):
    """The public address in a binding response."""

    def test_the_xor_mapped_address(self) -> None:
        request, transaction = stun_request()
        self.assertEqual(len(request), 20)
        address = struct.unpack("!I", socket.inet_aton("203.0.113.5"))[0]
        attribute = struct.pack("!HHBBHI", 0x0020, 8, 0, 0x01,
                                40000 ^ 0x2112, address ^ 0x2112A442)
        response = struct.pack("!HHI", 0x0101, len(attribute),
                               0x2112A442) + transaction + attribute
        self.assertEqual(stun_response_parse(response, transaction),
                         ("203.0.113.5", 40000))
        self.assertIsNone(stun_response_parse(response, b"x" * 12))


class RtpSessionTest(unittest.IsolatedAsyncioTestCase):
    """Two sessions on this computer send speech to each other."""

    async def test_speech_arrives_as_frames_and_the_sender_drains(
            self) -> None:
        drained = asyncio.Event()
        sender = RtpSession(drained.set, LevelMeter())
        receiver = RtpSession(asyncio.Event().set, LevelMeter())
        sender_port = (await sender.open())[1]
        receiver_port = (await receiver.open())[1]
        sender.start(MediaAddress("127.0.0.1", receiver_port))
        receiver.start(MediaAddress("127.0.0.1", sender_port))
        # 0.2 s of a 440 Hz tone at half scale.
        times = np.arange(int(SPEAKING_RATE * 0.2)) / SPEAKING_RATE
        sender.write((0.5 * np.sin(2 * np.pi * 440 * times))
                     .astype(np.float32))
        await asyncio.wait_for(drained.wait(), 5)
        frames = receiver.frames()
        peaks = [float(np.abs(await asyncio.wait_for(anext(frames), 5)).max())
                 for _ in range(8)]
        sender.close()
        receiver.close()
        self.assertFalse(sender.is_playing)
        # The tone comes through near half scale, with quiet frames around.
        self.assertGreater(max(peaks), 0.4)
        self.assertLess(max(peaks), 0.6)


    async def test_keys_go_out_as_rfc_4733_events(self) -> None:
        sender = RtpSession(asyncio.Event().set, LevelMeter())
        await sender.open()
        loop = asyncio.get_running_loop()
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", 0))
        receiver.setblocking(False)
        sender.start(MediaAddress("127.0.0.1", receiver.getsockname()[1],
                                  event_payload_type=101))
        self.assertTrue(sender.keys_send("1#"))
        events = []
        async with asyncio.timeout(5):
            while len(events) < 16:
                packet = await loop.sock_recv(receiver, 2048)
                marker_type, timestamp = packet[1], \
                    struct.unpack("!I", packet[4:8])[0]
                if marker_type & 0x7F == 101:
                    event, flags, duration = struct.unpack("!BBH",
                                                           packet[12:16])
                    events.append((event, bool(marker_type & 0x80),
                                   bool(flags & 0x80), duration, timestamp))
        sender.close()
        receiver.close()
        for index, event in enumerate((1, 11)):
            key = events[index * 8:index * 8 + 8]
            self.assertEqual({packet[0] for packet in key}, {event})
            # The marker on the first packet, the end on the last three,
            # and one timestamp for every packet of the key.
            self.assertEqual([packet[1] for packet in key],
                             [True] + [False] * 7)
            self.assertEqual([packet[2] for packet in key],
                             [False] * 5 + [True] * 3)
            self.assertEqual([packet[3] for packet in key],
                             [160, 320, 480, 640, 800, 800, 800, 800])
            self.assertEqual(len({packet[4] for packet in key}), 1)

    async def test_a_line_without_keypad_events_sends_no_event(self) -> None:
        sender = RtpSession(asyncio.Event().set, LevelMeter())
        await sender.open()
        sender.start(MediaAddress("127.0.0.1", 9))
        self.assertFalse(sender.keys_send("1"))
        sender.close()


if __name__ == "__main__":
    unittest.main()
