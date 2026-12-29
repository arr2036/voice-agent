"""Tests for the session descriptions, STUN, and the RTP media of a call."""

import asyncio
import socket
import struct
import unittest

import numpy as np

from voice_agent.audio import LevelMeter
from voice_agent.rtp import (PAYLOAD_PCMA, MediaAddress, RtpSession,
                             sdp_answer_parse, sdp_offer, stun_request,
                             stun_response_parse)
from voice_agent.speech import SPEAKING_RATE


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


if __name__ == "__main__":
    unittest.main()
