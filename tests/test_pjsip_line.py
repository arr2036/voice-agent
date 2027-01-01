"""Tests for a SIP call through PJSIP, against a SIP proxy and an RTP peer on
the loopback interface."""

import asyncio
import contextlib
import dataclasses
import math
import re
import struct
import tempfile
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile

from voice_agent import pjsip_endpoint, pjsip_line
from voice_agent.abstract_line import LineContext, LineFailure
from voice_agent.call import CallResources
from voice_agent.config import SipSettings
from voice_agent.daemon import CallRegistry
from voice_agent.meter import LevelMeter
from voice_agent.pcm import SPEAKING_RATE
from voice_agent.pjsip_endpoint import PjsipEndpoint
from voice_agent.pjsip_line import FAILURE_CODES, PjsipLine, sip_target
from voice_agent.settings import ErrorCode, RequestError
from voice_agent.validation import params_check

from sip_peer import (DOMAIN, LIMIT_S, PASSWORD, USERNAME, RtpPeer,
                      SipMessage, SipPeer, sdp, tone, ulaw_decode)
from test_conversation import FakeClient, FakeSpeech


class SipTargetTest(unittest.TestCase):
    """The INVITE target of each kind of URI."""

    def test_a_number_dials_through_the_domain(self) -> None:
        self.assertEqual(sip_target("tel:+18005550100", "sip.example.com"),
                         "sip:18005550100@sip.example.com")

    def test_a_sip_uri_goes_unchanged(self) -> None:
        self.assertEqual(sip_target("sip:alice@example.com", "x"),
                         "sip:alice@example.com")


class StunPeer(asyncio.DatagramProtocol):
    """A STUN server that gives one public address to every socket, and
    ignores the first requests, as a network that loses packets does."""

    def __init__(self, ignored_count: float) -> None:
        self._ignored_count = ignored_count
        self._transport: asyncio.DatagramTransport = None

    def connection_made(self, transport) -> None:
        self._transport = transport

    def datagram_received(self, data: bytes, addr) -> None:
        if self._ignored_count > 0:
            self._ignored_count -= 1
            return
        # MAPPED-ADDRESS of 203.0.113.5 port 40000, as RFC 3489 orders it.
        attribute = struct.pack("!HHBBH4B", 0x0001, 8, 0, 1, 40000,
                                203, 0, 113, 5)
        self._transport.sendto(struct.pack("!HH", 0x0101, len(attribute))
                               + data[4:20] + attribute, addr)


class PjsipLineTest(unittest.IsolatedAsyncioTestCase):
    """One line, from the INVITE to the end of the call."""

    async def asyncSetUp(self) -> None:
        self.drained = asyncio.Event()
        self.debug: asyncio.Queue = asyncio.Queue()
        self.peer = await self.enterAsyncContext(SipPeer())
        self.settings = SipSettings("127.0.0.1", DOMAIN, USERNAME,
                                    port=self.peer.port, stun_server="",
                                    ring_timeout_s=LIMIT_S)
        read = mock.patch.object(pjsip_line, "sip_password_read",
                                 mock.AsyncMock(return_value=PASSWORD))
        self.enterContext(read)

    def _debug_publish(self, kind: str, **fields) -> None:
        self.debug.put_nowait((kind, fields))

    def _line(self, endpoint: PjsipEndpoint) -> PjsipLine:
        return PjsipLine(LineContext(
            self.drained.set, self._debug_publish, LevelMeter(), None, None,
            True, "tel:+18005550199", endpoint))

    @contextlib.asynccontextmanager
    async def _ringing(self, **settings) -> AsyncIterator[
            tuple[PjsipLine, asyncio.Task, SipMessage]]:
        """Give a line whose INVITE the proxy has challenged and received."""
        async with PjsipEndpoint(dataclasses.replace(
                self.settings, **settings)) as endpoint, \
                self._line(endpoint) as line:
            waiting = asyncio.create_task(line.answer_wait())
            invite = await self.peer.invite_take()
            yield line, waiting, invite
            waiting.cancel()

    @contextlib.asynccontextmanager
    async def _answered(self, rtp: RtpPeer, payloads: str = "0 101",
                        names: str | None = None, **settings) \
            -> AsyncIterator[tuple[PjsipLine, SipMessage]]:
        """Give a line in an answered call, and take the BYE at the end."""
        async with self._ringing(**settings) as (line, waiting, invite):
            await self.peer.answer(invite, sdp(rtp.port, payloads, names))
            await waiting
            yield line, invite

    async def _bye_take(self) -> None:
        self.peer.respond(await self.peer.take("BYE"), "200 OK")

    async def test_each_challenge_is_answered(self) -> None:
        for challenge in (401, 407):
            with self.subTest(challenge):
                async with PjsipEndpoint(self.settings) as endpoint, \
                        self._line(endpoint) as line, RtpPeer() as rtp:
                    waiting = asyncio.create_task(line.answer_wait())
                    # `invite_take` checks the digest. An INVITE comes first,
                    # so the line has not registered.
                    invite = await self.peer.invite_take(challenge)
                    self.assertEqual(
                        invite.start,
                        f"INVITE sip:18005550199@{DOMAIN} SIP/2.0")
                    self.assertIn(f"<sip:{USERNAME}@{DOMAIN}>",
                                  f"<{invite.header('From')}>"
                                  .replace(";tag", ">;tag")
                                  .replace("<<", "<"))
                    self.assertIsNone(invite.header("Route"))
                    self.assertIn("RTP/AVP 0 8 101\r\n", invite.body)
                    self.assertEqual(invite.body.count("m="), 1)
                    await self.peer.answer(invite, sdp(rtp.port))
                    await waiting
                    await line.__aexit__(None, None, None)
                    await self._bye_take()

    async def test_closing_a_ringing_line_sends_cancel(self) -> None:
        async with self._ringing() as (line, waiting, invite):
            self.peer.respond(invite, "180 Ringing")
            waiting.cancel()
            closing = asyncio.create_task(line.__aexit__(None, None, None))
            cancel = await self.peer.take("CANCEL")
            self.peer.respond(cancel, "200 OK")
            self.peer.respond(invite, "487 Request Terminated")
            await self.peer.take("ACK")
            await closing

    async def test_a_ring_timeout_cancels_the_call(self) -> None:
        async with self._ringing(ring_timeout_s=0.3) as (_, waiting, invite):
            self.peer.respond(invite, "180 Ringing")
            with self.assertRaises(LineFailure) as raised:
                await waiting
            self.assertEqual(raised.exception.code, "call.no_answer")
            self.peer.respond(await self.peer.take("CANCEL"), "200 OK")
            self.peer.respond(invite, "487 Request Terminated")
            await self.peer.take("ACK")

    async def test_closing_an_answered_line_sends_bye(self) -> None:
        async with RtpPeer() as rtp:
            async with self._answered(rtp) as (line, _):
                await line.__aexit__(None, None, None)
                await self._bye_take()
        self.assertEqual(self.peer.connection_count, 1)

    async def test_a_bye_from_the_other_side_ends_the_call(self) -> None:
        async with RtpPeer() as rtp, self._answered(rtp) as (line, invite):
            hanging_up = asyncio.create_task(line.hang_up_wait())
            self.peer.request(invite, "BYE")
            response = await self.peer.take("SIP/2.0")
            self.assertEqual(response.start, "SIP/2.0 200 OK")
            async with asyncio.timeout(LIMIT_S):
                await hanging_up

    async def test_a_lost_connection_ends_the_call(self) -> None:
        async with RtpPeer() as rtp, self._answered(rtp) as (line, _):
            self.peer.disconnect()
            async with asyncio.timeout(LIMIT_S):
                await line.hang_up_wait()
            await line.__aexit__(None, None, None)
            await self._bye_take()

    async def test_requests_stay_on_the_connection_to_the_proxy(self) -> None:
        # 192.0.2.0/24 is a documentation network, so nothing answers at the
        # addresses of this answer.
        async with RtpPeer() as rtp, \
                self._ringing() as (line, waiting, invite):
            with self.assertLogs("voice_agent.pjsip", "INFO") as logs:
                ack = await self.peer.answer(
                    invite, sdp(rtp.port), "<sip:gateway@192.0.2.9:5060>",
                    (("Record-Route", "<sip:192.0.2.8:5060;lr>"),))
                await waiting
            # The log shows where a provider wants the requests of the call.
            self.assertIn(
                "INFO:voice_agent.pjsip:The answer names "
                "Contact: <sip:gateway@192.0.2.9:5060>, "
                "Record-Route: <sip:192.0.2.8:5060;lr>", logs.output)
            await line.__aexit__(None, None, None)
            bye = await self.peer.take("BYE")
            self.peer.respond(bye, "200 OK")
            for request in (ack, bye):
                self.assertIn("sip:gateway@192.0.2.9:5060", request.start)
                self.assertEqual(request.header("Route"),
                                 "<sip:192.0.2.8:5060;lr>")
        self.assertEqual(self.peer.connection_count, 1)

    async def test_early_media_is_not_heard(self) -> None:
        async with RtpPeer() as rtp, \
                self._ringing() as (line, waiting, invite):
            self.peer.respond(invite, "183 Session Progress", sdp(rtp.port),
                              (("Contact", "<sip:peer@127.0.0.1>"),))
            # The audio port of the line answers to early media with
            # silence, so the peer sends the tone by itself.
            port = int(re.search(r"m=audio (\d+)", invite.body).group(1))
            for _ in range(50):
                rtp.send(("127.0.0.1", port))
            self.assertFalse(waiting.done())
            await self.peer.answer(invite, sdp(rtp.port))
            await waiting
            self.assertEqual(line.heard, [])
            await line.__aexit__(None, None, None)
            await self._bye_take()

    async def test_each_failure_raises_with_the_stop_code(self) -> None:
        statuses = {**FAILURE_CODES, 500: "call.dropped"}
        async with PjsipEndpoint(self.settings) as endpoint:
            for status, code in statuses.items():
                with self.subTest(status):
                    async with self._line(endpoint) as line:
                        waiting = asyncio.create_task(line.answer_wait())
                        invite = await self.peer.invite_take()
                        self.peer.respond(invite, f"{status} Some Reason")
                        await self.peer.take("ACK")
                        with self.assertRaises(LineFailure) as raised:
                            await waiting
                    self.assertEqual(raised.exception.code, code)
                    self.assertEqual(str(raised.exception),
                                     f"SIP {status} Some Reason")
        # Each call comes over a new connection.
        self.assertEqual(self.peer.connection_count, len(statuses))

    async def test_two_lines_hear_each_other(self) -> None:
        # The proxy gives each line the offer of the other line as the
        # answer, so PJSIP is on both ends of the audio.
        async with PjsipEndpoint(self.settings) as endpoint, \
                self._line(endpoint) as first, self._line(endpoint) as second:
            waiting = [asyncio.create_task(first.answer_wait())]
            invites = [await self.peer.invite_take()]
            waiting.append(asyncio.create_task(second.answer_wait()))
            invites.append(await self.peer.invite_take())
            await self.peer.answer(invites[0], invites[1].body)
            await self.peer.answer(invites[1], invites[0].body)
            await asyncio.gather(*waiting)
            for talker, listener in ((first, second), (second, first)):
                talker.write(tone(SPEAKING_RATE // 2, SPEAKING_RATE))
                async with asyncio.timeout(LIMIT_S):
                    async for frame in listener.frames():
                        if np.abs(frame).max() > 0.45:
                            break
            for line in (first, second):
                await line.__aexit__(None, None, None)
                await self._bye_take()
        self.assertEqual(self.peer.connection_count, 1)

    async def test_an_answer_without_g711_drops_the_call(self) -> None:
        async with self._ringing() as (_, waiting, invite):
            self.peer.respond(
                invite, "200 OK",
                sdp(40000, "9", "a=rtpmap:9 G722/8000\r\n"),
                (("Contact", "<sip:peer@127.0.0.1>"),))
            # PJSIP refuses the answer before PJSIP confirms the answer, so
            # the BYE comes before the ACK.
            await self._bye_take()
            await self.peer.take("ACK")
            with self.assertRaises(LineFailure) as raised:
                await waiting
            self.assertEqual(raised.exception.code, "call.dropped")

    async def test_an_unreachable_proxy_refuses_the_call(self) -> None:
        self.settings = dataclasses.replace(self.settings, port=1)
        async with PjsipEndpoint(self.settings) as endpoint:
            with self.assertRaises(RequestError) as raised:
                await self._line(endpoint).__aenter__()
        self.assertEqual(raised.exception.code, ErrorCode.LINE_UNAVAILABLE)

    async def _stun_offer(self, ignored_count: float) -> str:
        """Return the session description that the line offers when the STUN
        server ignores the first `ignored_count` requests."""
        transport, _ = await asyncio.get_running_loop() \
            .create_datagram_endpoint(lambda: StunPeer(ignored_count),
                                      ("127.0.0.1", 0))
        port = transport.get_extra_info("sockname")[1]
        async with self._ringing(stun_server="127.0.0.1", stun_port=port) \
                as (_, waiting, invite):
            self.peer.respond(invite, "486 Busy Here")
            await self.peer.take("ACK")
            with self.assertRaises(LineFailure):
                await waiting
        transport.close()
        return invite.body

    async def test_the_offer_carries_the_stun_address(self) -> None:
        offer = await self._stun_offer(ignored_count=0)
        self.assertIn("c=IN IP4 203.0.113.5\r\n", offer)
        self.assertIn("m=audio 40000 ", offer)

    async def test_a_lost_stun_request_is_sent_again(self) -> None:
        # The call starts while the check of the server is still running.
        offer = await self._stun_offer(ignored_count=3)
        self.assertIn("c=IN IP4 203.0.113.5\r\n", offer)

    async def test_the_call_goes_on_without_an_answer_from_stun(self) -> None:
        with mock.patch.object(pjsip_endpoint, "_STUN_LIMIT_S", 0.2):
            offer = await self._stun_offer(ignored_count=math.inf)
        self.assertIn("c=IN IP4 ", offer)
        self.assertNotIn("203.0.113.5", offer)

    async def test_a_stun_server_that_answers_again_is_used_again(
            self) -> None:
        transport, _ = await asyncio.get_running_loop() \
            .create_datagram_endpoint(lambda: StunPeer(0), ("127.0.0.1", 0))
        settings = dataclasses.replace(
            self.settings, stun_server="127.0.0.1",
            stun_port=transport.get_extra_info("sockname")[1])
        offers = []
        async with PjsipEndpoint(settings) as endpoint:
            for failed_check in (False, True, False):
                # A failed check stands for a server that could not answer.
                if failed_check:
                    await endpoint._is_stun_checked.wait()
                    endpoint._stun_take(False)
                async with self._line(endpoint) as line:
                    waiting = asyncio.create_task(line.answer_wait())
                    invite = await self.peer.invite_take()
                    offers.append("203.0.113.5" in invite.body)
                    self.peer.respond(invite, "486 Busy Here")
                    await self.peer.take("ACK")
                    with self.assertRaises(LineFailure):
                        await waiting
        transport.close()
        self.assertEqual(offers, [True, True, True])

    async def test_audio_goes_both_ways(self) -> None:
        async with RtpPeer() as rtp, self._answered(rtp) as (line, _):
            self.assertTrue(line.rings)
            self.assertEqual(line.names,
                             ("tel:+18005550199", "SIP via 127.0.0.1"))
            line.write(tone(SPEAKING_RATE // 2, SPEAKING_RATE))
            self.assertTrue(line.is_playing)
            # PJSIP sends silence from the answer until the line connects the
            # audio, so the count starts at the first packet of the tone.
            packet = ulaw_decode((await rtp.take()).payload)
            while np.abs(packet).max() < 0.1:
                packet = ulaw_decode((await rtp.take()).payload)
            sent = [packet] + [ulaw_decode((await rtp.take()).payload)
                               for _ in range(59)]
            async with asyncio.timeout(LIMIT_S):
                await self.drained.wait()
                peaks = []
                async for frame in line.frames():
                    peaks.append(float(np.abs(frame).max()))
                    if len(peaks) == 30:
                        break
            self.assertFalse(line.is_playing)
            self.assertEqual(line.underflows, 0)
            self.assertAlmostEqual(float(np.concatenate(sent).max()), 0.5,
                                   delta=0.03)
            self.assertAlmostEqual(max(peaks), 0.5, delta=0.05)
            self.assertEqual(len(line.heard), 30)
            self.assertEqual(line.sent[0], 8000)
            self.assertGreaterEqual(len(line.sent[1]), 60)
            await line.__aexit__(None, None, None)
            await self._bye_take()

    async def test_audio_goes_to_where_the_audio_comes_from(self) -> None:
        # The answer names the port of `named`, and the audio comes from
        # `real`, as through a router that changes the port.
        async with RtpPeer() as named, RtpPeer() as real, \
                self._answered(named) as (line, invite):
            port = int(re.search(r"m=audio (\d+)", invite.body).group(1))
            await named.take()
            # PJSIP follows a new address after 10 packets from the address.
            for _ in range(20):
                real.send(("127.0.0.1", port))
            await real.take()
            await line.__aexit__(None, None, None)
            await self._bye_take()

    async def test_keys_go_out_as_events(self) -> None:
        async with RtpPeer() as rtp, self._answered(rtp) as (line, _):
            line.keys_press("1#")
            packets, starts, count = [], [], 0
            while len(packets) < 14:
                packet = await rtp.take()
                count += 1
                if packet.payload_type == 101:
                    packets.append(packet)
                    if packet.has_marker:
                        starts.append(count)
            for number, event in enumerate((1, 11)):
                key = packets[number * 7:number * 7 + 7]
                fields = [struct.unpack("!BBH", packet.payload)
                          for packet in key]
                self.assertEqual({field[0] for field in fields}, {event})
                # The marker is on the first packet, the end on the last
                # three, and every packet of a key has one timestamp.
                self.assertEqual([packet.has_marker for packet in key],
                                 [True] + [False] * 6)
                self.assertEqual([field[1] >> 7 for field in fields],
                                 [0, 0, 0, 0, 1, 1, 1])
                self.assertEqual([field[2] for field in fields],
                                 [160, 320, 480, 640, 800, 800, 800])
                self.assertEqual(len({packet.timestamp for packet in key}), 1)
            # Silence follows the 7 packets of a key, and the timestamp
            # moves on by 20 ms for each packet.
            self.assertGreater(starts[1] - starts[0], 7)
            self.assertEqual(packets[7].timestamp - packets[0].timestamp,
                             (starts[1] - starts[0]) * 160)
            await line.__aexit__(None, None, None)
            await self._bye_take()

    async def _tones_check(self, line: PjsipLine, rtp: RtpPeer) -> None:
        """Press 5, and check that 770 Hz and 1336 Hz go out as audio."""
        line.keys_press("5")
        packets = [await rtp.take() for _ in range(40)]
        self.assertEqual({packet.payload_type for packet in packets}, {0})
        loud = np.concatenate([samples for packet in packets if np.abs(
            samples := ulaw_decode(packet.payload)).max() > 0.3])
        spectrum = np.abs(np.fft.rfft(loud))
        peaks = sorted(np.argsort(spectrum)[-2:] * 8000 / len(loud))
        self.assertAlmostEqual(peaks[0], 770, delta=15)
        self.assertAlmostEqual(peaks[1], 1336, delta=15)
        await line.__aexit__(None, None, None)
        await self._bye_take()

    async def test_keys_go_out_as_tones_without_events(self) -> None:
        async with RtpPeer() as rtp, \
                self._answered(rtp, "0", "") as (line, _):
            await self._tones_check(line, rtp)

    async def test_keys_as_tones_wins_over_events(self) -> None:
        async with RtpPeer() as rtp, \
                self._answered(rtp, keys_as_tones=True) as (line, _):
            await self._tones_check(line, rtp)

    async def test_each_second_publishes_the_quality_of_the_audio(
            self) -> None:
        async with RtpPeer() as rtp, self._answered(rtp) as (line, _):
            async with asyncio.timeout(LIMIT_S):
                await self.debug.get()
                kind, fields = await self.debug.get()
            self.assertEqual(kind, "debug.line")
            params_check("events.json", kind, {
                "call_id": "20261229T000000Z", "seq": 1,
                "time": "2026-12-29T00:00:00.000Z", **fields})
            self.assertGreater(fields["packets_received"], 50)
            self.assertEqual(fields["packets_lost"], 0)
            await line.__aexit__(None, None, None)
            await self._bye_take()

    async def test_the_proxy_can_have_a_name_or_an_ipv6_address(self) -> None:
        for name, host in (("localhost", "127.0.0.1"), ("localhost", "::1"),
                           ("::1", "::1")):
            with self.subTest(name=name, host=host):
                async with SipPeer(host) as peer, PjsipEndpoint(
                        dataclasses.replace(self.settings, proxy=name,
                                            port=peer.port)) as endpoint, \
                        self._line(endpoint) as line, RtpPeer() as rtp:
                    waiting = asyncio.create_task(line.answer_wait())
                    invite = await peer.invite_take()
                    address = f"[{host}]" if ":" in host else host
                    await peer.answer(
                        invite, sdp(rtp.port),
                        f"<sip:peer@{address}:{peer.port};transport=tcp>")
                    await waiting
                    await rtp.take()
                    await line.__aexit__(None, None, None)
                    peer.respond(await peer.take("BYE"), "200 OK")
                    self.assertEqual(peer.connection_count, 1)

    async def test_four_calls_run_at_once(self) -> None:
        async with PjsipEndpoint(self.settings) as endpoint, \
                contextlib.AsyncExitStack() as stack:
            lines = []
            for level in (0.15, 0.3, 0.45, 0.6):
                rtp = await stack.enter_async_context(RtpPeer())
                line = await stack.enter_async_context(self._line(endpoint))
                waiting = asyncio.create_task(line.answer_wait())
                invite = await self.peer.invite_take()
                await self.peer.answer(invite, sdp(rtp.port))
                await waiting
                lines.append((line, rtp, level))
            for line, _, level in lines:
                line.write(tone(SPEAKING_RATE // 2, SPEAKING_RATE, level))
            for line, rtp, level in lines:
                loudest = max([float(np.abs(ulaw_decode(
                    (await rtp.take()).payload)).max()) for _ in range(40)])
                self.assertAlmostEqual(loudest, level, delta=0.03)
            for line, _, _ in lines:
                await line.__aexit__(None, None, None)
                await self._bye_take()
        self.assertEqual(self.peer.connection_count, 1)

    async def test_the_log_never_holds_the_password(self) -> None:
        with mock.patch.object(pjsip_endpoint, "_LOG_LEVEL", 6), \
                self.assertLogs("voice_agent.pjsip", 1) as logs:
            async with self._ringing() as (line, waiting, invite):
                self.peer.respond(invite, "403 Forbidden")
                await self.peer.take("ACK")
                with self.assertRaises(LineFailure) as raised:
                    await waiting
                text = "\n".join([*logs.output, repr(line),
                                  repr(raised.exception)])
        self.assertGreater(len(logs.output), 50)
        self.assertNotIn(PASSWORD, text)
        self.assertNotIn("response=", text)

    async def test_an_endpoint_that_fails_to_start_leaves_nothing(
            self) -> None:
        with mock.patch.object(pjsip_endpoint.pjsua2.Endpoint, "libStart",
                               side_effect=RuntimeError("made up")):
            with self.assertRaisesRegex(RuntimeError, "made up"):
                await PjsipEndpoint(self.settings).__aenter__()
        async with PjsipEndpoint(self.settings):
            pass

    async def test_a_second_endpoint_is_refused(self) -> None:
        # The constructor of a second pjsua2 endpoint would end this process.
        async with PjsipEndpoint(self.settings) as endpoint:
            with mock.patch.object(pjsip_endpoint, "_Endpoint") as created:
                with self.assertRaisesRegex(RuntimeError, "restart"):
                    await PjsipEndpoint(self.settings).__aenter__()
            created.assert_not_called()
            # The first endpoint still places calls.
            async with self._line(endpoint) as line:
                waiting = asyncio.create_task(line.answer_wait())
                invite = await self.peer.invite_take()
                self.peer.respond(invite, "486 Busy Here")
                await self.peer.take("ACK")
                with self.assertRaises(LineFailure):
                    await waiting

    async def test_closing_the_endpoint_ends_a_call_in_progress(self) -> None:
        errors = []
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _, context: errors.append(context))
        async with RtpPeer() as rtp:
            async with PjsipEndpoint(self.settings) as endpoint:
                line = await self._line(endpoint).__aenter__()
                waiting = asyncio.create_task(line.answer_wait())
                invite = await self.peer.invite_take()
                await self.peer.answer(invite, sdp(rtp.port))
                await waiting
                await rtp.take()
                # Leaving the block closes the endpoint, and not the line.
                answering = asyncio.create_task(self._bye_take())
            await answering
            await line.hang_up_wait()
            sent = len(line.sent[1])
            # A second endpoint in the same process proves that the first
            # endpoint is gone.
            async with PjsipEndpoint(self.settings):
                self.assertEqual(len(line.sent[1]), sent)
        self.assertEqual(errors, [])

    async def test_the_daemon_stops_with_a_call_in_progress(self) -> None:
        errors = []
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _, context: errors.append(context))
        calls_path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        client = SimpleNamespace(beta=SimpleNamespace(
            messages=FakeClient("Hi.")))
        async with RtpPeer() as rtp:
            # The order in which `_serve` of the daemon opens and closes.
            async with PjsipEndpoint(self.settings) as endpoint:
                registry = CallRegistry(CallResources(
                    FakeSpeech(), client, calls_path, endpoint))
                call = registry.start({
                    "to": "tel:+18005550199", "audio": {"save": True},
                    "brief": {"goal": "Ask for the opening hours"}}, "user")
                await registry.run(call)
                invite = await self.peer.invite_take()
                await self.peer.answer(invite, sdp(rtp.port))
                # PJSIP sends silence from the answer until the line connects
                # the audio, so not every packet counts.
                while len(call.line.sent[1]) < 30:
                    await rtp.take()
                answering = asyncio.create_task(self._bye_take())
                await registry.close()
                self.assertEqual(registry.running_count, 0)
            await answering
        stopped = [event for event in call.events.backlog
                   if event["type"] == "call.stopped"]
        self.assertEqual([event["code"] for event in stopped],
                         ["daemon.shutdown"])
        line, _ = soundfile.read(calls_path / call.call_id / "line.flac")
        self.assertGreaterEqual(len(line), 30 * 160)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
