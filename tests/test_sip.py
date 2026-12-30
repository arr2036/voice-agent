"""Tests for SIP messages, digest authentication, and one outbound call."""

import asyncio
import re
import unittest

from voice_agent.sip import (SipAccount, SipCall, SipConnection, SipError,
                             SipMessage, digest_response)

ACCOUNT = SipAccount(proxy="127.0.0.1", port=0, domain="sip.example.com",
                     username="5550100", password="secret")


class DigestTest(unittest.TestCase):
    """Digest authentication, against the worked example of RFC 2617."""

    def test_the_rfc_2617_example(self) -> None:
        challenge = ('Digest realm="testrealm@host.com", qop="auth,auth-int", '
                     'nonce="dcd98b7102dd2f0e8b11d0f600bfb0c093", '
                     'opaque="5ccc069c403ebaf9f0171e9517f40e41"')
        account = SipAccount("", 0, "", "Mufasa", "Circle Of Life")
        answer = digest_response(challenge, "GET", "/dir/index.html", account,
                                 cnonce="0a4f113b")
        self.assertIn('response="6629fae49393a05397450978507c4ef1"', answer)
        self.assertIn('opaque="5ccc069c403ebaf9f0171e9517f40e41"', answer)
        self.assertIn("nc=00000001", answer)


class SipMessageTest(unittest.TestCase):
    """Parsing and writing one message."""

    def test_folded_and_compact_headers(self) -> None:
        message = SipMessage.parse(
            b"SIP/2.0 180 Ringing\r\nv: SIP/2.0/TCP a;branch=z9hG4bKx\r\n"
            b"Subject: one\r\n  two\r\ni: abc\r\nCSeq: 1 INVITE", b"")
        self.assertEqual(message.status, 180)
        self.assertEqual(message.method, "INVITE")
        self.assertEqual(message.header("Subject"), "one two")
        self.assertEqual(message.header("Call-ID"), "abc")
        self.assertEqual(message.transaction_key,
                         ("z9hG4bKx", "abc", "INVITE"))

    def test_writing_sets_the_content_length(self) -> None:
        message = SipMessage("BYE sip:a@b SIP/2.0",
                             [("Content-Length", "99")], b"hi")
        self.assertEqual(message.to_bytes(),
                         b"BYE sip:a@b SIP/2.0\r\nContent-Length: 2\r\n\r\nhi")


async def _message_read(reader: asyncio.StreamReader) -> SipMessage:
    head = (await reader.readuntil(b"\r\n\r\n"))[:-4]
    message = SipMessage.parse(head, b"")
    length = int(message.header("Content-Length") or 0)
    if length:
        message.body = await reader.readexactly(length)
    return message


def _response(request: SipMessage, start: str,
              headers: list[tuple[str, str]] = (), body: bytes = b"",
              to_tag: str = "") -> bytes:
    copied = [(name, value + (f";tag={to_tag}"
                              if name == "To" and to_tag else ""))
              for name, value in request.headers
              if name in ("Via", "From", "To", "Call-ID", "CSeq")]
    return SipMessage(start, copied + list(headers), body).to_bytes()


class SipCallTest(unittest.IsolatedAsyncioTestCase):
    """One call against a scripted proxy."""

    async def test_challenge_answer_ack_and_a_bye_from_the_other_side(
            self) -> None:
        seen: dict[str, SipMessage] = {}
        hung_up = asyncio.Event()

        async def proxy(reader, writer) -> None:
            # 1. Challenge the first INVITE, and expect the ACK of the 407.
            invite = await _message_read(reader)
            writer.write(_response(invite, "SIP/2.0 407 Proxy Authentication "
                                   "Required", [("Proxy-Authenticate",
                                                 'Digest realm="example", '
                                                 'nonce="n1", qop="auth"')]))
            seen["error_ack"] = await _message_read(reader)
            # 2. Take the authenticated INVITE, ring, and answer.
            invite = seen["invite"] = await _message_read(reader)
            writer.write(_response(invite, "SIP/2.0 100 Trying"))
            writer.write(_response(invite, "SIP/2.0 180 Ringing",
                                   to_tag="remote"))
            writer.write(_response(
                invite, "SIP/2.0 200 OK",
                [("Contact", "<sip:gateway@10.0.0.9:5060>"),
                 ("Record-Route", "<sip:proxy.example.com;lr>"),
                 ("Content-Type", "application/sdp")], b"v=0\r\n",
                to_tag="remote"))
            seen["ack"] = await _message_read(reader)
            # 3. The other side hangs up.
            writer.write(SipMessage(
                "BYE sip:5550100@client SIP/2.0",
                [("Via", "SIP/2.0/TCP proxy;branch=z9hG4bKbye"),
                 ("From", "<sip:other@example.com>;tag=remote"),
                 ("To", "<sip:5550100@sip.example.com>;tag=local"),
                 ("Call-ID", invite.header("Call-ID")),
                 ("CSeq", "1 BYE")]).to_bytes())
            seen["bye_response"] = await _message_read(reader)
            hung_up.set()
            # A server closes only once every connection has closed.
            writer.close()

        server = await asyncio.start_server(proxy, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server, SipConnection("127.0.0.1", port) as connection:
            call = SipCall(connection, ACCOUNT, "sip:18005550100@example.com")
            answer = await call.invite(b"v=0\r\n", ring_timeout_s=5)
            self.assertTrue(call.is_ringing.is_set())
            await asyncio.wait_for(call.hung_up.wait(), 5)
            await asyncio.wait_for(hung_up.wait(), 5)

        self.assertEqual(answer, b"v=0\r\n")
        self.assertEqual(seen["error_ack"].start,
                         "ACK sip:18005550100@example.com SIP/2.0")
        authorization = seen["invite"].header("Proxy-Authorization")
        self.assertEqual(authorization, digest_response(
            'Digest realm="example", nonce="n1", qop="auth"', "INVITE",
            "sip:18005550100@example.com", ACCOUNT,
            cnonce=re.search(r'cnonce="([^"]+)"', authorization).group(1)))
        self.assertEqual(seen["ack"].start,
                         "ACK sip:gateway@10.0.0.9:5060 SIP/2.0")
        self.assertEqual(seen["ack"].header("CSeq"), "2 ACK")
        self.assertEqual(seen["ack"].header("Route"),
                         "<sip:proxy.example.com;lr>")
        self.assertEqual(seen["bye_response"].start, "SIP/2.0 200 OK")

    async def test_busy_raises_with_the_stop_code(self) -> None:
        async def proxy(reader, writer) -> None:
            invite = await _message_read(reader)
            writer.write(_response(invite, "SIP/2.0 486 Busy Here",
                                   to_tag="remote"))
            await _message_read(reader)
            writer.close()

        server = await asyncio.start_server(proxy, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server, SipConnection("127.0.0.1", port) as connection:
            call = SipCall(connection, ACCOUNT, "sip:1@example.com")
            with self.assertRaises(SipError) as raised:
                await call.invite(b"", ring_timeout_s=5)
        self.assertEqual(raised.exception.code, "call.busy")
        self.assertEqual(str(raised.exception), "SIP 486 Busy Here")


if __name__ == "__main__":
    unittest.main()
