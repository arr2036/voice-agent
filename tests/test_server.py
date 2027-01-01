"""Tests for the requests that the daemon serves, on the control socket and on
the TLS port. Both servers run the same tests."""

import asyncio
import contextlib
import datetime
import ipaddress
import json
import ssl
import tempfile
import unittest
import unittest.mock
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from voice_agent import line
from voice_agent.call import CallResources
from voice_agent.config import ConfigError, WebSettings, web_settings_load
from voice_agent.http2 import Http2Connection, Http2Stream
from voice_agent.pcm import SPEAKING_RATE, pcm_from
from voice_agent.registry import CallRegistry
from voice_agent.server import AbstractClientServer, TcpServer, UnixServer
from voice_agent.web import context_create, page_load, token_read

from test_client_audio import LOUD, FakeSpeech, OpenLine, _Claude

TOKEN = "made-up-token"


def certificate_write(folder: Path) -> WebSettings:
    """Write a certificate for 127.0.0.1, and return the settings."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = x509.CertificateBuilder().subject_name(name) \
        .issuer_name(name).public_key(key.public_key()) \
        .serial_number(x509.random_serial_number()) \
        .not_valid_before(now - datetime.timedelta(days=1)) \
        .not_valid_after(now + datetime.timedelta(days=1)) \
        .add_extension(x509.SubjectAlternativeName(
            [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False) \
        .sign(key, hashes.SHA256())
    (folder / "web.crt").write_bytes(
        certificate.public_bytes(serialization.Encoding.PEM))
    (folder / "web.key").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    return WebSettings("127.0.0.1", folder / "web.crt",
                       folder / "web.key", port=0)


class Browser:
    """A client that sends many short requests, as a browser does."""

    def __init__(self, http: Http2Connection) -> None:
        self.http = http
        self._run = asyncio.create_task(http.run())
        self._messages: Http2Stream = None
        self._lines = None
        self.path = ""

    def request(self, method: str, path: str,
                body: bytes | None = None) -> Http2Stream:
        """Send a request, with the whole body if any."""
        stream = self.http.request(method, path, body is None)
        if body is not None:
            stream.write(body)
            stream.end()
        return stream

    async def status(self, method: str, path: str,
                     body: bytes | None = None) -> int:
        """Send a request, and return the status of the response."""
        stream = self.request(method, path, body)
        return int((await asyncio.wait_for(stream.response_wait(), 5))
                   [":status"])

    async def session_open(self) -> None:
        """Open a session, and send the ping."""
        self._messages = self.request("POST", "/session", b"")
        headers = await asyncio.wait_for(self._messages.response_wait(), 5)
        self.path = f"/session/{headers['x-session']}"
        self._lines = self._messages.lines()
        # Safari waits for the first byte of the response before Safari
        # reports the response, so a line comes before any request.
        self.first_line = await asyncio.wait_for(anext(self._lines), 5)
        await self.call("ping", client="user")

    async def message(self) -> dict:
        """Return the next message from the daemon."""
        return json.loads(await asyncio.wait_for(anext(self._lines), 5))

    async def call(self, method: str, **params) -> dict:
        """Send one JSON-RPC request in an HTTP/2 request of its own, and
        return the result."""
        status = await self.status("POST", f"{self.path}/rpc", json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            .encode() + b"\n")
        assert status == 204, status
        while "id" not in (message := await self.message()):
            pass
        return message["result"]

    def session_close(self) -> None:
        """Close the page, and keep the connection, which other pages use."""
        self._messages.reset()

    async def close(self) -> None:
        """Close the connection."""
        self.http.close()
        await asyncio.gather(self._run, return_exceptions=True)


class AbstractServerTest(ABC):
    """The requests that every server takes, on real calls."""

    # A test case is not abstract to unittest, so only the subclasses are
    # test cases.
    token: str | None = None

    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patch = unittest.mock.patch.dict(line._LINE_CREATE,
                                         {"simulated": OpenLine})
        patch.start()
        self.addCleanup(patch.stop)
        calls_path = self.folder / "calls"
        calls_path.mkdir()
        self.registry = CallRegistry(CallResources(
            FakeSpeech(), _Claude("Thanks for waiting."), calls_path))
        self.server = self._server_create()
        await self.server.start()
        self.addAsyncCleanup(self.server.close)
        self.addAsyncCleanup(self.registry.close)

    @abstractmethod
    def _server_create(self) -> AbstractClientServer:
        raise NotImplementedError()

    @abstractmethod
    async def _streams_open(self) \
            -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        raise NotImplementedError()

    async def _browser(self, token: str | None = None) -> Browser:
        token = token or self.token
        browser = Browser(Http2Connection(
            *await self._streams_open(), fields={} if token is None
            else {"authorization": f"Bearer {token}"}))
        self.addAsyncCleanup(browser.close)
        return browser

    async def _call_start(self, browser: Browser) -> str:
        reply = await browser.call("call.start", to="simulated:",
                                   brief={"goal": "Book a table."})
        return reply["call_id"]

    async def test_short_requests_get_replies_on_the_session(self) -> None:
        browser = await self._browser()
        await browser.session_open()
        self.assertEqual(browser.first_line, b"")
        call_id = await self._call_start(browser)
        reply = await browser.call("call.list")
        self.assertEqual([call["call_id"] for call in reply["call"]],
                         [call_id])

    async def test_two_pages_on_one_connection_have_a_session_each(
            self) -> None:
        first = await self._browser()
        await first.session_open()
        second = Browser.__new__(Browser)
        second.__dict__.update(first.__dict__)
        await second.session_open()
        self.assertNotEqual(first.path, second.path)
        call_id = await self._call_start(first)
        await first.call("call.assist", call_id=call_id,
                         audio={"output_mode": "user"})
        # Closing the second page leaves the call of the first page alone.
        second.session_close()
        self.assertEqual(len((await first.call("call.list"))["call"]), 1)
        call = self.registry.running(call_id)
        self.assertFalse(call.is_ended)
        # Closing the page that took the call over ends the call.
        first.session_close()
        await asyncio.wait_for(call.closed.wait(), 5)
        stopped, = [event for event in call.events.backlog
                    if event["type"] == "call.stopped"]
        self.assertEqual(stopped["code"], "client.lost")

    async def test_the_pieces_of_a_microphone_play_in_order(self) -> None:
        browser = await self._browser()
        await browser.session_open()
        call_id = await self._call_start(browser)
        reply = await browser.call("audio.open", call_id=call_id)
        await browser.call("call.assist", call_id=call_id,
                           audio={"output_mode": "user"})
        path = browser.path + reply["microphone"]["path"]
        heard = OpenLine.opened.heard_by_other
        heard.clear()
        # Pieces 1 and 2 arrive before piece 0, and wait.
        later = [asyncio.ensure_future(browser.status(
            "POST", f"{path}/{number}", pcm_from(LOUD * (number + 1) / 4)))
            for number in (1, 2)]
        await browser.call("call.list")
        self.assertEqual(heard, [])
        self.assertEqual(await browser.status(
            "POST", f"{path}/0", pcm_from(LOUD / 4)), 204)
        self.assertEqual(await asyncio.gather(*later), [204] * 2)
        peaks = [float(np.abs(chunk).max()) for chunk in heard]
        self.assertEqual(len(peaks), 3)
        self.assertEqual(peaks, sorted(peaks))

    async def test_audio_that_arrives_together_is_dropped(self) -> None:
        browser = await self._browser()
        await browser.session_open()
        call_id = await self._call_start(browser)
        reply = await browser.call("audio.open", call_id=call_id)
        await browser.call("call.assist", call_id=call_id,
                           audio={"output_mode": "user"})
        heard = OpenLine.opened.heard_by_other
        heard.clear()
        # Two seconds of audio after a pause of the network. The line plays
        # less than half a second of the audio, and the next words on time.
        path = browser.path + reply["microphone"]["path"]
        self.assertEqual(await browser.status(
            "POST", f"{path}/0", pcm_from(LOUD)), 204)
        for number in range(1, 64):
            await browser.status("POST", f"{path}/{number}", pcm_from(LOUD))
        seconds = sum(len(chunk) for chunk in heard) / SPEAKING_RATE
        self.assertGreater(seconds, 0.3)
        self.assertLess(seconds, 0.7)

    async def test_a_new_audio_session_starts_a_new_microphone(self) -> None:
        browser = await self._browser()
        await browser.session_open()
        call_id = await self._call_start(browser)
        for _ in range(2):
            reply = await browser.call("audio.open", call_id=call_id)
            path = browser.path + reply["microphone"]["path"]
            self.assertEqual(await browser.status(
                "POST", f"{path}/0", pcm_from(LOUD)), 204)
            await browser.call("audio.close", call_id=call_id)

    async def test_a_microphone_needs_an_audio_session(self) -> None:
        browser = await self._browser()
        await browser.session_open()
        call_id = await self._call_start(browser)
        self.assertEqual(await browser.status(
            "POST", f"{browser.path}/microphone/{call_id}/0", b"\0\0"), 404)

    async def test_unknown_requests_get_404(self) -> None:
        browser = await self._browser()
        await browser.session_open()
        for method, path in (
                ("GET", "/nothing"), ("GET", "/session"),
                ("POST", "/session/AAAAAAAAAAAAAAAAAAAAAA/rpc"),
                ("GET", f"{browser.path}/rpc"),
                ("GET", f"{browser.path}/nothing"),
                ("GET", "/../config.py"), ("GET", "//etc/passwd")):
            with self.subTest(path=path):
                self.assertEqual(await browser.status(method, path), 404)


class UnixServerTest(AbstractServerTest, unittest.IsolatedAsyncioTestCase):
    """The control socket."""

    def _server_create(self) -> AbstractClientServer:
        return UnixServer(self.registry, self.folder / "daemon.sock")

    async def _streams_open(self):
        return await asyncio.open_unix_connection(
            str(self.folder / "daemon.sock"))


class TcpServerTest(AbstractServerTest, unittest.IsolatedAsyncioTestCase):
    """The TLS port, which also serves the page and checks the token."""

    token = TOKEN

    def _server_create(self) -> AbstractClientServer:
        page = self.folder / "page"
        (page / "assets").mkdir(parents=True)
        (page / "index.html").write_text("<p>The page</p>")
        (page / "assets" / "app-1a2b.js").write_text("let a;")
        (page / "notes.txt").write_text("not a file of the page")
        self.settings = certificate_write(self.folder)
        return TcpServer(self.registry, ("127.0.0.1", 0),
                         context_create(self.settings), TOKEN,
                         page_load(page))

    @property
    def _port(self) -> int:
        return self.server._server.sockets[0].getsockname()[1]

    def _tls(self) -> ssl.SSLContext:
        context = ssl.create_default_context(cafile=self.settings.certificate)
        context.set_alpn_protocols(["h2"])
        return context

    async def _streams_open(self):
        return await asyncio.open_connection("127.0.0.1", self._port,
                                             ssl=self._tls())

    async def test_every_session_request_needs_the_token(self) -> None:
        user = await self._browser()
        await user.session_open()
        call_id = await self._call_start(user)
        for token in ("wrong", TOKEN + "x", ""):
            stranger = await self._browser(token or " ")
            for method, path, body in (
                    ("POST", "/session", b""),
                    ("POST", f"{user.path}/rpc", b"{}"),
                    ("POST", f"{user.path}/microphone/{call_id}/0", b""),
                    ("GET", f"{user.path}/audio/{call_id}/other", None),
                    ("GET", f"{user.path}/recording/{call_id}/1", None),
                    ("GET", "/nothing", None)):
                with self.subTest(token=token, path=path):
                    self.assertEqual(
                        await stranger.status(method, path, body), 401)

    async def test_the_page_needs_no_token(self) -> None:
        stranger = await self._browser("wrong")
        for path, caching in (("/", "no-cache"), ("/index.html", "no-cache"),
                              ("/assets/app-1a2b.js",
                               "public, max-age=31536000, immutable")):
            with self.subTest(path=path):
                stream = stranger.request("GET", path)
                headers = await asyncio.wait_for(stream.response_wait(), 5)
                self.assertEqual(headers[":status"], "200")
                self.assertEqual(headers["cache-control"], caching)
                self.assertIn("script-src 'self';",
                              headers["content-security-policy"])
        self.assertEqual(await stranger.status("GET", "/notes.txt"), 401)

    async def test_a_client_without_http2_is_refused(self) -> None:
        context = self._tls()
        context.set_alpn_protocols(["http/1.1"])
        with self.assertRaises((ssl.SSLError, ConnectionError, AssertionError)):
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", self._port, ssl=context)
            with contextlib.closing(writer):
                writer.write(b"GET / HTTP/1.1\r\n\r\n")
                self.assertNotEqual(
                    await asyncio.wait_for(reader.read(), 5), b"")

    async def test_a_new_connection_gets_the_renewed_certificate(
            self) -> None:
        first = (await self._streams_open())[1]
        old = first.get_extra_info("ssl_object").getpeercert(True)
        first.close()
        certificate_write(self.folder)
        second = (await self._streams_open())[1]
        self.assertNotEqual(
            second.get_extra_info("ssl_object").getpeercert(True), old)
        second.close()


class WebFilesTest(unittest.TestCase):
    """The token, the page, and the settings."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_the_token_stays_the_same_and_private(self) -> None:
        path = self.folder / "data" / "web-token"
        token = token_read(path)
        self.assertGreaterEqual(len(token), 43)
        self.assertEqual(token_read(path), token)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_without_a_page_the_port_serves_programs(self) -> None:
        with self.assertLogs("voice_agent.daemon", "WARNING") as logs:
            self.assertEqual(page_load(self.folder), {})
        self.assertIn("pnpm", logs.output[0])

    def test_the_settings_need_a_host_and_a_certificate(self) -> None:
        path = self.folder / "config.ini"
        self.assertIsNone(web_settings_load(path))
        path.write_text("[web]\nhost = mac.example.net\n"
                        "certificate = ~/web.crt\n")
        with self.assertRaisesRegex(ConfigError, r"key is missing from \[web\]"):
            web_settings_load(path)
        path.write_text("[web]\nhost = mac.example.net\n"
                        "certificate = ~/web.crt\nkey = ~/web.key\n")
        settings = web_settings_load(path)
        self.assertEqual((settings.address, settings.port),
                         ("127.0.0.1", 8642))
        self.assertEqual(settings.key, Path.home() / "web.key")


if __name__ == "__main__":
    unittest.main()
