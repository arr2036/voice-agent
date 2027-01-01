"""Tests for the two ways that a client reaches the daemon."""

import tempfile
import unittest
import unittest.mock
from pathlib import Path

from voice_agent import transport
from voice_agent.config import (DaemonSettings,
                                daemon_settings_load)
from voice_agent.protocol import (ControlClient, ControlError,
                                  DaemonAbsentError)
from voice_agent.transport import (TcpTransport, UnixTransport,
                                   transport_load)

from test_server import TOKEN, TcpServerTest as _TcpServerTest


class TcpTransportTest(_TcpServerTest):
    """A program on the TLS port. The tests of the server run again here,
    because the base class brings the server."""

    async def _client(self, token: str | None = TOKEN) -> ControlClient:
        async def password_read(service: str, account: str) -> str | None:
            self.assertEqual((service, account),
                             ("voice_agent_daemon", "127.0.0.1"))
            return token

        patch = unittest.mock.patch.object(transport, "password_read",
                                           password_read)
        patch.start()
        self.addCleanup(patch.stop)
        return ControlClient("user", TcpTransport(DaemonSettings(
            "127.0.0.1", self._port, authority=self.settings.certificate)))

    async def test_a_program_runs_a_call_over_tcp(self) -> None:
        async with await self._client() as client:
            reply = await client.request("call.start", to="simulated:",
                                         brief={"goal": "Book a table."})
            audio = await client.audio_open(reply["call_id"])
            self.assertIsNotNone(audio)
            calls = (await client.request("call.list"))["call"]
            self.assertEqual(calls[0]["call_id"], reply["call_id"])

    async def test_a_wrong_token_is_refused(self) -> None:
        with self.assertRaisesRegex(ControlError, "refuses the token"):
            async with await self._client("wrong"):
                pass

    async def test_a_missing_token_says_how_to_add_the_token(self) -> None:
        with self.assertRaisesRegex(DaemonAbsentError,
                                    "security add-generic-password"):
            async with await self._client(None):
                pass

    async def test_an_untrusted_certificate_is_refused(self) -> None:
        client = await self._client()
        client._transport = TcpTransport(DaemonSettings("127.0.0.1",
                                                        self._port))
        with self.assertRaisesRegex(DaemonAbsentError, "certificate"):
            async with client:
                pass


class TransportLoadTest(unittest.TestCase):
    """Which transport the configuration picks."""

    def _load(self, text: str) -> transport.AbstractTransport:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.ini"
            path.write_text(text)
            with unittest.mock.patch.object(
                    transport, "daemon_settings_load",
                    lambda: daemon_settings_load(path)):
                return transport_load()

    def test_without_a_section_the_control_socket(self) -> None:
        self.assertIsInstance(self._load(""), UnixTransport)

    def test_with_a_section_tcp(self) -> None:
        picked = self._load("[daemon]\nhost = server.example.net\n")
        self.assertIsInstance(picked, TcpTransport)
        self.assertEqual(picked.name, "server.example.net port 8642")

    def test_a_section_without_a_host_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "host is missing"):
            self._load("[daemon]\nport = 1\n")


# Only the subclass runs here. The class from test_server runs there.
del _TcpServerTest


if __name__ == "__main__":
    unittest.main()
