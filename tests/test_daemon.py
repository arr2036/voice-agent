"""Tests for the control socket of the daemon, through `ControlClient`.

The tests run a real Unix socket server with a registry that has no speech
models, so the tests cover every command that works from call logs alone:
the protocol rules, `list`, the replay of ended calls, `wait_for_event`, and
the errors of every command.
"""

import asyncio
import functools
import json
import tempfile
import unittest
from pathlib import Path

from voice_agent.call import CallResources
from voice_agent.daemon import CallRegistry, ClientConnection
from voice_agent.protocol import ControlClient, ControlError

ENDED_CALL_ID = "20261229T014508Z"

ENDED_CALL = [
    {"type": "call", "time": "2026-12-29T01:45:08.000Z", "seq": 1,
     "by": "claude", "to": "simulated:",
     "brief": {"goal": "Ask them to stop texting this number",
               "may_give_out": {}, "principal_name": None,
               "agent_request_user_assist": True},
     "audio": {"input_mode": "agent", "output_mode": "agent"},
     "debug": False},
    {"type": "state", "time": "2026-12-29T01:45:08.100Z", "seq": 2,
     "state": "listening"},
    {"type": "said", "time": "2026-12-29T01:45:10.000Z", "seq": 3,
     "by": "other", "text": "Hello?"},
    {"type": "assist_request", "time": "2026-12-29T01:45:12.000Z", "seq": 4,
     "assist_id": 1, "mode": "text", "reason": "Need a number",
     "needed": ["callback number"]},
    {"type": "said", "time": "2026-12-29T01:45:13.000Z", "seq": 5,
     "by": "agent", "text": "Goodbye."},
    {"type": "stop", "time": "2026-12-29T01:45:14.000Z", "seq": 6,
     "by": "agent", "code": "completed", "reason": "done"},
    {"type": "state", "time": "2026-12-29T01:45:14.001Z", "seq": 7,
     "state": "ended"},
]


async def _serve(registry: CallRegistry, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter) -> None:
    await ClientConnection(registry, reader, writer).run()


class DaemonTest(unittest.IsolatedAsyncioTestCase):
    """The control socket, with one ended call on disk."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / f"{ENDED_CALL_ID}.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        self.socket_path = folder / "daemon.sock"
        registry = CallRegistry(CallResources(None, None, folder))
        self._server = await asyncio.start_unix_server(
            functools.partial(_serve, registry), path=str(self.socket_path))

    async def asyncTearDown(self) -> None:
        self._server.close()
        await self._server.wait_closed()
        self._folder.cleanup()

    def _client(self, party: str = "claude") -> ControlClient:
        return ControlClient(party, self.socket_path)

    async def _raw(self, *requests: dict) -> list[dict]:
        """Send requests without the client's ping, and return the replies."""
        reader, writer = await asyncio.open_unix_connection(self.socket_path)
        for request in requests:
            writer.write(json.dumps(request).encode() + b"\n")
        await writer.drain()
        replies = [json.loads(await asyncio.wait_for(reader.readline(), 5))
                   for _ in requests]
        writer.close()
        return replies

    async def test_ping_must_come_first(self) -> None:
        reply, = await self._raw({"request_id": 1, "command": "list"})
        self.assertEqual(reply, {"response_id": 1, "response": "error",
                                 "error": "ping must be the first command"})

    async def test_ping_fixes_the_party_of_the_connection(self) -> None:
        first, second = await self._raw(
            {"request_id": 1, "command": "ping", "client": "user"},
            {"request_id": 2, "command": "ping", "client": "claude"})
        self.assertEqual(first["response"], "ok")
        self.assertIn("version", first)
        self.assertEqual(second["error"], 'client is already "user"')

    async def test_an_unknown_client_is_refused(self) -> None:
        reply, = await self._raw(
            {"request_id": 1, "command": "ping", "client": "robot"})
        self.assertEqual(reply["error"], 'unknown client "robot"')

    async def test_unknown_commands_and_fields_are_refused(self) -> None:
        async with self._client() as client:
            with self.assertRaisesRegex(ControlError, 'unknown command "dial"'):
                await client.request("dial")
            with self.assertRaisesRegex(ControlError,
                                        'unknown field "colour"'):
                await client.request("list", colour="blue")

    async def test_list_summarises_an_ended_call_from_the_log(self) -> None:
        async with self._client() as client:
            reply = await client.request("list")
        entry, = reply["call"]
        self.assertEqual(entry["call_id"], ENDED_CALL_ID)
        self.assertEqual(entry["to"], "simulated:")
        self.assertEqual(entry["state"], "ended")
        self.assertEqual(entry["end_time"], "2026-12-29T01:45:14.001Z")
        self.assertEqual(entry["goal"], "Ask them to stop texting this number")
        self.assertEqual(entry["assist_open"], [])
        self.assertEqual(entry["last_said"], {"by": "agent",
                                              "text": "Goodbye."})

    async def test_subscribe_replays_an_ended_call_after_seq_pos(self) -> None:
        async with self._client() as client:
            events = [event async for event in
                      client.subscribe(ENDED_CALL_ID, seq_pos=4)]
        self.assertEqual([event["seq"] for event in events], [5, 6, 7])

    async def test_wait_for_event_filters_and_reports_the_scan(self) -> None:
        async with self._client() as client:
            reply = await client.request("wait_for_event",
                                         call_id=ENDED_CALL_ID, seq_pos=0,
                                         event=["stop"], timeout_s=0)
        self.assertEqual([event["code"] for event in reply["event"]],
                         ["completed"])
        self.assertEqual(reply["seq_pos"], 7)

    async def test_wait_for_event_checks_its_fields(self) -> None:
        async with self._client() as client:
            with self.assertRaisesRegex(ControlError,
                                        'unknown event type "ringing"'):
                await client.request("wait_for_event", call_id=ENDED_CALL_ID,
                                     seq_pos=0, event=["ringing"])
            with self.assertRaisesRegex(ControlError,
                                        "seq_pos is required"):
                await client.request("wait_for_event", call_id=ENDED_CALL_ID)

    async def test_an_ended_call_cannot_be_steered(self) -> None:
        async with self._client() as client:
            for command, fields in (("stop", {}), ("assist", {"text": "hi"})):
                with self.assertRaisesRegex(
                        ControlError, f'call "{ENDED_CALL_ID}" has ended'):
                    await client.request(command, call_id=ENDED_CALL_ID,
                                         **fields)

    async def test_an_unknown_call_is_refused(self) -> None:
        async with self._client() as client:
            with self.assertRaisesRegex(ControlError,
                                        'unknown call "20990101T000000Z"'):
                await client.request("stop", call_id="20990101T000000Z")

    async def test_start_refuses_a_bad_request_before_any_call(self) -> None:
        async with self._client() as client:
            for fields, error in (
                    ({"to": "fax:123", "brief": {"goal": "x"}},
                     'unknown scheme "fax"'),
                    ({"to": "tel:+18005550100", "brief": {"goal": "x"}},
                     "SIP calls are not supported yet"),
                    ({"to": "simulated:", "brief": {}},
                     "brief.goal is required"),
                    ({"to": "simulated:", "brief": {"goal": "x"},
                      "audio": {"output_mode": "none"}},
                     "audio.output_mode must include the agent"),
                    ({"to": "local:", "brief": {"goal": "x"},
                      "audio": {"input_mode": "agent+user"}},
                     "a local: call takes audio.input_mode agent")):
                with self.assertRaisesRegex(ControlError, error):
                    await client.request("start", **fields)
            calls = (await client.request("list"))["call"]
        self.assertEqual([entry["call_id"] for entry in calls],
                         [ENDED_CALL_ID])


if __name__ == "__main__":
    unittest.main()
