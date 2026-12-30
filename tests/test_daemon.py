"""Tests for the control socket of the daemon, through `ControlClient`.

The tests run a real Unix socket server with a registry that has no speech
models, so the tests cover every command that works from call logs alone:
the protocol rules, `list`, the replay of ended calls, `wait_for_event`, and
the errors of every command.
"""

import asyncio
import functools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from voice_agent.call import CallResources
from voice_agent.daemon import CallRegistry, ClientConnection, _Levels
from voice_agent.events import EventBus
from voice_agent.protocol import (PROTOCOL_VERSION, ControlClient,
                                 ControlError)

ENDED_CALL_ID = "20261229T014508Z"

ENDED_CALL = [
    {"type": "call.started", "time": "2026-12-29T01:45:08.000Z", "seq": 1,
     "by": "claude", "to": "simulated:",
     "brief": {"goal": "Ask them to stop texting this number",
               "may_give_out": {}, "principal_name": None,
               "assist_request_allowed": True},
     "audio": {"input_device": None, "output_device": None,
               "separate_streams": False, "input_mode": "agent",
               "output_mode": "agent", "headset_gain_db": 0.0,
               "mute_while_speaking": False, "save": True},
     "debug": False},
    {"type": "call.state", "time": "2026-12-29T01:45:08.100Z", "seq": 2,
     "state": "listening.speech"},
    {"type": "line.said", "time": "2026-12-29T01:45:10.000Z", "seq": 3,
     "by": "other", "text": "Hello?"},
    {"type": "assist.request", "time": "2026-12-29T01:45:12.000Z", "seq": 4,
     "assist_id": 1, "mode": "text", "reason": "Need a number",
     "needed": ["callback number"]},
    {"type": "line.said", "time": "2026-12-29T01:45:13.000Z", "seq": 5,
     "by": "agent", "text": "Goodbye."},
    {"type": "call.stopped", "time": "2026-12-29T01:45:14.000Z", "seq": 6,
     "by": "agent", "code": "goal_result.completed", "reason": "done"},
    {"type": "call.state", "time": "2026-12-29T01:45:14.001Z", "seq": 7,
     "state": "ended"},
]


class FakeCall:
    """A running call without speech or a line, which publishes the events
    of a call, and ends when the test says."""

    def __init__(self, call_id: str, folder: Path) -> None:
        self.call_id = call_id
        self.events = EventBus(folder / call_id / "events.jsonl")
        self.closed = asyncio.Event()
        self.local_audio_check = None
        self._end = asyncio.Event()

    async def __aenter__(self) -> "FakeCall":
        self.events.__enter__()
        self.events.publish("call.started", by="claude", to="simulated:",
                            brief={"goal": "Test"},
                            audio=ENDED_CALL[0]["audio"], debug=False)
        return self

    async def __aexit__(self, *exc) -> None:
        self.events.__exit__(*exc)
        self.closed.set()

    @property
    def is_ended(self) -> bool:
        """Whether the call has published `state` `ended`."""
        return self._end.is_set()

    async def run(self) -> None:
        """Listen until `end`, then end."""
        self.events.publish("call.state", state="listening.speech")
        self.events.publish("line.said", by="other", text="Hello?")
        await self._end.wait()
        self.events.publish("call.state", state="ended")

    def end(self) -> None:
        """End the call."""
        self._end.set()

    def stop(self, by: str, code: str, reason: str = "") -> int:
        """End the call, as a `stop` request does, and return the `seq` of
        the `stop` event."""
        seq = self.events.publish("call.stopped", by=by, code=code,
                                  reason=reason)
        self._end.set()
        return seq


class SlowCloseCall(FakeCall):
    """A call that closes only when the test releases the call, as a call
    that saves its recordings closes some time after the call ends."""

    def __init__(self, call_id: str, folder: Path) -> None:
        super().__init__(call_id, folder)
        self.release = asyncio.Event()

    async def __aexit__(self, *exc) -> None:
        await self.release.wait()
        await super().__aexit__(*exc)


class RawConnection:
    """A connection that sends requests and reads every message in order,
    without the client's routing."""

    def __init__(self, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._request_ids = 0

    async def send(self, command: str, **fields) -> None:
        """Send one request."""
        self._request_ids += 1
        self._writer.write(json.dumps({"request_id": self._request_ids,
                                       "command": command, **fields})
                           .encode() + b"\n")
        await self._writer.drain()

    async def read(self) -> dict:
        """Read the next message."""
        return json.loads(await asyncio.wait_for(self._reader.readline(), 5))

    def close(self) -> None:
        """Close the connection."""
        self._writer.close()


async def _serve(registry: CallRegistry, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter) -> None:
    await ClientConnection(registry, reader, writer).run()


class DaemonTest(unittest.IsolatedAsyncioTestCase):
    """The control socket, with one ended call on disk."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / ENDED_CALL_ID).mkdir()
        (folder / ENDED_CALL_ID / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        self.socket_path = folder / "daemon.sock"
        self.registry = CallRegistry(CallResources(None, None, folder))
        registry = self.registry
        self._server = await asyncio.start_unix_server(
            functools.partial(_serve, registry), path=str(self.socket_path))

    async def asyncTearDown(self) -> None:
        self._server.close()
        await self._server.wait_closed()
        self._folder.cleanup()

    def _client(self, party: str = "claude") -> ControlClient:
        return ControlClient(party, self.socket_path)

    async def _connect(self) -> RawConnection:
        connection = RawConnection(
            *await asyncio.open_unix_connection(self.socket_path))
        await connection.send("ping", client="user")
        self.assertEqual((await connection.read())["response"], "ok")
        return connection

    async def test_ping_names_the_protocol(self) -> None:
        async with self._client() as client:
            self.assertEqual(client.protocol, PROTOCOL_VERSION)

    async def test_subscribe_without_call_id_follows_every_call(self) -> None:
        connection = await self._connect()
        await connection.send("subscribe", event=["call.started", "call.state"])
        self.assertEqual(await connection.read(),
                         {"response_id": 2, "response": "ok"})
        call = FakeCall("20261229T150000Z", Path(self._folder.name))
        await self.registry.run(call)
        # 1. A new call sends every event of the kinds asked for, from the
        # `call` event on, and leaves out `said`.
        types = [(await connection.read())["event"]["type"]
                 for _ in range(2)]
        self.assertEqual(types, ["call.started", "call.state"])
        # 2. The end of the call ends the stream of the call.
        call.end()
        self.assertEqual((await connection.read())["event"]["state"],
                         "ended")
        self.assertEqual(await connection.read(),
                         {"call_id": call.call_id, "end": True})
        connection.close()

    async def test_a_running_call_sends_events_from_now_on(self) -> None:
        call = FakeCall("20261229T150000Z", Path(self._folder.name))
        await self.registry.run(call)
        connection = await self._connect()
        await connection.send("subscribe")
        await connection.read()
        await connection.send("unsubscribe")
        # The stream of the running call ends before the reply, with none
        # of the events from before the subscription.
        self.assertEqual(await connection.read(),
                         {"call_id": call.call_id, "end": True})
        self.assertEqual((await connection.read())["response"], "ok")
        call.end()
        connection.close()

    async def test_no_levels_event_follows_the_end_of_a_call(self) -> None:
        call = SlowCloseCall("20261229T150000Z", Path(self._folder.name))
        await self.registry.run(call)
        connection = await self._connect()
        try:
            await connection.send("subscribe", call_id=call.call_id,
                                  levels={})
            while "response" not in await connection.read():
                pass
            # The first level goes out at once, and the throttle holds the
            # second for a refresh interval.
            call.events.publish_transient("audio.levels", from_line=0.5, to_line=0.0,
                                          is_speech=False)
            call.events.publish_transient("audio.levels", from_line=0.05, to_line=0.0,
                                          is_speech=False)
            call.end()
            while (await connection.read()).get("event", {}) \
                    .get("state") != "ended":
                pass
            # The held level would go out while the call saves the
            # recordings.
            with self.assertRaises(TimeoutError):
                message = await asyncio.wait_for(connection.read(), 0.3)
                self.fail(f"a message followed the end of the call: "
                          f"{message}")
            call.release.set()
            self.assertEqual(await connection.read(),
                             {"call_id": call.call_id, "end": True})
        finally:
            # A failed check must still let the call close, or the server
            # waits for the call.
            call.release.set()
            connection.close()

    async def test_every_call_and_one_call_need_two_connections(self) -> None:
        call = FakeCall("20261229T150000Z", Path(self._folder.name))
        await self.registry.run(call)
        async with self._client() as client:
            await client.request("subscribe")
            with self.assertRaisesRegex(ControlError, "another connection"):
                await client.request("subscribe", call_id=call.call_id)
            with self.assertRaisesRegex(ControlError, "already subscribed"):
                await client.request("subscribe")
        async with self._client() as client:
            await client.request("subscribe", call_id=call.call_id)
            with self.assertRaisesRegex(ControlError, "another connection"):
                await client.request("subscribe")
        async with self._client() as client:
            with self.assertRaisesRegex(ControlError, "need a call_id"):
                await client.request("subscribe", seq_pos=1)
            with self.assertRaisesRegex(ControlError, "not subscribed"):
                await client.request("unsubscribe")
        call.end()
        await call.closed.wait()

    async def test_the_user_deletes_an_ended_call(self) -> None:
        folder = Path(self._folder.name) / ENDED_CALL_ID
        (folder / "16.flac").write_bytes(b"")
        async with self._client("user") as client:
            reply = await client.request("delete", call_id=ENDED_CALL_ID)
            self.assertEqual(reply["path"], str(folder))
            self.assertFalse(folder.exists())
            # Nothing of the call is left, not even the folder that the
            # erase works in.
            self.assertEqual(list(Path(self._folder.name).glob("*")),
                             [self.socket_path])
            self.assertEqual((await client.request("list"))["call"], [])
            with self.assertRaisesRegex(ControlError, "unknown call"):
                await client.request("delete", call_id=ENDED_CALL_ID)

    async def test_only_the_user_deletes_and_only_an_ended_call(self) -> None:
        async with self._client("claude") as client:
            with self.assertRaisesRegex(ControlError, "only the user"):
                await client.request("delete", call_id=ENDED_CALL_ID)
        call = FakeCall("20261229T150000Z", Path(self._folder.name))
        await self.registry.run(call)
        async with self._client("user") as client:
            with self.assertRaisesRegex(ControlError, "is running"):
                await client.request("delete", call_id=call.call_id)
            # A call ID that is not of the form that the daemon creates
            # names no folder, whatever the ID holds.
            for call_id in ("../calls", ENDED_CALL_ID + "/../x", ".", ""):
                with self.assertRaises(ControlError):
                    await client.request("delete", call_id=call_id)
        self.assertTrue((Path(self._folder.name) / ENDED_CALL_ID).exists())
        call.end()
        await call.closed.wait()

    async def test_delete_moves_a_symlink_and_leaves_the_target(self) -> None:
        folder = Path(self._folder.name)
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside)
        (outside / "keep.txt").write_text("keep")
        call_id = "20261229T170000Z"
        (folder / call_id).symlink_to(outside, target_is_directory=True)
        async with self._client("user") as client:
            await client.request("delete", call_id=call_id)
        self.assertFalse((folder / call_id).is_symlink())
        self.assertEqual((outside / "keep.txt").read_text(), "keep")

    async def test_a_follower_hears_of_a_deletion(self) -> None:
        connection = await self._connect()
        await connection.send("subscribe")
        await connection.read()
        async with self._client("user") as client:
            await client.request("delete", call_id=ENDED_CALL_ID)
        self.assertEqual(await connection.read(),
                         {"call_id": ENDED_CALL_ID, "deleted": True})
        connection.close()

    def _ended_calls_add(self, count: int) -> list[str]:
        """Add ended calls older than the ended call of the fixture, and
        return the IDs, newest first."""
        call_ids = [f"20261228T{hour:02d}0000Z" for hour in range(count)]
        for call_id in call_ids:
            events = [dict(event) for event in ENDED_CALL]
            folder = Path(self._folder.name) / call_id
            folder.mkdir()
            (folder / "events.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in events))
        return sorted(call_ids, reverse=True)

    async def test_list_pages_through_every_call_with_before(self) -> None:
        call_ids = [ENDED_CALL_ID] + self._ended_calls_add(5)
        seen: list[str] = []
        async with self._client() as client:
            reply = await client.request("list", limit=4)
            self.assertEqual((reply["more"], reply["total"]), (True, 6))
            seen += [entry["call_id"] for entry in reply["call"]]
            reply = await client.request("list", limit=4, before=seen[-1])
            self.assertEqual((reply["more"], reply["total"]), (False, 6))
            seen += [entry["call_id"] for entry in reply["call"]]
            with self.assertRaisesRegex(ControlError, "before must be"):
                await client.request("list", before="../x")
        # Every call shows once, newest first.
        self.assertEqual(seen, call_ids)

    async def test_a_call_that_no_daemon_ended_lists_as_ended(self) -> None:
        # A daemon stopped in the middle of the call, so the log holds no
        # end of the call.
        call_id = "20261228T010000Z"
        folder = Path(self._folder.name) / call_id
        folder.mkdir()
        (folder / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL[:4]))
        async with self._client() as client:
            entry = next(entry for entry in
                         (await client.request("list"))["call"]
                         if entry["call_id"] == call_id)
        self.assertEqual(entry["state"], "ended")
        self.assertEqual(entry["end_time"], ENDED_CALL[3]["time"])
        self.assertEqual(entry["assist_open"], [])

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

    async def test_a_request_without_request_id_is_refused(self) -> None:
        reply, = await self._raw({"command": "ping", "client": "user"})
        self.assertEqual(reply, {"response_id": None, "response": "error",
                                 "error": "request_id is required"})

    async def test_a_request_id_that_is_not_an_integer_is_refused(
            self) -> None:
        for request_id in ("1", 1.5, True):
            with self.subTest(request_id=request_id):
                reply, = await self._raw({"request_id": request_id,
                                          "command": "ping",
                                          "client": "user"})
                self.assertEqual(reply["response_id"], None)
                self.assertEqual(reply["error"],
                                 "request_id must be an integer")

    async def test_a_ping_without_client_is_refused(self) -> None:
        reply, = await self._raw({"request_id": 1, "command": "ping"})
        self.assertEqual(reply["error"], "client is required")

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
                                         event=["call.stopped"], timeout_s=0)
        self.assertEqual([event["code"] for event in reply["event"]],
                         ["goal_result.completed"])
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
                     "SIP is not configured"),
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


class LevelsTest(unittest.IsolatedAsyncioTestCase):
    """The `levels` throttle of one subscription."""

    @staticmethod
    def _block(from_line_peak: float, to_line_peak: float = 0.0) -> dict:
        return {"type": "audio.levels", "from_line": from_line_peak,
                "to_line": to_line_peak,
                "is_speech": False}

    async def test_silence_after_a_quiet_block(self) -> None:
        """A block within `resolution_db` of the last event, then silence,
        sends the silence within two refresh intervals."""
        sent = []
        silence_sent = asyncio.Event()

        def send(event):
            sent.append(event)
            if event["from_line"] < 0.001:
                silence_sent.set()

        levels = _Levels(1.0, 20, send)
        levels.add(self._block(0.5))
        levels.add(self._block(0.48))
        loop = asyncio.get_running_loop()
        # Blocks arrive every 32 ms, as the microphone delivers them.
        handles = [loop.call_later(0.032 * i, levels.add,
                                   self._block(0.0001))
                   for i in range(1, 10)]
        try:
            await asyncio.wait_for(silence_sent.wait(), 0.32)
        finally:
            for handle in handles:
                handle.cancel()
            levels.close()
        self.assertEqual(sent[0]["from_line"], 0.5)
