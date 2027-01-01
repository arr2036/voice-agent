"""Tests for the control socket of the daemon, through `ControlClient`.

The tests run a real Unix socket server with a registry that has no speech
models, so the tests cover every command that works from call logs alone:
the JSON-RPC envelope, `call.list`, the replay of ended calls, `call.get`,
and the errors of every method.
"""

import argparse
import asyncio
import contextlib
import faulthandler
import json
import os
import shutil
import signal
import stat
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2

from voice_agent import daemon
from voice_agent.call import CallResources
from voice_agent.subscription import _Levels
from voice_agent.registry import CallRegistry
from voice_agent.server import UnixServer
from voice_agent.events import EventBus
from voice_agent.folderwatch import FolderWatch
from voice_agent.http2 import Http2Connection, Http2Stream
from voice_agent.protocol import (PROTOCOL_VERSION, SESSION_HEADER,
                                  SESSION_PATH, ControlClient,
                                 ControlError)
from voice_agent.transport import UnixTransport

ENDED_CALL_ID = "20261229T014508Z"

ENDED_CALL = [
    {"type": "call.started", "time": "2026-12-29T01:45:08.000Z", "seq": 1,
     "by": "claude", "to": "simulated:",
     "brief": {"goal": "Ask them to stop texting this number",
               "may_give_out": {}, "principal_name": None,
               "assist_request_allowed": True},
     "audio": {"input_mode": "agent", "output_mode": "agent", "save": True},
     "debug": False},
    {"type": "call.state", "time": "2026-12-29T01:45:08.100Z", "seq": 2,
     "state": "listening.speech"},
    {"type": "line.said", "time": "2026-12-29T01:45:10.000Z", "seq": 3,
     "by": "other", "text": "Hello?", "audio_path": None},
    {"type": "assist.request", "time": "2026-12-29T01:45:12.000Z", "seq": 4,
     "assist_id": 1, "mode": "text", "reason": "Need a number",
     "needed": ["callback number"], "timeout_s": None},
    {"type": "line.said", "time": "2026-12-29T01:45:13.000Z", "seq": 5,
     "by": "agent", "text": "Goodbye.", "audio_path": None},
    {"type": "call.stopped", "time": "2026-12-29T01:45:14.000Z", "seq": 6,
     "by": "agent", "code": "goal_result.completed", "reason": "done"},
    {"type": "call.state", "time": "2026-12-29T01:45:14.001Z", "seq": 7,
     "state": "ended"},
]


VERDICT = {"outcome": "partly_met",
           "summary": "Acme stops the texts on January 14, not today.",
           "fact": [{"description": "reference number", "value": "QX 42"}],
           "next_step": "Check for texts after January 14."}

VERDICT_FILTER = {"call.verdict": {}}


class FakeJudge:
    """Stands for the client of the Claude API, and answers each request for
    a verdict with `answer`, once `gate` is open. An exception in `answer` is
    raised."""

    def __init__(self, answer=None) -> None:
        self.beta = self
        self.messages = self
        self.answer = answer or judged(VERDICT)
        self.gate = asyncio.Event()
        self.gate.set()
        # Set when a request arrives.
        self.asked = asyncio.Event()
        self.requests: list[dict] = []

    async def create(self, **request):
        """Return the answer."""
        self.requests.append(request)
        self.asked.set()
        await self.gate.wait()
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def judged(verdict: dict, stop_reason: str = "end_turn") -> SimpleNamespace:
    """Return the message of Claude that holds a verdict."""
    return SimpleNamespace(
        stop_reason=stop_reason, stop_details=None,
        content=[SimpleNamespace(type="thinking", thinking=""),
                 SimpleNamespace(type="text", text=json.dumps(verdict))])


class FakeCall:
    """A running call without speech or a line, which publishes the events
    of a call, and ends when the test says."""

    def __init__(self, call_id: str, folder: Path) -> None:
        self.call_id = call_id
        self.events = EventBus(folder / call_id / "events.jsonl")
        self.closed = asyncio.Event()
        self._end = asyncio.Event()

    async def __aenter__(self) -> "FakeCall":
        self.events.__enter__()
        self.events.publish("call.started", by="claude", to="simulated:",
                            brief=ENDED_CALL[0]["brief"],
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
        self.events.publish("line.said", by="other", text="Hello?",
                            audio_path=None)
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

    def __init__(self, http: Http2Connection) -> None:
        self.http = http
        self._messages = http.request("POST", SESSION_PATH, is_ended=True)
        self._rpc: Http2Stream = None
        # The path of the session, which every other request starts with.
        self.path: str = None
        self._lines = self._messages.lines()
        self._task = asyncio.create_task(self._run())
        self._reading: asyncio.Future | None = None
        self._request_ids = 0

    @classmethod
    async def open(cls, socket_path: Path) -> "RawConnection":
        """Connect to the daemon, and open a session."""
        connection = cls(Http2Connection(
            *await asyncio.open_unix_connection(socket_path)))
        await connection.session_open()
        return connection

    async def session_open(self) -> None:
        """Wait for the name of the session, and open the request that
        carries the lines."""
        headers = await asyncio.wait_for(self._messages.response_wait(), 5)
        self.path = f"{SESSION_PATH}/{headers[SESSION_HEADER]}"
        self._rpc = self.http.request("POST", f"{self.path}/rpc")

    async def _run(self) -> None:
        with contextlib.suppress(ConnectionError):
            await self.http.run()

    def write(self, line: bytes) -> None:
        """Write one line, whatever the line holds."""
        self._rpc.write(line + b"\n")

    async def send(self, method: str, **params) -> int:
        """Send one request, and return the id of the request."""
        self._request_ids += 1
        self.write(json.dumps({"jsonrpc": "2.0", "id": self._request_ids,
                               "method": method, "params": params}).encode())
        return self._request_ids

    async def read(self) -> dict:
        """Read the next message."""
        # The shield keeps the line for the next read when a read times out.
        if self._reading is None:
            self._reading = asyncio.ensure_future(anext(self._lines))
        line = await asyncio.wait_for(asyncio.shield(self._reading), 5)
        self._reading = None
        # The daemon starts the response with an empty line.
        return json.loads(line) if line else await self.read()

    def close(self) -> None:
        """Close the connection."""
        if self._reading is not None:
            self._reading.cancel()
        self.http.close()


def _ended(call_id: str) -> dict:
    """Return the `subscription.ended` notification of a call, without the
    time."""
    return {"jsonrpc": "2.0", "method": "subscription.ended",
            "params": {"call_id": call_id}}


def _timeless(message: dict) -> dict:
    """Return a notification without the time of the notification."""
    params = {name: value for name, value in message["params"].items()
              if name != "time"}
    return {**message, "params": params}


class AbstractDaemonTest(unittest.IsolatedAsyncioTestCase):
    """A daemon with one ended call on disk."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        folder = Path(self._folder.name)
        (folder / ENDED_CALL_ID).mkdir()
        (folder / ENDED_CALL_ID / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        self.socket_path = folder / "daemon.sock"
        self.judge = FakeJudge()
        self.registry = CallRegistry(CallResources(None, self.judge, folder))
        registry = self.registry
        self._server = UnixServer(registry, self.socket_path)
        await self._server.start()

    async def asyncTearDown(self) -> None:
        await self.registry.close()
        await self._server.close()
        self._folder.cleanup()

    def _client(self, party: str = "claude") -> ControlClient:
        return ControlClient(party, UnixTransport(self.socket_path))

    async def _connect(self) -> RawConnection:
        connection = await RawConnection.open(self.socket_path)
        await connection.send("ping", client="user")
        self.assertIn("result", await connection.read())
        return connection

    async def _call_run(self, call_class=None) -> "FakeCall":
        call = (call_class or FakeCall)("20261229T150000Z",
                                        Path(self._folder.name))
        await self.registry.run(call)
        return call


class DaemonTest(AbstractDaemonTest):
    """The control socket."""

    async def test_ping_names_the_protocol(self) -> None:
        async with self._client() as client:
            self.assertEqual(client.protocol, PROTOCOL_VERSION)

    async def test_subscribe_without_call_id_follows_every_call(self) -> None:
        connection = await self._connect()
        await connection.send("call.subscribe", event={"call.started": {},
                                                       "call.state": {}})
        self.assertEqual(await connection.read(),
                         {"jsonrpc": "2.0", "id": 2,
                          "result": {"seq_pos": None}})
        call = await self._call_run()
        # 1. A new call sends every event of the types asked for, from
        # `call.started` on, as notifications that carry the call ID, and
        # leaves out `line.said`.
        started = await connection.read()
        self.assertEqual(started["method"], "call.started")
        self.assertEqual((started["params"]["call_id"],
                          started["params"]["seq"]), (call.call_id, 1))
        self.assertNotIn("type", started["params"])
        self.assertEqual((await connection.read())["method"], "call.state")
        # 2. The end of the call ends the subscription to the call.
        call.end()
        self.assertEqual((await connection.read())["params"]["state"],
                         "ended")
        self.assertEqual(_timeless(await connection.read()),
                         _ended(call.call_id))
        connection.close()

    async def test_a_running_call_sends_events_from_now_on(self) -> None:
        call = await self._call_run()
        connection = await self._connect()
        await connection.send("call.subscribe")
        await connection.read()
        await connection.send("call.unsubscribe")
        # The subscription to the running call ends before the reply, with
        # none of the events from before the subscription.
        self.assertEqual(_timeless(await connection.read()),
                         _ended(call.call_id))
        self.assertEqual(await connection.read(),
                         {"jsonrpc": "2.0", "id": 3, "result": {}})
        call.end()
        connection.close()

    async def test_subscribe_with_seq_pos_replays_a_running_call(
            self) -> None:
        call = await self._call_run()
        async with self._client() as client:
            # Without seq_pos, only new events arrive.
            reply = await client.request("call.subscribe",
                                         call_id=call.call_id)
            self.assertEqual(reply, {"seq_pos": None})
            await client.request("call.unsubscribe", call_id=call.call_id)
            reply = await client.request("call.subscribe",
                                         call_id=call.call_id, seq_pos=1)
            self.assertEqual(reply, {"seq_pos": call.events.seq})
        call.end()
        await call.closed.wait()

    async def test_no_levels_event_follows_the_end_of_a_call(self) -> None:
        call = await self._call_run(SlowCloseCall)
        connection = await self._connect()
        try:
            await connection.send("call.subscribe", call_id=call.call_id,
                                  event={"call.state": {},
                                         "audio.levels": {}})
            while "result" not in await connection.read():
                pass
            # The first level goes out at once, and the throttle holds the
            # second for a refresh interval.
            call.events.publish_transient("audio.levels", from_line=0.5,
                                          to_line=0.0, is_speech=False)
            call.events.publish_transient("audio.levels", from_line=0.05,
                                          to_line=0.0, is_speech=False)
            call.end()
            while (await connection.read())["params"].get("state") \
                    != "ended":
                pass
            # The held level would go out while the call saves the
            # recordings.
            with self.assertRaises(TimeoutError):
                message = await asyncio.wait_for(connection.read(), 0.3)
                self.fail(f"a message followed the end of the call: "
                          f"{message}")
            call.release.set()
            self.assertEqual(_timeless(await connection.read()),
                             _ended(call.call_id))
        finally:
            # A failed check must still let the call close, or the server
            # waits for the call.
            call.release.set()
            connection.close()

    async def test_every_call_and_one_call_need_two_connections(self) -> None:
        call = await self._call_run()
        async with self._client() as client:
            await client.request("call.subscribe")
            with self.assertRaisesRegex(ControlError, "another connection"):
                await client.request("call.subscribe", call_id=call.call_id)
            with self.assertRaises(ControlError) as raised:
                await client.request("call.subscribe")
            self.assertEqual(raised.exception.code, -32009)
        async with self._client() as client:
            await client.request("call.subscribe", call_id=call.call_id)
            with self.assertRaisesRegex(ControlError, "another connection"):
                await client.request("call.subscribe")
        async with self._client() as client:
            with self.assertRaisesRegex(ControlError,
                                        "seq_pos needs a call_id"):
                await client.request("call.subscribe", seq_pos=1)
            # Unsubscribing without a subscription succeeds.
            self.assertEqual(await client.request("call.unsubscribe"), {})
            self.assertEqual(await client.request("call.unsubscribe",
                                                  call_id=call.call_id), {})
        call.end()
        await call.closed.wait()

    async def test_the_event_filter_is_checked(self) -> None:
        async with self._client() as client:
            for event, error in (
                    ({"ringing": {}}, 'unknown event type "ringing"'),
                    (["call.state"], "event has the wrong type"),
                    ({"call.state": {"x": 1}}, 'unknown field'),
                    ({"audio.levels": {"resolution_db": 0}},
                     "resolution_db must be from 0.1 to 60")):
                with self.subTest(event=event):
                    with self.assertRaisesRegex(ControlError, error):
                        await client.request("call.subscribe",
                                             call_id=ENDED_CALL_ID,
                                             event=event)

    async def test_the_user_deletes_an_ended_call(self) -> None:
        folder = Path(self._folder.name) / ENDED_CALL_ID
        (folder / "16.flac").write_bytes(b"")
        async with self._client("user") as client:
            reply = await client.request("call.delete", call_id=ENDED_CALL_ID)
            self.assertEqual(reply["path"], str(folder))
            self.assertFalse(folder.exists())
            # Nothing of the call is left, not even the folder that the
            # erase works in.
            self.assertEqual(list(Path(self._folder.name).glob("*")),
                             [self.socket_path])
            self.assertEqual((await client.request("call.list"))["call"], [])
            # Deleting the call again succeeds, with the same path.
            reply = await client.request("call.delete", call_id=ENDED_CALL_ID)
            self.assertEqual(reply["path"], str(folder))

    async def test_only_the_user_deletes_and_only_an_ended_call(self) -> None:
        async with self._client("claude") as client:
            with self.assertRaises(ControlError) as raised:
                await client.request("call.delete", call_id=ENDED_CALL_ID)
            self.assertEqual(raised.exception.code, -32007)
        call = await self._call_run()
        async with self._client("user") as client:
            with self.assertRaisesRegex(ControlError, "is running"):
                await client.request("call.delete", call_id=call.call_id)
            # A call ID that is not of the form that the daemon creates
            # names no folder, whatever the ID holds.
            for call_id in ("../calls", ENDED_CALL_ID + "/../x", ".", ""):
                with self.assertRaisesRegex(ControlError,
                                            "call_id must be a call ID"):
                    await client.request("call.delete", call_id=call_id)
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
            await client.request("call.delete", call_id=call_id)
        self.assertFalse((folder / call_id).is_symlink())
        self.assertEqual((outside / "keep.txt").read_text(), "keep")

    async def test_a_follower_hears_of_a_deletion(self) -> None:
        connection = await self._connect()
        await connection.send("call.subscribe")
        await connection.read()
        async with self._client("user") as client:
            await client.request("call.delete", call_id=ENDED_CALL_ID)
        self.assertEqual(_timeless(await connection.read()),
                         {"jsonrpc": "2.0", "method": "call.deleted",
                          "params": {"call_id": ENDED_CALL_ID}})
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

    async def test_search_finds_lines_until_the_call_is_deleted(
            self) -> None:
        call = await self._call_run()
        call.events.publish("line.said", by="agent", text="Hello there.",
                            audio_path=None)
        async with self._client("user") as client:
            # Claude can search too, and a search needs no ping.
            reply = await client.request("call.search", text="hell")
            self.assertCountEqual(
                [(match["call_id"], match["by"], match["text"])
                 for match in reply["match"]],
                [(call.call_id, "other", "Hello?"),
                 (call.call_id, "agent", "Hello there."),
                 (ENDED_CALL_ID, "other", "Hello?")])
            reply = await client.request("call.search", text="hell", limit=2)
            self.assertTrue(reply["more"])
            await client.request("call.delete", call_id=ENDED_CALL_ID)
            reply = await client.request("call.search", text="hell")
            self.assertEqual({match["call_id"] for match in reply["match"]},
                             {call.call_id})
            for text in ("", "x" * 201):
                with self.assertRaises(ControlError):
                    await client.request("call.search", text=text)

    async def test_list_pages_through_every_call_with_before(self) -> None:
        call_ids = [ENDED_CALL_ID] + self._ended_calls_add(5)
        seen: list[str] = []
        async with self._client() as client:
            reply = await client.request("call.list", limit=4)
            self.assertEqual((reply["more"], reply["total"]), (True, 6))
            seen += [entry["call_id"] for entry in reply["call"]]
            reply = await client.request("call.list", limit=4,
                                         before=seen[-1])
            self.assertEqual((reply["more"], reply["total"]), (False, 6))
            seen += [entry["call_id"] for entry in reply["call"]]
            with self.assertRaisesRegex(ControlError, "before must be"):
                await client.request("call.list", before="../x")
            for limit in (0, 101):
                with self.assertRaisesRegex(ControlError,
                                            "limit must be from 1 to 100"):
                    await client.request("call.list", limit=limit)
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
                         (await client.request("call.list"))["call"]
                         if entry["call_id"] == call_id)
            got = await client.request("call.get", call_id=call_id,
                                       event={})
        self.assertEqual(entry["state"], "ended")
        self.assertEqual(entry["end_time"], ENDED_CALL[3]["time"])
        self.assertEqual(entry["assist_open"], [])
        self.assertEqual(got["call"], entry)

    async def test_a_log_in_an_older_format_is_left_out_of_the_list(
            self) -> None:
        # A log from before ISO times holds the time as a Unix float.
        call_id = "20261228T010000Z"
        folder = Path(self._folder.name) / call_id
        folder.mkdir()
        (folder / "events.jsonl").write_text(json.dumps(
            {"type": "state", "time": 1798490125.317,
             "state": "listening"}) + "\n")
        async with self._client() as client:
            reply = await client.request("call.list")
        self.assertEqual([entry["call_id"] for entry in reply["call"]],
                         [ENDED_CALL_ID])

    async def _raw(self, *requests, count: int | None = None) -> list[dict]:
        """Send requests without the client's ping, and return `count`
        replies, one for each request by default."""
        connection = await RawConnection.open(self.socket_path)
        # A reply that never comes must still close the connection, or the
        # server waits for the connection when the test tears down.
        try:
            for request in requests:
                connection.write(request if isinstance(request, bytes)
                                 else json.dumps(request).encode())
            return [await connection.read()
                    for _ in range(len(requests) if count is None
                                   else count)]
        finally:
            connection.close()

    @staticmethod
    def _request(request_id, method: str, **params) -> dict:
        return {"jsonrpc": "2.0", "id": request_id, "method": method,
                "params": params}

    async def test_the_methods_that_need_the_party_need_a_ping(self) -> None:
        replies = await self._raw(
            self._request(1, "call.stop", call_id=ENDED_CALL_ID),
            self._request(2, "call.list"))
        self.assertEqual(replies[0], {"jsonrpc": "2.0", "id": 1, "error": {
            "code": -32001, "message": "call.stop needs a ping first"}})
        self.assertIn("result", replies[1])

    async def test_ping_fixes_the_party_of_the_connection(self) -> None:
        first, again, second = await self._raw(
            self._request(1, "ping", client="user"),
            self._request(2, "ping", client="user"),
            self._request(3, "ping", client="claude"))
        self.assertEqual(first["result"]["protocol"], PROTOCOL_VERSION)
        self.assertIn("version", first["result"])
        self.assertIn("result", again)
        self.assertEqual(second["error"], {"code": -32002, "message":
                                           'client is already "user"'})

    async def test_the_envelope_is_checked(self) -> None:
        for request, error in (
                (b"{", (None, -32700, "the request is not JSON")),
                ([self._request(1, "ping", client="user")],
                 (None, -32600, "the daemon does not serve batches")),
                ({"id": 1, "method": "ping"},
                 (None, -32600, "the request is not a JSON-RPC 2.0 request")),
                (self._request("1", "ping", client="user"),
                 (None, -32600, "id must be an integer")),
                (self._request(True, "ping", client="user"),
                 (None, -32600, "id must be an integer")),
                ({"jsonrpc": "2.0", "id": 1, "method": "ping",
                  "params": ["user"]},
                 (1, -32602, "params must be an object")),
                (self._request(1, "dial"),
                 (1, -32601, 'unknown method "dial"')),
                (self._request(1, "ping"),
                 (1, -32602, "client is required")),
                (self._request(1, "ping", client="robot"),
                 (1, -32602, "client must be one of: user, claude")),
                (self._request(1, "call.list", colour="blue"),
                 (1, -32602, 'unknown field "colour"'))):
            with self.subTest(request=request):
                reply, = await self._raw(request)
                request_id, code, message = error
                self.assertEqual(reply, {"jsonrpc": "2.0", "id": request_id,
                                         "error": {"code": code,
                                                   "message": message}})

    async def test_a_request_without_id_gets_no_reply(self) -> None:
        # The reply to the ping is the first message, so the notification
        # before the ping got none.
        reply, = await self._raw(
            {"jsonrpc": "2.0", "method": "call.list", "params": {}},
            self._request(1, "ping", client="user"), count=1)
        self.assertEqual(reply["id"], 1)

    async def test_the_discover_methods_return_the_documents(self) -> None:
        requests, events = await self._raw(
            self._request(1, "rpc.discover"),
            self._request(2, "events.discover"))
        self.assertEqual(requests["result"]["info"]["title"],
                         "voice-agent daemon: requests")
        self.assertIn("call.started", [method["name"] for method
                                       in events["result"]["methods"]])

    async def test_list_summarises_an_ended_call_from_the_log(self) -> None:
        async with self._client() as client:
            reply = await client.request("call.list")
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

    async def test_get_filters_the_logged_events(self) -> None:
        async with self._client() as client:
            reply = await client.request("call.get", call_id=ENDED_CALL_ID,
                                         event={"call.stopped": {}})
            summary = await client.request("call.get", call_id=ENDED_CALL_ID,
                                           seq_pos=5, event={})
            after = await client.request("call.get", call_id=ENDED_CALL_ID,
                                         seq_pos=5)
        self.assertEqual([event["code"] for event in reply["event"]],
                         ["goal_result.completed"])
        self.assertEqual(reply["seq_pos"], 7)
        self.assertEqual(reply["call"]["call_id"], ENDED_CALL_ID)
        self.assertEqual(summary["event"], [])
        self.assertEqual([event["seq"] for event in after["event"]], [6, 7])

    async def test_wait_returns_an_event_that_arrives(self) -> None:
        call = await self._call_run()
        async with self._client() as client:
            seq = call.events.seq
            waiting = asyncio.create_task(client.request(
                "call.wait", call_id=call.call_id, seq_pos=seq,
                event={"call.stopped": {}}))
            # An event of another type moves seq_pos without ending the
            # wait. The wait replays the call log after seq_pos, so an
            # event published before the daemon reads the request counts.
            call.events.publish("line.said", by="other", text="Hi.",
                                audio_path=None)
            # The event alone, without the end of the call, so that the
            # call is still running when the daemon reads the request.
            stop_seq = call.events.publish("call.stopped", by="user",
                                           code="client.requested",
                                           reason="")
            reply = await waiting
            self.assertEqual(reply["seq_pos"], stop_seq)
            self.assertEqual([event["type"] for event in reply["event"]],
                             ["call.stopped"])
            # A wait with nothing to return ends at the time limit.
            reply = await client.request("call.wait", call_id=call.call_id,
                                         seq_pos=call.events.seq,
                                         timeout_s=0)
            self.assertEqual(reply["event"], [])
        call.end()
        await call.closed.wait()

    async def test_the_settings_of_a_headset_belong_to_the_client(
            self) -> None:
        call = await self._call_run()
        async with self._client() as client:
            for name in ("input_device", "output_device", "separate_streams",
                         "mute_while_speaking", "headset_gain_db"):
                with self.subTest(name=name):
                    for method, fields in (
                            ("call.assist", {"call_id": call.call_id}),
                            ("call.start", {"to": "local:",
                                            "brief": {"goal": "x"}})):
                        with self.assertRaisesRegex(
                                ControlError, f'unknown field "audio.{name}"'):
                            await client.request(method, **fields,
                                                 audio={name: None})
        call.end()
        await call.closed.wait()

    async def test_wait_on_an_ended_call_reads_the_log(self) -> None:
        async with self._client() as client:
            reply = await client.request("call.wait", call_id=ENDED_CALL_ID,
                                         seq_pos=0,
                                         event={"call.stopped": {}})
        self.assertEqual((reply["seq_pos"], [event["seq"] for event
                                             in reply["event"]]), (7, [6]))

    async def test_get_refuses_the_events_that_are_not_logged(self) -> None:
        async with self._client() as client:
            with self.assertRaisesRegex(ControlError,
                                        "audio.levels events are not logged"):
                await client.request("call.get", call_id=ENDED_CALL_ID,
                                     event={"audio.levels": {}})

    async def test_an_ended_call_cannot_be_steered(self) -> None:
        async with self._client() as client:
            with self.assertRaises(ControlError) as raised:
                await client.request("call.assist", call_id=ENDED_CALL_ID,
                                     text="hi")
            self.assertEqual(raised.exception.code, -32005)
            # Stopping an ended call succeeds, with the seq of the
            # call.stopped event.
            reply = await client.request("call.stop", call_id=ENDED_CALL_ID)
        self.assertEqual(reply, {"seq": 6})

    async def test_an_unknown_call_is_refused(self) -> None:
        async with self._client() as client:
            for method in ("call.stop", "call.get", "call.subscribe"):
                with self.subTest(method=method):
                    with self.assertRaises(ControlError) as raised:
                        await client.request(method,
                                             call_id="20990101T000000Z")
                    self.assertEqual(raised.exception.code, -32003)

    async def test_stop_ends_a_running_call_by_the_client(self) -> None:
        call = await self._call_run()
        async with self._client("user") as client:
            reply = await client.request("call.stop", call_id=call.call_id,
                                         reason="done")
            stopped = call.events.backlog[reply["seq"] - 1]
        self.assertEqual((stopped["by"], stopped["code"]),
                         ("user", "client.requested"))
        await call.closed.wait()

    async def test_start_refuses_a_bad_request_before_any_call(self) -> None:
        async with self._client() as client:
            for fields, error in (
                    ({"to": "fax:123", "brief": {"goal": "x"}},
                     "to must be a URI with the scheme tel:"),
                    ({"to": "tel:+18005550100", "brief": {"goal": "x"}},
                     "SIP is not configured"),
                    ({"to": "simulated:"}, "brief is required"),
                    ({"to": "simulated:", "brief": {}},
                     "brief.goal is required"),
                    ({"to": "simulated:", "brief": {"goal": "x"},
                      "audio": {"output_mode": "none"}},
                     "audio.output_mode must be agent"),
                    ({"to": "simulated:", "brief": {"goal": "x"},
                      "audio": {"output_mode": "agent+user"}},
                     "audio.output_mode must be one of"),
                    ({"to": "local:", "brief": {"goal": "x"},
                      "audio": {"input_mode": "agent+user"}},
                     "audio.input_mode must be agent at the start")):
                with self.subTest(error=error):
                    with self.assertRaisesRegex(ControlError, error):
                        await client.request("call.start", **fields)
            calls = (await client.request("call.list"))["call"]
        self.assertEqual([entry["call_id"] for entry in calls],
                         [ENDED_CALL_ID])


if __name__ == "__main__":
    unittest.main()


class VerdictTest(AbstractDaemonTest):
    """The verdict on a call that has ended."""

    async def _wait(self, client: ControlClient, call_id: str,
                    **params) -> dict:
        return await client.request("call.wait", call_id=call_id, **{
            "seq_pos": 0, "event": VERDICT_FILTER, **params})

    async def test_nobody_waits_for_the_verdict_to_end_a_call(self) -> None:
        self.judge.gate.clear()
        call = await self._call_run()
        async with self._client() as client:
            followed = client.subscribe(call.call_id)
            self.assertEqual((await anext(followed))["type"], "call.started")
            any_event = asyncio.create_task(client.request(
                "call.wait", call_id=call.call_id, seq_pos=3))
            await client.request("call.stop", call_id=call.call_id)
            await self.judge.asked.wait()
            # 1. Claude has the transcript, and has not answered. The
            # subscription has ended, with `ended` as the last event, and so
            # has a wait for any event.
            events = [event async for event in followed]
            self.assertEqual((events[-1]["type"], events[-1]["state"]),
                             ("call.state", "ended"))
            self.assertTrue((await any_event)["event"])
            reply = await client.request("call.wait", call_id=call.call_id,
                                         seq_pos=events[-1]["seq"])
            self.assertEqual(reply["event"], [])
            self.assertEqual(self.registry.running_count, 0)
            # 2. Only a wait that names the verdict waits for the verdict.
            self.assertEqual((await self._wait(client, call.call_id,
                                               timeout_s=0))["event"], [])
            waiting = asyncio.create_task(self._wait(client, call.call_id))
            await client.request("ping", client="claude")
            self.assertFalse(waiting.done())
            self.judge.gate.set()
            verdict, = (await waiting)["event"]
            self.assertEqual({name: verdict[name] for name in VERDICT},
                             VERDICT)
            # 3. The log numbers the verdict after `ended`, and the state of
            # the call stays the same.
            self.assertEqual(verdict["seq"], events[-1]["seq"] + 1)
            got = await client.request("call.get", call_id=call.call_id)
            self.assertEqual([event["seq"] for event in got["event"]],
                             list(range(1, verdict["seq"] + 1)))
            self.assertEqual(got["event"][-1], verdict)
            self.assertEqual((got["call"]["state"], got["call"]["end_time"]),
                             ("ended", events[-1]["time"]))
            replayed = [event async for event in
                        client.subscribe(call.call_id)]
            self.assertEqual(replayed, got["event"])

    async def test_a_search_finds_the_verdict_that_arrives(self) -> None:
        self.judge.gate.clear()
        call = await self._call_run()
        call.stop("user", "client.requested")
        await self.judge.asked.wait()
        async with self._client() as client:
            # The first search reads the log before the verdict is there.
            reply = await client.request("call.search", text="january")
            self.assertEqual(reply["match"], [])
            self.judge.gate.set()
            await self._wait(client, call.call_id)
            for text, found in (
                    ("texts january", 2),
                    ('"reference number" qx', 1)):
                with self.subTest(text=text):
                    reply = await client.request("call.search", text=text)
                    self.assertEqual(
                        [(match["call_id"], match["type"], match["by"])
                         for match in reply["match"]],
                        [(call.call_id, "call.verdict", None)] * found)

    async def test_a_failed_request_leaves_the_log_as_it_is(self) -> None:
        request = httpx2.Request("POST", "https://api.invalid")
        for answer, reason in (
                (anthropic.APIConnectionError(request=request),
                 "APIConnectionError"),
                (judged({}, "refusal"), "Claude stopped with refusal"),
                (judged({}, "max_tokens"), "Claude stopped with max_tokens"),
                (TimeoutError(), "TimeoutError")):
            with self.subTest(reason=reason):
                self.judge.answer = answer
                self.judge.requests.clear()
                with self.assertLogs("voice_agent.daemon", "WARNING") as logs:
                    call = await self._call_run()
                    call.stop("user", "client.requested")
                    await call.closed.wait()
                    async with self._client("user") as client:
                        reply = await self._wait(client, call.call_id)
                        self.assertEqual(reply["event"], [])
                        got = await client.request("call.get",
                                                   call_id=call.call_id)
                        self.assertEqual(got["event"][-1]["type"],
                                         "call.state")
                        await client.request("call.delete",
                                             call_id=call.call_id)
                self.assertEqual(len(self.judge.requests), 1)
                self.assertEqual(len(logs.output), 1)
                self.assertIn(reason, logs.output[0])
                self.assertIn(call.call_id, logs.output[0])

    async def test_the_shutdown_does_not_wait_for_the_verdict(self) -> None:
        self.judge.gate.clear()
        call = await self._call_run()
        call.stop("user", "client.requested")
        await self.judge.asked.wait()
        running = FakeCall("20261229T160000Z", Path(self._folder.name))
        await self.registry.run(running)
        with self.assertLogs("voice_agent.daemon", "INFO") as logs:
            await asyncio.wait_for(self.registry.close(), 5)
        # A call that the shutdown ends gets no request either.
        self.assertEqual(len(self.judge.requests), 1)
        self.assertEqual(len(logs.output), 2)
        for ended in (call, running):
            self.assertEqual(self.registry.events(ended.call_id)[-1]["type"],
                             "call.state")

    async def test_a_deleted_call_gets_no_verdict(self) -> None:
        self.judge.gate.clear()
        call = await self._call_run()
        call.stop("user", "client.requested")
        await self.judge.asked.wait()
        async with self._client("user") as client:
            waiting = asyncio.create_task(self._wait(client, call.call_id))
            await client.request("ping", client="user")
            await client.request("call.delete", call_id=call.call_id)
            self.judge.gate.set()
            with self.assertRaises(ControlError) as raised:
                await waiting
            self.assertEqual(raised.exception.code, -32003)
            reply = await client.request("call.search", text="hello")
            self.assertEqual({match["call_id"] for match in reply["match"]},
                             {ENDED_CALL_ID})
        self.assertFalse((Path(self._folder.name) / call.call_id).exists())


class ClientCheckTest(unittest.IsolatedAsyncioTestCase):
    """The client checks each result and each notification against the
    OpenRPC documents, with a fake daemon that breaks the documents."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.socket_path = Path(self._folder.name) / "daemon.sock"
        self._server = await asyncio.start_unix_server(
            self._serve, path=str(self.socket_path))

    async def asyncTearDown(self) -> None:
        self._server.close()
        await self._server.wait_closed()
        self._folder.cleanup()

    async def _serve(self, reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter) -> None:
        tasks = []

        opened: list[Http2Stream] = []

        def request_open(stream: Http2Stream) -> None:
            opened.append(stream)
            if stream.headers[":path"] == SESSION_PATH:
                stream.respond(200, fields={SESSION_HEADER: "s"})
            else:
                tasks.append(asyncio.create_task(
                    self._answer(stream, opened[0])))

        await Http2Connection(reader, writer, request_open).run()
        await asyncio.gather(*tasks)

    @staticmethod
    async def _answer(stream: Http2Stream, messages: Http2Stream) -> None:
        # The ping gets a good result. call.subscribe gets a bad
        # notification and a good one, then a result without seq_pos.
        async for line in stream.lines():
            request = json.loads(line)
            replies = []
            match request["method"]:
                case "ping":
                    replies.append({"result": {"version": "0",
                                               "protocol": PROTOCOL_VERSION,
                                               "debug": False}})
                case "call.subscribe":
                    params = {"call_id": ENDED_CALL_ID,
                              "time": "2026-12-29T01:45:08.000Z", "seq": 2}
                    replies += [
                        {"method": "call.state",
                         "params": {**params, "state": "dancing"}},
                        {"method": "call.state",
                         "params": {**params, "state": "ended"}},
                        {"result": {}}]
            for reply in replies:
                if "result" in reply:
                    reply["id"] = request["id"]
                messages.write(json.dumps({"jsonrpc": "2.0", **reply})
                               .encode() + b"\n")

    async def test_a_bad_result_fails_and_a_bad_event_is_dropped(
            self) -> None:
        async with ControlClient("user", UnixTransport(self.socket_path)) as client:
            with self.assertLogs("voice_agent.protocol") as logs:
                with self.assertRaisesRegex(ControlError,
                                            "seq_pos is required"):
                    async for _ in client.subscribe(ENDED_CALL_ID):
                        pass
        self.assertIn("Dropping a call.state notification", logs.output[0])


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


class ConnectFailureTest(unittest.IsolatedAsyncioTestCase):
    """A connection that fails while the client connects."""

    async def test_a_failed_ping_closes_the_connection(self) -> None:
        closed = asyncio.Event()

        async def serve(reader: asyncio.StreamReader,
                        writer: asyncio.StreamWriter) -> None:
            await reader.read(1)
            writer.write(b"This is not an HTTP/2 frame.\n")
            # The read returns no data once the client has closed the
            # connection.
            while await reader.read(1024):
                pass
            writer.close()
            closed.set()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "daemon.sock"
            server = await asyncio.start_unix_server(serve, path=str(path))
            try:
                with self.assertRaisesRegex(ControlError, "does not speak HTTP/2"):
                    async with ControlClient("user", UnixTransport(path)):
                        pass
                await asyncio.wait_for(closed.wait(), 5)
            finally:
                server.close()


class _NoSpeech:
    """Stands for the speech engine, and loads no models."""

    def __init__(self, **_settings) -> None:
        pass

    async def __aenter__(self) -> "_NoSpeech":
        return self

    async def __aexit__(self, *exc) -> None:
        pass


class SocketTest(unittest.IsolatedAsyncioTestCase):
    """The control socket that the whole daemon creates."""

    async def test_only_the_user_can_open_the_socket(self) -> None:
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent) / "voice-agent"
            socket_path = folder / "daemon.sock"
            with unittest.mock.patch.multiple(
                    daemon, SOCKET_PATH=socket_path,
                    CALLS_PATH=folder / "calls", SpeechEngine=_NoSpeech,
                    sip_settings_load=lambda: None), \
                    unittest.mock.patch.dict(
                        os.environ, {"ANTHROPIC_API_KEY": "made-up"}):
                serving = asyncio.create_task(daemon._serve(
                    argparse.Namespace(voice="", no_openers=True,
                                       no_notify=True, model="",
                                       debug=True)))
                # The daemon creates the folder, and then the socket.
                with FolderWatch(Path(parent)) as watch:
                    while not folder.exists():
                        await asyncio.wait_for(watch.wait(), 5)
                with FolderWatch(folder) as watch:
                    while not socket_path.exists():
                        await asyncio.wait_for(watch.wait(), 5)
                # The daemon answers only after the daemon has set the mode.
                async with ControlClient(
                        "user", UnixTransport(socket_path)) as client:
                    self.assertTrue(client.is_debug)
                    self.assertEqual(stat.S_IMODE(
                        socket_path.stat().st_mode), 0o600)
                    self.assertEqual(stat.S_IMODE(folder.stat().st_mode),
                                     0o700)
                os.kill(os.getpid(), signal.SIGTERM)
                await asyncio.wait_for(serving, 5)
                # A daemon that stops arms a timer that ends the process.
                faulthandler.cancel_dump_traceback_later()
                self.assertFalse(socket_path.exists())
