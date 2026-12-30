"""Tests for the event bus of one call."""

import asyncio
import functools
import json
import tempfile
import unittest
from pathlib import Path

from voice_agent.events import EventBus, time_now, time_parse


class EventBusTest(unittest.IsolatedAsyncioTestCase):
    """Sequence numbers, replay after a sequence number, and waiting."""

    async def asyncSetUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.bus = EventBus(Path(self._folder.name) / "call.jsonl")
        self.bus.__enter__()

    async def asyncTearDown(self) -> None:
        self.bus.__exit__(None, None, None)
        self._folder.cleanup()

    async def test_events_are_numbered_from_one_and_logged(self) -> None:
        self.bus.publish("call.state", state="listening.speech")
        self.bus.publish("heard", text="hello")
        self.assertEqual(self.bus.seq, 2)
        lines = self.bus.log_path.read_text().splitlines()
        self.assertEqual([json.loads(line)["seq"] for line in lines], [1, 2])

    async def test_subscribe_after_replays_only_newer_events(self) -> None:
        for text in ("one", "two", "three"):
            self.bus.publish("heard", text=text)
        queue = self.bus.subscribe(after=1)
        self.bus.publish("heard", text="four")
        texts = [queue.get_nowait()["text"] for _ in range(queue.qsize())]
        self.assertEqual(texts, ["two", "three", "four"])

    async def test_transient_events_reach_subscribers_but_not_the_log(
            self) -> None:
        queue = self.bus.subscribe()
        self.bus.publish_transient("audio.levels", from_line=0.5, to_line=0.0,
                                    is_speech=False)
        event = queue.get_nowait()
        self.assertNotIn("seq", event)
        self.assertEqual(self.bus.seq, 0)
        self.assertEqual(self.bus.log_path.read_text(), "")
        self.assertEqual(self.bus.subscribe().qsize(), 0)

    async def test_wait_returns_at_once_when_newer_events_exist(self) -> None:
        self.bus.publish("heard", text="one")
        events = await self.bus.wait(after=0)
        self.assertEqual([event["seq"] for event in events], [1])

    async def test_wait_blocks_until_the_next_publish(self) -> None:
        self.bus.publish("heard", text="one")
        waiter = asyncio.create_task(self.bus.wait(after=1))
        # The loop runs callbacks in the order of scheduling, so the waiter
        # takes its first step, and blocks, before the publish runs.
        asyncio.get_running_loop().call_soon(
            functools.partial(self.bus.publish, "heard", text="two"))
        events = await asyncio.wait_for(waiter, 5)
        self.assertEqual([event["text"] for event in events], ["two"])


class TimeTest(unittest.TestCase):
    """Event times are ISO 8601 in UTC, to the millisecond."""

    def test_time_now_round_trips_through_time_parse(self) -> None:
        text = time_now()
        self.assertRegex(text, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual(time_parse(text).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
                         + "Z", text)
