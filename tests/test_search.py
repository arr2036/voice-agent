"""Tests for the full-text search of the transcripts."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from voice_agent.search import CallSearch, query_build

_OLD, _NEW = "20261228T010000Z", "20261229T010000Z"


def _call(*texts: str) -> list[dict]:
    """Return the events of an ended call, with a line for each text."""
    events = [{"type": "call.started", "by": "claude", "to": "tel:+15550100",
               "brief": {"goal": "Ask about a refund"}}]
    events += [{"type": "line.said", "by": "other", "text": text}
               for text in texts]
    events.append({"type": "call.stopped", "by": "agent", "reason": "Done"})
    return [{**event, "seq": seq} for seq, event in enumerate(events, 1)]


class QueryTest(unittest.TestCase):
    """What a person types becomes a safe query."""

    def test_the_query_of_each_text(self) -> None:
        for text, query in (
                ("refund", '"refund"*'),
                ("refund acc", '"refund" "acc"*'),
                ('"press 1" deliv', '"press 1" "deliv"*'),
                ('acc "press 1"', '"acc" "press 1"'),
                # An open quote, as while the person types a phrase.
                ('"press 1', '"press 1"'),
                # Words and signs of the FTS5 syntax are plain text.
                ("a OR b", '"a" "OR" "b"*'), ("NEAR(", '"NEAR("*'),
                ("text:x", '"text:x"*'), ("^refund*", '"^refund*"*')):
            with self.subTest(text=text):
                self.assertEqual(query_build(text), query)

    def test_text_without_a_word_has_no_query(self) -> None:
        for text in ("", " ", '"', "-- ?", '" "'):
            with self.subTest(text=text):
                self.assertIsNone(query_build(text))


class CallSearchTest(unittest.IsolatedAsyncioTestCase):
    """The index follows the call logs."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.search = CallSearch(self.folder)

    def _log_write(self, call_id: str, events: list[dict]) -> None:
        (self.folder / call_id).mkdir(exist_ok=True)
        (self.folder / call_id / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events))

    async def _find(self, text: str, limit: int = 20,
                    running: dict | None = None) -> list[tuple[str, int]]:
        matches, self.is_more = await self.search.find(text, limit,
                                                       running or {})
        return [(match["call_id"], match["seq"]) for match in matches]

    async def test_matches_come_newest_call_first(self) -> None:
        self._log_write(_OLD, _call("Two deliveries.", "No delivery today."))
        self._log_write(_NEW, _call("When is the delivery?"))
        self.assertEqual(await self._find("deliveries"),
                         [(_NEW, 2), (_OLD, 2), (_OLD, 3)])
        self.assertEqual(await self._find("delivery", limit=2),
                         [(_NEW, 2), (_OLD, 2)])
        self.assertTrue(self.is_more)
        # Every term must be in the same line.
        self.assertEqual(await self._find("delivery today"), [(_OLD, 3)])
        self.assertFalse(self.is_more)

    async def test_a_match_names_the_event_and_marks_the_words(self) -> None:
        self._log_write(_NEW, _call("Café, or the CAFE next door?"))
        (match,), _ = await self.search.find("cafe", 20, {})
        self.assertEqual(match, {
            "call_id": _NEW, "seq": 2, "type": "line.said", "by": "other",
            "text": "Café, or the CAFE next door?",
            "highlight": [[0, 4], [13, 17]]})

    async def test_the_goal_the_number_and_the_end_are_searched(self) -> None:
        self._log_write(_NEW, _call())
        for text, seq in (("refund", 1), ("1555", 1), ("done", 2)):
            with self.subTest(text=text):
                self.assertEqual(await self._find(text), [(_NEW, seq)])

    async def test_a_running_call_is_searched_as_it_grows(self) -> None:
        events = _call("Hold the line.")
        backlog = events[:1]
        self._log_write(_NEW, backlog)
        self.assertEqual(await self._find("hold", running={_NEW: backlog}),
                         [])
        backlog.append(events[1])
        self.assertEqual(await self._find("hold", running={_NEW: backlog}),
                         [(_NEW, 2)])
        # The call has ended, and the log holds the last event.
        self._log_write(_NEW, events)
        self.assertEqual(await self._find("hold"), [(_NEW, 2)])
        self.assertEqual(await self._find("done"), [(_NEW, 3)])

    async def test_a_line_that_nobody_heard_is_left_out(self) -> None:
        events = _call("One moment.", "Your balance is zero.")[:3]
        self._log_write(_NEW, events + [
            {"type": "line.interrupted", "seq": 4, "unplayed_said_seq": [3]}])
        self.assertEqual(await self._find("balance"), [])
        self.assertEqual(await self._find("moment"), [(_NEW, 2)])

    async def test_a_deleted_call_leaves_the_index(self) -> None:
        for how in ("forget", "the next search"):
            with self.subTest(how=how):
                self._log_write(_NEW, _call("Hello."))
                self.assertEqual(await self._find("hello"), [(_NEW, 2)])
                shutil.rmtree(self.folder / _NEW)
                if how == "forget":
                    self.search.forget(_NEW)
                    count, = self.search._database.execute(
                        "SELECT count(*) FROM line").fetchone()
                    self.assertEqual(count, 0)
                self.assertEqual(await self._find("hello"), [])

    async def test_a_damaged_log_does_not_fail_the_search(self) -> None:
        self._log_write(_NEW, _call("Hello."))
        (self.folder / _OLD).mkdir()
        (self.folder / _OLD / "events.jsonl").write_text("{broken\n")
        (self.folder / "notes").mkdir()
        (self.folder / "notes" / "events.jsonl").write_text("{}\n")
        with self.assertLogs("voice_agent.search", "WARNING") as logs:
            self.assertEqual(await self._find("hello"), [(_NEW, 2)])
            self.assertEqual(await self._find("hello"), [(_NEW, 2)])
        # The log of the daemon names the damaged log once.
        self.assertEqual(len(logs.output), 1)
        self.assertIn(_OLD, logs.output[0])


if __name__ == "__main__":
    unittest.main()
