"""Full-text search of the transcripts of every call.

The index lives in the memory of the daemon, in an SQLite FTS5 table with one
row for each piece of text that an event holds. Each search first brings the
index up to date: it adds the new events of the running calls and the logs of
ended calls that the index lacks, and drops the calls that no longer exist.
Because the call logs stay the only copy on disk, the index cannot go stale,
and a deleted call leaves no text behind in a file.
"""

import asyncio
import json
import logging
import re
import sqlite3
from pathlib import Path

from .paths import CALL_ID, CALL_LOG_NAME

LOG = logging.getLogger("voice_agent.search")

# The characters around each match in the output of `highlight()`. They never
# occur in speech or in typed text.
_START, _END = "\x02", "\x03"

# A phrase in double quotes, or a word.
_TERM = re.compile(r'"([^"]*)"?|([^\s"]+)')


def query_build(text: str) -> str | None:
    """Return the FTS5 query for what a person typed, or None when the text
    holds nothing to search for.

    Every term must occur in the same line. The last term also matches the
    start of a longer word, because the person may still be typing. The query
    quotes every term, so no character has a meaning in the FTS5 syntax.

    Worked example: `"press 1" deliv` -> `"press 1" "deliv"*`
    """
    terms = []
    for match in _TERM.finditer(text):
        term = match[1] if match[1] is not None else match[2]
        if any(character.isalnum() for character in term):
            terms.append((f'"{term}"', match[1] is None))
    if not terms:
        return None
    query = " ".join(term for term, _ in terms)
    return query + "*" if terms[-1][1] else query


def _texts(event: dict) -> list[str]:
    """Return the texts of an event that a search covers."""
    match event["type"]:
        case "call.started":
            return [event["brief"]["goal"], event["to"]]
        case "line.said" | "assist.action":
            return [event["text"] or ""]
        case "assist.request" | "call.stopped":
            return [event["reason"]]
        case "call.verdict":
            return [event["summary"],
                    *(f"{fact['description']}: {fact['value']}"
                      for fact in event["fact"]),
                    event["next_step"] or ""]
    return []


class CallSearch:
    """The index of the calls in one folder."""

    def __init__(self, calls_path: Path) -> None:
        self._calls_path = calls_path

        # Each search runs on a thread, and `_lock` lets one run at a time.
        self._database = sqlite3.connect(":memory:", check_same_thread=False)
        self._database.execute(
            "CREATE VIRTUAL TABLE line USING fts5(call_id UNINDEXED, "
            "seq UNINDEXED, type UNINDEXED, by UNINDEXED, text, "
            "tokenize = 'porter unicode61')")
        self._lock = asyncio.Lock()
        # How many events of each call the index holds.
        self._event_count: dict[str, int] = {}
        # The ended calls whose whole log the index holds.
        self._complete: set[str] = set()

    async def find(self, text: str, limit: int,
                   running: dict[str, list[dict]]) -> tuple[list[dict], bool]:
        """Return the matches for `text`, newest call first, and whether more
        matches exist than `limit`.

        `running` holds the events of each running call, by call ID.
        """
        query = query_build(text)
        if query is None:
            return [], False
        async with self._lock:
            return await asyncio.to_thread(self._find, query, limit, running)

    def forget(self, call_id: str) -> None:
        """Drop a deleted call. A search that runs now leaves the call to the
        next search."""
        if not self._lock.locked():
            self._call_drop(call_id)

    def _find(self, query: str, limit: int,
              running: dict[str, list[dict]]) -> tuple[list[dict], bool]:
        self._update(running)
        rows = self._database.execute(
            "SELECT call_id, seq, type, by, highlight(line, 4, ?, ?) "
            "FROM line WHERE line MATCH ? ORDER BY call_id DESC, seq LIMIT ?",
            (_START, _END, query, limit + 1)).fetchall()
        return [_match(*row) for row in rows[:limit]], len(rows) > limit

    def _update(self, running: dict[str, list[dict]]) -> None:
        logs = {path.parent.name: path for path
                in self._calls_path.glob(f"*/{CALL_LOG_NAME}")
                if CALL_ID.fullmatch(path.parent.name)}
        for call_id in self._event_count.keys() - logs.keys():
            self._call_drop(call_id)
        for call_id, path in logs.items():
            if call_id in running:
                self._events_add(call_id, running[call_id])
            elif call_id not in self._complete:
                try:
                    self._events_add(call_id, [
                        json.loads(line)
                        for line in path.read_text().splitlines()])
                except FileNotFoundError:
                    # The user deleted the call since the list of the logs.
                    continue
                except (OSError, ValueError, KeyError, TypeError) as error:
                    # One damaged log must not fail every search.
                    LOG.warning("Leaving the log %s out of the search, %r",
                                path, error)
                self._complete.add(call_id)

    def _events_add(self, call_id: str, events: list[dict]) -> None:
        for event in events[self._event_count.get(call_id, 0):]:
            self._database.executemany(
                "INSERT INTO line VALUES (?, ?, ?, ?, ?)",
                [(call_id, event["seq"], event["type"], event.get("by"),
                  text.replace(_START, "").replace(_END, ""))
                 for text in _texts(event)])
            if event["type"] == "line.interrupted":
                # Nobody heard these pieces, and the transcript drops them.
                self._database.executemany(
                    "DELETE FROM line WHERE call_id = ? AND seq = ?",
                    [(call_id, seq) for seq in event["unplayed_said_seq"]])
            self._event_count[call_id] = event["seq"]

    def _call_drop(self, call_id: str) -> None:
        self._database.execute("DELETE FROM line WHERE call_id = ?",
                               (call_id,))
        self._event_count.pop(call_id, None)
        self._complete.discard(call_id)


def _match(call_id: str, seq: int, kind: str, by: str | None,
           marked: str) -> dict:
    """Return one match of `call.search`, from a row whose text holds the
    marks of `highlight()`."""
    text, ranges = "", []
    for index, part in enumerate(re.split(f"[{_START}{_END}]", marked)):
        # The parts at the odd positions lie between two marks.
        if index % 2:
            ranges.append([len(text), len(text) + len(part)])
        text += part
    return {"call_id": call_id, "seq": seq, "type": kind, "by": by,
            "text": text, "highlight": ranges}
