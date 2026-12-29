"""Live events of a call, sent to subscribers and written to a log file.

Each event is a JSON object with a `type`, a `time` (see `time_now`), and a
`seq`. `seq` numbers the events of a call from 1, so that a client which
reconnects asks for the events after the last `seq` it saw, and misses none. The log holds
one event per line, so that a call can be read back after the call ends.

`publish_transient()` sends an event, such as a meter level, to the
subscribers only. A transient event has no `seq`, is not logged, and a
client which subscribes later does not receive the event.
"""

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def time_now() -> str:
    """Return the current time in the form that events use.

    Worked example: 2026-12-29T01:45:08.512Z, ISO 8601 in UTC, to the
    millisecond.
    """
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def time_parse(text: str) -> datetime:
    """Return the time that `time_now` wrote as `text`."""
    return datetime.fromisoformat(text)


class EventBus:
    """Sends each event to every subscriber, and appends the event to a log."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._backlog: list[dict] = []
        self._subscribers: set[asyncio.Queue] = set()
        self._published = asyncio.Event()
        self._log = None

    def __enter__(self) -> "EventBus":
        self._log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(self._log_path,
                             os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self._log = os.fdopen(descriptor, "a", encoding="utf-8")
        return self

    def __exit__(self, *exc) -> None:
        self._log.close()

    @property
    def log_path(self) -> Path:
        """Path of the log file."""
        return self._log_path

    @property
    def backlog(self) -> list[dict]:
        """Every logged event so far, oldest first. Callers must not change
        the list."""
        return self._backlog

    @property
    def seq(self) -> int:
        """The `seq` of the newest event, or 0 before the first event."""
        return len(self._backlog)

    def publish(self, kind: str, **fields) -> int:
        """Send and log an event, and return the `seq` of the event."""
        event = {"type": kind, "time": time_now(),
                 "seq": len(self._backlog) + 1, **fields}
        self._backlog.append(event)
        self._log.write(json.dumps(event) + "\n")
        self._log.flush()
        for queue in self._subscribers:
            queue.put_nowait(event)
        # Wakes every `wait()`, then arms a new event for the next publish.
        self._published.set()
        self._published = asyncio.Event()
        return event["seq"]

    def publish_transient(self, kind: str, **fields) -> None:
        """Send an event to the current subscribers only."""
        event = {"type": kind, "time": time_now(), **fields}
        for queue in self._subscribers:
            queue.put_nowait(event)

    def subscribe(self, after: int = 0) -> asyncio.Queue:
        """Return a queue of the events after `seq` `after`, then new ones."""
        queue = asyncio.Queue()
        for event in self._backlog[after:]:
            queue.put_nowait(event)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Stop sending events to a queue."""
        self._subscribers.discard(queue)

    async def wait(self, after: int) -> list[dict]:
        """Return the events after `seq` `after`, once at least one exists.

        A caller that needs a time limit wraps the call in
        `asyncio.wait_for`.
        """
        while self.seq <= after:
            await self._published.wait()
        return self._backlog[after:]
