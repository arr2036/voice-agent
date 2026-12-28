"""Live events of a call, sent to the live page and written to a log file.

Each event is a JSON object with a `type` and a `time`. The log holds one
event per line, so that a call can be read back after the call ends.
"""

import asyncio
import json
import os
import time
from pathlib import Path


class EventBus:
    """Sends each event to every subscriber, and appends the event to a log."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._backlog: list[dict] = []
        self._subscribers: set[asyncio.Queue] = set()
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

    def publish(self, kind: str, **fields) -> None:
        """Send an event to every subscriber, and log the event."""
        event = {"type": kind, "time": round(time.time(), 3), **fields}
        self._backlog.append(event)
        self._log.write(json.dumps(event) + "\n")
        self._log.flush()
        for queue in self._subscribers:
            queue.put_nowait(event)

    def subscribe(self) -> asyncio.Queue:
        """Return a queue that holds every past event, then each new event."""
        queue = asyncio.Queue()
        for event in self._backlog:
            queue.put_nowait(event)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Stop sending events to a queue."""
        self._subscribers.discard(queue)
