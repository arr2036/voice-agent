"""Checks every event that a test publishes against `openrpc/events.json`,
so that the code and the protocol document cannot drift apart."""

import pytest

from voice_agent.events import EventBus
from voice_agent.validation import params_check


def _event_check(event: dict) -> None:
    # A notification carries the call ID in place of the type.
    params_check("events.json", event["type"],
                 {"call_id": "20261229T000000Z",
                  **{name: value for name, value in event.items()
                     if name != "type"}})


@pytest.fixture(autouse=True)
def _events_checked(monkeypatch):
    publish = EventBus.publish
    publish_transient = EventBus.publish_transient

    def publish_checked(self, kind: str, **fields) -> int:
        seq = publish(self, kind, **fields)
        _event_check(self.backlog[-1])
        return seq

    def publish_transient_checked(self, kind: str, **fields) -> None:
        _event_check({"type": kind, "time": "2026-12-29T00:00:00.000Z",
                      **fields})
        publish_transient(self, kind, **fields)

    monkeypatch.setattr(EventBus, "publish", publish_checked)
    monkeypatch.setattr(EventBus, "publish_transient",
                        publish_transient_checked)
