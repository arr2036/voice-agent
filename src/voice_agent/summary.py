"""The `list` entry of a call, built from the events of the call.

The daemon builds the entry of a running call from the event bus, and of an
ended call from the call log. The terminal interface keeps the entries of
its list up to date from the events of every call. All three build the
entry the same way, so the three cannot disagree. The module imports nothing
from the speech side, so the terminal interface starts quickly.
"""


class CallSummary:
    """The `list` entry of one call, updated one event at a time."""

    def __init__(self, call_id: str) -> None:
        self._entry = {"call_id": call_id, "to": None, "state": "listening.speech",
                       "start_time": None, "end_time": None, "goal": None,
                       "audio": {"input_mode": "agent",
                                 "output_mode": "agent"},
                       "last_said": None}
        self._assist_open: dict[int, dict] = {}

    @classmethod
    def from_entry(cls, entry: dict) -> "CallSummary":
        """Return the summary of a `list` entry, to update with the events
        that follow the entry."""
        summary = cls(entry["call_id"])
        summary._entry = {name: value for name, value in entry.items()
                          if name != "assist_open"}
        summary._assist_open = {request["assist_id"]: request
                                for request in entry["assist_open"]}
        return summary

    def apply(self, event: dict) -> None:
        """Update the entry with one event of the call."""
        entry = self._entry
        if entry["start_time"] is None:
            entry["start_time"] = event["time"]
        match event["type"]:
            case "call.started":
                entry["to"] = event["to"]
                entry["goal"] = event["brief"]["goal"]
                entry["audio"] = {name: event["audio"][name]
                                  for name in ("input_mode", "output_mode")}
            case "call.state":
                entry["state"] = event["state"]
                if event["state"] == "ended":
                    entry["end_time"] = event["time"]
            case "audio.modify":
                entry["audio"] = {name: event["audio"][name]
                                  for name in ("input_mode", "output_mode")}
                if entry["audio"]["output_mode"] == "user":
                    # The take-over answers every request for a take-over.
                    self._assist_open = {
                        assist_id: request for assist_id, request
                        in self._assist_open.items()
                        if request["mode"] != "take_over"}
            case "assist.request" if event["mode"] != "listen_in":
                self._assist_open[event["assist_id"]] = {
                    name: event[name]
                    for name in ("assist_id", "mode", "reason", "needed")}
            case "assist.action" | "assist.timeout" \
                    if event["assist_id"] is not None:
                self._assist_open.pop(event["assist_id"], None)
            case "line.said":
                entry["last_said"] = {"by": event["by"],
                                      "text": event["text"]}

    @property
    def entry(self) -> dict:
        """The `list` entry. An ended call has no open assist request."""
        return {**self._entry, "assist_open":
                [] if self._entry["state"] == "ended"
                else list(self._assist_open.values())}


def call_summary(call_id: str, events: list[dict]) -> dict:
    """Return the `list` entry of a call, from the events of the call.

    A log from before the `call.started` event existed gives null for `to` and
    `goal`.
    """
    summary = CallSummary(call_id)
    for event in events:
        summary.apply(event)
    return summary.entry
