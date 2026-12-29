"""Terminal view of a call: the conversation as a log, and two level meters.

The view subscribes to the `EventBus` of the call, and prints one
line for each event that a person follows the call by. The JSON log keeps
every event, the debug events included.

The meters stay below the log. The call publishes a `levels` event for each
block of audio, and each event redraws the meters. Because a block lasts
32 ms, a redraw happens at most every `REDRAW_INTERVAL_S`, and the meters
show the loudest sample since the previous redraw.
"""

import asyncio
import contextlib
import math
import time
from datetime import datetime

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from .events import EventBus, time_parse

REDRAW_INTERVAL_S = 0.05

# The meters span FLOOR_DB to 0 dB full scale. Speech close to a microphone
# peaks around -20 dB to -6 dB.
FLOOR_DB = -60
METER_WIDTH = 40


def meter_text(label: str, peak: float, device: str,
               is_speech: bool = False) -> Text:
    """Return one meter line: label, bar, level in dB, and device name.

    `is_speech` lights a marker after the level, for the side that the speech
    detector listens to.
    """
    db = 20 * math.log10(peak) if peak > 0 else -math.inf
    filled = round(min(max((db - FLOOR_DB) / -FLOOR_DB, 0), 1) * METER_WIDTH)
    colour = "red" if db > -1 else "yellow" if db > -6 else "green"
    level = f"{db:4.0f} dB" if db > FLOOR_DB else "  -- dB"
    return Text.assemble(
        (f"{label:<6}", "bold"), ("█" * filled, colour),
        ("·" * (METER_WIDTH - filled), "dim"), f" {level} ",
        ("●" if is_speech else " ", "bold green"), " ", (device, "dim"))


# The label and style of each party in the transcript.
_SPEAKERS = {"other": ("Them:  ", "bold cyan"),
             "agent": ("Agent: ", "bold magenta"),
             "user": ("You:   ", "bold green")}


def event_text(event: dict) -> Text | None:
    """Return the log line for an event, or None for an event not shown."""
    line = None
    match event["type"]:
        case "said":
            label, style = _SPEAKERS[event["by"]]
            line = Text.assemble((label, style), event["text"])
        case "interrupt":
            line = Text(f"(cut off after {event['played_ms']} ms)", "yellow")
        case "latency":
            ms = {key: "-" if value is None else f"{value} ms"
                  for key, value in event["latency_ms"].items()}
            line = Text(f"  first sound {ms['first_sound']}: "
                        f"turn {ms['turn']}, "
                        f"transcribe {ms['transcribe']}, "
                        f"Claude {ms['claude']}, speech {ms['speech']}",
                        "dim")
        case "assist":
            # An assist without guidance changes settings, so the line names
            # what changed.
            changed = ", ".join(name for name in ("brief", "audio", "debug")
                                if event.get(name) is not None)
            line = Text(f"Assist from {event['by']}: "
                        f"{event['text'] or f'changes {changed}'}",
                        "bold yellow")
        case "audio":
            modes = event["audio"]
            line = Text(f"Audio: in {modes['input_mode']}, "
                        f"out {modes['output_mode']}", "bold yellow")
        case "stop":
            line = Text(f"Stopped by {event['by']} ({event['code']}): "
                        f"{event['reason']}", "bold")
        case "error":
            line = Text(f"Error ({event['code']}): {event['text']}",
                        "bold red")
    return line


def elapsed_text(seconds: float) -> Text:
    """Return the time since the call started, as minutes, seconds and milliseconds."""
    minutes, seconds = divmod(round(seconds, 3), 60)
    return Text(f"{int(minutes):02d}:{seconds:06.3f} ", "dim")


def log_text(event: dict, seconds: float) -> Text | None:
    """Return the log line for an event, after the time since the call started.

    `Text.assemble` keeps the dim style of the time on the time. Adding two
    `Text` objects would give the whole line the style of the first.
    """
    line = event_text(event)
    return Text.assemble(elapsed_text(seconds), line) if line else None


class CallConsole:
    """Shows the log and the meters of one call, from entry to exit."""

    def __init__(self, events: EventBus, devices: tuple[str, str]) -> None:
        self._events = events
        self._devices = devices

        self._console = Console(stderr=True)
        self._live: Live = None
        self._queue: asyncio.Queue = None
        self._task: asyncio.Task = None
        self._state = "starting"
        self._is_speech = False
        self._peaks = [0.0, 0.0]
        self._redrawn_at = 0.0
        self._started_at: datetime = None

    async def __aenter__(self) -> "CallConsole":
        self._live = Live(self._render(), console=self._console,
                          auto_refresh=False, redirect_stderr=True)
        self._live.start()
        self._queue = self._events.subscribe()
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc) -> None:
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._events.unsubscribe(self._queue)
        self._live.stop()

    async def _run(self) -> None:
        while True:
            event = await self._queue.get()
            if event["type"] == "levels":
                self._levels_add(event)
                continue
            if self._started_at is None:
                self._started_at = time_parse(event["time"])
            if event["type"] == "state":
                self._state = event["state"]
            elapsed = time_parse(event["time"]) - self._started_at
            line = log_text(event, elapsed.total_seconds())
            if line:
                self._live.console.print(line)
            self._redraw()

    def _levels_add(self, event: dict) -> None:
        # The meters show the loudest sample since the previous redraw.
        self._peaks = [max(self._peaks[0], event["input"]),
                       max(self._peaks[1], event["output"])]
        self._is_speech = event["is_speech"]
        if time.monotonic() - self._redrawn_at >= REDRAW_INTERVAL_S:
            self._redraw()
            self._peaks = [0.0, 0.0]

    def _redraw(self) -> None:
        self._live.update(self._render(), refresh=True)
        self._redrawn_at = time.monotonic()

    def _render(self) -> Group:
        return Group(
            Text(f"── {self._state} " + "─" * 30, "dim"),
            meter_text("Them", self._peaks[0], self._devices[0],
                       self._is_speech),
            meter_text("Agent", self._peaks[1], self._devices[1]))
