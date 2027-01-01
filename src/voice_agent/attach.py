"""The terminal interface: choose a call, follow the call, and steer the call.

`voice-agent attach` connects to the daemon as the "user" party, and lists
the calls. The list follows every call, so a new call joins the list, and
each row changes as the call changes. Enter on a call opens the call: the
transcript, the level meters, and a box for guidance to the agent. Leaving a
call only stops following the call, and the call carries on. An ended call
shows no guidance box, and no keys that stop or pause the call.

Keys on a call:

- Enter sends the guidance in the box to the agent, as a `call.assist`.
- The keypad presses keys on the phone keypad, by click or by typing a
  digit, `*`, or `#`.
- Ctrl-L listens in: the user hears the call on the headset of this
  computer, and the agent talks. Ctrl-L again stops listening. On a call that
  the user has taken over, Ctrl-L hands the call back to the agent, and the
  user keeps listening.
- Ctrl-T takes the call over: the agent stops in the middle of the sentence,
  the user talks on the headset, and the agent follows the call. Ctrl-T again
  hands the call back to the agent.
- Ctrl-O chooses the microphone and the speaker, as on the list of calls.
- Ctrl-U makes the voice of the other person louder in the headset of the
  user, and Ctrl-D makes the voice of the other person quieter, by
  `GAIN_STEP_DB` for each press.
- Ctrl-P pauses the agent, and resumes a paused agent.
- Ctrl-C stops the call.
- Ctrl-R plays the recording of every line of the transcript in order, and
  Ctrl-R again stops the replay. A click on a line plays the line.
- Escape goes back to the list of calls.

Each key shows only while the key would change the call.

On the list of calls, Ctrl-N opens the form for a new call, as Enter does
on an empty list, and Ctrl-E opens the form filled from the selected call,
to start the call again. Ctrl-Y starts the selected call again at once,
with the same details. Ctrl-E and Ctrl-Y on a call do the same. Backspace or
Delete deletes the selected call with the transcript and the recordings of
the call, once confirmed, Ctrl-D deletes every ended call, once confirmed,
Ctrl-F searches every transcript, and opens a call at the line that matches,
Ctrl-C stops the selected call, and Ctrl-Q quits. Ctrl-S on the form starts the
call and opens the call, and Escape goes back to the list.

When the agent or Claude asks the user to take a call over, the transcript of
the call shows the request with two buttons. Ctrl-T takes the call over, as the
first button does, and Ctrl-F declines. Any other screen shows a notification.

The headset stays on a call when the user goes back to the list. Quitting
during a take-over ends the call, because the other person would hear nobody.

On any screen, Ctrl-C twice within `QUIT_WINDOW_S` quits. The first Ctrl-C
still stops a running call.

`voice-agent attach <call_id>` opens the call directly.
"""

import argparse
import asyncio
import contextlib
import os
import sys
import time
from collections.abc import Callable, Coroutine

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Static
from textual.worker import WorkerCancelled, WorkerFailed

from .audio import devices_refresh
from .callscreen import CallScreen
from .callselectscreen import CallSelectScreen
from .headset import HeadsetError, RecordingPlayer
from .headsetscreen import HeadsetScreen
from .headsetsettings import (ATTACH_SETTINGS_PATH, HeadsetSettings,
                              headset_settings_load, headset_settings_save)
from .newcall import NewCallScreen, is_value_missing, start_request
from .protocol import (PROTOCOL_VERSION, ControlClient, ControlError,
                       DaemonAbsentError)
from .transcript import take_over_is_asked
from .transport import AbstractTransport, transport_load
from .useraudio import UserAudio

# The most seconds between two presses of Ctrl-C that quit the app.
QUIT_WINDOW_S = 1.0

class _DaemonOldError(ControlError):
    """The daemon speaks an older protocol than attach."""


class WaitScreen(Screen):
    """Shown while no daemon answers on the control socket."""

    BINDINGS = [Binding("enter", "app.connect_again", "Try again",
                        key_display="⏎"),
                Binding("ctrl+q", "app.quit", "Quit")]

    def __init__(self, reason: str) -> None:
        self._reason = reason
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the reason, and what the screen waits for."""
        yield Static(f"{self._reason}\n\nWaiting for the daemon on "
                     f"{self.app.transport.name}. Press Enter to try again.",
                     id="wait", markup=False)
        yield Footer()


class AttachApp(App):
    """Connects to the daemon as the user, and shows the calls. When no
    daemon answers, or the daemon goes away, the app waits for a daemon to
    start, and then connects again."""

    TITLE = "voice-agent"
    # Textual draws the "tall" border of a field with partial block
    # characters, which many terminal fonts draw narrower than a cell, so the
    # edge shows as a stray bar beside the field. A solid border uses box
    # line characters, which every font draws whole.
    CSS = """
    /* The grey of an unfocused border shows in every terminal, as the
       blurred border colour of the theme does not. */
    Input, TextArea, ToggleButton, SelectCurrent, SelectOverlay {
        border: solid $foreground 30%;
    }
    Input:focus, TextArea:focus, ToggleButton:focus,
    Select:focus > SelectCurrent, SelectOverlay:focus {
        border: solid $border;
    }
    /* Scrollbars in greys of the text colour, which adds no colour of its
       own to the screen. */
    * {
        scrollbar-background: $surface;
        scrollbar-background-hover: $surface;
        scrollbar-background-active: $surface;
        scrollbar-color: $foreground 20%;
        scrollbar-color-hover: $foreground 35%;
        scrollbar-color-active: $foreground 50%;
        scrollbar-corner-color: $surface;
    }
    """
    # Ctrl-P pauses the agent, and the command palette would take Ctrl-P.
    ENABLE_COMMAND_PALETTE = False
    # A screen key on Ctrl-C, such as the stop key, goes first. Ctrl-C comes
    # here on a screen where Ctrl-C has nothing to stop.
    BINDINGS = [Binding("ctrl+c", "interrupt", "Quit", show=False)]

    def __init__(self, call_id: str | None = None,
                 transport: AbstractTransport | None = None,
                 headset_settings: HeadsetSettings | None = None) -> None:
        self._call_id = call_id
        self.transport = transport or transport_load()
        # Settings given by the caller serve one run, and the settings in the
        # file stay.
        self.audio = UserAudio(
            headset_settings
            or headset_settings_load(ATTACH_SETTINGS_PATH),
            self._levels_show, self._user_mode_show, self._playback_end)

        self.client: ControlClient = None
        # Set when the user asks to connect again.
        self._is_asked = asyncio.Event()
        # Set when attach exits to run again as the newer code on disk.
        self.is_restart = False
        self._interrupted_at = -float("inf")
        super().__init__()

    def interrupt_press(self) -> bool:
        """Count a press of Ctrl-C, and quit on the second press within
        `QUIT_WINDOW_S`. Return whether the app quits."""
        now = time.monotonic()
        is_quit = now - self._interrupted_at <= QUIT_WINDOW_S
        self._interrupted_at = now
        if is_quit:
            self.exit()
        return is_quit

    def action_interrupt(self) -> None:
        """Quits on a second Ctrl-C, and says so on the first."""
        if not self.interrupt_press():
            self.notify("Press Ctrl-C again to quit")

    def on_mount(self) -> None:
        """Starts connecting to the daemon."""
        self.run_worker(self._connect_run(), exclusive=True,
                        group="connection")

    async def on_unmount(self) -> None:
        """Closes the headset before the app exits."""
        await self.audio.reset()

    async def _connect_run(self) -> None:
        # The watch starts before each attempt to connect, so a daemon that
        # starts after a failed attempt is never missed.
        # Each pass of the loop is one connection to the daemon.
        while True:
            with self.transport.watch() as watch:
                try:
                    async with ControlClient("user",
                                             self.transport) as client:
                        # A daemon with newer messages needs the newer
                        # attach, which the code on disk holds.
                        if client.protocol > PROTOCOL_VERSION:
                            self.is_restart = True
                            self.exit()
                            return
                        if client.protocol < PROTOCOL_VERSION:
                            raise _DaemonOldError(
                                f"The daemon speaks protocol "
                                f"{client.protocol}, older than protocol "
                                f"{PROTOCOL_VERSION} of attach. Restart the "
                                "daemon.")
                        self.client = self.audio.client = client
                        try:
                            await self._screens_reset(CallSelectScreen())
                            if self._call_id is not None:
                                await self.push_screen(
                                    CallScreen(self._call_id))
                                self._call_id = None
                            await client.closed.wait()
                        finally:
                            await self.audio.reset()
                    reason = "The daemon closed the connection."
                except DaemonAbsentError as error:
                    reason = f"Not connected, {error}."
                except _DaemonOldError as error:
                    reason = str(error)
                except ControlError as error:
                    reason = f"The daemon refused the connection: {error}."
                self.client = None
                await self._screens_reset(WaitScreen(reason))
                # The watch sees a daemon start on this computer. A daemon on
                # another computer gives no sign, so the user says when.
                self._is_asked.clear()
                waits = [asyncio.ensure_future(watch.wait()),
                         asyncio.ensure_future(self._is_asked.wait())]
                try:
                    await asyncio.wait(waits,
                                       return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for wait in waits:
                        wait.cancel()
                    await asyncio.gather(*waits, return_exceptions=True)

    def action_connect_again(self) -> None:
        """Connects to the daemon again at once."""
        self._is_asked.set()

    def _levels_show(self, from_line: float, to_line: float) -> None:
        screen = self.screen
        if isinstance(screen, CallScreen) \
                and screen.call_id == self.audio.call_id:
            screen.levels_show(from_line, to_line)

    def _user_mode_show(self) -> None:
        if isinstance(self.screen, CallScreen):
            self.screen.user_mode_show()

    async def user_mode_set(self, call_id: str, target: str,
                            assist_id: int | None = None) -> None:
        """Changes what the user does on a call, as `UserAudio.mode_set()`
        does, and shows a failure."""
        await self._audio_run(self.audio.mode_set(call_id, target, assist_id))

    async def local_answer(self, call_id: str) -> None:
        """Answers a `local:` call with the headset."""
        await self._audio_run(self.audio.answer(call_id))

    async def _audio_run(self, change: Coroutine) -> None:
        try:
            await change
        except ControlError as error:
            self.notify(str(error), severity="error")
        except HeadsetError as error:
            self.notify(f"The headset did not open: {error}. Press Ctrl-O to "
                        "choose another device.", severity="error",
                        timeout=15)
        self._user_mode_show()

    def action_headset_choose(self) -> None:
        """Opens the form for the headset."""
        if isinstance(self.screen, HeadsetScreen):
            return
        self.run_worker(self._headset_choose(), group="audio")

    async def _headset_choose(self) -> None:
        if self.audio.call_id is None:
            # A device that connected since attach started joins the list.
            # Reading the devices again closes every stream of this program.
            await self._playback_end()
            devices_refresh()
        await self.push_screen(HeadsetScreen(self.audio.settings),
                               self._headset_chosen)

    async def _headset_chosen(self, settings: HeadsetSettings | None) -> None:
        if settings is None:
            return
        headset_settings_save(ATTACH_SETTINGS_PATH, settings)
        await self._audio_run(self.audio.settings_set(settings))

    def player_create(self, on_played: Callable[[float], None]) \
            -> RecordingPlayer:
        """Return a player of recordings on the speaker of the settings."""
        if self.audio.call_id is None:
            # Reading the devices again closes every stream of this program,
            # so a headset that is on a call keeps its devices.
            devices_refresh()
        return RecordingPlayer(self.audio.settings, on_played)

    async def _playback_end(self) -> None:
        """Stop the recording that plays, and return once the speaker has
        closed."""
        workers = [worker for worker in self.workers
                   if worker.group == "playback"]
        for worker in workers:
            worker.cancel()
        for worker in workers:
            with contextlib.suppress(WorkerCancelled, WorkerFailed):
                await worker.wait()

    def call_event_take(self, call_id: str, event: dict) -> None:
        """Take an event of any call, on any screen, such as a request for
        the user."""
        self.audio.event_take(call_id, event)
        match event["type"]:
            case "assist.request" if event["mode"] == "listen_in":
                self._listen_join(call_id)
            case "assist.action" if event["by"] == "claude" \
                    and "user" in (event["audio"] or {}) \
                    .get("input_mode", "") and not take_over_is_asked(event):
                self._listen_join(call_id)
        if take_over_is_asked(event):
            self._take_over_notify(call_id, event)

    def _take_over_notify(self, call_id: str, event: dict) -> None:
        """Say on any other screen that a call asks for the user. The screen
        of the call shows the request in the transcript."""
        if isinstance(self.screen, CallScreen) \
                and self.screen.call_id == call_id:
            return
        reason = event.get("reason") or event.get("text") or ""
        self.notify(f"{reason}\nOpen the call to answer.".lstrip(),
                    title=f"Call {call_id} asks you to take over",
                    severity="warning", timeout=30, markup=False)

    def _listen_join(self, call_id: str) -> None:
        """Listen in to a call whose agent, or Claude, asks the user to
        listen, while the call is on the screen."""
        if isinstance(self.screen, CallScreen) \
                and self.screen.call_id == call_id \
                and self.audio.mode(call_id) == "agent":
            self.run_worker(self.user_mode_set(call_id, "listen_in"),
                            group="audio")

    async def call_redial(self, call: dict) -> None:
        """Starts the call of the `call.started` event again, and opens the
        new call, with the user listening when the user listened on the last
        call."""
        if is_value_missing(call):
            self.notify("Type the private facts again, no call log holds the "
                        "values")
            self.push_screen(NewCallScreen(call), self.call_open)
            return
        try:
            reply = await self.client.request("call.start",
                                              **start_request(call))
        except ControlError as error:
            self.notify(str(error), severity="error")
            return
        self.call_open(reply["call_id"], self.audio.is_listening)

    def call_open(self, call_id: str | None,
                  want_listen: bool = False) -> None:
        """Opens a call that the form for a new call started, if any. With
        `want_listen`, the user listens in to the call."""
        if call_id is None:
            return
        # A call screen sits directly on the list of calls, so that Escape
        # goes back to the list. A call started from a call, as a retry
        # does, takes the place of that call.
        if isinstance(self.screen, CallScreen):
            self.switch_screen(CallScreen(call_id, want_listen))
        else:
            self.push_screen(CallScreen(call_id, want_listen))

    async def _screens_reset(self, screen: Screen) -> None:
        # Every screen of the old connection goes, with the workers of the
        # screen, which followed the calls on the old connection.
        while len(self.screen_stack) > 1:
            await self.pop_screen()
        await self.push_screen(screen)


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run the terminal interface."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("call_id", nargs="?",
                        help="open this call directly")
    args = parser.parse_args(argv)
    app = AttachApp(args.call_id)
    app.run()
    if app.is_restart:
        # Textual has restored the terminal, so the new process starts on a
        # clean screen.
        os.execv(sys.executable, [sys.executable, *sys.argv])
