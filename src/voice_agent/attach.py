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
Ctrl-C stops the selected call, and Ctrl-Q quits. Ctrl-S on the form starts the
call and opens the call, and Escape goes back to the list.

When the agent or Claude asks the user to take a call over, a prompt shows
above whichever screen is open. Ctrl-G takes the call over, and Ctrl-F
declines.

The headset stays on a call when the user goes back to the list. Quitting
during a take-over ends the call, because the other person would hear nobody.

On any screen, Ctrl-C twice within `QUIT_WINDOW_S` quits. The first Ctrl-C
still stops a running call.

`voice-agent attach <call_id>` opens the call directly.
"""

import argparse
import contextlib
import os
import sys
import time
from collections.abc import Callable, Coroutine
from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Static
from textual.worker import WorkerCancelled, WorkerFailed

from .assistprompt import AssistPrompt, TakeOverRequest
from .audio import devices_refresh
from .callscreen import CallScreen
from .callselectscreen import CallSelectScreen
from .folderwatch import FolderWatch
from .headset import HeadsetError, RecordingPlayer
from .headsetscreen import HeadsetScreen
from .headsetsettings import (ATTACH_SETTINGS_PATH, HeadsetSettings,
                              headset_settings_load, headset_settings_save)
from .newcall import start_request
from .paths import SOCKET_PATH
from .protocol import (PROTOCOL_VERSION, ControlClient, ControlError,
                       DaemonAbsentError)
from .useraudio import UserAudio

# The most seconds between two presses of Ctrl-C that quit the app.
QUIT_WINDOW_S = 1.0

class _DaemonOldError(ControlError):
    """The daemon speaks an older protocol than attach."""


class WaitScreen(Screen):
    """Shown while no daemon answers on the control socket."""

    BINDINGS = [Binding("ctrl+q", "app.quit", "Quit")]

    def __init__(self, reason: str) -> None:
        self._reason = reason
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the reason, and what the screen waits for."""
        yield Static(f"{self._reason}\n\nWaiting for the daemon on "
                     f"`{self.app.socket_path}`. Start the daemon with "
                     "`voice-agent daemon`.",
                     id="wait", markup=False)
        yield Footer()


class AttachApp(App):
    """Connects to the daemon as the user, and shows the calls. When no
    daemon answers, or the daemon goes away, the app waits for the daemon
    to create the control socket again, and then connects again."""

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
    BINDINGS = [Binding("ctrl+c", "interrupt", "Quit", show=False),
                # The answers to a prompt work on every screen, before any
                # key of the screen.
                Binding("ctrl+g", "assist_accept", "Take over", show=False,
                        priority=True),
                Binding("ctrl+f", "assist_decline", "Decline", show=False,
                        priority=True)]

    def __init__(self, call_id: str | None = None,
                 socket_path: Path = SOCKET_PATH,
                 headset_settings: HeadsetSettings | None = None) -> None:
        self._call_id = call_id
        self.socket_path = socket_path
        # Settings given by the caller serve one run, and the settings in the
        # file stay.
        self.audio = UserAudio(
            headset_settings
            or headset_settings_load(ATTACH_SETTINGS_PATH),
            self._levels_show, self._user_mode_show, self._playback_end)

        self.client: ControlClient = None
        # The requests to take a call over that wait for the user, by call.
        self._requests: dict[str, TakeOverRequest] = {}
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
        # A prompt moves to each screen that opens.
        self.screen_change_signal.subscribe(self, self._prompt_show)
        self.run_worker(self._connect_run(), exclusive=True,
                        group="connection")

    async def on_unmount(self) -> None:
        """Closes the headset before the app exits."""
        await self.audio.reset()

    async def _connect_run(self) -> None:
        # The daemon creates the control socket once the daemon listens, so a
        # change to the folder of the socket is the moment to connect again.
        # The watch starts before each attempt to connect, so a daemon that
        # starts after a failed attempt is never missed.
        self.socket_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Each pass of the loop is one connection to the daemon.
        while True:
            with FolderWatch(self.socket_path.parent) as watch:
                try:
                    async with ControlClient("user",
                                             self.socket_path) as client:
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
                except DaemonAbsentError:
                    reason = "No daemon answered."
                except _DaemonOldError as error:
                    reason = str(error)
                except ControlError as error:
                    reason = f"The daemon refused the connection: {error}."
                self.client = None
                self._requests.clear()
                await self._screens_reset(WaitScreen(reason))
                await watch.changed()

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
        """Take an event of any call, on any screen: a request for the user,
        or the end of a request."""
        self.audio.event_take(call_id, event)
        match event["type"]:
            case "assist.request" if event["mode"] == "take_over":
                self._request_add(TakeOverRequest(
                    call_id, "agent", event["assist_id"], event["reason"]))
            case "assist.request" if event["mode"] == "listen_in":
                self._listen_join(call_id)
            case "assist.action":
                self._assist_action_take(call_id, event)
            case "audio.modify" if event["audio"]["output_mode"] == "user":
                self._request_remove(call_id)
            case "call.state" if event["state"] == "ended":
                self._request_remove(call_id)

    def _assist_action_take(self, call_id: str, event: dict) -> None:
        request = self._requests.get(call_id)
        if request is not None and event["assist_id"] is not None \
                and event["assist_id"] == request.assist_id:
            # A client has answered the request.
            self._request_remove(call_id)
        if event["by"] != "claude" or event["audio"] is None:
            return
        if event["audio"].get("output_mode") == "user":
            self._request_add(TakeOverRequest(call_id, "claude", None,
                                              event["text"] or ""))
        elif "user" in event["audio"].get("input_mode", ""):
            self._listen_join(call_id)

    def assist_open_show(self, entry: dict) -> None:
        """Show a request of the agent that waited before attach connected,
        from a `call.list` entry."""
        for request in entry["assist_open"]:
            if request["mode"] == "take_over":
                self._request_add(TakeOverRequest(
                    entry["call_id"], "agent", request["assist_id"],
                    request["reason"]))

    def _listen_join(self, call_id: str) -> None:
        """Listen in to a call whose agent, or Claude, asks the user to
        listen, while the call is on the screen."""
        if isinstance(self.screen, CallScreen) \
                and self.screen.call_id == call_id \
                and self.audio.mode(call_id) == "agent":
            self.run_worker(self.user_mode_set(call_id, "listen_in"),
                            group="audio")

    def _request_add(self, request: TakeOverRequest) -> None:
        # The newest request of a call replaces an older one.
        if self.audio.mode(request.call_id) != "take_over":
            self._requests[request.call_id] = request
            self._prompt_show(self.screen)

    def _request_remove(self, call_id: str) -> None:
        if self._requests.pop(call_id, None) is not None:
            self._prompt_show(self.screen)

    @property
    def _request(self) -> TakeOverRequest | None:
        """The request that the prompt shows: the oldest."""
        return next(iter(self._requests.values()), None)

    def _prompt_show(self, screen: Screen) -> None:
        """Show the oldest request on `screen`, and on no other screen."""
        request = self._request
        is_shown = False
        for stacked in self.screen_stack:
            for prompt in stacked.query(AssistPrompt):
                if stacked is screen and prompt.request == request:
                    is_shown = True
                else:
                    prompt.remove()
        if request is not None and not is_shown:
            screen.mount(AssistPrompt(request))

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        """Leaves the keys of a prompt to the screen while no prompt
        shows."""
        if action in ("assist_accept", "assist_decline"):
            return self._request is not None
        return super().check_action(action, parameters)

    async def action_assist_accept(self) -> None:
        """Takes over the call of the prompt, and opens the call, unless the
        user is filling in a form."""
        request = self._request
        self._request_remove(request.call_id)
        await self.user_mode_set(request.call_id, "take_over",
                                 request.assist_id)
        screen = self.screen
        if isinstance(screen, CallSelectScreen) or (
                isinstance(screen, CallScreen)
                and screen.call_id != request.call_id):
            self.call_open(request.call_id)

    async def action_assist_decline(self) -> None:
        """Tells the agent that the user does not take over. A request from
        Claude has nothing to answer, so the prompt only closes."""
        request = self._request
        self._request_remove(request.call_id)
        if request.assist_id is None:
            return
        try:
            await self.client.request(
                "call.assist", call_id=request.call_id,
                assist_id=request.assist_id,
                text="The user cannot take over the call. Carry on with the "
                     "call yourself.")
        except ControlError as error:
            self.notify(str(error), severity="error")

    async def call_redial(self, call: dict) -> None:
        """Starts the call of the `call.started` event again, and opens the
        new call, with the user listening when the user listened on the last
        call."""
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
