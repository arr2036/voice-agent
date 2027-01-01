"""One call in the terminal interface."""

import contextlib
from collections.abc import AsyncIterator

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Footer, Input, Static

from .events import time_parse
from .headset import HeadsetError, RecordingPlayer
from .keypadwidget import Keypad, KeyRoutingScreen
from .newcall import NewCallScreen
from .protocol import ControlError
from .transcript import (RequestLine, Transcript, TranscriptLine, audio_text,
                         log_text, meter_text, recorded_by,
                         take_over_is_asked)

# The change of the headset gain for each press of Ctrl-U or Ctrl-D.
GAIN_STEP_DB = 3.0

# The range of the headset gain.
HEADSET_GAIN_DB_MIN = -20.0
HEADSET_GAIN_DB_MAX = 30.0

# The longest wait for the verdict on a call, which is longer than the daemon
# waits for Claude.
_VERDICT_LIMIT_S = 180

# What the user of this client does on a call, which Ctrl-L and Ctrl-T switch
# to, from each such mode.
_AUDIO_KEYS = {"agent": {"ctrl+l": "listen_in", "ctrl+t": "take_over"},
               "listen_in": {"ctrl+l": "agent", "ctrl+t": "take_over"},
               "take_over": {"ctrl+l": "listen_in", "ctrl+t": "agent"}}


class CallScreen(KeyRoutingScreen):
    """One call: the transcript, the meters, the keypad, and the guidance
    box."""

    DEFAULT_CSS = """
    CallScreen #bottom { height: auto; }
    CallScreen #meters { width: 1fr; height: 100%;
                         content-align: left bottom; }
    """

    # The keys have priority over the guidance box, which takes the focus.
    BINDINGS = [
        # One key, several labels: the screen shows the binding that fits
        # the audio mode of the call.
        Binding("ctrl+l", "audio('ctrl+l', 'listen_in')", "Listen in",
                priority=True),
        Binding("ctrl+l", "audio('ctrl+l', 'agent')", "Stop listening",
                priority=True),
        Binding("ctrl+t", "audio('ctrl+t', 'take_over')", "Take over",
                priority=True),
        Binding("ctrl+t", "audio('ctrl+t', 'agent')", "Hand back",
                priority=True),
        # The key shows only while a request to take over waits. Ctrl-T
        # accepts the request.
        Binding("ctrl+f", "request_decline", "Decline", priority=True),
        Binding("ctrl+u", f"gain({GAIN_STEP_DB})", "Louder", priority=True),
        Binding("ctrl+d", f"gain({-GAIN_STEP_DB})", "Quieter", priority=True),
        Binding("ctrl+c", "stop", "Stop the call", priority=True),
        # One key, two labels: the screen shows the binding that fits.
        Binding("ctrl+p", "pause('none')", "Pause", priority=True),
        Binding("ctrl+p", "pause('agent')", "Resume", priority=True),
        Binding("ctrl+r", "replay", "Replay", priority=True),
        Binding("ctrl+r", "replay_stop", "Stop replay", priority=True),
        Binding("ctrl+o", "app.headset_choose", "Headset", priority=True),
        Binding("ctrl+e", "retry", "Retry", priority=True),
        Binding("ctrl+y", "redial", "Redial", priority=True),
        Binding("escape", "back", "Calls")]

    def __init__(self, call_id: str, want_listen: bool = False,
                 show_seq: int | None = None) -> None:
        self.call_id = call_id
        self._want_listen = want_listen
        # The event whose line the screen scrolls to, for a search.
        self._show_seq = show_seq

        # The newest `seq` of the call when the screen opened.
        self._replay_end = 0
        # The `seq` of the last event that the screen showed.
        self._seq = 0
        self._details: dict = {}
        self._state = "?"
        self._audio = {"input_mode": "agent", "output_mode": "agent"}
        self._is_on_hold = False
        self._started_at = None
        # The request to take the call over that waits for the user.
        self._request_line: RequestLine | None = None
        self._levels = {"from_line": 0.0, "to_line": 0.0, "is_speech": False}
        self._playing: TranscriptLine | None = None
        self._is_replaying = False
        super().__init__()

    def compose(self) -> ComposeResult:
        """Lays out the call details, the transcript, the meters, and the
        guidance box."""
        yield Static(id="header")
        yield Transcript(is_at_line=self._show_seq is not None)
        # The keypad sits in the bottom right, beside the meters.
        with Horizontal(id="bottom"):
            yield Static(id="meters")
            yield Keypad()
        # A letter typed with nothing focused starts the text, which a
        # selection on focus would replace with the next letter.
        yield Input(placeholder="Guidance for the agent. Press ⏎ to send.",
                    select_on_focus=False)
        yield Footer()

    def on_mount(self) -> None:
        """Starts following the call."""
        self._header_show()
        self._meters_show()
        # The worker belongs to the screen, so leaving the screen cancels
        # the worker, and the subscription ends.
        self.run_worker(self._follow(), exclusive=True)

    async def _follow(self) -> None:
        async for event in self.app.client.subscribe(
                self.call_id, on_subscribed=self._replay_end_set):
            self._event_show(event)
            self._seq = event.get("seq", self._seq)
            if event.get("seq", 0) >= self._replay_end:
                self._answer_check()
                if self._show_seq is not None:
                    self._transcript.line_show(self._show_seq)
                    self._show_seq = None
        self._transcript.line_add(TranscriptLine(Text("The stream ended.", "dim")))
        if self._state == "ended":
            await self._verdict_follow()

    async def _verdict_follow(self) -> None:
        """Show the verdict of a call that has just ended. The subscription
        ends before Claude has judged the call. The subscription to a call
        that ended earlier already returns any verdict."""
        # An older daemon, without the `call.verdict` event, refuses the
        # request. A daemon that stops ends the request.
        with contextlib.suppress(ControlError):
            reply = await self.app.client.request(
                "call.wait", call_id=self.call_id, seq_pos=self._seq,
                event={"call.verdict": {}}, timeout_s=_VERDICT_LIMIT_S)
            for event in reply["event"]:
                self._event_show(event)

    def _replay_end_set(self, seq: int) -> None:
        self._replay_end = seq

    @property
    def _is_local(self) -> bool:
        """Whether the user of a client is the other person."""
        return self._details.get("to", "").startswith("local:")

    def _answer_check(self) -> None:
        """Opens the headset for a call that the user has just started or
        opened: to answer a `local:` call that rings, or to listen in to a
        call that the user redialled while listening."""
        if self._state == "ended" or self.app.audio.call_id == self.call_id:
            self._want_listen = False
        elif self._is_local and self._state == "ringing":
            self._want_listen = False
            self.run_worker(self.app.local_answer(self.call_id),
                            group="audio")
        elif self._want_listen:
            self._want_listen = False
            self.run_worker(self.app.user_mode_set(self.call_id, "listen_in"),
                            group="audio")

    def levels_show(self, from_line: float, to_line: float) -> None:
        """Shows the levels of the audio that this client plays and
        records."""
        self._levels = {**self._levels, "from_line": from_line,
                        "to_line": to_line}
        self._meters_show()

    def user_mode_show(self) -> None:
        """Shows what the user of this client does on the call."""
        self._header_show()
        self._meters_show()
        self.refresh_bindings()

    def _event_show(self, event: dict) -> None:
        # The line of an audio.modify event names the change from the
        # settings before the event.
        audio_before, is_on_hold = self._audio, self._is_on_hold
        match event["type"]:
            case "audio.levels":
                # While the headset is on the call, the meters follow the
                # audio of the headset. The speech detector runs in the
                # daemon.
                self._levels = {**self._levels,
                                "is_speech": event["is_speech"]} \
                    if self.app.audio.call_id == self.call_id else event
                self._meters_show()
                return
            case "call.started":
                self._details = event
                self._audio = event["audio"]
                self._started_at = time_parse(event["time"])
            case "call.state":
                self._state = event["state"]
                # The agent can speak during a hold, and the call stays on
                # hold until the agent listens for speech again.
                if self._state in ("listening.hold", "listening.speech",
                                   "ended"):
                    self._is_on_hold = self._state == "listening.hold"
                if self._state == "ended":
                    self._controls_hide()
                    # No `audio.levels` event follows the end of a call, so the
                    # meters would hold the last reading.
                    self._levels = {"from_line": 0.0, "to_line": 0.0,
                                    "is_speech": False}
                    self._meters_show()
            case "audio.modify":
                self._audio = event["audio"]
                self.refresh_bindings()
            case "line.interrupted":
                # Nobody heard the queued pieces, so the transcript drops the
                # words of the pieces.
                self._transcript.lines_remove(event["unplayed_said_seq"])
        # While the agent has the call, the keypad collects keys for the
        # agent.
        self.query_one(Keypad).is_collecting = \
            self._audio["output_mode"] == "agent"
        self._header_show()
        if self._started_at is None:
            return
        seconds = (time_parse(event["time"]) - self._started_at) \
            .total_seconds()
        line = log_text(event, seconds, audio_before, is_on_hold)
        if take_over_is_asked(event) \
                and self._audio["output_mode"] != "user":
            request_line = RequestLine(line, event)
            self._transcript.line_add(request_line)
            self._request_set(request_line)
            return
        if self._request_line is not None \
                and self._request_line.is_answered_by(event):
            self._request_set(None)
        if line is not None:
            self._transcript.line_add(TranscriptLine(line, recorded_by(event),
                                          event.get("seq")))

    def _request_set(self, line: RequestLine | None) -> None:
        # A newer request replaces an older one.
        if self._request_line is not None:
            self._request_line.close()
        self._request_line = line
        self._header_show()
        self.refresh_bindings()

    @property
    def _transcript(self) -> Transcript:
        return self.query_one(Transcript)

    def playback_toggle(self, line: TranscriptLine) -> None:
        """Plays the recording of `line`, or stops the recording when
        `line` plays. Any other playback, a replay included, stops first."""
        is_playing = line is self._playing
        self._playback_stop()
        if is_playing:
            return
        self._playback_run(self._play_one(line))

    def action_replay(self) -> None:
        """Plays the recording of every line in order."""
        self._playback_stop()
        self._playback_run(self._replay())

    def action_replay_stop(self) -> None:
        """Stops the replay."""
        self._playback_stop()

    def _playback_run(self, playback) -> None:
        # One playback runs at a time, so a new playback stops the one
        # before.
        self.run_worker(playback, group="playback", exclusive=True)

    async def _play_one(self, line: TranscriptLine) -> None:
        async with self._player_open() as player:
            if not await self._play(player, line):
                # The recording of a piece of the agent exists once the piece
                # has played.
                self.notify("The recording of the line is not written yet, "
                            "the line is still playing on the call")

    async def _replay(self) -> None:
        self._is_replaying = True
        self.refresh_bindings()
        try:
            async with self._player_open() as player:
                # A line whose recording does not exist yet, such as the
                # piece that plays on the call now, is left out.
                for line in self._transcript.lines:
                    if line.recorded is not None:
                        await self._play(player, line)
        finally:
            self._is_replaying = False
            self.refresh_bindings()

    @contextlib.asynccontextmanager
    async def _player_open(self) -> AsyncIterator[RecordingPlayer]:
        """Open the speaker for recordings. A speaker that does not open, or
        a daemon that goes away, ends the playback with a message."""
        try:
            async with self.app.player_create(self._recording_levels) \
                    as player:
                yield player
        except (HeadsetError, ControlError) as error:
            self.notify(str(error), severity="error")

    def _recording_levels(self, peak: float) -> None:
        # The recording shows on the meter of the party that the recording
        # holds. A live call keeps the meters.
        if self._state != "ended" and self.app.audio.call_id \
                == self.call_id:
            return
        is_other = self._playing is not None \
            and self._playing.recorded == "other"
        self.levels_show(peak if is_other else 0.0,
                         0.0 if is_other else peak)

    async def _play(self, player: RecordingPlayer,
                    line: TranscriptLine) -> bool:
        """Play the recording of a line, and return whether the recording
        exists."""
        recording = await self.app.client.recording_read(self.call_id,
                                                         line.seq)
        if recording is None:
            return False
        line.scroll_visible()
        self._playing = line
        line.add_class("-playing")
        try:
            await player.play(recording)
        finally:
            line.remove_class("-playing")
            self._recording_levels(0.0)
            self._playing = None
        return True

    def _playback_stop(self) -> None:
        """Stops the recording that plays, and the replay, if any."""
        self.workers.cancel_group(self, "playback")

    def on_unmount(self) -> None:
        """Stops the recording when the screen closes."""
        self._playback_stop()

    def _controls_hide(self) -> None:
        # An ended call takes no guidance or keys, and cannot stop or pause.
        self.query_one(Input).display = False
        self.query_one(Keypad).display = False
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        """Leaves out the keys that steer the call once the call has ended,
        and an audio key that would not change the modes."""
        is_ended = self._state == "ended"
        if (action in ("stop", "pause", "audio", "gain") and is_ended) \
                or (action == "request_decline"
                    and self._request_line is None):
            return False
        match action:
            case "gain":
                return self._gain_is_allowed(parameters[0])
            case "replay" | "replay_stop":
                return self._is_replaying == (action == "replay_stop")
            case "pause":
                return self._is_paused == (parameters[0] == "agent")
            case "audio":
                key, target = parameters
                # On a `local:` call the user is on the call already.
                return not self._is_local \
                    and _AUDIO_KEYS[self._user_mode][key] == target
        return True

    def _gain_is_allowed(self, step_db: float) -> bool:
        return HEADSET_GAIN_DB_MIN <= self.app.audio.gain_db + step_db \
            <= HEADSET_GAIN_DB_MAX

    @property
    def _is_paused(self) -> bool:
        """Whether the agent is paused, with `output_mode` `none`, so that
        nobody speaks to the other person."""
        return self._audio["output_mode"] == "none"

    @property
    def _user_mode(self) -> str:
        """What the user of this client does on the call: a key of
        `_AUDIO_KEYS`."""
        return self.app.audio.mode(self.call_id)

    def _header_show(self) -> None:
        goal = self._details.get("brief", {}).get("goal", "")
        self.query_one("#header", Static).update(Text.assemble(
            (f"{self.call_id}  ", "bold"), (self._state, "bold yellow"),
            ("  PAUSED" if self._state == "listening.paused" else "",
             "bold red"),
            ("  ON HOLD" if self._state == "listening.hold" else "",
             "bold magenta"),
            # The buttons of the request scroll away as the call goes on.
            ("  ASKS YOU TO TAKE OVER" if self._request_line else "",
             "bold yellow"),
            f"  to {self._details.get('to', '?')}  ",
            (audio_text(self._audio, self.app.audio.gain_db
                        if self.app.audio.call_id == self.call_id
                        else None), "dim"),
            f"\n{goal}"))

    def _meters_show(self) -> None:
        # During a take-over, the voice that goes to the line is the user's.
        speaker = "You" if self._audio["output_mode"] == "user" else "Agent"
        self.query_one("#meters", Static).update(Text("\n").join([
            meter_text("Them", self._levels["from_line"], "from the line",
                       self._levels["is_speech"]),
            meter_text(speaker, self._levels["to_line"], "to the line")]))

    async def _request(self, command: str, **fields) -> None:
        try:
            await self.app.client.request(command, call_id=self.call_id,
                                          **fields)
        except ControlError as error:
            self.notify(str(error), severity="error")

    async def on_keypad_pressed(self, message: Keypad.Pressed) -> None:
        """Presses the clicked key on the call."""
        await self._request("call.assist", keys=message.key)

    async def on_keypad_entered(self, message: Keypad.Entered) -> None:
        """Passes the keys collected while the agent had the call to the
        agent, which presses the keys at once."""
        await self._request("call.assist",
                            text=f"The user typed {message.keys} on the "
                                 f"keypad. Press the keys {message.keys} "
                                 "now.")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """Sends the guidance in the box to the agent."""
        text = event.value.strip()
        if text:
            await self._request("call.assist", text=text)
        event.input.clear()

    async def action_audio(self, _key: str, target: str) -> None:
        """Switches what the user does: nothing, listen in, or take over.

        `_key` names the key of the binding, for `check_action`.
        """
        # A take-over answers the request that waits, if any.
        assist_id = self._request_line.assist_id \
            if self._request_line and target == "take_over" else None
        await self.app.user_mode_set(self.call_id, target, assist_id)

    async def action_request_decline(self) -> None:
        """Tells the agent that the user does not take over. A request from
        Claude takes no answer, so only the buttons go."""
        assist_id = self._request_line.assist_id
        if assist_id is None:
            self._request_set(None)
            return
        await self._request(
            "call.assist", assist_id=assist_id,
            text="The user cannot take over the call. Carry on with the "
                 "call yourself.")

    def action_gain(self, step_db: float) -> None:
        """Raises or lowers the headset gain on the voice of the other person
        by `step_db`."""
        self.app.audio.gain_set(self.app.audio.gain_db + step_db)

    async def action_redial(self) -> None:
        """Starts this call again, with the same details."""
        if self._details:
            await self.app.call_redial(self._details)

    def action_retry(self) -> None:
        """Opens the form for a new call, filled from this call."""
        if self._details:
            self.app.push_screen(NewCallScreen(self._details),
                                 self.app.call_open)

    async def action_stop(self) -> None:
        """Stops the call, or quits on a second Ctrl-C."""
        if self.app.interrupt_press():
            return
        await self._request("call.stop", reason="stopped from the terminal")

    async def action_pause(self, output_mode: str) -> None:
        """Pauses the agent with `output_mode` `none`, or resumes the agent
        with `output_mode` `agent`."""
        await self._request("call.assist", audio={"output_mode": output_mode})

    def action_back(self) -> None:
        """Goes back to the list of calls. The call carries on."""
        self.app.pop_screen()
