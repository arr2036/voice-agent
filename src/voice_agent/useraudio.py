"""What the user of a client does on the calls, and the headset for it.

The user listens in to a call, takes a call over, or answers a `local:` call.
`UserAudio` sends the requests to the daemon, and opens and closes the
headset. One headset serves one call at a time.
"""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable

from .callheadset import CallHeadset
from .headsetsettings import HeadsetSettings
from .protocol import ControlClient, ControlError


class UserAudio:
    """The user of this client on the calls of one daemon.

    `on_levels` receives the levels from the line and to the line while the
    headset is on a call. `on_change` runs when the mode of the user on a
    call changes. `before_open` returns once no other audio of this program
    plays, which opening the headset would cut off.
    """

    def __init__(self, settings: HeadsetSettings,
                 on_levels: Callable[[float, float], None],
                 on_change: Callable[[], None],
                 before_open: Callable[[], Awaitable[None]]) -> None:
        self.settings = settings
        self._on_levels = on_levels
        self._on_change = on_change
        self._before_open = before_open

        # The connection to the daemon, set by the owner for each connection.
        self.client: ControlClient | None = None
        # The gain on the other person, and whether the user listened on the
        # last call, both of which the next call starts with.
        self.gain_db = 0.0
        self.is_listening = False
        self._headset: CallHeadset | None = None
        self._taken_call_id: str | None = None
        # The `seq` of the event that recorded the take-over. An older event
        # says nothing about the take-over.
        self._taken_seq = 0
        # One change at a time opens or closes the headset.
        self._lock = asyncio.Lock()
        self._endings: set[asyncio.Task] = set()

    @property
    def call_id(self) -> str | None:
        """The call that the headset is on, or None."""
        return None if self._headset is None else self._headset.call_id

    def mode(self, call_id: str) -> str:
        """Return what the user does on a call: "take_over", "listen_in", or
        "agent" when the agent has the call alone."""
        if call_id == self._taken_call_id:
            return "take_over"
        return "listen_in" if call_id == self.call_id else "agent"

    async def mode_set(self, call_id: str, target: str,
                       assist_id: int | None = None) -> None:
        """Change what the user does on a call. `assist_id` names the assist
        request that a take-over answers.

        A take-over mutes the agent first, and then opens the headset. A user
        who takes over wants to stop the agent, even when the headset then
        fails to open. In that case `mode_set()` raises `HeadsetError`, and
        the take-over stays.
        """
        async with self._lock:
            self.is_listening = target != "agent"
            if target == "take_over":
                await self._take_over(call_id, assist_id)
            elif self.mode(call_id) == "take_over":
                await self._hand_back()
            if target == "agent":
                await self._headset_close()
            else:
                await self._headset_open(call_id, is_callee=False)
                self._headset.is_talking = target == "take_over"
            self._on_change()

    async def answer(self, call_id: str) -> None:
        """Answer a `local:` call, as the other person."""
        async with self._lock:
            await self._headset_open(call_id, is_callee=True)
            self._on_change()

    def gain_set(self, gain_db: float) -> None:
        """Set the gain, in decibels, on the voice of the other person."""
        self.gain_db = gain_db
        if self._headset is not None:
            self._headset.gain_set(gain_db)
        self._on_change()

    async def settings_set(self, settings: HeadsetSettings) -> None:
        """Use other devices, at once on a call."""
        async with self._lock:
            self.settings = settings
            if self._headset is not None:
                await self._headset.devices_change(settings, self.gain_db)
            elif self._taken_call_id is not None:
                # The headset did not open for the take-over.
                await self._headset_open(self._taken_call_id,
                                         is_callee=False)
                self._headset.is_talking = True
                self._on_change()

    def event_take(self, call_id: str, event: dict) -> None:
        """Take an event of a call, which can end the take-over: another
        client can pause the call or hand the call back."""
        if call_id != self._taken_call_id:
            return
        match event["type"]:
            case "audio.modify" if event["seq"] > self._taken_seq \
                    and event["audio"]["output_mode"] != "user":
                self._taken_end()
            case "call.state" if event["state"] == "ended":
                self._taken_end()

    async def reset(self) -> None:
        """Close the headset after the connection to the daemon has ended,
        which also ended the audio sessions and the take-over."""
        async with self._lock:
            self.client = None
            self._taken_call_id = None
            await self._headset_close()

    async def _take_over(self, call_id: str, assist_id: int | None) -> None:
        if self._taken_call_id not in (None, call_id):
            await self._hand_back()
        answer = {} if assist_id is None else {"assist_id": assist_id}
        reply = await self.client.request("call.assist", call_id=call_id,
                                          audio={"output_mode": "user"},
                                          **answer)
        self._taken_call_id = call_id
        self._taken_seq = reply["seq"]
        self._on_change()

    async def _hand_back(self) -> None:
        call_id = self._taken_call_id
        self._taken_end()
        await self.client.request("call.assist", call_id=call_id,
                                  audio={"output_mode": "agent"})

    def _taken_end(self) -> None:
        self._taken_call_id = None
        if self._headset is not None:
            self._headset.is_talking = self._headset.is_callee
        self._on_change()

    async def _headset_open(self, call_id: str, is_callee: bool) -> None:
        if self.call_id == call_id:
            return
        await self._headset_close()
        await self._before_open()
        headset = CallHeadset(self.client, call_id, is_callee,
                              self._on_levels, self._headset_ended)
        await headset.open(self.settings, self.gain_db)
        self._headset = headset

    async def _headset_close(self) -> None:
        if self._headset is None:
            return
        headset, self._headset = self._headset, None
        await headset.close()
        if self.client is not None:
            # The call, or the connection, can end at the same time.
            with contextlib.suppress(ControlError):
                await self.client.request("audio.close",
                                          call_id=headset.call_id)

    def _headset_ended(self, headset: CallHeadset) -> None:
        # The headset calls from a task of the headset, which closing the
        # headset cancels.
        task = asyncio.create_task(self._ended_close(headset))
        self._endings.add(task)
        task.add_done_callback(self._endings.discard)

    async def _ended_close(self, headset: CallHeadset) -> None:
        async with self._lock:
            if self._headset is headset:
                await self._headset_close()
                self._on_change()
