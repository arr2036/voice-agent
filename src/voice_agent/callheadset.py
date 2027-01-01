"""The headset of the user on one call, which joins the streams of an audio
session to the devices of this computer."""

import asyncio
import contextlib
from collections.abc import Callable

import numpy as np

from .audio import Levels
from .callaudio import CallAudio
from .headset import Headset
from .headsetsettings import HeadsetSettings


class CallHeadset:
    """The headset of the user on one call.

    `client` is the `ControlClient` of the connection. `on_levels` receives
    the peaks of the audio from the line and to the line. `on_ended` runs
    when the daemon ends the audio, such as at the end of the call.

    The microphone goes to the daemon only while `is_talking` is set, which
    the owner sets for a take-over, and for a `local:` call, where the user
    is the other person (`is_callee`).
    """

    def __init__(self, client, call_id: str, is_callee: bool,
                 on_levels: Callable[[float, float], None],
                 on_ended: Callable[[], None]) -> None:
        self._client = client
        self.call_id = call_id
        self._is_callee = is_callee
        self._on_levels = on_levels
        self._on_ended = on_ended

        self.is_talking = is_callee
        self._headset: Headset | None = None
        self._stack = contextlib.AsyncExitStack()
        self._tasks: list[asyncio.Task] = []
        self._played: Levels = (0.0, 0.0)
        self._spoken = 0.0

    async def open(self, settings: HeadsetSettings, gain_db: float) -> None:
        """Open the headset, then the audio session.

        A headset that does not open raises `HeadsetError`, and a session
        that the daemon refuses raises `ControlError`. Either leaves nothing
        open.
        """
        async with contextlib.AsyncExitStack() as stack:
            self._headset = await stack.enter_async_context(
                Headset(settings, gain_db, self._levels_play))
            audio = await self._client.audio_open(self.call_id)
            # The headset and the session are open, so leaving this block
            # keeps them open.
            self._stack = stack.pop_all()
        self._tasks = [asyncio.create_task(self._voices_run(audio)),
                       asyncio.create_task(self._microphone_run(audio))]

    async def close(self) -> None:
        """Close the headset. The caller ends the audio session, which a lost
        connection has ended already."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._stack.aclose()

    def gain_set(self, gain_db: float) -> None:
        """Set the gain on the voice of the other person."""
        self._headset.gain_set(gain_db)

    async def _voices_run(self, audio: CallAudio) -> None:
        async for other, agent in audio.voices():
            self._headset.play(other, agent)
        self._on_ended()

    async def _microphone_run(self, audio: CallAudio) -> None:
        async for frame in self._headset.frames():
            if not self.is_talking:
                continue
            audio.microphone_write(frame)
            self._spoken = float(np.abs(frame).max())
            self._levels_publish()

    def _levels_play(self, levels: Levels) -> None:
        self._played = levels
        self._levels_publish()

    def _levels_publish(self) -> None:
        other, agent = self._played
        if self._is_callee:
            self._on_levels(self._spoken, agent)
        elif self.is_talking:
            self._on_levels(other, self._spoken)
        else:
            self._on_levels(other, agent)
