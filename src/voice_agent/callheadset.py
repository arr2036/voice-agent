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

    The microphone goes to the daemon only while `is_talking` is set. The
    owner sets `is_talking` for a take-over. On a `local:` call the user is
    the other person (`is_callee`), and always talks.
    """

    def __init__(self, client, call_id: str, is_callee: bool,
                 on_levels: Callable[[float, float], None],
                 on_ended: Callable[["CallHeadset"], None]) -> None:
        self._client = client
        self.call_id = call_id
        self.is_callee = is_callee
        self._on_levels = on_levels
        self._on_ended = on_ended

        self.is_talking = is_callee
        self._devices = contextlib.AsyncExitStack()
        # None while the devices change.
        self._headset: Headset | None = None
        self._audio: CallAudio | None = None
        self._voices: asyncio.Task | None = None
        self._microphone: asyncio.Task | None = None
        self._played: Levels = (0.0, 0.0)
        self._spoken = 0.0

    async def open(self, settings: HeadsetSettings, gain_db: float) -> None:
        """Open the headset, then the audio session.

        A headset that does not open raises `HeadsetError`, and a session
        that the daemon refuses raises `ControlError`. Either leaves nothing
        open. The headset opens first, so that no other client sees the user
        listen before the user can hear.
        """
        await self._headset_open(settings, gain_db)
        try:
            self._audio = await self._client.audio_open(self.call_id)
        except BaseException:
            await self._headset_close()
            raise
        self._voices = asyncio.create_task(self._voices_run())
        self._microphone = asyncio.create_task(self._microphone_run())

    async def close(self) -> None:
        """Close the headset. The caller ends the audio session, which a lost
        connection has ended already."""
        self._voices.cancel()
        await asyncio.gather(self._voices, return_exceptions=True)
        await self._headset_close()

    async def devices_change(self, settings: HeadsetSettings,
                             gain_db: float) -> None:
        """Open the headset again with other settings, and keep the audio
        session. A headset that does not open raises `HeadsetError`, and a
        later change of the devices tries again."""
        await self._headset_close()
        await self._headset_open(settings, gain_db)
        self._microphone = asyncio.create_task(self._microphone_run())

    def gain_set(self, gain_db: float) -> None:
        """Set the gain on the voice of the other person."""
        if self._headset is not None:
            self._headset.gain_set(gain_db)

    async def _headset_open(self, settings: HeadsetSettings,
                            gain_db: float) -> None:
        self._headset = await self._devices.enter_async_context(
            Headset(settings, gain_db, self._levels_play))

    async def _headset_close(self) -> None:
        if self._microphone is not None:
            self._microphone.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._microphone
            self._microphone = None
        self._headset = None
        await self._devices.aclose()

    async def _voices_run(self) -> None:
        async for other, agent in self._audio.voices():
            if self._headset is not None:
                self._headset.play(other, agent)
        self._on_ended(self)

    async def _microphone_run(self) -> None:
        async for frame in self._headset.frames():
            if not self.is_talking:
                continue
            self._audio.microphone_write(frame)
            self._spoken = float(np.abs(frame).max())
            self._levels_publish()

    def _levels_play(self, levels: Levels) -> None:
        self._played = levels
        self._levels_publish()

    def _levels_publish(self) -> None:
        other, agent = self._played
        if self.is_callee:
            self._on_levels(self._spoken, agent)
        elif self.is_talking:
            self._on_levels(other, self._spoken)
        else:
            self._on_levels(other, agent)
