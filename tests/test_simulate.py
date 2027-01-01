"""Tests for the simulated caller."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from voice_agent import simulate
from voice_agent.events import EventBus
from voice_agent.pcm import SPEAKING_RATE
from voice_agent.simulate import CallerLine, CallerTurn


class _Voice:
    """Renders every text as a tenth of a second of a tone."""

    async def caller_speak(self, _text: str, _voice: str) -> np.ndarray:
        """Return the tone at the speaking rate."""
        return np.full(SPEAKING_RATE // 10, 0.5, np.float32)


class CallerLineTest(unittest.IsolatedAsyncioTestCase):
    """The caller, against an agent whose states the test publishes."""

    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, value in (("INTERRUPT_AFTER_S", 0), ("TURN_GAP_S", 0),
                            ("REPLY_TIMEOUT_S", 2)):
            patch = mock.patch.object(simulate, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.events = EventBus(Path(folder.name) / "call.jsonl")
        self.enterContext(self.events)
        self.caller = CallerLine(_Voice(), self.events)
        self.heard = asyncio.Queue()
        frames = asyncio.create_task(self._frames_read())
        self.addCleanup(frames.cancel)

    async def _frames_read(self) -> None:
        # Puts one item on `heard` for each run of sound from the caller.
        was_sound = False
        async for frame in self.caller.frames():
            is_sound = bool(np.abs(frame).max() > 0.1)
            if was_sound and not is_sound:
                self.heard.put_nowait(None)
            was_sound = is_sound

    def _state(self, state: str) -> None:
        self.events.publish("call.state", state=state)

    def _errors(self) -> list[dict]:
        return [event for event in self.events.backlog
                if event["type"] == "call.error"]

    async def test_interrupts_the_reply_to_the_turn(self) -> None:
        script = (CallerTurn("Who is this?", interruption="Stop there."),)
        play = asyncio.create_task(self.caller.play(script))
        async with asyncio.timeout(5):
            await self.heard.get()
            self._state("speaking")
            # The agent never stops by itself, so only an interruption of
            # this reply makes more sound.
            await self.heard.get()
            self._state("listening.speech")
            self._state("speaking")
            self._state("listening.speech")
            await play
        self.assertEqual(self._errors(), [])

    async def test_a_reply_in_a_pause_does_not_answer_the_turn(self) -> None:
        script = (CallerTurn("Okay,", 0.3, "which number?"),
                  CallerTurn("Bye."))
        play = asyncio.create_task(self.caller.play(script))
        async with asyncio.timeout(5):
            await self.heard.get()
            self._state("speaking")
            self._state("listening.speech")
            await self.heard.get()
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(self.heard.get(), 0.5)
            self._state("speaking")
            self._state("listening.speech")
            await self.heard.get()
            self._state("ended")
            await play
        self.assertEqual(self._errors(), [])

    async def test_answers_a_user_who_has_taken_over(self) -> None:
        script = (CallerTurn("Which number?"), CallerTurn("Thanks."),
                  CallerTurn("Bye."))
        play = asyncio.create_task(self.caller.play(script))
        async with asyncio.timeout(5):
            await self.heard.get()
            # 1. The user cuts the agent off. The caller waits for the user.
            self._state("speaking")
            self._state("listening.user")
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(self.heard.get(), 0.4)
            self.events.publish("line.said", by="user", text="One hundred.",
                                audio_path=None)
            await self.heard.get()
            # 2. The agent gets the call back, and the caller waits for the
            # agent again.
            self._state("listening.speech")
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(self.heard.get(), 0.4)
            self._state("speaking")
            self._state("listening.speech")
            await self.heard.get()
            self._state("ended")
            await play
        self.assertEqual(self._errors(), [])

    async def test_moves_on_when_the_agent_does_not_reply(self) -> None:
        with mock.patch.object(simulate, "REPLY_TIMEOUT_S", 0.1):
            await self.caller.play((CallerTurn("Hello?"),))
        self.assertEqual([event["code"] for event in self._errors()],
                         ["simulated.no_reply"])


if __name__ == "__main__":
    unittest.main()
