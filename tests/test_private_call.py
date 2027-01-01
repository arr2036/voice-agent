"""Tests of calls that give out a private fact: the value reaches the other
person, and reaches neither Claude nor the folder of the call."""

import asyncio
import json
import tempfile
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile
from test_conversation import FakeClient, FakeSpeech

from voice_agent.abstract_line import AbstractLine
from voice_agent.brief import CallBrief
from voice_agent.call import Call, CallResources, CallStart
from voice_agent.conversation import PAUSE_FRAMES
from voice_agent.private_fact import PrivateFacts
from voice_agent.settings import AudioSettings, CallSettings
from voice_agent.speech import VAD_FRAME_SAMPLES

TIMEOUT_S = 5
# Every way in which the value "4821" could show up in a file or a request.
SECRETS = ("4821", "4 8 2 1", "Four eight", "four eight")


class RecordingSpeech(FakeSpeech):
    """Notes the words that the voice says."""

    def __init__(self) -> None:
        super().__init__()
        self.said: list[str] = []
        # What speech recognition hears in the voice, for each try.
        self.checks: list[str] = []
        self._is_voice_checked = False

    async def speak(self, text: str) -> np.ndarray:
        """Return one loud clip, which the next transcription checks."""
        self.said.append(text)
        self._is_voice_checked = True
        return np.full(2400, 0.5, dtype=np.float32)

    async def transcribe(self, audio: np.ndarray) -> str:
        """Return the words of the voice after `speak`, or of the turn."""
        if self._is_voice_checked:
            self._is_voice_checked = False
            return self.checks.pop(0) if self.checks else "4821"
        return await super().transcribe(audio)

    async def speak_stream(self, text: str, _turn=None):
        """Yield one loud chunk."""
        self.said.append(text)
        yield np.full(2400, 0.5, dtype=np.float32)


class ScriptLine(AbstractLine):
    """A line whose frames the test feeds, and that plays each chunk at once.

    With `has_tones`, the line plays keys as tones in the audio.
    """

    def __init__(self, on_drained, has_tones: bool) -> None:
        super().__init__(True)
        self._on_drained = on_drained
        self._has_tones = has_tones
        self._queue: asyncio.Queue = asyncio.Queue()
        self._playing = 0
        self.keys: list[str] = []
        # Whether the line was private at each chunk.
        self.private: list[bool] = []

    async def __aenter__(self) -> "ScriptLine":
        return self

    async def __aexit__(self, *exc) -> None:
        pass

    async def _frames(self) -> AsyncIterator[np.ndarray]:
        while True:
            yield await self._queue.get()
            self._queue.task_done()

    async def feed(self, is_speech: bool, count: int) -> None:
        """Feed frames, and return once the call has handled the frames."""
        for _ in range(count):
            self._queue.put_nowait(np.full(
                VAD_FRAME_SAMPLES, 0.1 if is_speech else 0.0, np.float32))
        await self._queue.join()

    @property
    def names(self) -> tuple[str, str]:
        return ("test", "test")

    @property
    def is_playing(self) -> bool:
        return self._playing > 0

    @property
    def underflows(self) -> int:
        return 0

    def write(self, chunk: np.ndarray) -> None:
        self.private.append(self.is_private)
        self._playing += 1
        asyncio.get_running_loop().call_soon(self._played)

    def _played(self) -> None:
        self._playing -= 1
        if not self._playing:
            self._on_drained()

    def keys_press(self, keys: str) -> None:
        self.keys.append(keys)
        if self._has_tones:
            super().keys_press(keys)

    def clear(self) -> None:
        pass


class PrivateCallTest(unittest.IsolatedAsyncioTestCase):
    """A call whose brief has the private fact "PIN"."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.speech = RecordingSpeech()
        self.client = FakeClient("")
        self.line: ScriptLine = None
        self.has_tones = False
        self.call = Call("20270101T120000Z", CallStart(
            "simulated:", CallBrief("Ask about the account.", private_fact={
                "PIN": {"source": "text"}}),
            CallSettings(AudioSettings(save=True), debug=True), "user",
            PrivateFacts({"PIN": "4821"})), CallResources(
                self.speech, SimpleNamespace(beta=SimpleNamespace(
                    messages=SimpleNamespace(stream=self._stream))),
                self.path))

    def _stream(self, **request):
        self.requests.append(json.dumps(
            {name: request[name] for name in ("system", "messages", "tools")}))
        return self.client.stream(**request)

    async def asyncSetUp(self) -> None:
        self.requests: list[str] = []

        def line_create(_to, context) -> ScriptLine:
            self.line = ScriptLine(context.on_drained, self.has_tones)
            return self.line

        # The test plays the turns faster than real time, so the time for the
        # echo would reach into the next turn.
        for patch in (mock.patch("voice_agent.call.line_create", line_create),
                      mock.patch("voice_agent.abstract_line._ECHO_S", 0)):
            patch.start()
            self.addCleanup(patch.stop)

    async def test_a_fact_and_a_key_go_out_in_order(self) -> None:
        async with asyncio.timeout(TIMEOUT_S), self.call:
            run = asyncio.create_task(self.call.run())
            self.speech.heard = "Enter your PIN, then press pound."
            final = SimpleNamespace(stop_reason="tool_use", content=[
                SimpleNamespace(type="tool_use", id="toolu_1",
                                name="fact_send",
                                input={"name": "PIN", "by": "keys"}),
                SimpleNamespace(type="tool_use", id="toolu_2",
                                name="keys_press",
                                input={"keys": "#", "reason": "pound"})])
            with mock.patch("test_conversation.FakeStream.get_final_message",
                            mock.AsyncMock(return_value=final)):
                await self.line.feed(True, 10)
                await self.line.feed(False, PAUSE_FRAMES)
                await self.client.asked.wait()
                await self.line.feed(False, 60)
                await self.call.conversation.agent_silence(want_cut=False)
            self.call.stop("user", "client.requested")
            await run
        self.assertEqual(self.line.keys, ["4821", "#"])
        self.assertEqual([(event["keys"], event["fact"]) for event
                          in self.call.events.backlog
                          if event["type"] == "line.keys"],
                         [(None, "PIN"), ("#", None)])

    async def _turn(self, heard: str, text: str, **tool) -> None:
        """Play one turn of the other person, and the reply of the agent."""
        self.speech.heard = heard
        self.client = FakeClient(text)
        if tool:
            self.client.tool_use = SimpleNamespace(
                type="tool_use", id="toolu_1", name="fact_send", input=tool)
        await self.line.feed(True, 10)
        await self.line.feed(False, PAUSE_FRAMES)
        await self.client.asked.wait()
        await self.line.feed(False, 60)
        await self.call.conversation.agent_silence(want_cut=False)

    async def _call_play(self, *turns: tuple[str, str, dict]) -> list[dict]:
        async with asyncio.timeout(TIMEOUT_S), self.call:
            run = asyncio.create_task(self.call.run())
            for heard, text, tool in turns:
                await self._turn(heard, text, **tool)
            self.call.stop("user", "client.requested")
            await run
        for secret in SECRETS:
            for request in self.requests:
                self.assertNotIn(secret, request)
            for path in self.path.rglob("*"):
                if path.is_file():
                    self.assertNotIn(secret.encode(), path.read_bytes(), path)
        return self.call.events.backlog

    def _said(self) -> list[tuple[str, str]]:
        return [(event["by"], event["text"])
                for event in self.call.events.backlog
                if event["type"] == "line.said"]

    def _fragment_level(self, text: str) -> float:
        """Return the peak of the recording of a `line.said` event."""
        path, = [event["audio_path"] for event in self.call.events.backlog
                 if event["type"] == "line.said" and event["text"] == text]
        return float(np.abs(soundfile.read(path)[0]).max())

    async def test_the_voice_says_the_fact_and_nothing_keeps_the_fact(
            self) -> None:
        self.speech.checks = ["4 8 2 1 8 8"]
        await self._call_play(
            ("What is the PIN?", "Sure, it's", {"name": "PIN",
                                                "by": "voice"}),
            ("So 4 8 2 1, right?", "Yes, that's right.", {}),
            ("Thank you.", "Bye.", {}))
        # The first try had a wrong digit, so the voice said the fact again.
        self.assertEqual(self.speech.said.count("Four eight two one."), 2)
        self.assertEqual(self._said(), [
            ("other", "What is the PIN?"), ("agent", "Sure, it's"),
            ("agent", "[PIN]"), ("other", "So [PIN], right?"),
            ("agent", "Yes, that's right."), ("other", "Thank you."),
            ("agent", "Bye.")])
        # The line was private for the fact alone.
        self.assertEqual(self.line.private, [False, True, False, False])
        for text, is_silent in (("What is the PIN?", False),
                                ("Sure, it's", False), ("[PIN]", True),
                                ("So [PIN], right?", True),
                                ("Yes, that's right.", False),
                                ("Thank you.", False)):
            with self.subTest(text):
                self.assertEqual(self._fragment_level(text) == 0, is_silent)
        # The whole-call recordings: the first and the last turn of the
        # other person stay, and the read-back is silent.
        heard = soundfile.read(self.path / self.call.call_id / "them.flac")[0]
        self.assertEqual(np.count_nonzero(heard), 20 * VAD_FRAME_SAMPLES)
        # Claude learns what became of the fact, and sees no label in the
        # words of the agent.
        self.assertIn("The other person heard PIN.", self.requests[1])
        self.assertNotIn("it's [PIN]", self.requests[1])
        self.assertIn("So [PIN], right?", self.requests[1])

    async def test_the_keys_enter_the_fact(self) -> None:
        for self.has_tones in (False, True):
            with self.subTest(has_tones=self.has_tones):
                self.setUp()
                events = await self._call_play(
                    ("Enter your PIN.", "", {"name": "PIN", "by": "keys"}),
                    ("Thank you.", "", {}))
                self.assertEqual(self.line.keys, ["4821"])
                keys, = [event for event in events
                         if event["type"] == "line.keys"]
                self.assertEqual((keys["by"], keys["keys"], keys["fact"]),
                                 ("agent", None, "PIN"))
                self.assertEqual(self.line.private[:1],
                                 [True] if self.has_tones else [])
                self.assertFalse(self.line.is_private)
                self.assertIn("PIN went in on the keypad.", self.requests[1])

    async def test_a_fact_that_cannot_go_out_gets_another_reply(self) -> None:
        self.call.start.facts.update({"PIN": "blue 4821"})
        async with asyncio.timeout(TIMEOUT_S), self.call:
            run = asyncio.create_task(self.call.run())
            await self._turn("Enter your PIN.", "", name="PIN", by="keys")
            # The agent replies again, without a turn of the other person.
            self.client.tool_use = None
            while len(self.requests) < 2:
                await self.line.feed(False, 1)
            self.call.stop("user", "client.requested")
            await run
        self.assertEqual(self.line.keys, [])
        self.assertIn("not a number that a keypad can enter",
                      self.requests[1])

    async def test_the_words_of_the_user_hide_the_fact(self) -> None:
        async with asyncio.timeout(TIMEOUT_S), self.call:
            run = asyncio.create_task(self.call.run())
            await self.line.feed(False, 1)
            self.call._user_said("It is 4821.", np.ones(1600, np.float32))
            self.call.stop("user", "client.requested")
            await run
        self.assertEqual(self._said(), [("user", "It is [PIN].")])
        self.assertEqual(self._fragment_level("It is [PIN]."), 0)


if __name__ == "__main__":
    unittest.main()
