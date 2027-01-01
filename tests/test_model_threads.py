"""Tests for the recognition thread and for the sentence renderer."""

import asyncio
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from voice_agent.recognition import (BATCH_SIZE, Recognizer, Transcribe,
                                     TurnScore)
from voice_agent.orpheus import Speech
from voice_agent.synthesis import SentenceRenderer

TIMEOUT_S = 10


class FakeRecognizer(Recognizer):
    """Answers with the first sample of each clip, and notes each batch.

    A clip that starts with -1 fails the whole batch.
    """

    def __init__(self) -> None:
        self.batches: list[tuple[str, int]] = []
        self.started = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        super().__init__()

    def _load(self) -> None:
        pass

    def _answer(self, kind: str, clips: list[np.ndarray]) -> list[float]:
        self.batches.append((kind, len(clips)))
        self.started.set()
        self.gate.wait()
        values = [float(clip[0]) for clip in clips]
        if -1.0 in values:
            raise ValueError("a bad turn")
        return values

    def _transcribe(self, clips: list[np.ndarray]) -> list[str]:
        return [str(value) for value in self._answer("words", clips)]

    def _turn_score(self, clips: list[np.ndarray]) -> list[float]:
        return self._answer("score", clips)


def _clip(value: float) -> np.ndarray:
    return np.full(4, value, np.float32)


class RecognizerTest(unittest.TestCase):
    """Turns that wait together run together."""

    def setUp(self) -> None:
        self.recognizer = FakeRecognizer()
        self.recognizer.start().result(TIMEOUT_S)
        self.addCleanup(self.recognizer.close)
        # Cleanups run last first, so that the thread can end.
        self.addCleanup(self.recognizer.gate.set)

    def _post_together(self, messages: list) -> None:
        """Post the messages while the thread is busy with another turn."""
        self.recognizer.gate.clear()
        first = Transcribe(_clip(0.5))
        self.recognizer.post(first)
        self.assertTrue(self.recognizer.started.wait(TIMEOUT_S))
        for message in messages:
            self.recognizer.post(message)
        self.recognizer.gate.set()
        first.result.result(TIMEOUT_S)

    def test_a_turn_alone_does_not_wait(self) -> None:
        message = Transcribe(_clip(1))
        self.recognizer.post(message)
        self.assertEqual(message.result.result(TIMEOUT_S), "1.0")
        self.assertEqual(self.recognizer.batches, [("words", 1)])

    def test_waiting_turns_run_in_batches_and_each_gets_its_own_words(
            self) -> None:
        messages = [Transcribe(_clip(value))
                    for value in range(BATCH_SIZE + 1)]
        self._post_together(messages)
        self.assertEqual([message.result.result(TIMEOUT_S)
                          for message in messages],
                         [f"{value}.0" for value in range(BATCH_SIZE + 1)])
        self.assertEqual(self.recognizer.batches,
                         [("words", 1), ("words", BATCH_SIZE), ("words", 1)])

    def test_the_scores_run_before_the_words(self) -> None:
        words, score = Transcribe(_clip(1)), TurnScore(_clip(2))
        self._post_together([words, score])
        self.assertEqual(words.result.result(TIMEOUT_S), "1.0")
        self.assertEqual(score.result.result(TIMEOUT_S), 2.0)
        self.assertEqual(self.recognizer.batches[1:],
                         [("score", 1), ("words", 1)])

    def test_a_bad_turn_fails_alone(self) -> None:
        good, bad = Transcribe(_clip(1)), Transcribe(_clip(-1))
        self._post_together([good, bad])
        self.assertEqual(good.result.result(TIMEOUT_S), "1.0")
        with self.assertRaises(ValueError):
            bad.result.result(TIMEOUT_S)

    def test_a_cancelled_turn_does_not_run(self) -> None:
        message = Transcribe(_clip(1))
        message.result.cancel()
        self._post_together([message])
        score = TurnScore(_clip(2))
        self.recognizer.post(score)
        score.result.result(TIMEOUT_S)
        self.assertEqual(self.recognizer.batches,
                         [("words", 1), ("score", 1)])

    def test_close_answers_the_turns_that_wait(self) -> None:
        recognizer = FakeRecognizer()
        recognizer.start().result(TIMEOUT_S)
        message = Transcribe(_clip(1))
        recognizer.post(message)
        recognizer.close()
        self.assertEqual(message.result.result(0), "1.0")


class LoadFailureTest(unittest.IsolatedAsyncioTestCase):
    """A model that does not load fails the start."""

    async def test_the_failure_reaches_the_caller_of_start(self) -> None:
        recognizer = FakeRecognizer()

        def load() -> None:
            raise OSError("no model")

        recognizer._load = load  # pylint: disable=protected-access
        async with asyncio.timeout(TIMEOUT_S):
            with self.assertRaises(OSError):
                await asyncio.wrap_future(recognizer.start())


class FakeVoice:
    """Renders each line of a text as one loud sentence, and fails at the word
    'bad'."""

    def generate(self, text: str):
        """Yield one sentence for each line."""
        for line in text.split("\n"):
            if line == "bad":
                raise ValueError("a bad sentence")
            yield SimpleNamespace(audio=np.full(len(line), 0.5, np.float32))


class SentenceRendererTest(unittest.TestCase):
    """Chatterbox speeches take turns, one sentence each."""

    def setUp(self) -> None:
        self.renderer = SentenceRenderer(FakeVoice())
        self.steps: list = []

    def _speech(self, name: str, text: str) -> Speech:
        return Speech(text, None,
                      lambda step: self.steps.append((name, step)))

    def _run(self) -> None:
        while self.renderer.is_active:
            self.renderer.step()

    def test_two_speeches_take_turns(self) -> None:
        self.renderer.join(self._speech("a", "one\ntwo"))
        self.renderer.join(self._speech("b", "three"))
        self._run()
        self.assertEqual([(name, len(audio), is_final)
                          for name, (audio, is_final) in self.steps],
                         [("a", 3, False), ("b", 5, False), ("a", 3, False),
                          ("b", 0, True), ("a", 0, True)])

    def test_a_failure_ends_only_the_speech_that_failed(self) -> None:
        self.renderer.join(self._speech("a", "bad"))
        self.renderer.join(self._speech("b", "three"))
        self._run()
        self.assertIsInstance(self.steps[0][1], ValueError)
        self.assertEqual([name for name, _ in self.steps], ["a", "b", "b"])

    def test_a_speech_that_leaves_gets_no_more_audio(self) -> None:
        speech = self._speech("a", "one\ntwo")
        self.renderer.join(speech)
        self.renderer.step()
        self.renderer.leave(speech)
        self.renderer.leave(speech)
        self.assertFalse(self.renderer.is_active)
        self.assertEqual(len(self.steps), 1)

    def test_render_returns_the_whole_speech(self) -> None:
        self.assertEqual(len(self.renderer.render("one\ntwo", None)), 6)


if __name__ == "__main__":
    unittest.main()
