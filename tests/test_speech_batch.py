"""Tests for the batch that renders the speech of several calls at once."""

import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_audio.lm.models.llama import Model, ModelArgs
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_logits_processors

from voice_agent import orpheus
from voice_agent.orpheus import (AUDIO_TOKENS_START, CODE_OFFSET,
                                 CODES_PER_FRAME, END_OF_SPEECH,
                                 REPETITION_PENALTY, REPETITION_TOKENS,
                                 START_OF_SPEECH, Speech, SpeechBatch)
from voice_agent.recognition import Recognizer
from voice_agent.speech import SpeechEngine
from voice_agent.synthesis import ORPHEUS, SentenceRenderer, Synthesizer

VOCABULARY = AUDIO_TOKENS_START + 512
TIMEOUT_S = 10


class FakeGenerator:
    """Writes `frames` frames for each speech, one token for each step."""

    def __init__(self, frames: int = 4) -> None:
        self._tokens = [START_OF_SPEECH] + [CODE_OFFSET] * (
            frames * CODES_PER_FRAME) + [END_OF_SPEECH]
        self.left: dict[int, list[int]] = {}
        self.prompts: list[list[int]] = []
        self.error: Exception | None = None
        self.is_closed = False
        # A test clears the gate to stop the thread inside a step.
        self.gate = threading.Event()
        self.gate.set()
        # How many speeches each step rendered.
        self.speeches_by_step: list[int] = []

    def insert(self, prompts: list[list[int]], _max: list[int]) -> list[int]:
        """Add one prompt."""
        self.prompts += prompts
        uid = len(self.prompts)
        self.left[uid] = list(self._tokens)
        return [uid]

    def remove(self, uids: list[int]) -> None:
        """Drop the speeches."""
        for uid in uids:
            del self.left[uid]

    def next(self) -> tuple[list, list[SimpleNamespace]]:
        """Write one token for each speech, or fail as the test asks."""
        self.gate.wait()
        if self.error is not None:
            raise self.error
        self.speeches_by_step.append(len(self.left))
        responses = []
        for uid, tokens in list(self.left.items()):
            token = tokens.pop(0)
            if not tokens:
                del self.left[uid]
            responses.append(SimpleNamespace(
                uid=uid, token=token, finish_reason=None if tokens else "stop"))
        return [], responses

    def close(self) -> None:
        """Note the close."""
        self.is_closed = True


def _frames_decode(_codes: list[int], start: int, end: int) -> np.ndarray:
    """Return one loud sample for each frame."""
    return np.ones(end - start, np.float32)


def _lines_split(text: str) -> list[str]:
    """Return the lines with words."""
    return [line for line in text.split("\n") if line.strip()]


def _prompt_create(_model, segment: str, _voice: str | None
                   ) -> tuple[list[int], int]:
    """Return one token for each character."""
    return [ord(letter) for letter in segment], 1000


class AbstractBatchTest(unittest.IsolatedAsyncioTestCase):
    """Replaces every part that needs a model.

    The fakes keep the tests from importing the Orpheus module of mlx-audio,
    because the import loads the decoder, and can download the decoder.
    """

    def setUp(self) -> None:
        self.generators: list[FakeGenerator] = []
        for name, fake in (("_generator_create", self._generator_create),
                           ("_segments_split", _lines_split),
                           ("_prompt_create", _prompt_create),
                           ("_decode", _frames_decode)):
            patch = mock.patch.object(orpheus, name, fake)
            patch.start()
            self.addCleanup(patch.stop)

    def _generator_create(self, _model) -> FakeGenerator:
        self.generators.append(FakeGenerator())
        return self.generators[-1]


class SpeechBatchTest(AbstractBatchTest):
    """The speeches of a batch join, leave, and fail."""

    def setUp(self) -> None:
        super().setUp()
        self.batch = SpeechBatch(None)

    def _run(self) -> None:
        while self.batch.is_active:
            self.batch.step()

    def test_each_speech_gets_the_chunks_of_the_speech(self) -> None:
        first: list = []
        second: list = []
        self.batch.join(Speech("One.", None, first.append))
        self.batch.step()
        self.batch.join(Speech("Two.", None, second.append))
        self._run()
        for steps in (first, second):
            self.assertEqual(sum(len(audio) for audio, _ in steps), 4)
            self.assertEqual([is_final for _, is_final in steps],
                             [False] * (len(steps) - 1) + [True])

    def test_the_lines_of_a_text_render_one_after_the_other(self) -> None:
        audio = self.batch.render("One.\nTwo.", None)
        self.assertEqual(len(audio), 8)
        self.assertEqual(len(self.generators[0].prompts), 2)

    def test_a_text_without_words_ends_at_once(self) -> None:
        self.assertEqual(len(self.batch.render(" \n ", None)), 0)

    def test_a_speech_that_leaves_gets_no_more_audio(self) -> None:
        steps: list = []
        others: list = []
        speech = Speech("One.", None, steps.append)
        self.batch.join(speech)
        self.batch.join(Speech("Two.", None, others.append))
        self.batch.step()
        self.batch.leave(speech)
        self.batch.leave(speech)
        self._run()
        self.assertEqual(steps, [])
        self.assertTrue(others[-1][1])

    def test_a_failure_ends_every_speech_and_the_next_speech_works(
            self) -> None:
        steps: list = []
        error = RuntimeError("no memory")
        self.batch.join(Speech("One.", None, steps.append))
        self.batch.join(Speech("Two.", None, steps.append))
        self.batch.fail(error)
        self.assertEqual(steps, [error, error])
        self.assertTrue(self.generators[0].is_closed)
        self.assertFalse(self.batch.is_active)
        self.assertEqual(len(self.batch.render("Three.", None)), 4)


class EngineBatchTest(AbstractBatchTest):
    """The engine runs the batch on the synthesis thread."""

    async def asyncSetUp(self) -> None:
        self.engine = SpeechEngine()

        def synthesizer_load(synthesizer: Synthesizer) -> None:
            # pylint: disable-next=protected-access
            synthesizer._renderer = SpeechBatch(None)

        for owner, name, fake in (
                (Synthesizer, "_load", synthesizer_load),
                (Recognizer, "_load", lambda _: None),
                (SpeechEngine, "_vad_load", lambda _: None),
                (SpeechEngine, "_music_load", lambda _: None)):
            patch = mock.patch.object(owner, name, fake)
            patch.start()
            self.addCleanup(patch.stop)
        await self.engine.__aenter__()
        self.addAsyncCleanup(self.engine.__aexit__)
        self.generator = self.generators[0]
        # A failed test must not leave the thread stopped.
        self.addCleanup(self.generator.gate.set)

    async def _only_speech_check(self, text: str) -> None:
        """Speak `text`, and check that no other speech is in the batch."""
        self.generator.gate.set()
        before = len(self.generator.speeches_by_step)
        async with asyncio.timeout(TIMEOUT_S):
            await self.engine.speak(text)
        # The thread handles the drop before the thread handles `text`.
        self.assertEqual(self.generator.left, {})
        self.assertEqual(self.generator.speeches_by_step[before:][-1], 1)

    async def test_two_replies_render_at_the_same_time(self) -> None:
        self.generator.gate.clear()
        tasks = [asyncio.create_task(self.engine.speak(text))
                 for text in ("One.", "Two.")]
        await asyncio.sleep(0)
        self.generator.gate.set()
        async with asyncio.timeout(TIMEOUT_S):
            audio = await asyncio.gather(*tasks)
        self.assertEqual([len(part) for part in audio], [4, 4])
        self.assertEqual(max(self.generator.speeches_by_step), 2)

    async def test_the_end_of_a_turn_drops_the_speech_of_the_turn(
            self) -> None:
        turn = object()
        stream = self.engine.speak_stream("One.", turn)
        async with asyncio.timeout(TIMEOUT_S):
            await anext(stream)
        self.generator.gate.clear()
        self.engine.turn_end(turn)
        await self._only_speech_check("Two.")
        await stream.aclose()

    async def test_a_cancelled_reply_leaves_the_batch(self) -> None:
        self.generator.gate.clear()
        task = asyncio.create_task(self.engine.speak("One."))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self._only_speech_check("Two.")

    async def test_the_simulated_caller_shares_the_batch(self) -> None:
        async with asyncio.timeout(TIMEOUT_S):
            audio = await self.engine.caller_speak("One.", "tara")
        self.assertEqual(len(audio), 4)
        self.assertEqual(len(self.generators), 1)

    async def test_a_failed_step_reaches_the_reply_and_the_next_reply_works(
            self) -> None:
        self.generator.error = ValueError("the GPU failed")
        async with asyncio.timeout(TIMEOUT_S):
            with self.assertRaises(RuntimeError) as caught:
                await self.engine.speak("One.")
            self.assertIsInstance(caught.exception.__cause__, ValueError)
            self.assertEqual(len(await self.engine.speak("Two.")), 4)

    async def test_a_failed_recovery_does_not_stop_the_thread(self) -> None:
        self.generator.error = ValueError("no memory")
        with mock.patch.object(orpheus, "_generator_create",
                               side_effect=ValueError("still no memory")):
            async with asyncio.timeout(TIMEOUT_S):
                for _ in range(2):
                    with self.assertRaises(RuntimeError):
                        await self.engine.speak("One.")
        async with asyncio.timeout(TIMEOUT_S):
            self.assertEqual(len(await self.engine.speak("Two.")), 4)

    async def test_a_line_that_cannot_join_fails_the_reply(self) -> None:
        insert = self.generator.insert

        def first_insert(*args) -> list[int]:
            self.generator.insert = mock.Mock(
                side_effect=ValueError("no memory"))
            return insert(*args)

        self.generator.insert = first_insert
        async with asyncio.timeout(TIMEOUT_S):
            with self.assertRaises(RuntimeError):
                await self.engine.speak("One.\nTwo.")

    async def test_a_speech_that_cannot_join_fails_the_reply(self) -> None:
        self.generator.insert = mock.Mock(side_effect=ValueError("no memory"))
        async with asyncio.timeout(TIMEOUT_S):
            with self.assertRaises(RuntimeError):
                await self.engine.speak("One.")

    async def test_the_first_chunk_waits_longer_beside_another_speech(
            self) -> None:
        alone_s = self.engine.first_chunk_hold_s(10.0)
        streams = [self.engine.speak_stream(text, text)
                   for text in ("One.", "Two.")]
        async with asyncio.timeout(TIMEOUT_S):
            for stream in streams:
                await anext(stream)
        self.assertGreater(self.engine.first_chunk_hold_s(10.0), alone_s)
        for stream in streams:
            await stream.aclose()
        self.assertEqual(self.engine.first_chunk_hold_s(10.0), alone_s)


class ChatterboxCallerTest(unittest.IsolatedAsyncioTestCase):
    """The simulated caller has an Orpheus voice beside a Chatterbox agent."""

    async def asyncSetUp(self) -> None:
        self.load_gate = threading.Event()
        self.addCleanup(self.load_gate.set)
        self.loads = 0
        self.load_error: Exception | None = None

        def load(synthesizer: Synthesizer) -> None:
            # pylint: disable-next=protected-access
            if synthesizer._model_name == ORPHEUS:
                self.loads += 1
                self.load_gate.wait()
                if self.load_error is not None:
                    raise self.load_error
            voice = SimpleNamespace(generate=lambda _text, **_options: iter(
                [SimpleNamespace(audio=np.ones(4, np.float32))]))
            # pylint: disable-next=protected-access
            synthesizer._renderer = SentenceRenderer(voice)

        for owner, name, fake in (
                (Synthesizer, "_load", load),
                (Recognizer, "_load", lambda _: None),
                (SpeechEngine, "_vad_load", lambda _: None),
                (SpeechEngine, "_music_load", lambda _: None)):
            patch = mock.patch.object(owner, name, fake)
            patch.start()
            self.addCleanup(patch.stop)
        self.engine = SpeechEngine(voice="chatterbox")
        await self.engine.__aenter__()
        self.addAsyncCleanup(self.engine.__aexit__)

    async def test_the_end_of_one_call_keeps_the_voice_for_the_others(
            self) -> None:
        first, second = (asyncio.create_task(
            self.engine.caller_speak("One.", "tara")) for _ in range(2))
        await asyncio.sleep(0)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.load_gate.set()
        async with asyncio.timeout(TIMEOUT_S):
            self.assertEqual(len(await second), 4)
        self.assertEqual(self.loads, 1)

    async def test_the_next_call_loads_the_voice_again_after_a_failure(
            self) -> None:
        self.load_gate.set()
        self.load_error = OSError("no model")
        async with asyncio.timeout(TIMEOUT_S):
            with self.assertRaises(OSError):
                await self.engine.caller_speak("One.", "tara")
            self.load_error = None
            self.assertEqual(
                len(await self.engine.caller_speak("One.", "tara")), 4)

    async def test_a_voice_that_did_not_load_does_not_stop_the_shutdown(
            self) -> None:
        self.load_gate.set()
        self.load_error = OSError("no model")
        async with asyncio.timeout(TIMEOUT_S):
            with self.assertRaises(OSError):
                await self.engine.caller_speak("One.", "tara")
        # The cleanup of the test closes the engine, and fails on an error.

    async def test_a_second_speech_does_not_lengthen_the_first_wait(
            self) -> None:
        alone_s = self.engine.first_chunk_hold_s(10.0)
        streams = [self.engine.speak_stream(text, text)
                   for text in ("One.", "Two.")]
        async with asyncio.timeout(TIMEOUT_S):
            for stream in streams:
                await anext(stream)
        self.assertEqual(self.engine.first_chunk_hold_s(10.0), alone_s)
        for stream in streams:
            await stream.aclose()


def _tiny_model_create() -> Model:
    """Return a small Llama model with random weights.

    As in Orpheus, the quantized embedding is also the output layer.
    """
    mx.random.seed(7)
    model = Model(ModelArgs(
        model_type="llama", hidden_size=64, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=2, head_dim=32,
        rms_norm_eps=1e-5, vocab_size=VOCABULARY, num_key_value_heads=2,
        tie_word_embeddings=True))
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def _audio_sampler(scores: mx.array) -> mx.array:
    """Return the audio token with the eighth highest score.

    A small change of a score can change which token is eighth. A step that
    scores the tokens in another way soon writes other tokens.
    """
    audio = scores[:, AUDIO_TOKENS_START - VOCABULARY:]
    return mx.argsort(audio, axis=-1)[:, -8]


class AudioStepTest(unittest.TestCase):
    """The faster step picks the tokens that the step of mlx-lm picks."""

    def _tokens(self, model: Model, is_faster: bool
                ) -> dict[int, list[int]]:
        offset = 0 if is_faster else AUDIO_TOKENS_START

        def sampler(scores: mx.array) -> mx.array:
            # The first token of a speech always comes from the step of
            # mlx-lm, which scores the whole vocabulary.
            is_whole = scores.shape[-1] == VOCABULARY
            return _audio_sampler(scores) + (
                AUDIO_TOKENS_START if is_whole else offset)

        generator = BatchGenerator(
            model, max_tokens=60, sampler=sampler,
            logits_processors=make_logits_processors(
                None, REPETITION_PENALTY, REPETITION_TOKENS),
            completion_batch_size=4, prefill_batch_size=1)
        if is_faster:
            # pylint: disable=protected-access
            generator._generation_batch = orpheus._audio_batch_create(
                model, sampler)
        written: dict[int, list[int]] = {}
        prompts = [[5, 6, 7], [9, 8, 7, 6, 5, 4], [11, 12]]
        # The speeches join at different steps, and have different lengths.
        for step in range(150):
            if step % 20 == 0 and prompts:
                generator.insert([prompts.pop(0)], [60 - step])
            for response in generator.next()[1]:
                written.setdefault(response.uid, []).append(response.token)
        generator.close()
        return written

    def test_the_faster_step_picks_the_same_tokens(self) -> None:
        model = _tiny_model_create()
        expected = self._tokens(model, False)
        self.assertEqual([len(tokens) for tokens in expected.values()],
                         [60, 40, 20])
        self.assertGreater(len(set(expected[0])), 5)
        self.assertEqual(self._tokens(model, True), expected)


if __name__ == "__main__":
    unittest.main()
