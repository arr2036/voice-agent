"""Render Orpheus speech for several replies at once, in chunks that start small

A reply starts to play when the first chunk of the reply arrives. Each later
chunk must arrive before the audio already queued finishes playing. Because
Orpheus renders a frame of 85 ms faster than the frame plays, the queued audio
covers the render time of the next chunk while the chunks grow slowly. The
chunks start at 3 frames and grow to 7 frames, as `CHUNK_FRAMES` sets.

`SpeechBatch` renders the speech of every call in one batch. A step of the
batch writes one token for each speech in the batch, and a step for
`BATCH_SIZE` speeches takes less than twice as long as a step for one. A
speech can join or leave the batch between any two steps. A speech waits for
another speech only when the batch is full.

`BatchGenerator` of `mlx_lm` runs the batch. `_audio_batch_create()` replaces
the step of `BatchGenerator` with a step that scores only the audio tokens,
because the step of `mlx_lm` is too slow for four speeches in real time.

The code uses parts of `mlx_lm` and `mlx_audio` that are not in the documented
interface of either package. After an update of `mlx_lm`, compare
`_audio_batch_create()` with `GenerationBatch._step`. After an update of
`mlx_audio`, compare this module with `Model.generate` in
`mlx_audio.tts.models.llama.llama`. The sampling settings, the split into
segments, and the token limit must match.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

# The largest number of speeches that render at once. Each added speech makes
# a step slower, and a larger batch renders audio no faster than the audio
# plays. A speech that finds the batch full waits until a segment of another
# speech ends. The next segment of a long speech waits in the same queue.
BATCH_SIZE = 4

# The number of frames in each chunk, in order. The last size repeats for
# every later chunk. In a full batch, 7 frames take about 0.55 s to render.
# The third chunk must arrive before the first two chunks, 0.68 s of audio,
# finish playing. The wait that `SpeechEngine.first_chunk_hold_s()` adds
# before playback covers a third chunk of 7 frames, but not of 9 frames.
CHUNK_FRAMES = (3, 5, 7)

# Orpheus writes 7 codes for each frame.
CODES_PER_FRAME = 7
# The decoder needs this many frames of context on each side of a chunk.
# With the context, the chunk decodes to the same audio as in a decode of the
# whole segment.
CONTEXT_FRAMES = 2
# Orpheus writes `START_OF_SPEECH`, then the codes, then `END_OF_SPEECH`.
# Each code token is the code plus `CODE_OFFSET`.
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
CODE_OFFSET = 128266
# Every token from `AUDIO_TOKENS_START` on is an audio token, or a mark around
# the text or the audio. Orpheus never writes `AUDIO_TOKENS_START` itself.
AUDIO_TOKENS_START = 128256

# The sampling settings of `Model.generate`.
TEMPERATURE = 0.6
TOP_P = 0.8
REPETITION_PENALTY = 1.3
REPETITION_TOKENS = 20
# The number of steps between two clears of the MLX cache, as in
# `Model.generate`.
CACHE_CLEAR_STEPS = 50


class FrameChunker:
    """Collect the codes of one segment, and report when a chunk is ready

    The first chunk is ready when the chunk holds `sizes[0]` frames and
    `CONTEXT_FRAMES` more frames follow the chunk. The second chunk needs
    `sizes[1]` frames, and so on. The last size repeats for every later
    chunk.
    """

    def __init__(self, sizes: tuple[int, ...] = CHUNK_FRAMES):
        self._sizes = iter(sizes)
        self._size_last = sizes[-1]

        self.codes: list[int] = []
        self._is_speech = False
        self._target = next(self._sizes)
        self._decoded = 0

    def push(self, token: int) -> tuple[int, int] | None:
        """Add a token, and return the (start, end) frames of any ready chunk"""
        if token == START_OF_SPEECH:
            self._is_speech = True
            return None
        if not self._is_speech:
            return None
        self.codes.append(token - CODE_OFFSET)
        if len(self.codes) % CODES_PER_FRAME:
            return None
        end = len(self.codes) // CODES_PER_FRAME - CONTEXT_FRAMES
        if end - self._decoded < self._target:
            return None
        self._target = next(self._sizes, self._size_last)
        return self._chunk_take(end)

    def rest(self) -> tuple[int, int] | None:
        """Return the (start, end) frames that no chunk holds yet, if any"""
        end = len(self.codes) // CODES_PER_FRAME
        return self._chunk_take(end) if end > self._decoded else None

    def _chunk_take(self, end: int) -> tuple[int, int]:
        start = self._decoded
        self._decoded = end
        return start, end


@dataclass(eq=False)
class Speech:
    """One text to speak, and where the audio goes

    `deliver` gets `(audio, is_final)` pairs, or the exception that ended the
    speech. The last pair has a true `is_final` and holds no audio.
    `SpeechBatch` calls `deliver` on the thread that runs the batch.
    """

    text: str
    voice: str | None
    deliver: Callable[[tuple[np.ndarray, bool] | Exception], None]
    # The parts of the text that have not joined the batch yet. A long text
    # has several, and the parts render one after the other.
    segments: list[str] = field(default_factory=list)
    chunker: FrameChunker = field(default_factory=FrameChunker)


class SpeechBatch:
    """Renders several speeches at once, one step at a time

    Create, use, and close a batch on one thread, because MLX ties arrays to
    the thread that made the arrays.
    """

    def __init__(self, model) -> None:
        self._model = model
        self._generator = _generator_create(model)
        # The speeches in the batch, and the speeches that wait for a place,
        # by the id that the generator gives each segment.
        self._speeches: dict[int, Speech] = {}
        self._steps = 0

    @property
    def is_active(self) -> bool:
        """Whether any speech still renders"""
        return bool(self._speeches)

    def join(self, speech: Speech) -> None:
        """Add a speech, to render as soon as the batch has a place

        A text without words ends the speech before `join` returns.
        """
        speech.segments = _segments_split(speech.text)
        self._segment_start(speech)

    def leave(self, speech: Speech) -> None:
        """Drop a speech. A speech that is not in the batch changes nothing"""
        for uid, other in list(self._speeches.items()):
            if other is speech:
                self._generator.remove([uid])
                del self._speeches[uid]

    def step(self) -> None:
        """Write a token for each speech that renders, and deliver the chunks

        A step also processes the prompt of a speech that joins, and then
        takes longer.
        """
        import mlx.core as mx  # pylint: disable=import-outside-toplevel

        _, responses = self._generator.next()
        self._steps += 1
        if self._steps % CACHE_CLEAR_STEPS == 0:
            mx.clear_cache()
        for response in responses:
            speech = self._speeches[response.uid]
            if response.token != END_OF_SPEECH:
                self._chunk_deliver(speech,
                                    speech.chunker.push(response.token))
            if response.finish_reason is not None:
                self._chunk_deliver(speech, speech.chunker.rest())
                # The speech stays in `_speeches` until the next segment has
                # joined, so that `fail()` reaches the speech when the join
                # fails.
                self._segment_start(speech)
                del self._speeches[response.uid]

    def fail(self, error: Exception) -> None:
        """End every speech with `error`, and start again with an empty batch

        A failed step leaves the batch in an unknown state.
        """
        speeches = list(self._speeches.values())
        self._speeches.clear()
        for speech in speeches:
            speech.deliver(error)
        self._generator.close()
        self._generator = _generator_create(self._model)

    def render(self, text: str, voice: str | None) -> np.ndarray:
        """Render `text`, and return the whole speech

        The call steps the batch until every speech in the batch ends.
        """
        steps: list = []
        self.join(Speech(text, voice, steps.append))
        while self.is_active:
            self.step()
        return np.concatenate([audio for audio, _ in steps])

    def close(self) -> None:
        """Give back the memory limit that the generator raised"""
        self._generator.close()

    def _segment_start(self, speech: Speech) -> None:
        """Queue the next segment of the speech, or end the speech"""
        if not speech.segments:
            speech.deliver((np.zeros(0, np.float32), True))
            return
        prompt, max_tokens = _prompt_create(
            self._model, speech.segments.pop(0), speech.voice)
        speech.chunker = FrameChunker()
        uid, = self._generator.insert([prompt], [max_tokens])
        self._speeches[uid] = speech

    @staticmethod
    def _chunk_deliver(speech: Speech, frames: tuple[int, int] | None) -> None:
        if frames is not None:
            speech.deliver((_decode(speech.chunker.codes, *frames), False))


def _segments_split(text: str) -> list[str]:
    """Return the parts of `text` that Orpheus renders one at a time"""
    # The import runs at the first call, because importing `mlx_audio` takes
    # seconds and loads the decoder.
    # pylint: disable-next=import-outside-toplevel
    from mlx_audio.tts.models.llama import llama
    return [segment for line in text.split("\n") if line.strip()
            for segment in llama.split_long_segment(line)]


def _prompt_create(model, segment: str, voice: str | None
                   ) -> tuple[list[int], int]:
    """Return the prompt for `segment`, and the largest number of tokens that
    the speech can have"""
    # pylint: disable-next=import-outside-toplevel
    from mlx_audio.tts.models.llama import llama
    prompt = model.prepare_input_ids(segment, voice or llama.DEFAULT_VOICE,
                                     None)
    text_tokens = len(model.tokenizer(segment).input_ids)
    return prompt.squeeze(0).tolist(), \
        max(llama.MIN_MAX_TOKENS, llama.MAX_TOKENS_PER_TEXT_TOKEN * text_tokens)


def _generator_create(model):
    """Return a `BatchGenerator` of `mlx_lm` for Orpheus"""
    # pylint: disable=import-outside-toplevel
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    sampler = make_sampler(TEMPERATURE, TOP_P)
    generator = BatchGenerator(
        model, stop_tokens=[[END_OF_SPEECH]], sampler=sampler,
        logits_processors=make_logits_processors(None, REPETITION_PENALTY,
                                                 REPETITION_TOKENS),
        completion_batch_size=BATCH_SIZE, prefill_batch_size=1)
    # `BatchGenerator` computes the first token of a new speech in a separate
    # `GenerationBatch`, then adds the speech to `_generation_batch`.
    # pylint: disable-next=protected-access
    generator._generation_batch = _audio_batch_create(model, sampler)
    return generator


def _audio_batch_create(model, sampler):
    """Return an empty `GenerationBatch` with a faster step

    The step differs from `GenerationBatch._step` in four ways:

    1. The output layer scores only the audio tokens, a fifth of the
       vocabulary.
    2. The repetition penalty applies to the whole batch in one operation.
    3. The step returns None for each log probability, because no caller
       reads the log probabilities.
    4. Every speech uses `sampler` and the repetition settings of this module.
       The step ignores a sampler or a logits processor passed to `insert()`.
    """
    # The imports run at the first call, because importing `mlx_lm` takes
    # seconds.
    # pylint: disable=import-outside-toplevel
    import mlx.core as mx
    from mlx_lm.generate import GenerationBatch

    # Orpheus uses the embedding as the output layer.
    layer = model.model.embed_tokens
    head = [mx.contiguous(layer[name][AUDIO_TOKENS_START:])
            for name in ("weight", "scales", "biases")]
    mx.eval(head)

    class AudioBatch(GenerationBatch):
        """A batch that writes only audio tokens"""

        def _step(self) -> tuple[list[int], list[None]]:
            inputs = self._next_tokens
            hidden = self.model.model(inputs[:, None], cache=self.prompt_cache)
            scores = mx.quantized_matmul(
                hidden[:, -1, :], *head, transpose=True,
                group_size=layer.group_size, bits=layer.bits)

            # The penalty reads the last tokens of each speech. `inputs` holds
            # the newest token, which `self.tokens` gets at the end of the
            # step. A token below `AUDIO_TOKENS_START`, such as a text token
            # of the prompt, counts as `AUDIO_TOKENS_START`. Orpheus never
            # writes `AUDIO_TOKENS_START`, so the penalty has no effect.
            before = np.full((len(self.uids), REPETITION_TOKENS - 1),
                             AUDIO_TOKENS_START, np.int32)
            for row, tokens in zip(before, self.tokens):
                last = tokens[-len(row):]
                row[len(row) - len(last):] = last
            recent = mx.concatenate(
                [mx.array(before), inputs[:, None].astype(mx.int32)], axis=1)
            recent = mx.maximum(recent - AUDIO_TOKENS_START, 0)
            picked = mx.take_along_axis(scores, recent, axis=-1)
            picked = mx.where(picked < 0, picked * REPETITION_PENALTY,
                              picked / REPETITION_PENALTY)
            scores = mx.put_along_axis(scores, recent, picked, axis=-1)

            scores = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
            self._current_tokens = inputs
            self._next_tokens = sampler(scores) + AUDIO_TOKENS_START
            self._current_logprobs = [None] * len(self.uids)
            self._next_logprobs = [None] * len(self.uids)
            # The GPU computes the next tokens while the caller handles the
            # tokens in `inputs`.
            mx.async_eval(self._next_tokens)
            values = inputs.tolist()
            for tokens, value in zip(self.tokens, values):
                tokens.append(value)
            return values, self._current_logprobs

    return AudioBatch.empty(model, sampler)


def _decode(codes: list[int], start: int, end: int) -> np.ndarray:
    """Decode frames [start, end) of `codes`, with the context frames"""
    # pylint: disable-next=import-outside-toplevel
    from mlx_audio.tts.models.llama import llama

    first = max(0, start - CONTEXT_FRAMES)
    last = min(len(codes) // CODES_PER_FRAME, end + CONTEXT_FRAMES)
    layers = llama.codes_to_layers(
        codes[first * CODES_PER_FRAME:last * CODES_PER_FRAME])
    audio = llama.snac_model.decode_range(layers, start - first, end - first,
                                          CONTEXT_FRAMES, CONTEXT_FRAMES)
    return np.asarray(audio.squeeze(-1)[0], dtype=np.float32)
