"""Render Orpheus speech in chunks that start small

A reply starts to play when the first chunk of the reply arrives. Each later
chunk must arrive before the audio already queued finishes playing. Because
Orpheus renders a frame of 85 ms in about 55 ms, the queued audio covers the
render time of the next chunk while the chunks grow slowly. The chunks start
at 3 frames and grow to 9 frames, as `CHUNK_FRAMES` sets.

`Model.generate` in `mlx_audio.tts.models.llama.llama` decodes a chunk each
time a fixed number of tokens arrives. Because the number does not change,
the first chunk waits as long as every later chunk. Each decode in
`Model.generate` also costs about 45 ms more than the decode itself:

1. `parse_output` reads every token generated so far again, one MLX scalar
   at a time.
2. `decode_audio_stream` calls `mx.clear_cache()`. The next decode then
   allocates the freed memory again.

`FrameChunker` collects the codes as plain integers when each token arrives.
`_decode()` decodes a chunk without clearing the cache. Because `_decode()`
keeps the same context frames as `decode_audio_stream` (`CONTEXT_FRAMES` on
each side), the chunks join as cleanly as the chunks of `Model.generate`.

`chunks_generate()` and `_segment_chunks()` call parts of `mlx_audio` that
are not in the documented interface of `mlx_audio`: `prepare_input_ids`,
`split_long_segment`, `codes_to_layers`, and `snac_model.decode_range`.
`chunks_generate()` also copies the sampling settings that `Model.generate`
passes to `stream_generate`. After an update of `mlx_audio`, compare both
functions with `Model.generate`.
"""

from collections.abc import Iterator

# The number of frames in each chunk, in order. The last size repeats for
# every later chunk.
CHUNK_FRAMES = (3, 5, 9)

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


def chunks_generate(model, text: str, voice: str | None
                    ) -> Iterator[tuple[object, bool]]:
    """Yield the speech for `text` as (`audio`, `is_final`) pairs

    `audio` is an MLX array. `is_final` is true for the last pair, which
    holds no audio.
    """
    # The imports run at the first call, because importing `mlx_audio` takes
    # seconds and loads the decoder.
    # pylint: disable=import-outside-toplevel
    import mlx.core as mx
    from mlx_audio.lm.sample_utils import make_logits_processors, make_sampler
    from mlx_audio.tts.models.llama import llama

    voice = voice or llama.DEFAULT_VOICE
    segments = [segment for line in text.split("\n") if line.strip()
                for segment in llama.split_long_segment(line)]
    sampler = make_sampler(0.6, 0.8, top_k=-1)
    processors = make_logits_processors(None, 1.3, 20)
    for segment in segments:
        for audio in _segment_chunks(model, segment, voice, sampler,
                                     processors):
            yield audio, False
        mx.clear_cache()
    yield mx.zeros((0,), dtype=mx.float32), True


def _segment_chunks(model, segment: str, voice: str, sampler, processors
                    ) -> Iterator[object]:
    # pylint: disable=import-outside-toplevel
    import mlx.core as mx
    from mlx_audio.lm.generate import stream_generate
    from mlx_audio.tts.models.llama import llama

    input_ids = model.prepare_input_ids(segment, voice, None)
    text_tokens = len(model.tokenizer(segment).input_ids)
    max_tokens = max(llama.MIN_MAX_TOKENS,
                     llama.MAX_TOKENS_PER_TEXT_TOKEN * text_tokens)
    chunker = FrameChunker()
    for count, response in enumerate(stream_generate(
            model, tokenizer=model.tokenizer, prompt=input_ids.squeeze(0),
            max_tokens=max_tokens, sampler=sampler,
            logits_processors=processors), start=1):
        # `Model.generate` clears the MLX cache every 50 tokens, and the loop
        # does the same.
        if count % 50 == 0:
            mx.clear_cache()
        if response.token == END_OF_SPEECH:
            break
        if (frames := chunker.push(response.token)) is not None:
            yield _decode(chunker.codes, *frames)
    if (frames := chunker.rest()) is not None:
        yield _decode(chunker.codes, *frames)


def _decode(codes: list[int], start: int, end: int) -> object:
    """Decode frames [start, end) of `codes`, with the context frames"""
    # pylint: disable=import-outside-toplevel
    import mlx.core as mx
    from mlx_audio.tts.models.llama import llama

    first = max(0, start - CONTEXT_FRAMES)
    last = min(len(codes) // CODES_PER_FRAME, end + CONTEXT_FRAMES)
    layers = llama.codes_to_layers(
        codes[first * CODES_PER_FRAME:last * CODES_PER_FRAME])
    audio = llama.snac_model.decode_range(layers, start - first, end - first,
                                          CONTEXT_FRAMES, CONTEXT_FRAMES)
    audio = audio.squeeze(-1)[0]
    mx.eval(audio)
    return audio
