"""Local speech models: hearing, speaking, and turn detection.

MLX arrays belong to the thread that created the arrays, so every MLX model
runs on one worker thread. The voice activity model runs on onnxruntime, on a
second thread, because each frame must be checked within the 32 ms that the
frame lasts. Run under MLX at the same time as Chatterbox, even on the CPU,
the voice activity model slowed Chatterbox from 0.3 s to 29 s. The music
model also runs on onnxruntime, on a third thread, because one score takes
about 300 ms and would hold up the frames of the voice activity model.
"""

import asyncio
import math
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Self

import numpy as np

from .executor import (PRIORITY_BACKGROUND, PRIORITY_HEARING,
                       PRIORITY_SPEECH, PRIORITY_TURN, PriorityExecutor)
from .joiner import ChunkJoiner
from .music import HoldTracker, MusicDetector
from .pcm import HEARING_FRAME_SAMPLES, HEARING_RATE, SPEAKING_RATE
from .turn import SpeechGate

VAD_FRAME_SAMPLES = HEARING_FRAME_SAMPLES

PARAKEET = "mlx-community/parakeet-tdt-0.6b-v3"
WHISPER = "mlx-community/whisper-large-v3-turbo"
CHATTERBOX = "mlx-community/chatterbox-turbo-4bit"
ORPHEUS = "mlx-community/orpheus-3b-0.1-ft-4bit"
# A voice is a speech model and, for a model with named voices, the name.
# Worked example: "orpheus:leo" -> model ORPHEUS, voice "leo"
VOICES = {"chatterbox": CHATTERBOX, "orpheus": ORPHEUS}
DEFAULT_VOICE = "orpheus:leo"
SMART_TURN = "mlx-community/smart-turn-v3"
SILERO_REPO = "onnx-community/silero-vad"
SILERO_FILE = "onnx/model.onnx"
# Silero v5 reads the last 64 samples of the frame before, with each frame.
SILERO_CONTEXT = 64

# The models that render a piece of a reply in chunks. Each chunk plays
# while the model renders the next chunk. In streaming mode, Chatterbox
# renders the whole text again for each chunk, and the timing of each render
# drifts. Because of the drift, sound repeats or goes missing at each join,
# and the speech sounds garbled. Because Chatterbox renders each piece whole,
# the joins fall at the punctuation between pieces. Orpheus renders only
# about 1.5 times faster than real time. At that speed, Orpheus cannot render
# a piece whole before the piece plays. Orpheus renders in the chunks that
# `orpheus.CHUNK_FRAMES` sets, and the chunks join cleanly.
STREAMED_MODELS = {ORPHEUS}

# The starting value of the estimate of the time from the first chunk of a
# streamed piece to the second chunk. Each streamed piece then moves the
# estimate toward the measured time. The value is the time measured with
# Orpheus on an M2 Max.
_FIRST_CHUNK_INTERVAL_S = 0.33
# The first chunk of a piece plays this much longer than the time to the
# second chunk, to cover a slow render, which delivers the second chunk up to
# about 120 ms later than the engine expects.
_CHUNK_MARGIN_S = 0.13

# Each join between streamed chunks overlaps by this much. The joiner holds
# this much audio back, so the crossfade adds the same delay. A crossfade
# hides a jump where two renders meet, as in Chatterbox streaming. Orpheus
# chunks follow on from each other without a jump, and a crossfade there
# throws away 8 ms of real sound at each join, which sounds like a dropped
# piece of a word.
CROSSFADE_SAMPLES = {"chatterbox": SPEAKING_RATE * 8 // 1000, "orpheus": 0}

# Short openers, rendered once at start-up. A reply that starts with an opener
# plays the stored audio at once, while the speech model renders the rest of
# the reply, so the time to the first sound does not include rendering. With
# Orpheus the rest of the reply is often not ready when a short opener ends,
# so a pause can follow the opener.
OPENERS = ("Sure,", "Okay,", "Right,", "Thanks,", "Thank you,", "Of course,",
           "Yes,", "No,", "Great,", "Got it,", "Glad to hear it,",
           "Good to hear,", "Nice,", "Oh,", "Ah,", "I see,", "Alright,",
           "Absolutely,", "Fair enough,", "Perfect,")

# Greetings and apologies that open the replies of a phone call, stored the
# same way. The brief lists only `OPENERS` as acknowledgements, so that the
# agent does not start every reply with a greeting.
GREETINGS = ("Hi,", "Hello,", "Hi there,", "Sorry,", "Sorry about that,")

# The speech models pad each clip with silence. A word that starts or ends
# softly, such as the breath of an "h", stays below a loud threshold for up to
# 0.3 s, so the threshold is low and the margin wide, which keeps such a
# sound.
SILENCE_THRESHOLD = 0.002
SILENCE_MARGIN = SPEAKING_RATE * 100 // 1000


def _leading_silence_trim(audio: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > SILENCE_THRESHOLD)
    return audio[max(0, loud[0] - SILENCE_MARGIN):] if loud.size else audio[:0]


def _trailing_silence_trim(audio: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > SILENCE_THRESHOLD)
    return audio[:loud[-1] + SILENCE_MARGIN] if loud.size else audio[:0]


def silence_trim(audio: np.ndarray) -> np.ndarray:
    """Remove the silence before and after speech, but keep a short margin."""
    return _trailing_silence_trim(_leading_silence_trim(audio))


def _opener_key(text: str) -> str:
    return text.strip().lower()


def models_source_set(is_update: bool) -> None:
    """Choose where the speech models load from. Call before any model loads.

    By default the models load from the local Hugging Face cache only.
    Otherwise `huggingface_hub` asks the Hub for the file list of every model
    on every start, and downloads a new version of a model without asking,
    which changes the voice or the transcription between two calls.
    `is_update`, from `voice-agent --models-update`, allows the requests, to
    download new versions and any model missing from the cache. An
    `HF_HUB_OFFLINE` already in the environment takes precedence over the
    default.
    """
    if is_update:
        os.environ["HF_HUB_OFFLINE"] = "0"
    else:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


class SpeechEngine:
    """Loads the models, and runs the models off the event loop."""

    def __init__(self, stt_model: str = PARAKEET,
                 voice: str = DEFAULT_VOICE, openers: bool = True,
                 speaks: bool = True) -> None:
        self._stt_model = stt_model
        # Without speech, the engine only hears, which is all a check of a
        # recording needs.
        self._speaks = speaks
        self._use_openers = openers
        model_name, _, self._voice_name = voice.partition(":")
        if model_name not in VOICES:
            raise SystemExit(f'Exiting, unknown voice "{voice}". Choose one '
                             f"of: {', '.join(VOICES)}, as model or "
                             "model:name")
        self._tts_model = VOICES[model_name]
        self._crossfade_samples = CROSSFADE_SAMPLES[model_name]
        self._is_streamed = self._tts_model in STREAMED_MODELS
        self._executor = PriorityExecutor("speech")
        self._vad_executor = ThreadPoolExecutor(max_workers=1,
                                                thread_name_prefix="vad")
        self._music_executor = ThreadPoolExecutor(max_workers=1,
                                                  thread_name_prefix="music")
        self._music: MusicDetector = None
        self._chunk_interval_s = _FIRST_CHUNK_INTERVAL_S
        self._stt = None
        self._tts = None
        self._turn = None
        self._openers: dict[str, np.ndarray] = {}
        self._vad = None
        # The turns that render speech, oldest first. The oldest turn holds
        # the priority of the speech thread until the turn ends.
        self._turns: list[object] = []

    async def __aenter__(self) -> Self:
        # pylint: disable=import-outside-toplevel
        from huggingface_hub.errors import LocalEntryNotFoundError
        try:
            await asyncio.gather(self.run(self._load),
                                 self._vad_run(self._vad_load),
                                 self._music_run(self._music_load))
        except LocalEntryNotFoundError as error:
            raise SystemExit("Exiting, a speech model is not in the local "
                             "cache. Run again as voice-agent --models-update to "
                             f"download the model: {error}") from error
        return self

    async def __aexit__(self, *exc) -> None:
        self._executor.shutdown()
        self._vad_executor.shutdown()
        self._music_executor.shutdown()

    async def run(self, function, *args, priority: int = PRIORITY_BACKGROUND):
        """Run a function on the thread that owns the models.

        `priority` orders the function among the work of every call, as
        `executor.py` describes.
        """
        return await asyncio.wrap_future(
            self._executor.submit(priority, function, *args))

    def _speech_priority(self, turn: object | None) -> int:
        """Return the priority of the next chunk of speech of `turn`.

        A whole turn takes priority once the turn starts to render, so that
        the reply plays without gaps, and later turns wait their turn.
        """
        if turn is None:
            return PRIORITY_SPEECH
        if turn not in self._turns:
            self._turns.append(turn)
        return PRIORITY_TURN if self._turns[0] is turn else PRIORITY_SPEECH

    def turn_end(self, turn: object) -> None:
        """Release the priority of a turn that has finished rendering."""
        if turn in self._turns:
            self._turns.remove(turn)


    async def _vad_run(self, function, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._vad_executor, function, *args)

    async def _music_run(self, function, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._music_executor, function,
                                          *args)

    def _music_load(self) -> None:
        self._music = MusicDetector()
        # The first run sets up onnxruntime, so the first turn does not wait.
        self._music.score(np.zeros(HEARING_RATE, dtype=np.float32))

    def _load(self) -> None:
        # The imports take seconds, and MLX must first run on this thread.
        # pylint: disable=import-outside-toplevel
        from mlx_audio.stt.utils import load_model as stt_load
        from mlx_audio.tts.utils import load_model as tts_load
        from mlx_audio.vad.utils import load_model as vad_load

        self._stt = stt_load(self._stt_model)
        self._turn = vad_load(SMART_TURN)
        silence = np.zeros(HEARING_RATE, dtype=np.float32)
        self._transcribe(silence)
        self._turn_probability(silence)
        if not self._speaks:
            return
        self._tts = tts_load(self._tts_model)

        # The first call compiles the Metal kernels. Run every model once, so
        # that the first reply is as fast as the later replies.
        for _ in self._speak_start("Hello, this is a warm up."):
            pass
        for opener in OPENERS + GREETINGS if self._use_openers else ():
            self._openers[_opener_key(opener)] = self._render_whole(opener)

    def _render_whole(self, text: str) -> np.ndarray:
        options = {"voice": self._voice_name} if self._voice_name else {}
        audio = np.concatenate([np.asarray(result.audio, np.float32).reshape(-1)
                                for result in self._tts.generate(text,
                                                                 **options)])
        return silence_trim(audio)

    def _vad_load(self) -> None:
        # pylint: disable=import-outside-toplevel
        import onnxruntime
        from huggingface_hub import hf_hub_download

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._vad = onnxruntime.InferenceSession(
            hf_hub_download(SILERO_REPO, SILERO_FILE), sess_options=options,
            providers=["CPUExecutionProvider"])

    def _speak_start(self, text: str):
        """Return an iterator of (audio, is_final) pairs for `text`"""
        if self._tts_model == ORPHEUS:
            # pylint: disable-next=import-outside-toplevel
            from .orpheus import chunks_generate
            return chunks_generate(self._tts, text, self._voice_name or None)
        options = {"voice": self._voice_name} if self._voice_name else {}
        return ((result.audio, result.is_final_chunk)
                for result in self._tts.generate(text, **options))

    def _speak_next(self, chunks) -> tuple[np.ndarray, bool] | None:
        # The conversion to numpy reads the MLX array, so the conversion must
        # run on this thread, as the generation does.
        step = next(chunks, None)
        if step is None:
            return None
        audio, is_final = step
        return np.asarray(audio, dtype=np.float32).reshape(-1), bool(is_final)

    def _transcribe(self, audio: np.ndarray) -> str:
        if self._stt_model == WHISPER:
            result = self._stt.generate(audio, language="en", temperature=0.0,
                                        condition_on_previous_text=False,
                                        return_timestamps=False)
        else:
            import mlx.core as mx  # pylint: disable=import-outside-toplevel
            result = self._stt.generate(mx.array(audio))
        return result.text.strip()

    def _turn_probability(self, audio: np.ndarray) -> float:
        result = self._turn.predict_endpoint(audio, sample_rate=HEARING_RATE)
        return float(result.probability)

    async def speak_stream(self, text: str, turn: object | None = None
                           ) -> AsyncIterator[np.ndarray]:
        """Yield speech for the text in chunks at `SPEAKING_RATE`.

        The first chunk starts at the first sound, and the chunk that the
        model marks as final ends at the last sound. Each chunk is yielded as
        soon as the model returns the chunk, less the crossfade that
        `ChunkJoiner` holds back for the next join. `turn` names the reply
        that the speech belongs to, for the priority of the speech thread,
        and `turn_end()` releases the turn.
        """
        chunks = await self.run(self._speak_start, text,
                                priority=self._speech_priority(turn))
        joiner = ChunkJoiner(self._crossfade_samples)
        is_first = True
        loop = asyncio.get_running_loop()
        first_at: float | None = None
        while (step := await self.run(
                self._speak_next, chunks,
                priority=self._speech_priority(turn))) is not None:
            chunk, is_final = step
            # The time from the first chunk to the second tells the reply how
            # long a first chunk waits.
            if first_at is None:
                first_at = loop.time()
            elif first_at > 0:
                self._chunk_interval_s = 0.7 * self._chunk_interval_s \
                    + 0.3 * (loop.time() - first_at)
                first_at = 0.0
            # Without streaming, each result is a whole sentence.
            is_final = is_final or not self._is_streamed
            if is_first:
                chunk = _leading_silence_trim(chunk)
                is_first = False
            ready = joiner.push(chunk)
            if is_final:
                ready = _trailing_silence_trim(
                    np.concatenate([ready, joiner.flush()]))
            if ready.size:
                yield ready
        if (rest := joiner.flush()).size:
            yield rest

    def first_chunk_hold_s(self, chunk_s: float) -> float:
        """Return how long the first chunk of a streamed piece, `chunk_s`
        seconds long, waits for the second chunk.

        A first chunk that plays at once runs out before the second chunk
        arrives, and the gap sounds like a lost piece of a word. A first
        chunk that waits only until the chunk outlasts the time to the
        second chunk starts sooner than a first chunk that waits for the
        second chunk itself.
        """
        return max(0.0, self._chunk_interval_s - chunk_s) + _CHUNK_MARGIN_S

    @property
    def opener_words(self) -> frozenset[str]:
        """The openers, lower case and without punctuation."""
        return frozenset(key.rstrip(",.") for key in self._openers)

    def opener_audio(self, piece: str) -> np.ndarray | None:
        """Return the stored audio when the piece is an opener, or None."""
        return self._openers.get(_opener_key(piece))

    async def speak(self, text: str) -> np.ndarray:
        """Return speech for the text as one clip at `SPEAKING_RATE`."""
        return np.concatenate([chunk async for chunk in self.speak_stream(text)])

    async def transcribe(self, audio: np.ndarray) -> str:
        """Return the words in the audio. The audio is at `HEARING_RATE`."""
        return await self.run(self._transcribe, audio,
                              priority=PRIORITY_HEARING)

    async def music_score(self, audio: np.ndarray) -> tuple[float, float]:
        """Return the probabilities of music and of speech in the audio, at
        `HEARING_RATE`."""
        return await self._music_run(self._music.score, audio)

    async def turn_probability(self, audio: np.ndarray) -> float:
        """Return how likely the speaker is to have finished, from 0 to 1."""
        return await self.run(self._turn_probability, audio,
                              priority=PRIORITY_HEARING)

    def detector_create(self, threshold: float) -> "SpeechDetector":
        """Return a speech detector for one audio stream.

        A frame with a speech probability of `threshold` or more counts as
        speech. Call after the engine has loaded the models.
        """
        return SpeechDetector(self._vad, self._vad_run, threshold)


class SpeechDetector:
    """Decides, frame by frame, whether one audio stream holds the speech of
    the person on the phone.

    Silero scores each frame, and a `SpeechGate` drops speech well below the
    loudest speech of the stream, such as a television behind the person.

    Silero v5 carries a recurrent state, and the last `SILERO_CONTEXT`
    samples, from each frame to the next. Two streams that shared the state
    would each hear the audio of the other, so every stream gets a detector
    of its own. The detectors of an engine share the Silero session and the
    speech-detector thread of the engine. `SpeechEngine.detector_create`
    makes a detector.
    """

    def __init__(self, session,
                 run: Callable[..., Awaitable[float]],
                 threshold: float) -> None:
        self._session = session
        self._run = run
        self._threshold = threshold

        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(SILERO_CONTEXT, dtype=np.float32)
        self._gate = SpeechGate(1000 * VAD_FRAME_SAMPLES / HEARING_RATE)
        self.is_speech = False
        self.has_changed = False
        self.probability = 0.0
        self.level_db = -120.0
        # Hold music is not the person on the phone either. The music model
        # scores the recent audio that `hold` keeps.
        self.hold = HoldTracker(VAD_FRAME_SAMPLES)

    async def push(self, frame: np.ndarray) -> float:
        """Return how likely `frame` is to contain speech, from 0 to 1.

        `is_speech` then says whether the frame counts as speech of the
        person on the phone, `has_changed` whether `is_speech` differs from
        the frame before, `probability` holds the return value, and
        `level_db` holds the level of the frame.
        """
        self.hold.push(frame)
        probability = await self._run(self._probability, frame)
        power = float(np.mean(np.square(frame)))
        # Digital silence has no level in dB, so -120 dB is the floor.
        self.level_db = 10 * math.log10(max(power, 1e-12))
        is_speech = self._gate.push(probability >= self._threshold, power)
        self.has_changed = is_speech != self.is_speech
        self.is_speech = is_speech
        self.probability = probability
        return probability

    def _probability(self, frame: np.ndarray) -> float:
        audio = np.concatenate([self._context, frame])[np.newaxis, :]
        probability, self._state = self._session.run(
            None, {"input": audio, "state": self._state,
                   "sr": np.array(HEARING_RATE, dtype=np.int64)})
        self._context = audio[0, -SILERO_CONTEXT:]
        return float(probability[0, 0])
