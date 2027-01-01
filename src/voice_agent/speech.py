"""The local speech models, as the event loop uses the models.

`SpeechEngine` starts a thread for each kind of work, and passes messages
between the calls on the event loop and the threads:

- Recognition (`recognition.py`): the words of each turn, and the end of the
  turn, on the GPU.
- Synthesis (`synthesis.py`): the speech of each reply, on the GPU.
- Voice activity: each frame must be scored within the 32 ms that the frame
  lasts. The model runs on onnxruntime. Under MLX at the same time as
  Chatterbox, even on the CPU, the model slowed Chatterbox from 0.3 s to 29 s.
- Music: one score takes about 300 ms, and would hold up the frames of the
  voice activity model. The model also runs on onnxruntime.
"""

import asyncio
import math
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from typing import Self

import numpy as np

from .music import HoldTracker, MusicDetector
from .orpheus import Speech
from .pcm import HEARING_FRAME_SAMPLES, HEARING_RATE
from .recognition import Recognizer, Transcribe, TurnScore
from .synthesis import (CHATTERBOX, ORPHEUS, SpeechDrop, Synthesizer,
                        leading_silence_trim)
from .turn import SpeechGate

VAD_FRAME_SAMPLES = HEARING_FRAME_SAMPLES

# A voice is a speech model and, for a model with named voices, the name.
# Worked example: "orpheus:leo" -> model ORPHEUS, voice "leo"
VOICES = {"chatterbox": CHATTERBOX, "orpheus": ORPHEUS}
DEFAULT_VOICE = "orpheus:leo"
SILERO_REPO = "onnx-community/silero-vad"
SILERO_FILE = "onnx/model.onnx"
# Silero v5 reads the last 64 samples of the frame before, with each frame.
SILERO_CONTEXT = 64

# The starting value of the estimate of the time from the first chunk of a
# streamed piece to the second chunk. Each streamed piece then moves the
# estimate toward the measured time. The value is the time measured with
# Orpheus on an M2 Max.
_FIRST_CHUNK_INTERVAL_S = 0.24
# The first chunk of a piece ends at least this long after the engine expects
# the second chunk. A slow render delivers the second chunk up to about 120 ms
# later than the engine expects.
_CHUNK_MARGIN_S = 0.13
# The margin while more than one piece renders. Each step of a larger batch
# takes longer, and a piece that joins holds up the pieces already in the
# batch. Both delay the second chunk by more than `_CHUNK_MARGIN_S` covers.
_CHUNK_MARGIN_SHARED_S = 0.38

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
    """Starts the threads of the speech models, and passes work to them."""

    def __init__(self, voice: str = DEFAULT_VOICE, openers: bool = True,
                 speaks: bool = True) -> None:
        model_name, _, voice_name = voice.partition(":")
        if model_name not in VOICES:
            raise SystemExit(f'Exiting, unknown voice "{voice}". Choose one '
                             f"of: {', '.join(VOICES)}, as model or "
                             "model:name")
        self._voice_name = voice_name or None
        self._model_name = VOICES[model_name]
        self._recognizer = Recognizer()
        # Without speech, the engine only hears, which is all a check of a
        # recording needs.
        self._synthesizer = Synthesizer(
            self._model_name, self._voice_name,
            OPENERS + GREETINGS if openers else ()) if speaks else None
        # The synthesis thread of the simulated caller. The simulated caller
        # needs the thread only when the agent does not speak with Orpheus.
        self._caller: asyncio.Task[Synthesizer] | None = None
        self._vad_executor = ThreadPoolExecutor(max_workers=1,
                                                thread_name_prefix="vad")
        self._music_executor = ThreadPoolExecutor(max_workers=1,
                                                  thread_name_prefix="music")
        self._music: MusicDetector = None
        self._chunk_interval_s = _FIRST_CHUNK_INTERVAL_S
        self._openers: dict[str, np.ndarray] = {}
        self._vad = None
        # The speeches that render or wait, each with the turn that the speech
        # belongs to and the thread that renders the speech. Only the event
        # loop uses the dictionary.
        self._speeches: dict[Speech, tuple[object | None, Synthesizer]] = {}

    async def __aenter__(self) -> Self:
        # pylint: disable=import-outside-toplevel
        from huggingface_hub.errors import LocalEntryNotFoundError
        threads = [self._recognizer]
        if self._synthesizer is not None:
            threads.append(self._synthesizer)
        try:
            await asyncio.gather(
                *(asyncio.wrap_future(thread.start()) for thread in threads),
                self._vad_run(self._vad_load),
                self._music_run(self._music_load))
        except LocalEntryNotFoundError as error:
            raise SystemExit("Exiting, a speech model is not in the local "
                             "cache. Run again as voice-agent --models-update to "
                             f"download the model: {error}") from error
        if self._synthesizer is not None:
            self._openers = {_opener_key(text): audio for text, audio
                             in self._synthesizer.openers.items()}
        return self

    async def __aexit__(self, *exc) -> None:
        self._recognizer.close()
        if self._synthesizer is not None:
            self._synthesizer.close()
        if self._caller is not None:
            # A caller voice that did not load has no thread to close.
            result, = await asyncio.gather(self._caller,
                                           return_exceptions=True)
            if isinstance(result, Synthesizer):
                result.close()
        self._vad_executor.shutdown()
        self._music_executor.shutdown()

    def turn_end(self, turn: object) -> None:
        """Drop the speech that a finished or cancelled turn still renders.

        The `speak_stream()` of a dropped speech yields nothing more and does
        not end. The caller must close or cancel the stream.
        """
        for speech in [speech for speech, (owner, _) in self._speeches.items()
                       if owner is turn]:
            self._speech_drop(speech)

    def _speech_drop(self, speech: Speech) -> None:
        if speech in self._speeches:
            _, synthesizer = self._speeches.pop(speech)
            synthesizer.post(SpeechDrop(speech))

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

    async def _chunks(self, text: str, voice: str | None,
                      turn: object | None, synthesizer: Synthesizer
                      ) -> AsyncIterator[np.ndarray]:
        """Yield the audio of `text` as the synthesis thread renders the
        audio."""
        loop = asyncio.get_running_loop()
        steps: asyncio.Queue = asyncio.Queue()
        speech = Speech(text, voice,
                        lambda step: loop.call_soon_threadsafe(
                            steps.put_nowait, step))
        self._speeches[speech] = (turn, synthesizer)
        is_final = False
        first_at: float | None = None
        try:
            synthesizer.post(speech)
            while not is_final:
                step = await steps.get()
                if isinstance(step, Exception):
                    raise RuntimeError("the speech model failed") from step
                # The time from the first chunk to the second tells the reply
                # how long a first chunk waits. A chunk of Chatterbox is a
                # whole sentence, and says nothing about the next chunk.
                if first_at is None:
                    first_at = loop.time()
                elif first_at > 0 and self._model_name == ORPHEUS:
                    self._chunk_interval_s = 0.7 * self._chunk_interval_s \
                        + 0.3 * (loop.time() - first_at)
                    first_at = 0.0
                audio, is_final = step
                yield audio
        finally:
            self._speech_drop(speech)

    async def speak_stream(self, text: str, turn: object | None = None
                           ) -> AsyncIterator[np.ndarray]:
        """Yield speech for the text in chunks at `SPEAKING_RATE`.

        The first chunk starts at the first sound. With Chatterbox, each
        chunk is a sentence, and ends at the last sound. Orpheus speech keeps
        the silence at the end. `turn` names the reply that the speech belongs
        to, and `turn_end()` drops the speech that the turn still renders.
        """
        is_first = True
        # When a caller closes this stream early, `aclosing` closes the
        # chunks, and `_chunks()` then drops the speech.
        async with aclosing(self._chunks(text, self._voice_name, turn,
                                         self._synthesizer)) as chunks:
            async for chunk in chunks:
                if is_first:
                    chunk = leading_silence_trim(chunk)
                    is_first = False
                if chunk.size:
                    yield chunk

    def first_chunk_hold_s(self, chunk_s: float) -> float:
        """Return how long the first chunk of a streamed piece, `chunk_s`
        seconds long, waits for the second chunk.

        A first chunk that plays at once runs out before the second chunk
        arrives, and the gap sounds like a lost piece of a word. A first
        chunk that waits only until the chunk outlasts the time to the
        second chunk starts sooner than a first chunk that waits for the
        second chunk itself.
        """
        is_shared = self._model_name == ORPHEUS and len(self._speeches) > 1
        margin_s = _CHUNK_MARGIN_SHARED_S if is_shared else _CHUNK_MARGIN_S
        return max(0.0, self._chunk_interval_s - chunk_s) + margin_s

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

    async def caller_speak(self, text: str, voice: str) -> np.ndarray:
        """Return speech in an Orpheus voice, for the simulated caller."""
        synthesizer = self._synthesizer
        if self._model_name != ORPHEUS:
            # The next call loads the voice again after a failure.
            if self._caller is None or (self._caller.done()
                                        and self._caller.exception()):
                self._caller = asyncio.create_task(self._caller_start(voice))
            # Several calls can wait for the voice, and the end of one call
            # must not cancel the loading for the others.
            synthesizer = await asyncio.shield(self._caller)
        return np.concatenate([chunk async for chunk in self._chunks(
            text, voice, None, synthesizer)])

    @staticmethod
    async def _caller_start(voice: str) -> Synthesizer:
        synthesizer = Synthesizer(ORPHEUS, voice)
        await asyncio.wrap_future(synthesizer.start())
        return synthesizer

    async def transcribe(self, audio: np.ndarray) -> str:
        """Return the words in the audio. The audio is at `HEARING_RATE`."""
        message = Transcribe(audio)
        self._recognizer.post(message)
        return await asyncio.wrap_future(message.result)

    async def music_score(self, audio: np.ndarray) -> tuple[float, float]:
        """Return the probabilities of music and of speech in the audio, at
        `HEARING_RATE`."""
        return await self._music_run(self._music.score, audio)

    async def turn_probability(self, audio: np.ndarray) -> float:
        """Return how likely the speaker is to have finished, from 0 to 1."""
        message = TurnScore(audio)
        self._recognizer.post(message)
        return await asyncio.wrap_future(message.result)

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
