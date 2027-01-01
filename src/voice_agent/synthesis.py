"""The synthesis thread: the speech of every reply.

The thread adds each speech to a renderer, and runs the renderer one step at a
time. Between two steps, the thread takes the messages from the inbox, so a
speech can join or leave while other speeches render. Audio goes back through
the `deliver` callback of each `Speech`.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .model_thread import AbstractModelThread
from .orpheus import Speech, SpeechBatch
from .pcm import SPEAKING_RATE

CHATTERBOX = "mlx-community/chatterbox-turbo-4bit"
ORPHEUS = "mlx-community/orpheus-3b-0.1-ft-4bit"

# The speech models pad each clip with silence. A word that starts or ends
# softly, such as the breath of an "h", stays below a loud threshold for up to
# 0.3 s, so the threshold is low and the margin wide, which keeps such a
# sound.
SILENCE_THRESHOLD = 0.002
SILENCE_MARGIN = SPEAKING_RATE * 100 // 1000


def leading_silence_trim(audio: np.ndarray) -> np.ndarray:
    """Remove the silence before speech, but keep a short margin."""
    loud = np.flatnonzero(np.abs(audio) > SILENCE_THRESHOLD)
    return audio[max(0, loud[0] - SILENCE_MARGIN):] if loud.size else audio[:0]


def trailing_silence_trim(audio: np.ndarray) -> np.ndarray:
    """Remove the silence after speech, but keep a short margin."""
    loud = np.flatnonzero(np.abs(audio) > SILENCE_THRESHOLD)
    return audio[:loud[-1] + SILENCE_MARGIN] if loud.size else audio[:0]


def silence_trim(audio: np.ndarray) -> np.ndarray:
    """Remove the silence before and after speech, but keep a short margin."""
    return trailing_silence_trim(leading_silence_trim(audio))


@dataclass(frozen=True)
class SpeechDrop:
    """Takes a speech out of the renderer. A speech that has ended changes
    nothing."""

    speech: Speech


class SentenceRenderer:
    """Renders one whole sentence at each step, for Chatterbox.

    In streaming mode, Chatterbox renders the whole text again for each chunk,
    and the timing of each render drifts. Because of the drift, sound repeats
    or goes missing at each join. Whole sentences join at the punctuation.
    The speeches take turns, one sentence each. The methods match
    `SpeechBatch`.
    """

    def __init__(self, model) -> None:
        self._model = model
        self._speeches: dict[Speech, Iterator] = {}

    @property
    def is_active(self) -> bool:
        """Whether any speech still renders."""
        return bool(self._speeches)

    def join(self, speech: Speech) -> None:
        """Add a speech, behind the speeches that render already."""
        options = {"voice": speech.voice} if speech.voice else {}
        self._speeches[speech] = iter(
            self._model.generate(speech.text, **options))

    def leave(self, speech: Speech) -> None:
        """Drop a speech. A speech that is not here changes nothing."""
        self._speeches.pop(speech, None)

    def step(self) -> None:
        """Render and deliver the next sentence of one speech."""
        speech = next(iter(self._speeches))
        results = self._speeches.pop(speech)
        try:
            result = next(results, None)
            if result is None:
                speech.deliver((np.zeros(0, np.float32), True))
                return
            audio = np.asarray(result.audio, np.float32).reshape(-1)
        except Exception as error:  # pylint: disable=broad-exception-caught
            speech.deliver(error)
            return
        self._speeches[speech] = results
        speech.deliver((trailing_silence_trim(audio), False))

    def fail(self, error: Exception) -> None:
        """End every speech with `error`."""
        speeches = list(self._speeches)
        self._speeches.clear()
        for speech in speeches:
            speech.deliver(error)

    def render(self, text: str, voice: str | None) -> np.ndarray:
        """Render `text`, and return the whole speech."""
        steps: list = []
        self.join(Speech(text, voice, steps.append))
        while self.is_active:
            self.step()
        if isinstance(steps[-1], Exception):
            raise steps[-1]
        return np.concatenate([audio for audio, _ in steps])

    def close(self) -> None:
        """Do nothing. `SpeechBatch` has a memory limit to give back."""


class Synthesizer(AbstractModelThread):
    """Renders each `Speech` that arrives, until a `SpeechDrop` for the speech
    arrives."""

    def __init__(self, model_name: str, voice: str | None,
                 openers: tuple[str, ...] = ()) -> None:
        self._model_name = model_name
        self._voice = voice
        self._opener_texts = openers
        # The audio of each opener. Read the dictionary only after the future
        # of `start()` has ended.
        self.openers: dict[str, np.ndarray] = {}
        self._renderer: SpeechBatch | SentenceRenderer = None
        # Why the renderer cannot render, after a failure that the renderer
        # did not recover from.
        self._failure: Exception | None = None
        super().__init__("synthesis")

    def _load(self) -> None:
        # The import takes seconds.
        # pylint: disable-next=import-outside-toplevel
        from mlx_audio.tts.utils import load_model

        model = load_model(self._model_name)
        self._renderer = SpeechBatch(model) if self._model_name == ORPHEUS \
            else SentenceRenderer(model)
        # The first call compiles the Metal kernels. Render once, so that the
        # first reply is as fast as the later replies.
        self._renderer.render("Hello, this is a warm up.", self._voice)
        for text in self._opener_texts:
            self.openers[text] = silence_trim(
                self._renderer.render(text, self._voice))

    def _handle(self, messages: list) -> None:
        for message in messages:
            if isinstance(message, SpeechDrop):
                try:
                    self._renderer.leave(message.speech)
                except Exception as error:  # pylint: disable=broad-exception-caught
                    self._recover(error)
                continue
            if self._failure is not None:
                self._recover(self._failure)
            if self._failure is not None:
                message.deliver(self._failure)
                continue
            try:
                self._renderer.join(message)
            except Exception as error:  # pylint: disable=broad-exception-caught
                message.deliver(error)

    def _recover(self, error: Exception) -> None:
        """End every speech with `error`, and prepare the renderer again.

        The recovery itself can fail, for example when the GPU has no memory
        left. The next speech then tries the recovery again.
        """
        try:
            self._renderer.fail(error)
            self._failure = None
        except Exception as failure:  # pylint: disable=broad-exception-caught
            self._failure = failure

    @property
    def _is_working(self) -> bool:
        return self._renderer.is_active

    def _work(self) -> None:
        try:
            self._renderer.step()
        except Exception as error:  # pylint: disable=broad-exception-caught
            self._recover(error)

    def _unload(self) -> None:
        self._renderer.close()
