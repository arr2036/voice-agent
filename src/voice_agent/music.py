"""Music detection: hold music and hearing a person, told apart.

Hold music makes speech recognition hear words that nobody said, such as
"Oh." or "Mm.", and the agent then answers the music. The Audio Spectrogram
Transformer (AST), trained on the AudioSet labels, scores a window of audio
for 'Music' and for 'Speech' separately, so music under a voice still scores
as speech.

AST takes a Kaldi filterbank of the audio. The feature extractor in
transformers needs PyTorch, so `features()` computes the same filterbank
with numpy.
"""

import collections
import json
import math
import time
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import numpy as np

AST_REPO = "onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX"
AST_FILE = "onnx/model_int8.onnx"
AST_CONFIG = "config.json"

_RATE = 16000
_FRAME_SAMPLES = 400
_HOP_SAMPLES = 160
_FFT_SAMPLES = 512
_MEL_BINS = 128
_MEL_LOW_HZ = 20
_PREEMPHASIS = 0.97
_LOG_FLOOR = 1.192092955078125e-07
# AST always reads 1024 frames, 10.24 s. A shorter window is padded with
# zeros after the filterbank, as AST was trained.
_FRAMES = 1024
# The mean and the standard deviation of the AudioSet filterbanks, from the
# preprocessor configuration of the model.
_MEAN = -4.2677393
_STD = 4.5689974


def _mel(hz: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log(1.0 + hz / 700.0)


def _mel_filters() -> np.ndarray:
    """Return the Kaldi mel filters, one column per mel bin.

    Kaldi spaces the triangles evenly in mel, and draws each triangle in
    mel, not in hertz.
    """
    bin_mels = _mel(np.arange(_FFT_SAMPLES // 2 + 1) * _RATE / _FFT_SAMPLES)
    edges = np.linspace(_mel(np.float64(_MEL_LOW_HZ)),
                        _mel(np.float64(_RATE // 2)), _MEL_BINS + 2)
    lower, centre, upper = edges[:-2], edges[1:-1], edges[2:]
    rising = (bin_mels[:, None] - lower) / (centre - lower)
    falling = (upper - bin_mels[:, None]) / (upper - centre)
    return np.maximum(0.0, np.minimum(rising, falling))


_FILTERS = _mel_filters()
_WINDOW = np.hanning(_FRAME_SAMPLES)


def features(audio: np.ndarray) -> np.ndarray:
    """Return the input of AST for `audio` at 16 kHz: shape (1, 1024, 128)."""
    count = max(0, 1 + (len(audio) - _FRAME_SAMPLES) // _HOP_SAMPLES)
    starts = np.arange(count) * _HOP_SAMPLES
    frames = audio[starts[:, None] + np.arange(_FRAME_SAMPLES)] \
        .astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= _PREEMPHASIS * frames[:, :-1].copy()
    frames[:, 0] *= 1 - _PREEMPHASIS
    power = np.abs(np.fft.rfft(frames * _WINDOW, _FFT_SAMPLES)) ** 2
    fbank = np.log(np.maximum(power @ _FILTERS, _LOG_FLOOR))
    out = np.zeros((_FRAMES, _MEL_BINS), dtype=np.float32)
    out[:min(_FRAMES, count)] = fbank[:_FRAMES]
    return ((out - _MEAN) / (_STD * 2))[None]


class MusicDetector:
    """Scores audio for music and for speech with AST on onnxruntime."""

    def __init__(self) -> None:
        # pylint: disable=import-outside-toplevel
        import onnxruntime
        from huggingface_hub import hf_hub_download

        labels = json.loads(Path(hf_hub_download(AST_REPO, AST_CONFIG))
                            .read_text(encoding="utf-8"))["id2label"]
        index = {label: int(key) for key, label in labels.items()}
        self._music = index["Music"]
        self._speech = index["Speech"]
        self._session = onnxruntime.InferenceSession(
            hf_hub_download(AST_REPO, AST_FILE),
            providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def score(self, audio: np.ndarray) -> tuple[float, float]:
        """Return the probabilities of music and of speech in `audio`."""
        logits = self._session.run(None, {self._input: features(audio)})[0][0]
        music, speech = 1 / (1 + np.exp(-logits[[self._music,
                                                 self._speech]]))
        return float(music), float(speech)


# The seconds of audio before a pause that the music model scores. Measured
# on a call with a queue, 3 s windows of hold music scored 0.30 to 0.67 for
# music and at most 0.05 for speech. Windows of a person scored at most
# 0.02 for music.
WINDOW_S = 3.0
# A window is music when the window scores at least `MUSIC_MIN` for music
# and less than `SPEECH_MAX` for speech. A recorded announcement over the
# music scores as speech, and goes to Claude.
MUSIC_MIN = 0.25
SPEECH_MAX = 0.2
# The call counts as on hold for this long after the last window of music,
# unless a window of speech ends the hold first.
HOLD_S = 60.0
# A window that scores at least this for speech ends a hold at once: a
# person, or an announcement, has taken over from the music. Windows of a
# person score 0.8 or more, and windows of hold music at most 0.05.
SPEECH_ENDS_HOLD = 0.5


def is_music(music: float, speech: float) -> bool:
    """Whether the scores of a window are music without speech."""
    return music >= MUSIC_MIN and speech < SPEECH_MAX


class HoldChange(Enum):
    """How a window of audio changes whether the call waits on hold."""

    STARTED = "started"
    ENDED = "ended"


class HoldTracker:
    """The recent audio of the other side of one call, and whether the call
    waits on hold.

    `push()` keeps the last `WINDOW_S` of audio for the music model, and
    `note()` takes the scores of each window. When `on_change` is set,
    `note()` calls `on_change` at each start and each end of a hold.
    """

    def __init__(self, frame_samples: int,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._frames: collections.deque = collections.deque(
            maxlen=round(WINDOW_S * _RATE / frame_samples))
        self._music_at = -math.inf
        self._is_held = False
        self.on_change: Callable[[HoldChange], None] | None = None

    def push(self, frame: np.ndarray) -> None:
        """Keep a frame of the other side, at 16 kHz."""
        self._frames.append(frame)

    def window(self) -> np.ndarray:
        """Return the last `WINDOW_S` of audio."""
        return np.concatenate(self._frames) if self._frames \
            else np.zeros(0, dtype=np.float32)

    @property
    def is_on_hold(self) -> bool:
        """Whether a window of music ended less than `HOLD_S` ago."""
        return self._clock() - self._music_at < HOLD_S

    def note(self, music: float, speech: float) -> None:
        """Take the scores of a window, and pass any start or end of a hold
        to `on_change`.

        A window of speech ends a hold at once. Because the music model
        scores audio only at a pause, a hold without speech ends at the first
        window scored after `HOLD_S` without music, not at `HOLD_S` itself.
        """
        if is_music(music, speech):
            self._music_at = self._clock()
        elif speech >= SPEECH_ENDS_HOLD:
            self._music_at = -math.inf
        if self.is_on_hold == self._is_held:
            return
        self._is_held = self.is_on_hold
        if self.on_change is not None:
            self.on_change(HoldChange.STARTED if self._is_held
                           else HoldChange.ENDED)
