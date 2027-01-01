"""The recognition thread: what the other person said, and whether the other
person has finished.

The thread transcribes the turns of every call with Parakeet, and scores the
end of each turn with smart-turn. Turns that wait together run as one batch.
A batch of four turns takes less than twice as long as one turn. The thread
never waits for a batch to fill, so a turn that arrives alone runs at once.
"""

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from itertools import batched

import numpy as np

from .model_thread import AbstractModelThread
from .pcm import HEARING_RATE

PARAKEET = "mlx-community/parakeet-tdt-0.6b-v3"
SMART_TURN = "mlx-community/smart-turn-v3"

# The most turns in one batch. Speech that renders at the same time slows down
# for the length of a batch.
BATCH_SIZE = 4


@dataclass(eq=False)
class Transcribe:
    """Asks for the words in `audio`, at `HEARING_RATE`."""

    audio: np.ndarray
    result: Future = field(default_factory=Future)


@dataclass(eq=False)
class TurnScore:
    """Asks how likely the speaker in `audio` is to have finished, from 0 to
    1."""

    audio: np.ndarray
    result: Future = field(default_factory=Future)


class Recognizer(AbstractModelThread):
    """Answers `Transcribe` and `TurnScore` messages."""

    def __init__(self) -> None:
        self._stt = None
        self._turn = None
        super().__init__("recognition")

    def _load(self) -> None:
        # The imports take seconds.
        # pylint: disable=import-outside-toplevel
        from mlx_audio.stt.utils import load_model as stt_load
        from mlx_audio.vad.utils import load_model as turn_load

        self._stt = stt_load(PARAKEET)
        self._turn = turn_load(SMART_TURN)
        # The first call compiles the Metal kernels. Run every model once, so
        # that the first turn is as fast as the later turns.
        silence = np.zeros(HEARING_RATE, dtype=np.float32)
        for count in (1, BATCH_SIZE):
            self._transcribe([silence] * count)
            self._turn_score([silence] * count)

    def _handle(self, messages: list) -> None:
        # A call asks for the words only after the score of the turn, and a
        # score is the shorter job, so the scores run first.
        for kind, function in ((TurnScore, self._turn_score),
                               (Transcribe, self._transcribe)):
            waiting = [message for message in messages
                       if isinstance(message, kind)]
            for batch in batched(waiting, BATCH_SIZE):
                self._batch_run(function, batch)

    @staticmethod
    def _batch_run(function: Callable[[list[np.ndarray]], list],
                   batch: tuple) -> None:
        """Run `function` on the audio of each message, and answer each
        message."""
        # A call that no longer needs the answer has cancelled the future.
        batch = [message for message in batch
                 if message.result.set_running_or_notify_cancel()]
        if not batch:
            return
        try:
            results = function([message.audio for message in batch])
        except Exception as error:  # pylint: disable=broad-exception-caught
            if len(batch) == 1:
                batch[0].result.set_exception(error)
                return
            # One bad turn must not fail the turns of the other calls.
            for message in batch:
                try:
                    message.result.set_result(function([message.audio])[0])
                except Exception as alone:  # pylint: disable=broad-exception-caught
                    message.result.set_exception(alone)
            return
        for message, result in zip(batch, results, strict=True):
            message.result.set_result(result)

    def _transcribe(self, clips: list[np.ndarray]) -> list[str]:
        import mlx.core as mx  # pylint: disable=import-outside-toplevel
        if len(clips) == 1:
            return [self._stt.generate(mx.array(clips[0])).text.strip()]
        # `generate()` takes one clip, so a batch goes through the steps of
        # `generate()`: the features, in half precision, and then `decode()`.
        # `lengths` tells `decode()` where the padding of each clip starts.
        features = [
            self._stt._log_mel_spectrogram(  # pylint: disable=protected-access
                mx.array(clip).astype(mx.bfloat16))[0] for clip in clips]
        lengths = [len(feature) for feature in features]
        padded = mx.stack([
            mx.pad(feature, ((0, max(lengths) - len(feature)), (0, 0)))
            for feature in features])
        return [result.text.strip() for result in
                self._stt.decode(padded, lengths=mx.array(lengths))]

    def _turn_score(self, clips: list[np.ndarray]) -> list[float]:
        import mlx.core as mx  # pylint: disable=import-outside-toplevel
        # The features of every clip cover the same 8 s, so a batch needs no
        # padding.
        features = mx.stack([
            self._turn.prepare_input_features(clip, sample_rate=HEARING_RATE)
            for clip in clips])
        return self._turn(features)[:, 0].tolist()
