"""Crossfade between chunks of streamed speech.

For each chunk, Chatterbox renders the whole sentence so far again, and
returns only the samples after the samples that the previous chunk returned.
Each new render differs a little from the render before, so the waveform jumps
where two chunks meet, and the jump sounds like a click. `ChunkJoiner` holds
back the end of each chunk, and blends the end into the start of the next.
"""

import numpy as np


class ChunkJoiner:
    """Joins chunks with a crossfade of `fade_samples` samples.

    Each join overlaps the last samples of one chunk with the first samples of
    the next, so the joined audio is `fade_samples` shorter for each join.
    """

    def __init__(self, fade_samples: int) -> None:
        self._fade_samples = fade_samples
        self._tail = np.zeros(0, dtype=np.float32)

    @staticmethod
    def _ramps(length: int) -> tuple[np.ndarray, np.ndarray]:
        # Cosine ramps that add up to 1, for two parts of the same voice. A
        # chunk shorter than the fade gets a shorter pair of ramps.
        ramp = np.linspace(0.0, np.pi / 2, length, dtype=np.float32)
        return np.sin(ramp) ** 2, np.cos(ramp) ** 2

    def push(self, chunk: np.ndarray) -> np.ndarray:
        """Add a chunk, and return the audio that is ready to play."""
        if self._tail.size:
            overlap = min(self._tail.size, chunk.size)
            fade_in, fade_out = self._ramps(overlap)
            head = self._tail[:self._tail.size - overlap]
            blend = (self._tail[self._tail.size - overlap:] * fade_out
                     + chunk[:overlap] * fade_in)
            chunk = np.concatenate([head, blend, chunk[overlap:]])
        keep = min(self._fade_samples, chunk.size)
        self._tail = chunk[chunk.size - keep:]
        return chunk[:chunk.size - keep]

    def flush(self) -> np.ndarray:
        """Return the audio held back from the last chunk."""
        tail, self._tail = self._tail, np.zeros(0, dtype=np.float32)
        return tail
