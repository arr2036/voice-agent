"""The audio format of the streams between the daemon and a client.

Each audio stream holds signed 16-bit little-endian samples of one channel
(pulse-code modulation, PCM). The code on both sides works with float32
samples from -1 to 1. An HTTP/2 DATA frame can end in the middle of a
sample, so `PcmFramer` joins the bytes before `PcmFramer` splits the samples
into audio frames.

The daemon sends the voice of the other person and the voice of the agent as
two streams that cover the same time: each audio frame of the one stream
pairs with the audio frame of the same number of the other stream.
"""

from collections import deque
from collections.abc import Iterator

import numpy as np

# The voice of the other person, and the microphone of a client.
HEARING_RATE = 16000
# The voice of the agent.
SPEAKING_RATE = 24000
# One audio frame, 32 ms, which is the frame of the speech detector.
HEARING_FRAME_SAMPLES = 512
SPEAKING_FRAME_SAMPLES = HEARING_FRAME_SAMPLES * SPEAKING_RATE \
    // HEARING_RATE

SAMPLE_BYTES = 2
_FULL_SCALE = 32767


def pcm_from(samples: np.ndarray) -> bytes:
    """Return the bytes of float32 samples."""
    return (np.clip(samples, -1.0, 1.0) * _FULL_SCALE).round() \
        .astype("<i2").tobytes()


class PcmFramer:
    """Splits the bytes of one audio stream into frames of `frame_samples`
    float32 samples."""

    def __init__(self, frame_samples: int) -> None:
        self._frame_bytes = frame_samples * SAMPLE_BYTES

        self._pending = bytearray()

    def push(self, data: bytes) -> Iterator[np.ndarray]:
        """Yield each frame that `data` completes."""
        self._pending += data
        while len(self._pending) >= self._frame_bytes:
            frame = np.frombuffer(bytes(self._pending[:self._frame_bytes]),
                                  dtype="<i2")
            del self._pending[:self._frame_bytes]
            yield frame.astype(np.float32) / _FULL_SCALE


class SampleQueue:
    """Queued speech, which leaves the queue at the pace of the call."""

    def __init__(self) -> None:
        self._chunks: deque[np.ndarray] = deque()

    def __bool__(self) -> bool:
        return bool(self._chunks)

    def push(self, samples: np.ndarray) -> None:
        """Queue samples behind the samples already queued."""
        if len(samples):
            self._chunks.append(samples)

    def take(self, count: int) -> np.ndarray:
        """Return and remove `count` samples, with silence after the last
        queued sample."""
        taken = np.zeros(count, dtype=np.float32)
        filled = 0
        while self._chunks and filled < count:
            chunk = self._chunks.popleft()
            part = chunk[:count - filled]
            if len(part) < len(chunk):
                self._chunks.appendleft(chunk[len(part):])
            taken[filled:filled + len(part)] = part
            filled += len(part)
        return taken

    def clear(self) -> None:
        """Drop the queued samples."""
        self._chunks.clear()
