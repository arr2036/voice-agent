"""G.711 audio coding: μ-law and A-law, the codecs that every SIP trunk offers.

G.711 carries 8 kHz audio as one byte per sample. Each byte holds a sign, a
3-bit segment, and a 4-bit step within the segment, so that quiet sounds get
finer steps than loud sounds. These functions convert between float samples
from -1 to 1 and the bytes of an RTP payload, with numpy, a whole packet at a
time. `audioop` left the standard library in Python 3.13, so this module
replaces `audioop`. The coders give the same bytes and samples as `audioop`
for every 16-bit sample and every byte. tests/test_g711.py checks the coders
against the output of `audioop` in tests/data/g711/.
"""

import numpy as np

_ULAW_BIAS = 0x84


def _pcm(samples: np.ndarray) -> np.ndarray:
    return np.clip(np.round(samples * 32767), -32768, 32767).astype(np.int32)


def _segment_find(value: np.ndarray, first_end: int) -> np.ndarray:
    """Return the segment of each value: how many of the segment ends, from
    `first_end` doubling seven times, lie below the value."""
    segment = np.zeros(value.shape, dtype=np.int32)
    for index in range(8):
        segment += value > (first_end << index) | ((1 << index) - 1)
    return segment


def ulaw_encode(samples: np.ndarray) -> bytes:
    """Return the μ-law bytes of float samples from -1 to 1.

    μ-law codes 14-bit samples, so the encoder drops the 2 lowest bits first.
    """
    value = _pcm(samples) >> 2
    mask = np.where(value < 0, 0x7F, 0xFF)
    value = np.minimum(np.abs(value), 8159) + (_ULAW_BIAS >> 2)
    segment = _segment_find(value, 0x3F)
    code = np.where(segment >= 8, 0x7F,
                    (np.minimum(segment, 7) << 4)
                    | ((value >> (np.minimum(segment, 7) + 1)) & 0x0F))
    return ((code ^ mask) & 0xFF).astype(np.uint8).tobytes()


def ulaw_decode(payload: bytes) -> np.ndarray:
    """Return the float samples, from -1 to 1, of μ-law bytes."""
    code = ~np.frombuffer(payload, dtype=np.uint8).astype(np.int32) & 0xFF
    segment = (code >> 4) & 0x07
    magnitude = (((code & 0x0F) << 3) + _ULAW_BIAS) << segment
    pcm = np.where(code & 0x80, _ULAW_BIAS - magnitude,
                   magnitude - _ULAW_BIAS)
    return (pcm / 32768).astype(np.float32)


def alaw_encode(samples: np.ndarray) -> bytes:
    """Return the A-law bytes of float samples from -1 to 1.

    A-law codes 13-bit samples, so the encoder drops the 3 lowest bits
    first.
    """
    value = _pcm(samples) >> 3
    mask = np.where(value >= 0, 0xD5, 0x55)
    value = np.where(value >= 0, value, -value - 1)
    segment = _segment_find(value, 0x1F)
    shift = np.where(segment < 2, 1, np.minimum(segment, 7))
    code = np.where(segment >= 8, 0x7F,
                    (np.minimum(segment, 7) << 4) | ((value >> shift) & 0x0F))
    return ((code ^ mask) & 0xFF).astype(np.uint8).tobytes()


def alaw_decode(payload: bytes) -> np.ndarray:
    """Return the float samples, from -1 to 1, of A-law bytes."""
    code = np.frombuffer(payload, dtype=np.uint8).astype(np.int32) ^ 0x55
    segment = (code >> 4) & 0x07
    step = code & 0x0F
    magnitude = np.where(segment == 0, (step << 4) + 8,
                         ((step << 4) + 0x108) << np.maximum(segment - 1, 0))
    pcm = np.where(code & 0x80, magnitude, -magnitude)
    return (pcm / 32768).astype(np.float32)
