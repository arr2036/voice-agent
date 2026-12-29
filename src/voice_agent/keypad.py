"""The tones of the telephone keypad, for keys that a line plays in the audio.

Each key is the sum of two tones, one tone for the row of the key and one
tone for the column (International Telecommunication Union Telecommunication
Standardization Sector (ITU-T) recommendation Q.23). A SIP line sends a key
as an RFC 4733 event when the other side takes keypad events and
`keys_as_tones` is false. Every other line plays the tones of the key in the
audio.
"""

import numpy as np

# The keys of the keypad. The index of a key is the RFC 4733 event code of the
# key.
KEYS = "0123456789*#ABCD"

# The row and column tone of each key, in hertz.
# Worked example: key 5 is row 2 (770 Hz) and column 2 (1336 Hz).
_ROWS = (697, 770, 852, 941)
_COLUMNS = (1209, 1336, 1477, 1633)
_LAYOUT = ("123A", "456B", "789C", "*0#D")

# Each key sounds for `TONE_S` seconds, then `GAP_S` seconds of silence
# follow the key. The gap lets a keypad decoder tell two presses of one key
# apart.
TONE_S = 0.1
GAP_S = 0.1
# The phone path clips the end of each burst of sound, and can clip the
# whole of a last key of 100 ms. With quiet noise after the last key, the
# clipping removes the noise instead of the end of the key.
TAIL_S = 0.3
_TAIL_LEVEL = 0.01
# The level of each of the two tones, well below full scale, so that the sum
# of the two tones never clips.
_AMPLITUDE = 0.3


def keys_audio(keys: str, rate: int) -> np.ndarray:
    """Return the tones of `keys` at `rate`, each key followed by a gap,
    and quiet noise after the gap of the last key."""
    times = np.arange(int(TONE_S * rate)) / rate
    gap = np.zeros(int(GAP_S * rate), dtype=np.float32)
    parts = []
    for key in keys:
        row = next(index for index, line in enumerate(_LAYOUT) if key in line)
        column = _LAYOUT[row].index(key)
        tone = _AMPLITUDE * (np.sin(2 * np.pi * _ROWS[row] * times)
                             + np.sin(2 * np.pi * _COLUMNS[column] * times))
        parts += [tone.astype(np.float32), gap]
    return np.concatenate(parts + [keys_tail(rate)]) if parts else gap[:0]


def keys_tail(rate: int) -> np.ndarray:
    """Return the quiet noise that follows the last key, at `rate`."""
    noise = np.random.default_rng().normal(0, _TAIL_LEVEL, int(TAIL_S * rate))
    return noise.astype(np.float32)
