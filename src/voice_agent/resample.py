"""Resampling of audio that arrives in pieces, without damage at the joins.

`scipy.signal.resample_poly` treats everything outside the samples it gets
as silence, so resampling each packet or chunk on its own bends the first
and last samples of every piece. On 20 ms RTP packets the damage reaches a
quarter of full scale. `StreamResampler` carries the state of its filter,
and the phase of its decimation, from one piece to the next, so that the
pieces come out exactly as the whole signal would.
"""

import numpy as np
from scipy.signal import firwin, lfilter

# Taps of the low-pass filter for each rate step. More taps give a sharper
# cut-off and a longer delay, 1.3 ms for 24 kHz to 8 kHz.
_TAPS_PER_STEP = 32


class StreamResampler:
    """Changes the rate of audio by `up / down`, one piece at a time."""

    def __init__(self, up: int, down: int) -> None:
        self._up = up
        self._down = down

        taps = _TAPS_PER_STEP * max(up, down) + 1
        # The cut-off sits at the lower of the two Nyquist frequencies, and
        # the gain of `up` restores the level that the zero-stuffing lowers.
        self._filter = (firwin(taps, 1 / max(up, down),
                               window=("kaiser", 5.0)) * up).astype(np.float64)
        self._state = np.zeros(taps - 1, dtype=np.float64)
        self._phase = 0

    def push(self, samples: np.ndarray) -> np.ndarray:
        """Return the resampled audio of the next piece."""
        stuffed = np.zeros(len(samples) * self._up, dtype=np.float64)
        stuffed[::self._up] = samples
        filtered, self._state = lfilter(self._filter, 1.0, stuffed,
                                        zi=self._state)
        out = filtered[self._phase::self._down]
        # The next piece continues the decimation where this piece stopped.
        self._phase = (self._phase - len(stuffed)) % self._down
        return out.astype(np.float32)

    def reset(self) -> None:
        """Forget the audio so far, as for the start of a new stream."""
        self._state[:] = 0
        self._phase = 0
