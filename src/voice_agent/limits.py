"""The limits that end a call that is stuck.

A call can outlive the other person: the line can stay open without a sound,
an answered hold can go silent, or the network can fail without closing the
connection. Nobody then hangs up, and the line costs money. `CallLimits`
counts the audio of the other side, which a line delivers at a steady pace for
as long as the call lasts, so no timer runs.

A call that the user has taken over has no limits, because the user decides
when the call ends.
"""

from dataclasses import dataclass

import numpy as np

from .speech import HEARING_RATE

# A frame whose level, as a root mean square, is below this counts as silence:
# about -46 dB. The quiet parts of recorded calls were below -57 dB. Hold music
# and speech are louder.
SILENCE_LEVEL = 0.005

# How long an answered line can stay without a first sound.
FIRST_SOUND_S = 75.0

# How long a line that has made a sound can then stay silent, such as a hold
# without music.
SILENCE_S = 600.0

# How long a call can last, and how long before that the agent is told to say
# goodbye.
LENGTH_S = 7200.0
GOODBYE_S = 60.0


@dataclass(frozen=True)
class LimitStop:
    """Why a limit ends the call, for the `call.stopped` event."""

    code: str
    reason: str


class CallLimits:
    """Counts the length and the silence of one call."""

    def __init__(self) -> None:
        self._length_s = 0.0
        self._silence_s = 0.0
        self._has_sound = False
        # The length of the call when the agent was told to say goodbye.
        self._goodbye_at: float | None = None

    def push(self, frame: np.ndarray, is_user_talking: bool) \
            -> LimitStop | None:
        """Count a frame of the other side, and return the reason to end the
        call, if a limit has passed."""
        frame_s = len(frame) / HEARING_RATE
        self._length_s += frame_s
        if np.sqrt(np.mean(np.square(frame))) >= SILENCE_LEVEL:
            self._has_sound = True
            self._silence_s = 0.0
        else:
            self._silence_s += frame_s
        if is_user_talking:
            # The user has looked after the call, so the count starts again
            # when the user hands the call back.
            self._silence_s = 0.0
            return None
        if self._silence_s >= (SILENCE_S if self._has_sound
                               else FIRST_SOUND_S):
            return LimitStop("call.silent", "no sound from the other side for "
                                            f"{self._silence_s:.0f} seconds")
        if self._goodbye_at is not None \
                and self._length_s >= self._goodbye_at + GOODBYE_S:
            return LimitStop("call.too_long", "the call reached the limit of "
                                              f"{LENGTH_S / 60:.0f} minutes")
        return None

    def goodbye_take(self) -> bool:
        """Return true once, when the agent has to say goodbye because the
        call comes close to the longest length."""
        if self._goodbye_at is None \
                and self._length_s >= LENGTH_S - GOODBYE_S:
            self._goodbye_at = self._length_s
            return True
        return False
