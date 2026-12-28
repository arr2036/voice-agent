"""Pause and resume events from per-frame speech probabilities.

A pause can be the end of a turn or a breath in the middle of a sentence. The
agent starts a reply at each pause, and drops the reply if the speaker
resumes, so that the reply is ready when the turn really ends.
"""

from enum import Enum


class TurnEvent(Enum):
    """A change between speech and silence."""

    PAUSE = "pause"
    RESUME = "resume"


class PauseDetector:
    """Turns the speech probability of each frame into pause and resume events.

    A pause starts after `pause_frames` quiet frames that follow speech, so
    that a quiet frame inside a word does not count. Silence before the first
    speech is ignored.
    """

    def __init__(self, frame_ms: float, threshold: float = 0.5,
                 pause_frames: int = 2) -> None:
        self._frame_ms = frame_ms
        self._threshold = threshold
        self._pause_frames = pause_frames
        self._has_speech = False
        self._is_paused = False
        self._quiet_frames = 0

    def push(self, probability: float) -> TurnEvent | None:
        """Add one frame, and return the event that the frame causes."""
        if probability >= self._threshold:
            self._has_speech = True
            self._quiet_frames = 0
            if self._is_paused:
                self._is_paused = False
                return TurnEvent.RESUME
            return None
        if not self._has_speech:
            return None
        self._quiet_frames += 1
        if not self._is_paused and self._quiet_frames >= self._pause_frames:
            self._is_paused = True
            return TurnEvent.PAUSE
        return None

    @property
    def silence_ms(self) -> float:
        """Length of the current pause, or 0 when the speaker is talking."""
        return self._quiet_frames * self._frame_ms if self._is_paused else 0.0

    @property
    def quiet_frames(self) -> int:
        """Number of quiet frames since the last speech."""
        return self._quiet_frames

    def reset(self) -> None:
        """Start a new turn: wait for speech again."""
        self._has_speech = False
        self._is_paused = False
        self._quiet_frames = 0
