"""Pause and resume events from per-frame speech probabilities.

A pause can be the end of a turn or a breath in the middle of a sentence. The
agent starts a reply at each pause, and drops the reply if the speaker
resumes, so that the reply is ready when the turn really ends.
"""

import math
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
    def has_speech(self) -> bool:
        """Whether the current turn has speech."""
        return self._has_speech

    @property
    def quiet_frames(self) -> int:
        """Number of quiet frames since the last speech."""
        return self._quiet_frames

    def reset(self) -> None:
        """Start a new turn: wait for speech again."""
        self._has_speech = False
        self._is_paused = False
        self._quiet_frames = 0


class SpeechGate:
    """Keeps the speech of the person on the phone, and drops quieter speech
    in the background.

    The person who holds the phone speaks much louder on the line than a
    television or a conversation behind the person: about 20 dB louder on a
    test call. Within one sentence, though, a soft consonant is easily 20 dB
    below a loud vowel, so the gate compares a smoothed level, the power of
    the frames averaged over about a syllable (`smoothing_s`), not the level
    of single frames.

    The gate keeps a reference: the loudest smoothed level of speech so far.
    The reference rises at once to louder speech, and sinks slowly, by
    `sink_db_s` decibels a second, so that the reference follows a change in
    the volume of the line but not a pause in the talk. Speech whose
    smoothed level lies more than `gate_db` below the reference does not
    count. At the start of a call the reference is the floor, so speech of
    any level counts until the first loud speech arrives.
    """

    def __init__(self, frame_ms: float, gate_db: float = 10.0,
                 smoothing_s: float = 0.4, sink_db_s: float = 0.1,
                 floor_db: float = -60.0) -> None:
        self._gate_db = gate_db
        self._smoothing = frame_ms / 1000 / smoothing_s
        self._sink_db = sink_db_s * frame_ms / 1000
        self._floor_db = floor_db
        self._power = 0.0
        self._reference_db = floor_db

    def push(self, is_speech: bool, power: float) -> bool:
        """Add one frame and its power, the mean of the squared samples, and
        return whether the frame counts as speech."""
        self._power += self._smoothing * (power - self._power)
        level_db = 10 * math.log10(max(self._power, 1e-12))
        if is_speech and level_db > self._reference_db:
            self._reference_db = level_db
        else:
            self._reference_db = max(self._floor_db,
                                     self._reference_db - self._sink_db)
        return is_speech and level_db >= self._reference_db - self._gate_db
