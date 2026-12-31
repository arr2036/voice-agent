"""Tests for the hold tracker."""

import unittest

from voice_agent.music import HOLD_S, HoldChange, HoldTracker

MUSIC = (0.6, 0.02)
SPEECH = (0.01, 0.8)


class HoldTrackerTest(unittest.TestCase):
    """The starts and ends of a hold that the tracker reports."""

    def setUp(self) -> None:
        self.now = 0.0
        self.changes: list[HoldChange] = []
        self.hold = HoldTracker(512, clock=lambda: self.now)
        self.hold.on_change = self.changes.append

    def test_music_starts_a_hold_once(self) -> None:
        self.hold.note(*MUSIC)
        self.now += 10
        self.hold.note(*MUSIC)
        self.assertEqual(self.changes, [HoldChange.STARTED])

    def test_speech_ends_the_hold_at_once(self) -> None:
        self.hold.note(*MUSIC)
        self.now += 10
        self.hold.note(*SPEECH)
        self.assertEqual(self.changes, [HoldChange.STARTED, HoldChange.ENDED])
        # Music after the speech starts a new hold.
        self.now += 10
        self.hold.note(*MUSIC)
        self.assertEqual(self.changes, [HoldChange.STARTED, HoldChange.ENDED,
                                        HoldChange.STARTED])

    def test_a_quiet_window_keeps_the_hold(self) -> None:
        self.hold.note(*MUSIC)
        self.now += 10
        self.hold.note(0.1, 0.1)
        self.assertEqual(self.changes, [HoldChange.STARTED])

    def test_the_hold_ends_at_a_window_after_the_hold_time(self) -> None:
        self.hold.note(*MUSIC)
        self.now += HOLD_S + 1
        self.hold.note(0.1, 0.1)
        self.assertEqual(self.changes, [HoldChange.STARTED, HoldChange.ENDED])


if __name__ == "__main__":
    unittest.main()
