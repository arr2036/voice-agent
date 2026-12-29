"""Tests for comparing what the agent meant to say with what was heard."""

import unittest

from voice_agent.check import piece_compare, words_normalise


class CheckTest(unittest.TestCase):
    """Word comparison."""

    def test_normalises_numbers_and_punctuation(self) -> None:
        self.assertEqual(words_normalise("Call 555 0134, OK?"),
                         ["call", "five", "five", "five", "zero", "one",
                          "three", "four", "ok"])
        self.assertEqual(words_normalise("in 30 days"),
                         ["in", "thirty", "days"])
        self.assertEqual(words_normalise("zero oh"), ["zero", "zero"])

    def test_finds_a_skipped_digit(self) -> None:
        missing, added = piece_compare(
            "The number is five five five, zero one three four.",
            "The number is 55 0134.")
        self.assertEqual(missing, ["five", "five"])
        self.assertEqual(added, ["fifty"])

    def test_matching_speech_has_no_problem(self) -> None:
        self.assertEqual(piece_compare("five five five, zero one three four.",
                                       "555-0134"), ([], []))


class InterruptedTest(unittest.TestCase):
    """A piece that the other person cut short."""

    def test_the_unplayed_end_does_not_count(self) -> None:
        self.assertEqual(piece_compare(
            "No, I'm an AI assistant calling on someone's behalf.",
            "No, I'm an AI assistant call", interrupted=True),
            ([], ["call"]))

    def test_a_skip_before_the_cut_still_counts(self) -> None:
        missing, _ = piece_compare("The number is five five five, zero one.",
                                   "The number is five five, zero",
                                   interrupted=True)
        self.assertEqual(missing, ["five"])


if __name__ == "__main__":
    unittest.main()
