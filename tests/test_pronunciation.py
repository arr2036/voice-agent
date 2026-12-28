"""Tests for the rewrites applied before speaking."""

import unittest

from voice_agent.pronunciation import pronunciation_fix


class NameTest(unittest.TestCase):
    """How the speech model receives Sam's name."""

    def test_rewrites_on_behalf_of(self) -> None:
        self.assertEqual(pronunciation_fix("I'm calling on behalf of Sam."),
                         "I'm calling for Sam.")

    def test_leaves_other_text_alone(self) -> None:
        for text in ("Sam asked me to call.", "I'm calling for Sam.",
                     "a friend of Sam's", "the Isle of Samdale"):
            with self.subTest(text=text):
                self.assertEqual(pronunciation_fix(text), text)


class NumberTest(unittest.TestCase):
    """How the speech model receives numbers."""

    def test_reads_a_phone_number_digit_by_digit(self) -> None:
        self.assertEqual(pronunciation_fix("The number is 555 0134."),
                         "The number is five five five, zero one three four.")
        self.assertEqual(pronunciation_fix("Call (555) 012-3456 today"),
                         "Call five five five, zero one two, three four five six "
                         "today")

    def test_reads_a_reference_number_digit_by_digit(self) -> None:
        self.assertEqual(pronunciation_fix("Reference 40698171, please."),
                         "Reference four zero six nine eight one seven one, "
                         "please.")

    def test_reads_small_numbers_as_words(self) -> None:
        self.assertEqual(pronunciation_fix("up to 30 days"),
                         "up to thirty days")
        self.assertEqual(pronunciation_fix("between 2 and 3 weeks"),
                         "between two and three weeks")

    def test_reads_thousands_and_decimals_as_numbers(self) -> None:
        self.assertEqual(pronunciation_fix("about 1,000 texts"),
                         "about one thousand texts")
        self.assertEqual(pronunciation_fix("rated 3.5 stars"),
                         "rated three point five stars")

    def test_reads_money(self) -> None:
        self.assertEqual(pronunciation_fix("It costs $11.44."),
                         "It costs eleven dollars and forty-four cents.")
        self.assertEqual(pronunciation_fix("a $1 fee"), "a one dollar fee")
        self.assertEqual(pronunciation_fix("$1,250.00 owed"),
                         "one thousand, two hundred and fifty dollars owed")


if __name__ == "__main__":
    unittest.main()
