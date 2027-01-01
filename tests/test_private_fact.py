"""Tests for the private facts: what hides in the words of the other person,
and what the voice and the keypad send."""

import unittest
from unittest import mock

from voice_agent import private_fact
from voice_agent.private_fact import PrivateFacts, brief_split, fact_say
from voice_agent.settings import RequestError


class MaskTest(unittest.TestCase):
    """A label takes the place of each private fact that somebody says."""

    def setUp(self) -> None:
        self.facts = PrivateFacts({
            "PIN": "4821", "card": "4929 1234 5678 9012", "code": "AB-1234",
            "birthday": "1980-02-03", "pet": "Bluebird"})

    def _check(self, cases: dict[str, str]) -> None:
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertEqual(self.facts.mask(text), expected)

    def test_the_whole_fact_hides_however_somebody_says_the_fact(self) -> None:
        self._check({
            "So 4821, right?": "So [PIN], right?",
            "4 8 2 1": "[PIN]",
            "four eight two one.": "[PIN].",
            "four eight, and then two one": "[PIN]",
            "forty-eight twenty-one": "[PIN]",
            "A B one two three four": "[code]",
            "ab1234 yes": "[code] yes",
            "blue bird, lovely": "[pet], lovely",
            "February 3rd, 1980": "[birthday]",
            "02/03/1980": "[birthday]",
            "3/2/1980": "[birthday]",
            "the third of February nineteen eighty": "the [birthday]",
            "4929 1234, double five": "[part of card], double five"})

    def test_a_part_or_a_mistake_hides_and_says_so(self) -> None:
        self._check({
            "The last three are 821.": "The last three are [part of PIN].",
            "That's 4831.": "That's [PIN, wrong].",
            "4822": "[PIN, wrong]",
            "4, 8, 2, 1, 4, 1, 8, 8": "[PIN, wrong]",
            "4 8.": "[part of PIN].",
            "four eight two two": "[PIN, wrong]"})

    def test_other_words_and_numbers_stay(self) -> None:
        for text in ("I have 48 here.",
                     "Ask the third person about it, one second.",
                     "Your balance is $1,250.50 as of May 2.",
                     "Call 555 0142 between 9 and 5.", "It was in 1999.",
                     "", "..."):
            with self.subTest(text):
                self.assertEqual(self.facts.mask(text), text)

    def test_a_replaced_value_stays_hidden(self) -> None:
        self.facts.update({"PIN": "7355"})
        self._check({"4821 or 7355": "[PIN] or [PIN]"})


class SendTest(unittest.TestCase):
    """What the voice says, and which keys go out."""

    def test_the_voice_spells_numbers_and_keeps_words_and_dates(self) -> None:
        for value, expected in {
                "4821": "Four eight two one.",
                "482139": "Four eight two one, three nine.",
                "AB-12": "A. B. One two.",
                "Bluebird": "Bluebird",
                "12 Oak Road": "One two. Oak Road",
                "sam7@example.com": "S. A. M. Seven. At. E. X. A. M. P. L. E. "
                                    "Dot. C. O. M.",
                "1980-02-03": "February third, nineteen eighty"}.items():
            with self.subTest(value):
                self.assertEqual(fact_say(value), expected)

    def test_the_check_of_the_voice_wants_every_digit(self) -> None:
        facts = PrivateFacts({"PIN": "4821", "code": "AB-12",
                              "birthday": "1980-02-03", "pet": "Bluebird"})
        for name, heard, expected in (
                ("PIN", "4 8 2 1.", True), ("PIN", "4, 8, 2, 1, 8, 8,", False),
                ("PIN", "482", False), ("PIN", "", False),
                ("code", "a b one two", True), ("code", "AB 13", False),
                ("birthday", "February 3rd, 1980.", True),
                ("birthday", "February 3rd, 1918.", False),
                ("pet", "Blue bird", True)):
            with self.subTest(heard):
                self.assertEqual(facts.is_said(name, heard), expected)

    def test_only_a_number_goes_to_the_keypad(self) -> None:
        facts = PrivateFacts({"PIN": "48-21", "code": "AB 1234",
                              "long": "1" * 33})
        self.assertEqual(facts.keys("PIN"), "4821")
        for name in ("code", "long", "unknown"):
            self.assertIsNone(facts.keys(name))
        self.assertIsNone(facts.spoken("unknown"))


class BriefSplitTest(unittest.IsolatedAsyncioTestCase):
    """The values leave the brief before anything logs the brief."""

    async def _split(self, fact: dict | None, party: str = "user") -> tuple:
        with mock.patch.object(private_fact, "password_read",
                               self.password_read):
            return await brief_split({"goal": "x",
                                      "private_fact": {"PIN": fact}}, party)

    def setUp(self) -> None:
        self.password_read = mock.AsyncMock(return_value="4821")

    async def test_a_typed_value_leaves_the_brief(self) -> None:
        brief, values = await self._split({"source": "text",
                                           "value": " 4821 "})
        self.assertEqual(brief, {"goal": "x", "private_fact": {
            "PIN": {"source": "text"}}})
        self.assertEqual(values, {"PIN": "4821"})

    async def test_the_name_of_the_fact_names_the_keychain_item(self) -> None:
        brief, values = await self._split({"source": "keychain"}, "claude")
        self.password_read.assert_awaited_once_with("voice_agent_fact", "PIN")
        self.assertEqual(brief["private_fact"], {"PIN": {"source":
                                                         "keychain"}})
        self.assertEqual(values, {"PIN": "4821"})

    async def test_a_withdrawn_fact_needs_no_value(self) -> None:
        brief, values = await self._split(None)
        self.assertEqual(brief["private_fact"], {"PIN": None})
        self.assertEqual(values, {})

    async def test_a_fact_without_a_value_refuses_the_request(self) -> None:
        for fact in ({"source": "text"}, {"source": "text", "value": " "},
                     {"source": "keychain", "value": "4821"}):
            with self.subTest(fact), self.assertRaises(RequestError) as caught:
                await self._split(fact)
            self.assertNotIn("4821", str(caught.exception))
        self.password_read.return_value = None
        with self.assertRaisesRegex(RequestError, "security add-generic"):
            await self._split({"source": "keychain"})

    async def test_claude_cannot_type_a_value(self) -> None:
        with self.assertRaisesRegex(RequestError, "only the user"):
            await self._split({"source": "text", "value": "4821"}, "claude")


if __name__ == "__main__":
    unittest.main()
