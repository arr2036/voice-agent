"""Tests for the call brief and the scenarios."""

import unittest

from voice_agent.brief import CallBrief
from voice_agent.scenarios import SCENARIOS, WRONG_NUMBER


class BriefTest(unittest.TestCase):
    """The system prompt that the agent receives."""

    def test_lists_only_the_given_facts(self) -> None:
        prompt = CallBrief("Cancel the order.",
                           {"order number": "1234"},
                           principal_name="Sam").system_prompt()
        self.assertIn("- order number: 1234", prompt)
        self.assertIn("Goal: Cancel the order.", prompt)
        self.assertIn('Say "I\'m calling for Sam"', prompt)

    def test_says_nothing_extra_without_facts(self) -> None:
        prompt = CallBrief("Ask the opening hours.").system_prompt()
        self.assertIn("- Nothing beyond your goal.", prompt)

    def test_keeps_an_unnamed_principal_out_of_the_prompt(self) -> None:
        prompt = CallBrief("Ask the opening hours.").system_prompt()
        self.assertNotIn("Sam", prompt)
        self.assertIn("Never give a name", prompt)

    def test_does_not_tell_the_model_that_it_is_an_ai(self) -> None:
        prompt = CallBrief("Ask the opening hours.").system_prompt()
        self.assertNotIn("You are an AI", prompt)
        self.assertIn("Do not say that you are an AI unless someone asks",
                      prompt)

    def test_wrong_number_brief_keeps_the_name_private(self) -> None:
        self.assertIsNone(WRONG_NUMBER.principal_name)
        self.assertNotIn("Sam", WRONG_NUMBER.system_prompt())

    def test_scenario_names_are_unique(self) -> None:
        names = [scenario.name for scenario in SCENARIOS]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
