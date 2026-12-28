"""Tests for the call brief and the scenarios."""

import unittest

from voice_agent.brief import CallBrief
from voice_agent.scenarios import SCENARIOS


class BriefTest(unittest.TestCase):
    """The system prompt that the agent receives."""

    def test_lists_only_the_given_facts(self) -> None:
        prompt = CallBrief("Sam", "Cancel the order.",
                           ("Order number 1234.",)).system_prompt()
        self.assertIn("- Order number 1234.", prompt)
        self.assertIn("Goal: Cancel the order.", prompt)
        self.assertIn('Say "I\'m calling for Sam"', prompt)

    def test_says_nothing_extra_without_facts(self) -> None:
        prompt = CallBrief("Sam", "Ask the opening hours.").system_prompt()
        self.assertIn("- Nothing beyond your goal.", prompt)

    def test_scenario_names_are_unique(self) -> None:
        names = [scenario.name for scenario in SCENARIOS]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
