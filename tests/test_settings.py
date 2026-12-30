"""Tests for the settings of a call: the update of the brief, which the
schemas cannot describe."""

import unittest

from voice_agent.brief import CallBrief
from voice_agent.settings import brief_create, brief_update


class BriefUpdateTest(unittest.TestCase):
    """`may_give_out` merges into the facts of the brief."""

    def test_a_fact_is_added_replaced_and_withdrawn(self) -> None:
        brief = brief_create({"goal": "Book a table.",
                              "may_give_out": {"party size": "2",
                                               "time": "7 pm"}})
        brief = brief_update(brief, {"may_give_out": {
            "party size": "4", "time": None, "name": "Sam"}})
        self.assertEqual(brief.may_give_out, {"party size": "4",
                                              "name": "Sam"})
        self.assertEqual(brief.goal, "Book a table.")

    def test_an_update_without_facts_keeps_the_facts(self) -> None:
        brief = CallBrief(goal="Book a table.",
                          may_give_out={"party size": "2"})
        brief = brief_update(brief, {"goal": "Move the booking."})
        self.assertEqual((brief.goal, brief.may_give_out),
                         ("Move the booking.", {"party size": "2"}))


if __name__ == "__main__":
    unittest.main()
