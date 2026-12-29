"""Tests for what the daemon tells the agent when the audio modes change."""

import unittest

from voice_agent.call import mode_message
from voice_agent.settings import AudioSettings


def _modes(input_mode: str, output_mode: str) -> AudioSettings:
    return AudioSettings(input_mode=input_mode, output_mode=output_mode)


class ModeMessageTest(unittest.TestCase):
    """Each change of the modes gets the message that the protocol names."""

    def test_pause_and_take_over_mute_the_agent(self) -> None:
        agent = _modes("agent", "agent")
        self.assertIn("paused", mode_message(agent, _modes("agent", "none")))
        self.assertIn("taken over",
                      mode_message(agent, _modes("agent+user", "user")))

    def test_handing_back_gives_the_call_back(self) -> None:
        self.assertIn("yours again", mode_message(_modes("agent+user", "user"),
                                                  _modes("agent", "agent")))

    def test_listening_in(self) -> None:
        self.assertIn("listening", mode_message(_modes("agent", "agent"),
                                                _modes("agent+user", "agent")))

    def test_no_message_when_nothing_changes_for_the_agent(self) -> None:
        self.assertIsNone(mode_message(_modes("agent+user", "agent"),
                                       _modes("agent", "agent")))
