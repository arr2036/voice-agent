"""Tests for the checks on the settings of a call."""

import unittest

from voice_agent.settings import (HEADSET_GAIN_DB_MAX, AudioSettings,
                                  RequestError, audio_settings_update)


class AudioSettingsTest(unittest.TestCase):
    """The headset gain of `audio`."""

    def test_the_headset_gain_changes_during_a_call(self) -> None:
        audio = audio_settings_update(AudioSettings(),
                                      {"headset_gain_db": 9}, is_running=True)
        self.assertEqual(audio.headset_gain_db, 9)

    def test_a_headset_gain_out_of_range_is_refused(self) -> None:
        with self.assertRaisesRegex(RequestError, "between"):
            audio_settings_update(AudioSettings(),
                                  {"headset_gain_db": HEADSET_GAIN_DB_MAX + 1},
                                  is_running=True)

    def test_a_headset_gain_must_be_a_number(self) -> None:
        for value in ("6", True):
            with self.subTest(value=value), \
                    self.assertRaisesRegex(RequestError, "wrong type"):
                audio_settings_update(AudioSettings(),
                                      {"headset_gain_db": value},
                                      is_running=True)


if __name__ == "__main__":
    unittest.main()
