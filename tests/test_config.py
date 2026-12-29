"""Tests for the configuration file, and the SIP target of a tel: URI."""

import tempfile
import unittest
from pathlib import Path

from voice_agent.config import ConfigError, sip_settings_load
from voice_agent.line import sip_target


class ConfigTest(unittest.TestCase):
    """The [sip] section of config.ini."""

    def _load(self, text: str):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.ini"
            path.write_text(text)
            return sip_settings_load(path)

    def test_no_section_means_no_trunk(self) -> None:
        self.assertIsNone(self._load("[other]\nkey = value\n"))

    def test_the_file_overrides_only_what_the_file_names(self) -> None:
        settings = self._load("[sip]\nproxy = proxy.example.com\nport = 5010\n"
                              "domain = sip.example.com\nusername = 5550100\n")
        self.assertEqual(settings.port, 5010)
        self.assertEqual(settings.keychain_service, "voice_agent_sip")

    def test_a_missing_required_key_is_an_error(self) -> None:
        with self.assertRaisesRegex(ConfigError, "domain is missing"):
            self._load("[sip]\nproxy = p\nusername = u\n")

    def test_keys_as_tones_reads_the_words_of_a_bool(self) -> None:
        base = "[sip]\nproxy = p\ndomain = d\nusername = u\n"
        self.assertFalse(self._load(base).keys_as_tones)
        self.assertTrue(self._load(base + "keys_as_tones = yes\n")
                        .keys_as_tones)
        self.assertFalse(self._load(base + "keys_as_tones = false\n")
                         .keys_as_tones)
        with self.assertRaisesRegex(ConfigError, "keys_as_tones in"):
            self._load(base + "keys_as_tones = maybe\n")

    def test_a_bad_number_is_an_error(self) -> None:
        with self.assertRaisesRegex(ConfigError, "port in"):
            self._load("[sip]\nproxy = p\ndomain = d\nusername = u\n"
                       "port = fifty\n")


class SipTargetTest(unittest.TestCase):
    """The INVITE target of each kind of URI."""

    def test_a_number_dials_through_the_domain(self) -> None:
        self.assertEqual(sip_target("tel:+18005550100", "sip.example.com"),
                         "sip:18005550100@sip.example.com")

    def test_a_sip_uri_goes_unchanged(self) -> None:
        self.assertEqual(sip_target("sip:alice@example.com", "x"),
                         "sip:alice@example.com")
