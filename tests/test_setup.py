"""Tests of `voice-agent setup`, against a temporary folder.

The tests never run launchctl, so that a test cannot stop or start the
daemon of the user.
"""

import plistlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from voice_agent import setup


class SetupTest(unittest.TestCase):
    """Tests of the app and of the launchd agent."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        root = Path(self._directory.name)
        self.app_path = root / "Applications/Voice Agent.app"
        self.agent_path = root / "Library/LaunchAgents/agent.plist"

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_the_app_is_signed_and_runs_the_program(self) -> None:
        self.assertTrue(setup.app_build(self.app_path))
        subprocess.run(["codesign", "--verify", "--strict",
                        str(self.app_path)], check=True)
        info = plistlib.loads(
            (self.app_path / "Contents/Info.plist").read_bytes())
        self.assertEqual(info["CFBundleIdentifier"], setup.LABEL)
        self.assertIn("NSMicrophoneUsageDescription", info)
        launcher = self.app_path / "Contents/MacOS" / setup.LAUNCHER
        result = subprocess.run([str(launcher), "/bin/sh", "-c", "exit 7"],
                                check=False)
        self.assertEqual(result.returncode, 7)

    def test_a_second_build_keeps_the_signature(self) -> None:
        setup.app_build(self.app_path)
        signature = self.app_path / "Contents/_CodeSignature/CodeResources"
        before = signature.read_bytes()
        self.assertFalse(setup.app_build(self.app_path))
        self.assertEqual(signature.read_bytes(), before)

    def test_the_agent_runs_the_daemon_through_the_app(self) -> None:
        setup.app_build(self.app_path)
        setup.agent_write(self.agent_path, self.app_path)
        subprocess.run(["plutil", "-lint", str(self.agent_path)],
                       check=True, capture_output=True)
        agent = plistlib.loads(self.agent_path.read_bytes())
        self.assertEqual(agent["Label"], setup.LABEL)
        self.assertEqual(agent["ProgramArguments"], [
            str(self.app_path / "Contents/MacOS" / setup.LAUNCHER),
            sys.executable, "-m", "voice_agent", "daemon"])
        self.assertEqual(agent["ProcessType"], "Interactive")

    def test_remove_deletes_the_agent_and_the_app(self) -> None:
        setup.app_build(self.app_path)
        setup.agent_write(self.agent_path, self.app_path)
        setup.files_remove(self.agent_path, self.app_path)
        self.assertFalse(self.app_path.exists())
        self.assertFalse(self.agent_path.exists())


if __name__ == "__main__":
    unittest.main()
