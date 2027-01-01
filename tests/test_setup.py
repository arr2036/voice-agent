"""Tests of `voice-agent setup`, against a temporary folder.

The tests never run launchctl, so that a test cannot stop or start the
daemon of the user.
"""

import os
import plistlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from voice_agent import setup
from voice_agent.launcher import app_enter, launcher_path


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
        launcher = launcher_path(self.app_path)
        result = subprocess.run([str(launcher), "/bin/sh", "-c", "exit 7"],
                                check=False)
        self.assertEqual(result.returncode, 7)

    def test_the_app_is_responsible_for_the_program(self) -> None:
        setup.app_build(self.app_path)
        # The launcher is the parent of the program. No header declares the
        # function that returns the responsible process.
        program = (
            "import ctypes, os; "
            "find = ctypes.CDLL(None)"
            ".responsibility_get_pid_responsible_for_pid; "
            "print(find(os.getpid()) == os.getppid())")
        result = subprocess.run(
            [str(launcher_path(self.app_path)), sys.executable, "-c",
             program], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), "True")

    def test_a_command_starts_again_through_the_app_once(self) -> None:
        setup.app_build(self.app_path)
        launcher = launcher_path(self.app_path)
        with (mock.patch.dict(os.environ), mock.patch("os.execv") as execv):
            os.environ.pop("VOICE_AGENT_LAUNCHED", None)
            app_enter(self.app_path)
            execv.assert_called_once_with(
                launcher,
                [str(launcher), sys.executable, *sys.orig_argv[1:]])
            app_enter(self.app_path)
            execv.assert_called_once()

    def test_a_command_runs_directly_without_the_app(self) -> None:
        with (mock.patch.dict(os.environ), mock.patch("os.execv") as execv):
            os.environ.pop("VOICE_AGENT_LAUNCHED", None)
            app_enter(self.app_path)
            execv.assert_not_called()

    def test_a_second_build_keeps_the_signature(self) -> None:
        setup.app_build(self.app_path)
        signature = self.app_path / "Contents/_CodeSignature/CodeResources"
        before = signature.read_bytes()
        self.assertFalse(setup.app_build(self.app_path))
        self.assertEqual(signature.read_bytes(), before)

    def test_the_agent_runs_the_daemon(self) -> None:
        setup.agent_write(self.agent_path)
        subprocess.run(["plutil", "-lint", str(self.agent_path)],
                       check=True, capture_output=True)
        agent = plistlib.loads(self.agent_path.read_bytes())
        self.assertEqual(agent["Label"], setup.LABEL)
        self.assertEqual(agent["ProgramArguments"], [
            sys.executable, "-m", "voice_agent", "daemon"])
        self.assertEqual(agent["ProcessType"], "Interactive")

    def test_remove_deletes_the_agent_and_the_app(self) -> None:
        setup.app_build(self.app_path)
        setup.agent_write(self.agent_path)
        setup.files_remove(self.agent_path, self.app_path)
        self.assertFalse(self.app_path.exists())
        self.assertFalse(self.agent_path.exists())


if __name__ == "__main__":
    unittest.main()
