"""The `voice-agent setup` command: run the daemon at login, as an app.

macOS grants the microphone to an app, and asks again whenever the code
signature of the app changes. The daemon runs as a child of the Voice Agent
app, so the permission names Voice Agent rather than the Python interpreter.
The command:

1. Builds `~/Applications/Voice Agent.app` around a small launcher, and
   signs the app ad hoc. Two builds of one source differ byte for byte, so
   the Info.plist of the app records the SHA-256 of the launcher source. An
   app with the same Info.plist stays as it is, so that the signature, and
   with the signature the permission, survive a second run of the command.
2. Writes a launchd agent that starts the daemon through the app at login,
   and restarts the daemon after a crash.
3. Loads the agent, which starts the daemon now.

`voice-agent setup --remove` unloads the agent, and deletes the agent and the
app. The app needs `clang` from the Xcode command line tools
(`xcode-select --install`).
"""

import argparse
import hashlib
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path

from .paths import DATA_PATH

LABEL = "local.voice-agent"
APP_PATH = Path.home() / "Applications/Voice Agent.app"
AGENT_PATH = Path.home() / f"Library/LaunchAgents/{LABEL}.plist"
LAUNCHER = "voice-agent-launcher"

_INFO = {
    "CFBundleIdentifier": LABEL,
    "CFBundleName": "Voice Agent",
    "CFBundleExecutable": LAUNCHER,
    "CFBundlePackageType": "APPL",
    "CFBundleVersion": "1",
    # The app has no window and no Dock icon.
    "LSUIElement": True,
    "NSMicrophoneUsageDescription":
        "Voice Agent listens to the microphone during local calls, and "
        "while you listen in on or take over a call.",
}


class SetupError(Exception):
    """A step of the setup failed. The message says what to do."""


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True,
                            check=False)
    if result.returncode != 0:
        raise SetupError(f"{command[0]} failed: {result.stderr.strip()}")


def _info() -> dict:
    source = (resources.files("voice_agent") / "launcher.c").read_bytes()
    return _INFO | {"VoiceAgentLauncherSHA256":
                    hashlib.sha256(source).hexdigest()}


def app_build(app_path: Path) -> bool:
    """Build and sign the app at `app_path`, and return whether the app
    changed."""
    info = plistlib.dumps(_info())
    info_path = app_path / "Contents/Info.plist"
    if info_path.exists() and info_path.read_bytes() == info:
        return False
    if shutil.which("clang") is None:
        raise SetupError("Not building the app, clang is missing. Install the "
                         "Xcode command line tools with xcode-select --install")
    with tempfile.TemporaryDirectory() as directory:
        built = Path(directory) / app_path.name
        macos = built / "Contents/MacOS"
        macos.mkdir(parents=True)
        source = resources.files("voice_agent") / "launcher.c"
        with resources.as_file(source) as source_path:
            _run(["clang", "-O2", "-o", str(macos / LAUNCHER),
                  str(source_path)])
        (built / "Contents/Info.plist").write_bytes(info)
        _run(["codesign", "--force", "--sign", "-", str(built)])
        if app_path.exists():
            shutil.rmtree(app_path)
        app_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(built, app_path, symlinks=True)
    return True


def agent_write(agent_path: Path, app_path: Path) -> None:
    """Write the launchd agent that runs the daemon through the app."""
    agent = {
        "Label": LABEL,
        "ProgramArguments": [
            str(app_path / "Contents/MacOS" / LAUNCHER),
            sys.executable, "-m", "voice_agent", "daemon"],
        "RunAtLoad": True,
        # launchd restarts the daemon after a crash, and leaves a daemon
        # that a client stopped cleanly.
        "KeepAlive": {"SuccessfulExit": False},
        # Without a process type, launchd throttles the CPU and the I/O of
        # the job (launchd.plist(5)), and the audio of a call needs both.
        "ProcessType": "Interactive",
        "StandardErrorPath": str(DATA_PATH / "daemon.log"),
    }
    # launchd opens the log before the daemon creates the folder.
    DATA_PATH.mkdir(mode=0o700, parents=True, exist_ok=True)
    agent_path.parent.mkdir(parents=True, exist_ok=True)
    agent_path.write_bytes(plistlib.dumps(agent))


def _domain() -> str:
    return f"gui/{os.getuid()}"


def agent_load(agent_path: Path) -> None:
    """Load the agent, replacing a loaded copy, so that the daemon starts
    with the new settings."""
    _agent_unload()
    _run(["launchctl", "bootstrap", _domain(), str(agent_path)])


def _agent_unload() -> None:
    # launchctl fails on an agent that is not loaded, and an agent that is
    # not loaded needs nothing.
    subprocess.run(["launchctl", "bootout", f"{_domain()}/{LABEL}"],
                   capture_output=True, check=False)


def files_remove(agent_path: Path, app_path: Path) -> None:
    """Delete the agent and the app. Unload the agent first."""
    agent_path.unlink(missing_ok=True)
    if app_path.exists():
        shutil.rmtree(app_path)


def main(argv: list[str], prog: str) -> None:
    """Run `voice-agent setup`."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Run the voice-agent daemon at login, through "
                               "the Voice Agent app, which holds the "
                               "microphone permission.")
    parser.add_argument("--no-load", action="store_true",
                        help="write the app and the launchd agent, and do "
                             "not start the daemon")
    parser.add_argument("--remove", action="store_true",
                        help="stop the daemon, and delete the launchd agent "
                             "and the app")
    args = parser.parse_args(argv)
    try:
        if args.remove:
            _agent_unload()
            files_remove(AGENT_PATH, APP_PATH)
            print(f"Removed {AGENT_PATH} and {APP_PATH}")
            return
        is_changed = app_build(APP_PATH)
        print(f"{'Built' if is_changed else 'Kept'} {APP_PATH}")
        agent_write(AGENT_PATH, APP_PATH)
        print(f"Wrote {AGENT_PATH}")
        if not args.no_load:
            agent_load(AGENT_PATH)
            print(f"Started the daemon, log in {DATA_PATH / 'daemon.log'}")
    except SetupError as error:
        sys.exit(str(error))
