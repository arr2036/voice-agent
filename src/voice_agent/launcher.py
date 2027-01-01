"""The Voice Agent app, which holds the microphone permission.

macOS grants the microphone to the app that is responsible for a process. A
subcommand that opens the microphone calls `app_enter` first, so that the
permission names Voice Agent, and not the terminal program of the user.
`voice-agent setup` builds the app.
"""

import os
import sys
from pathlib import Path

APP_PATH = Path.home() / "Applications/Voice Agent.app"
LAUNCHER = "voice-agent-launcher"

# Set in a process that the launcher started.
_ENTERED = "VOICE_AGENT_LAUNCHED"


def launcher_path(app_path: Path) -> Path:
    """Return the path of the executable of the app."""
    return app_path / "Contents/MacOS" / LAUNCHER


def app_enter(app_path: Path = APP_PATH) -> None:
    """Start this command again through the app.

    Returns when the command already runs through the app, and when the app
    is not installed. The command then uses the permission of the terminal
    program.
    """
    launcher = launcher_path(app_path)
    if _ENTERED in os.environ or not launcher.exists():
        return
    os.environ[_ENTERED] = "1"
    os.execv(launcher, [str(launcher), sys.executable, *sys.orig_argv[1:]])
