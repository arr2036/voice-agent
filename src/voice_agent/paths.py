"""Where the voice agent keeps its files.

Every program of the voice agent reads the paths from here, so that the
daemon, the clients, and the checker agree on one location.
"""

from pathlib import Path

DATA_PATH = Path.home() / "Library/Application Support/voice-agent"

# The log and the recordings of each call.
CALLS_PATH = DATA_PATH / "calls"

# The control socket of the daemon. The folder has mode 700, so only the
# user who runs the daemon can reach the socket.
SOCKET_PATH = DATA_PATH / "daemon.sock"
