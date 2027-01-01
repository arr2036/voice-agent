"""Where the voice agent keeps its files.

Every program of the voice agent reads the paths from here, so that the
daemon, the clients, and the checker agree on one location.
"""

import re
from pathlib import Path

DATA_PATH = Path.home() / "Library/Application Support/voice-agent"

# The calls. Each call keeps every file of the call in a folder named after
# the call ID, so that one rename removes the whole call. Worked example, for
# call 20261229T152236Z:
#
#     calls/20261229T152236Z/events.jsonl   the call log
#     calls/20261229T152236Z/agent.flac     the whole call, agent side
#     calls/20261229T152236Z/them.flac      the whole call, the other person
#     calls/20261229T152236Z/line.flac      the whole call, as the line sent
#     calls/20261229T152236Z/agent.json     the pieces of agent.flac
#     calls/20261229T152236Z/25.flac        the fragment of `said` seq 25
CALLS_PATH = DATA_PATH / "calls"

# The name of the call log in the folder of a call.
CALL_LOG_NAME = "events.jsonl"

# The form of a call ID: the start time, and a counter for the second call to
# start in the same second. Worked example: 20261229T152236Z-2
CALL_ID = re.compile(r"\d{8}T\d{6}Z(-\d+)?")


def call_log_path(calls_path: Path, call_id: str) -> Path:
    """Return the path of the log of a call."""
    return calls_path / call_id / CALL_LOG_NAME

# The control socket of the daemon. The folder has mode 700, so only the
# user who runs the daemon can reach the socket.
SOCKET_PATH = DATA_PATH / "daemon.sock"

# The secret that a browser sends with each request. Only the user who runs
# the daemon can read the file.
WEB_TOKEN_PATH = DATA_PATH / "web-token"
