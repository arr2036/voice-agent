"""The folders of the calls on disk: the log and the recordings of each call.

Another program can change the folders at any time. To stay inside the folder
of the call, the functions that send a recording to a client or erase a call
open each name relative to the folder before, and never follow a symlink.
"""

import asyncio
import errno
import json
import logging
import os
import secrets
import shutil
import stat
from pathlib import Path

from .paths import CALL_ID, CALL_LOG_NAME, call_log_path

LOG = logging.getLogger("voice_agent.daemon")

# The start of the name that the folder of a deleted call takes until the
# folder is erased.
_TRASH_PREFIX = ".deleting-"


def _folder_open(calls_path) -> int:
    """Open the folder of the calls, refusing a symlink in its place, and
    return the descriptor. Paths relative to the descriptor cannot be
    redirected by a change to the path of the folder."""
    return os.open(calls_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _trash_erase(calls_path, name: str) -> None:
    """Erase a trash folder of the calls folder, without following any
    symlink inside the trash folder."""
    folder = _folder_open(calls_path)
    try:
        # A symlink in place of the folder of a call is removed, and the
        # target stays. `rmtree` refuses a symlink, so a symlink that
        # replaces a folder after this check cannot steer the erase.
        mode = os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            os.unlink(name, dir_fd=folder)
        else:
            shutil.rmtree(name, dir_fd=folder)
    finally:
        os.close(folder)


def _recording_read(calls_path, call_id: str, name: str) -> bytes | None:
    """Return a file in the folder of a call, or None when the file does not
    exist.

    Each step opens the next name relative to the descriptor of the folder
    before, and refuses a symlink, so that no change to the folders during
    the read can lead to a file outside the folder of the call.
    """
    descriptors = []
    try:
        descriptors.append(_folder_open(calls_path))
        descriptors.append(os.open(
            call_id, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=descriptors[-1]))
        # Without O_NONBLOCK, opening a named pipe would wait for a writer.
        descriptors.append(os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=descriptors[-1]))
        if not stat.S_ISREG(os.fstat(descriptors[-1]).st_mode):
            return None
        with os.fdopen(descriptors.pop(), "rb") as file:
            return file.read()
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR):
            LOG.warning("Refusing the recording %s of call %s, %s", name,
                        call_id, error)
        return None
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


class CallStore:
    """The folders of every call, running or ended."""

    def __init__(self, calls_path: Path) -> None:
        self.path = calls_path

    def log_path(self, call_id: str) -> Path:
        """Return the path of the log of a call."""
        return call_log_path(self.path, call_id)

    def log_exists(self, call_id: str) -> bool:
        """Whether the call has a log."""
        return self.log_path(call_id).exists()

    def log_read(self, call_id: str) -> list[dict]:
        """Return the events in the log of a call."""
        return [json.loads(line)
                for line in self.log_path(call_id).read_text().splitlines()]

    def call_ids(self) -> list[str]:
        """Return the ID of each call that has a log, in no order."""
        # Only a folder named after a call ID holds a call.
        return [path.parent.name for path in self.path.glob(f"*/{CALL_LOG_NAME}")
                if CALL_ID.fullmatch(path.parent.name)]

    async def recording_read(self, call_id: str, seq: int) -> bytes | None:
        """Return the FLAC file of the event `seq` of a call, or None when no
        such recording exists."""
        if not CALL_ID.fullmatch(call_id):
            return None
        return await asyncio.to_thread(_recording_read, self.path, call_id,
                                       f"{seq}.flac")

    def trash_move(self, call_id: str) -> str | None:
        """Move the folder of a call out of sight, and return the name that
        the folder takes, or None when no folder exists.

        One rename, relative to the descriptor of the calls folder, takes the
        whole folder of the call out of sight. A rename moves the name itself
        and never follows a symlink, so a symlink in place of the folder
        moves, and the target of the symlink stays.
        """
        trash = f"{_TRASH_PREFIX}{call_id}-{secrets.token_hex(8)}"
        folder = _folder_open(self.path)
        try:
            os.rename(call_id, trash, src_dir_fd=folder, dst_dir_fd=folder)
        except FileNotFoundError:
            return None
        finally:
            os.close(folder)
        return trash

    async def trash_erase(self, trash: str) -> None:
        """Erase a folder that `trash_move` moved, on a thread."""
        await asyncio.to_thread(_trash_erase, self.path, trash)

    async def trash_erase_left(self) -> None:
        """Erase the folders that a daemon left when the daemon stopped in
        the middle of a deletion."""
        for path in self.path.glob(f"{_TRASH_PREFIX}*"):
            await self.trash_erase(path.name)
