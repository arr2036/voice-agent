"""Tests for the kqueue watch on a folder."""

import asyncio
import socket
import tempfile
import unittest
from pathlib import Path

from voice_agent.folderwatch import FolderWatch


class FolderWatchTest(unittest.IsolatedAsyncioTestCase):
    """A watch reports every change after the watch starts."""

    async def test_a_socket_made_at_once_after_the_watch_starts_is_seen(
            self) -> None:
        # The socket appears before the event loop runs again, which is the
        # moment that a watch started on another thread can miss.
        for attempt in range(20):
            with self.subTest(attempt=attempt), \
                    tempfile.TemporaryDirectory() as folder, \
                    FolderWatch(Path(folder)) as watch, \
                    socket.socket(socket.AF_UNIX) as server:
                server.bind(str(Path(folder) / "daemon.sock"))
                await asyncio.wait_for(watch.changed(), 2)


if __name__ == "__main__":
    unittest.main()
