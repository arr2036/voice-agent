"""Changes to the entries of one folder, through kqueue.

A process that waits for a file to appear must start watching before the
process last checks for the file. A file that appears between the check and
the start of the watch is otherwise never reported. `FolderWatch` registers
with the kernel before the constructor returns, so a change after the
constructor returns is always reported.
"""

import asyncio
import os
import select
from pathlib import Path
from typing import Self


class FolderWatch:
    """Reports each added, removed, or renamed entry of a folder.

    Use as a context manager, which closes the watch.
    """

    def __init__(self, path: Path) -> None:
        self._fd = os.open(path, os.O_EVTONLY)
        self._kqueue = select.kqueue()
        # EV_CLEAR keeps one pending report until `changed()` reads the
        # report, however many changes happen.
        self._kqueue.control([select.kevent(
            self._fd, filter=select.KQ_FILTER_VNODE,
            flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
            fflags=select.KQ_NOTE_WRITE)], 0, 0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self._kqueue.close()
        os.close(self._fd)

    async def changed(self) -> None:
        """Wait for a change to the entries of the folder since the watch
        started, or since the last return of `changed()`."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        loop.add_reader(self._kqueue.fileno(), self._wake, future)
        try:
            await future
        finally:
            loop.remove_reader(self._kqueue.fileno())
        # Reading the pending report clears the report.
        self._kqueue.control(None, 1, 0)

    @staticmethod
    def _wake(future: asyncio.Future) -> None:
        if not future.done():
            future.set_result(None)
