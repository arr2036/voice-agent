"""One worker thread that runs the most urgent job first.

The speech models of every call share one thread, because MLX ties its
arrays to the thread that made them. With several calls, the order of the
jobs on that thread decides which call waits. `PriorityExecutor` runs the
job with the lowest priority number first, and jobs of the same priority in
the order of submission. The worker thread waits on a condition variable
for work, so the worker never polls.
"""

import heapq
import itertools
import threading
from collections.abc import Callable
from concurrent.futures import Future

# Speech recognition and the turn model: every call waits on these to reply.
PRIORITY_HEARING = 0
# The speech of every reply. Each step of the speech batch is a separate job.
# Because of the separate jobs, a hearing job waits for at most one step of
# the batch, not for a whole speech.
PRIORITY_SPEECH = 1
# Work that no call waits on, such as loading and the simulated caller.
PRIORITY_BACKGROUND = 2


class PriorityExecutor:
    """Runs submitted functions on one thread, the lowest number first."""

    def __init__(self, name: str) -> None:
        self._jobs: list[tuple[int, int, Callable, tuple, Future]] = []
        self._order = itertools.count()
        self._condition = threading.Condition()
        self._is_shut_down = False
        self._thread = threading.Thread(target=self._run, name=name,
                                        daemon=True)
        self._thread.start()

    def submit(self, priority: int, function: Callable, *args) -> Future:
        """Queue `function(*args)`, and return the future of the result."""
        future: Future = Future()
        with self._condition:
            if self._is_shut_down:
                raise RuntimeError("the executor is shut down")
            heapq.heappush(self._jobs, (priority, next(self._order),
                                        function, args, future))
            self._condition.notify()
        return future

    def shutdown(self) -> None:
        """Finish the queued jobs, then stop the thread."""
        with self._condition:
            self._is_shut_down = True
            self._condition.notify()
        self._thread.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._jobs and not self._is_shut_down:
                    self._condition.wait()
                if not self._jobs:
                    return
                _, _, function, args, future = heapq.heappop(self._jobs)
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(function(*args))
            except BaseException as error:  # pylint: disable=broad-exception-caught
                # The caller gets the failure, through the future.
                future.set_exception(error)
