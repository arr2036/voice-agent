"""A thread that owns speech models, and takes messages from an inbox.

MLX ties an array to the thread that made the array, so one thread loads a
model and makes every call of the model. Other threads post messages, and the
results travel back through the future or the callback in each message. The
threads share nothing else. The thread sleeps while the inbox is empty and no
work is in progress.

A thread takes every message in the inbox at once. Requests that arrive while
the thread is busy therefore wait together, and the thread can run the
requests as one batch.
"""

import queue
import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future


class AbstractModelThread(ABC):
    """Loads models on a thread of its own, and then handles messages."""

    def __init__(self, name: str) -> None:
        # None asks the thread to stop.
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._loaded: Future = Future()
        self._thread = threading.Thread(target=self._run, name=name,
                                        daemon=True)

    def start(self) -> Future:
        """Start the thread, and return the future of the end of loading.

        A caller that stops waiting does not stop the loading.
        """
        # A running future cannot be cancelled, so the thread can always set
        # the result.
        self._loaded.set_running_or_notify_cancel()
        self._thread.start()
        return self._loaded

    def post(self, message: object) -> None:
        """Queue a message. Any thread can call `post`."""
        self._inbox.put(message)

    def close(self) -> None:
        """Handle the messages in the inbox, then stop the thread."""
        self._inbox.put(None)
        self._thread.join()

    @abstractmethod
    def _load(self) -> None:
        """Load the models."""
        raise NotImplementedError

    @abstractmethod
    def _handle(self, messages: list) -> None:
        """Handle every message that the inbox held. A failure must reach the
        sender of the message, because an exception here stops the thread."""
        raise NotImplementedError

    @property
    def _is_working(self) -> bool:
        """Whether `_work()` has more to do."""
        return False

    def _work(self) -> None:
        """Do one short piece of work, between two looks at the inbox."""

    def _unload(self) -> None:
        """Release what `_load()` took."""

    def _inbox_take(self) -> list:
        messages = []
        try:
            messages.append(self._inbox.get(block=not self._is_working))
            while True:
                messages.append(self._inbox.get_nowait())
        except queue.Empty:
            return messages

    def _run(self) -> None:
        try:
            self._load()
        except BaseException as error:  # pylint: disable=broad-exception-caught
            # The caller of `start()` gets the failure.
            self._loaded.set_exception(error)
            return
        self._loaded.set_result(None)
        is_closing = False
        while not is_closing:
            messages = self._inbox_take()
            is_closing = None in messages
            self._handle([message for message in messages
                          if message is not None])
            if self._is_working and not is_closing:
                self._work()
        self._unload()
