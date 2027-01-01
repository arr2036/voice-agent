"""The microphone of a client, in the daemon.

The microphone arrives as one or more HTTP/2 requests, which `Microphone`
joins into one stream of bytes.
"""

import asyncio
from collections.abc import AsyncIterator

from .http2 import Http2Stream
from .pcm import HEARING_RATE, SAMPLE_BYTES

# The daemon plays the microphone at the pace of the call. After a pause of the
# network, the delayed audio arrives together, and would delay every later word
# of the user. The daemon drops new audio while more than this much earlier
# audio waits to play.
_BACKLOG_S = 0.4
# The most requests that wait for a missing request. A request that the client
# has dropped never arrives. When more requests than this wait, the microphone
# skips the missing request.
_WAITING_MAX = 8


class Microphone:
    """Joins the requests of one microphone, in the order of the numbers."""

    def __init__(self) -> None:
        self._waiting: dict[int, Http2Stream] = {}
        self._next = 0
        self._arrival = asyncio.Event()
        self.is_ended = False
        # The time at which the accepted audio finishes playing.
        self._played_at = 0.0

    def take(self, number: int, stream: Http2Stream) -> bool:
        """Take request `number`. Return false for a number that the
        microphone has passed, and after the end of the microphone."""
        if self.is_ended or number < self._next:
            return False
        self._waiting[number] = stream
        self._arrival.set()
        return True

    def end(self) -> None:
        """End the microphone, and every request of the microphone."""
        self.is_ended = True
        for stream in self._waiting.values():
            # The client can still be sending, and a reset tells the client
            # to stop.
            stream.reset()
        self._arrival.set()

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield the audio as the audio arrives, until the microphone ends.
        The microphone ends when the audio session closes, or when the client
        resets the request that the daemon reads."""
        while (stream := await self._stream_wait()) is not None:
            async for data in stream.chunks():
                if not self._is_backlogged(data):
                    yield data
            # `end()` has reset the request, or the client has left.
            if self.is_ended or stream.gone.is_set():
                return
            del self._waiting[self._next]
            self._next += 1
            stream.respond(204, is_ended=True)

    async def _stream_wait(self) -> Http2Stream | None:
        """Return the next request, or None once the microphone has ended."""
        while self._next not in self._waiting:
            if self.is_ended:
                return None
            if len(self._waiting) > _WAITING_MAX:
                self._next = min(self._waiting)
                break
            self._arrival.clear()
            await self._arrival.wait()
        return self._waiting[self._next]

    def _is_backlogged(self, data: bytes) -> bool:
        now = asyncio.get_running_loop().time()
        if self._played_at - now > _BACKLOG_S:
            return True
        self._played_at = max(self._played_at, now) \
            + len(data) / SAMPLE_BYTES / HEARING_RATE
        return False
