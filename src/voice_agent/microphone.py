"""The microphone of a client, in the daemon.

The microphone arrives as one or more HTTP/2 requests, which `Microphone`
joins into one stream of bytes.
"""

import asyncio
from collections.abc import AsyncIterator

from .http2 import Http2Stream
from .pcm import HEARING_RATE, SAMPLE_BYTES

# The daemon plays the microphone at the pace of the call. Audio that arrives
# this far behind the pace, after a pause of the network, would delay every
# later word of the user, so the daemon drops the audio.
_LATE_S = 0.4
# The most requests that wait for the request before them. A request that the
# client gave up never arrives, and the microphone carries on without it.
_WAITING_MAX = 8


class Microphone:
    """Joins the requests of one microphone, in the order of the numbers."""

    def __init__(self) -> None:
        self._waiting: dict[int, Http2Stream] = {}
        self._next = 0
        self._arrival = asyncio.Event()
        self._is_ended = False
        # When the audio so far has played, if the call plays without a pause.
        self._played_at = 0.0

    def take(self, number: int, stream: Http2Stream) -> bool:
        """Take request `number`. Return false for a number that the
        microphone has passed, and after the end of the microphone."""
        if self._is_ended or number < self._next:
            return False
        self._waiting[number] = stream
        self._arrival.set()
        return True

    def end(self) -> None:
        """End the microphone, and every request of the microphone."""
        self._is_ended = True
        for stream in self._waiting.values():
            # The client can still be sending, and a reset tells the client
            # to stop.
            stream.reset()
        self._arrival.set()

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield the audio as the audio arrives, until the microphone
        ends. The client ends the microphone by closing the session."""
        while (stream := await self._stream_wait()) is not None:
            async for data in stream.chunks():
                if not self._is_late(data):
                    yield data
            # `end()` has reset the request, or the client has left.
            if self._is_ended or stream.gone.is_set():
                return
            del self._waiting[self._next]
            self._next += 1
            stream.respond(204, is_ended=True)

    async def _stream_wait(self) -> Http2Stream | None:
        """Return the next request, or None once the microphone has ended."""
        while self._next not in self._waiting:
            if self._is_ended:
                return None
            if len(self._waiting) > _WAITING_MAX:
                self._next = min(self._waiting)
                break
            self._arrival.clear()
            await self._arrival.wait()
        return self._waiting[self._next]

    def _is_late(self, data: bytes) -> bool:
        now = asyncio.get_running_loop().time()
        if self._played_at - now > _LATE_S:
            return True
        self._played_at = max(self._played_at, now) \
            + len(data) / SAMPLE_BYTES / HEARING_RATE
        return False
