"""The audio streams of one client on one call, in the daemon.

An `AudioSession` starts with `audio.open`. The client then opens the streams
of the session, in any order: the voices `other` and `agent` to the client,
and the microphone from the client.

`pcm.py` describes the format of each stream.
"""

import asyncio
from collections.abc import AsyncIterator

import numpy as np

from .http2 import Http2Stream
from .microphone import Microphone
from .pcm import (HEARING_FRAME_SAMPLES, HEARING_RATE, SAMPLE_BYTES,
                  SPEAKING_RATE, PcmFramer, pcm_from)

# The streams to the client hold at most this much audio that the client has
# not taken. Live audio that arrives later than this is of no use.
_BACKLOG_S = 0.5
_BACKLOG_BYTES = int(_BACKLOG_S * SAMPLE_BYTES
                     * (HEARING_RATE + SPEAKING_RATE))


class AudioSession:
    """The audio streams that one client holds for one call."""

    def __init__(self) -> None:
        # The streams of the two voices, `other` and `agent`.
        self._voices: dict[str, Http2Stream] = {}
        self._microphone: Microphone | None = None
        self._is_closed = False
        # Set once the client has opened the microphone, or the session has
        # closed.
        self._microphone_known = asyncio.Event()

    def voice_open(self, name: str, stream: Http2Stream) -> bool:
        """Take the stream of a voice from the client. Return false when the
        session holds that stream already, or has closed."""
        if self._is_closed or name in self._voices:
            return False
        self._voices[name] = stream
        stream.respond(200, "application/octet-stream",
                       fields={"cache-control": "no-store"})
        return True

    def microphone_open(self, microphone: Microphone) -> bool:
        """Take the microphone of the client. Return false when the session
        holds a microphone already, or has closed."""
        if self._is_closed or self._microphone is not None:
            return False
        self._microphone = microphone
        self._microphone_known.set()
        return True

    def send(self, other: np.ndarray, agent: np.ndarray) -> None:
        """Send one audio frame of each voice.

        The two streams cover the same time, so the session sends both
        frames or neither: nothing before the client has opened both
        streams, and nothing while the client falls behind.
        """
        if len(self._voices) < 2:
            return
        streams = (self._voices["other"], self._voices["agent"])
        # Each count includes what waits for the socket, which the two
        # streams share, so the larger count is the limit.
        if max(stream.unsent_bytes for stream in streams) > _BACKLOG_BYTES:
            return
        streams[0].write(pcm_from(other))
        streams[1].write(pcm_from(agent))

    async def microphone_wait(self) -> bool:
        """Return once the client has opened the microphone stream, or with
        false when the session closes first."""
        await self._microphone_known.wait()
        return self._microphone is not None

    async def microphone_frames(self) -> AsyncIterator[np.ndarray]:
        """Yield the audio frames of the microphone, from the moment that
        the client opens the stream until the microphone ends."""
        if not await self.microphone_wait():
            return
        framer = PcmFramer(HEARING_FRAME_SAMPLES)
        async for data in self._microphone.chunks():
            for frame in framer.push(data):
                yield frame

    def close(self) -> None:
        """End every stream."""
        self._is_closed = True
        self._microphone_known.set()
        for stream in self._voices.values():
            stream.end()
        if self._microphone is not None:
            self._microphone.end()
