"""The streams of an audio session, in a client.

`ControlClient.audio_open()` returns a `CallAudio`. This module opens no audio
device, so that a program without a headset can use the streams.
"""

from collections.abc import AsyncIterator

import numpy as np

from .http2 import Http2Stream
from .pcm import (HEARING_FRAME_SAMPLES, SPEAKING_FRAME_SAMPLES, PcmFramer,
                  pcm_from)


async def _frames_read(stream: Http2Stream, frame_samples: int) \
        -> AsyncIterator[np.ndarray]:
    framer = PcmFramer(frame_samples)
    async for data in stream.chunks():
        for frame in framer.push(data):
            yield frame


class CallAudio:
    """The streams of one audio session: the two voices, and the
    microphone."""

    def __init__(self, other: Http2Stream, agent: Http2Stream,
                 microphone: Http2Stream) -> None:
        self._other = other
        self._agent = agent
        self._microphone = microphone

    async def voices(self) -> AsyncIterator[tuple[np.ndarray, np.ndarray]]:
        """Yield each frame of the other person at `HEARING_RATE`, with the
        frame of the agent for the same time at `SPEAKING_RATE`, until the
        daemon ends the session."""
        agent_frames = _frames_read(self._agent, SPEAKING_FRAME_SAMPLES)
        async for other in _frames_read(self._other, HEARING_FRAME_SAMPLES):
            agent = await anext(agent_frames, None)
            if agent is None:
                return
            yield other, agent

    def microphone_write(self, frame: np.ndarray) -> None:
        """Send a frame of the microphone at `HEARING_RATE`."""
        self._microphone.write(pcm_from(frame))
