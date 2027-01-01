"""One SIP call, as an object of pjsua2, and the audio port of the call.

Outside the callbacks, only the command thread of `PjsipEndpoint` uses a
`PjsipCall`. PJSIP runs the callbacks on threads of its own. The only pjsua2
function that a callback of `PjsipCall` calls is `getInfo`, in `onCallState`.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import pjsua2

from .pjsip_media import FRAME_S, LINE_RATE, PjsipMedia

LOG = logging.getLogger("voice_agent.pjsip")


@dataclass(frozen=True)
class SipCallState:
    """The state of a call, one of the PJSIP_INV_STATE values.

    `status` and `reason` come from the last SIP response. `has_audio` is
    false when the two sides have not agreed on a codec.
    """

    state: int
    status: int
    reason: str
    has_audio: bool


@dataclass(frozen=True)
class StreamStatistics:
    """The measurements that PJSIP makes of the audio stream of a call."""

    jitter_ms: float
    packets_received: int
    packets_lost: int
    packets_lost_by_other: int
    round_trip_ms: float | None
    buffer_ms: float


# pjsua2 fixes the names of the callbacks below.
# pylint: disable=invalid-name

class _AudioPort(pjsua2.AudioMediaPort):
    """Connects the queues of a call to the conference bridge of PJSIP."""

    def __init__(self, media: PjsipMedia) -> None:
        self._media = media
        super().__init__()

    def onFrameReceived(self, frame) -> None:
        """Take 20 ms from the other person."""
        pcm = bytearray(frame.buf.size())
        frame.buf.copy_to_bytearray(pcm)
        self._media.received(bytes(pcm))

    def onFrameRequested(self, frame) -> None:
        """Give 20 ms for the other person."""
        frame.type = pjsua2.PJMEDIA_FRAME_TYPE_AUDIO
        frame.buf.assign_from_bytes(self._media.requested())


class PjsipCall(pjsua2.Call):
    """One call of PJSIP. Outside the callbacks, only the command thread uses
    the object.

    A function for `PjsipEndpoint.call_run` or `PjsipEndpoint.call_post`
    takes the object as the first argument.
    """

    def __init__(self, account: pjsua2.Account,
                 on_state: Callable[[SipCallState], None],
                 on_media: Callable[[], None]) -> None:
        self._on_state = on_state
        self._on_media = on_media
        self._port: _AudioPort | None = None
        super().__init__(account)

    def onCallState(self, prm) -> None:
        """Report a new state of the call."""
        info = self.getInfo()
        if info.state == pjsua2.PJSIP_INV_STATE_CONNECTING:
            # The addresses decide where a SIP device without the patch
            # proxy-route.patch sends the ACK and the BYE.
            answer = prm.e.body.tsxState.src.rdata.wholeMsg
            LOG.info("The answer names %s", ", ".join(
                line for line in answer.splitlines()
                if line.lower().startswith(("contact:", "m:",
                                            "record-route:")))
                     or "no address")
        self._on_state(SipCallState(
            info.state, info.lastStatusCode, info.lastReason,
            any(media.status not in (pjsua2.PJSUA_CALL_MEDIA_NONE,
                                     pjsua2.PJSUA_CALL_MEDIA_ERROR)
                for media in info.media)))

    def onCallMediaState(self, _prm) -> None:
        """Report a new audio stream."""
        self._on_media()

    def _stream_index(self) -> int | None:
        """Return the index of the stream that carries audio, or None without
        such a stream, as when the other side stops the audio both ways."""
        # The list belongs to `info`, and is gone once `info` is gone.
        info = self.getInfo()
        return next((media.index for media in info.media
                     if media.audioConfSlot != pjsua2.INVALID_ID), None)

    def media_connect(self, media: PjsipMedia) -> bool:
        """Connect the audio stream to `media` in both directions, and return
        whether the other side takes keypad events.

        PJSIP replaces the stream when the other side changes the session, so
        the function can run many times in one call.
        """
        index = self._stream_index()
        if index is None:
            return False
        if self._port is None:
            audio_format = pjsua2.MediaFormatAudio()
            audio_format.init(pjsua2.PJMEDIA_FORMAT_PCM, LINE_RATE, 1,
                              round(FRAME_S * 1_000_000), 16)
            self._port = _AudioPort(media)
            self._port.createPort("voice-agent", audio_format)
        stream = self.getAudioMedia(index)
        stream.startTransmit(self._port)
        self._port.startTransmit(stream)
        # PJSIP gives -1 for an answer without telephone-event.
        return self.getStreamInfo(index).audTxEventPt > 0

    def port_close(self) -> None:
        """Detach the audio. No callback of the audio runs after the function
        returns."""
        if self._port is not None:
            self._port.detachCallbacks()
            self._port = None

    def key_send(self, key: str) -> None:
        """Send one keypad event."""
        self.dialDtmf(key)

    def statistics(self) -> StreamStatistics | None:
        """Return the measurements of the audio stream, or None without a
        stream."""
        index = self._stream_index()
        if index is None:
            return None
        statistics = self.getStreamStat(index)
        rtcp = statistics.rtcp
        return StreamStatistics(
            jitter_ms=rtcp.rxStat.jitterUsec.last / 1000,
            packets_received=rtcp.rxStat.pkt,
            packets_lost=rtcp.rxStat.loss,
            packets_lost_by_other=rtcp.txStat.loss,
            round_trip_ms=rtcp.rttUsec.last / 1000 if rtcp.rttUsec.n
            else None,
            buffer_ms=statistics.jbuf.avgDelayMsec)

    def end(self) -> bool:
        """Detach the audio, and send CANCEL to a call that rings, or BYE to
        an answered call. Return whether PJSIP will report the end."""
        self.port_close()
        if not self.isActive():
            return False
        try:
            self.hangup(pjsua2.CallOpParam())
        except pjsua2.Error:
            # The other side ended the call first.
            return False
        return True
