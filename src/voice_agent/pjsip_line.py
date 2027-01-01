"""A phone call through the SIP trunk, as a line of the daemon.

`PjsipLine` joins the call of PJSIP in `pjsip_endpoint.py` to the audio queues
in `pjsip_media.py`, and implements `AbstractLine`. docs/pjsip-plan.md
describes the steps of a call, and the threads.
"""

import asyncio
import dataclasses
from collections.abc import AsyncIterator

import numpy as np
import pjsua2

from .abstract_line import AbstractLine, LineContext, LineFailure
from .config import ConfigError, sip_password_read
from .keypad import keys_tail
from .pcm import SPEAKING_RATE
from .pjsip_endpoint import CallReports, CallState, PjsipCall
from .pjsip_media import LINE_RATE, MediaEvents, PjsipMedia, Spread
from .settings import ErrorCode, RequestError

# Final responses that end an outbound call before the call connects, and
# the `call.stopped` code of each. Any other failure is `call.dropped`. A
# 487 answers our CANCEL of a ringing call, so the client that sent
# `call.stop` ended the call.
FAILURE_CODES = {404: "call.bad_number", 484: "call.bad_number",
                 410: "call.bad_number", 408: "call.no_answer",
                 480: "call.no_answer", 486: "call.busy", 600: "call.busy",
                 603: "call.rejected", 403: "call.rejected",
                 487: "client.requested"}


def sip_target(to: str, domain: str) -> str:
    """Return the SIP URI that the INVITE goes to.

    Worked example: tel:+18005550100 with domain sip.example.com gives
    sip:18005550100@sip.example.com. A sip: URI goes unchanged.
    """
    scheme, _, rest = to.partition(":")
    if scheme == "tel":
        return f"sip:{rest.lstrip('+')}@{domain}"
    return to


class PjsipLine(AbstractLine):
    """A phone call through the SIP trunk.

    Opening the line checks that the proxy answers. `answer_wait()` places
    the call. Closing the line sends BYE to an answered call, or CANCEL to a
    call that still rings.
    """

    def __init__(self, context: LineContext) -> None:
        self._debug_publish = context.debug_publish
        self._to = context.to
        self._endpoint = context.sip

        self._media = PjsipMedia(
            MediaEvents(context.on_drained, self._second_report,
                        self._key_start),
            context.meter, context.is_audio_kept)
        # The number of the call at the endpoint, once the line has a call.
        self._number: int | None = None
        # The IP address of the proxy, which opening the line finds out.
        self._proxy_address: str = None
        self._is_answered = False
        self._is_keys_taken = False
        self._failure: LineFailure | None = None
        # Set when the other person answers, and when the call fails.
        self._settled = asyncio.Event()
        self._hung_up = asyncio.Event()
        # The tasks that read the statistics of the call.
        self._tasks: set[asyncio.Task] = set()
        super().__init__(context.is_audio_kept)

    async def __aenter__(self) -> "PjsipLine":
        settings = self._endpoint.settings
        # PJSIP connects to the proxy only with the INVITE, which is too late
        # to refuse the request for the call.
        try:
            _, writer = await asyncio.open_connection(settings.proxy,
                                                      settings.port)
        except OSError as error:
            raise RequestError(f"the SIP proxy {settings.proxy} is "
                               f"unreachable: {error}",
                               ErrorCode.LINE_UNAVAILABLE) from error
        self._proxy_address = writer.get_extra_info("peername")[0]
        writer.close()
        return self

    async def __aexit__(self, *exc) -> None:
        for task in self._tasks:
            task.cancel()
        if self._number is not None:
            await asyncio.wrap_future(self._endpoint.call_end(self._number))
        self._media.close()

    @property
    def rings(self) -> bool:
        return True

    @property
    def sent(self) -> tuple[int, list[np.ndarray]] | None:
        return None if self._media.sent is None \
            else (LINE_RATE, self._media.sent)

    async def answer_wait(self) -> None:
        settings = self._endpoint.settings
        try:
            password = await sip_password_read(settings)
        except ConfigError as error:
            raise LineFailure("call.dropped", str(error)) from error
        self._number = self._endpoint.call_open(CallReports(
            self._state_take, self._media_take, self._hung_up.set))
        try:
            await self._endpoint.call_make(
                self._number, sip_target(self._to, settings.domain), password,
                self._proxy_address)
            async with asyncio.timeout(settings.ring_timeout_s):
                await self._settled.wait()
        except ValueError as error:
            raise LineFailure("call.dropped", str(error)) from error
        except TimeoutError as error:
            self._endpoint.call_end(self._number)
            raise LineFailure("call.no_answer", "nobody answered") from error
        if self._failure is not None:
            raise self._failure
        await self._media_connect()

    def _state_take(self, state: CallState) -> None:
        match state.state:
            case pjsua2.PJSIP_INV_STATE_CONFIRMED if state.has_audio:
                self._is_answered = True
                self._settled.set()
            case pjsua2.PJSIP_INV_STATE_CONFIRMED:
                # PJSIP ends the call without our help.
                self._failure = LineFailure(
                    "call.dropped", "the answer offers no G.711 audio")
                self._settled.set()
            case pjsua2.PJSIP_INV_STATE_DISCONNECTED:
                if not self._settled.is_set():
                    self._failure = LineFailure(
                        FAILURE_CODES.get(state.status, "call.dropped"),
                        f"SIP {state.status} {state.reason}")
                self._settled.set()
                self._hung_up.set()

    def _media_take(self) -> None:
        # Before the answer, a stream carries early media, which the agent
        # must not hear. `answer_wait` connects the stream after the answer.
        if self._is_answered:
            self._task_start(self._media_connect())

    async def _media_connect(self) -> None:
        self._is_keys_taken = bool(await self._endpoint.call_run(
            self._number, PjsipCall.media_connect, self._media))

    def _task_start(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _second_report(self, handoff: Spread, frame_late: Spread) -> None:
        self._task_start(self._debug_report(handoff, frame_late))

    async def _debug_report(self, handoff: Spread,
                            frame_late: Spread) -> None:
        """Publish the quality of the audio of the last second."""
        statistics = await self._endpoint.call_run(self._number,
                                                   PjsipCall.statistics)
        if statistics is not None:
            self._debug_publish("debug.line",
                                **dataclasses.asdict(statistics),
                                handoff_ms=dataclasses.asdict(handoff),
                                frame_late_ms=dataclasses.asdict(frame_late))

    async def hang_up_wait(self) -> None:
        # The BYE of the other person comes over the connection to the proxy,
        # so the loss of the connection ends the call too.
        await self._hung_up.wait()

    def _frames(self) -> AsyncIterator[np.ndarray]:
        return self._media.frames()

    @property
    def names(self) -> tuple[str, str]:
        return (self._to, f"SIP via {self._endpoint.settings.proxy}")

    @property
    def is_playing(self) -> bool:
        return self._media.is_playing

    @property
    def underflows(self) -> int:
        # The line never waits for speech: a reply that runs dry sends
        # silence, which the conversation reports as a gap.
        return 0

    def private_set(self, is_private: bool) -> None:
        self._media.is_private = is_private
        super().private_set(is_private)

    def write(self, chunk: np.ndarray) -> None:
        self._media.write(chunk)

    def keys_press(self, keys: str) -> None:
        # Because no codec can distort an RFC 4733 event, the line sends the
        # keys as events when the other side takes keypad events. The line
        # plays the tones of the keys in the audio when `keys_as_tones` is
        # set, or when the other side does not take keypad events.
        if self._endpoint.settings.keys_as_tones or not self._is_keys_taken:
            super().keys_press(keys)
            return
        self._media.keys_send(keys)
        # The queued speech waits for the keys, so the quiet noise follows
        # the last key when no speech is queued. The tones of the keys end
        # with the same noise.
        self.write(keys_tail(SPEAKING_RATE))

    def _key_start(self, key: str) -> None:
        # Runs on the media thread.
        self._endpoint.call_post(self._number, PjsipCall.key_send, key)

    def clear(self) -> None:
        self._media.clear()
