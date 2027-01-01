"""The PJSIP endpoint of the daemon, and the thread that calls pjsua2.

pjsua2 accepts calls only from a thread that PJSIP knows, and some functions
of pjsua2 block. So one thread, the command thread, makes every call of a
pjsua2 function, in the order of submission. The event loop submits work with
`PjsipEndpoint`, and never calls pjsua2.

PJSIP reports the state of a call from threads of its own. The callbacks here
only pass the report to the event loop, because PJSIP holds the locks of the
call during a callback.

The endpoint keeps the pjsua2 object of each call until PJSIP disconnects the
call. The event loop names a call by a number, so that only the command thread
ever drops the last reference to an object of pjsua2.
"""

import asyncio
import functools
import itertools
import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import pjsua2

from .config import SipSettings
from .pjsip_media import FRAME_S, LINE_RATE, PjsipMedia

LOG = logging.getLogger("voice_agent.pjsip")

# PJSIP numbers the levels from 1, a fatal error, to 6, a detailed trace.
# Level 4 adds each step of each call.
_LOG_LEVEL = 3
_LOG_LEVELS = {1: logging.ERROR, 2: logging.WARNING, 3: logging.INFO}

# How long closing the endpoint waits for the other side to confirm the end of
# the last calls.
_CLOSE_LIMIT_S = 2

# How long a call waits to learn that the STUN server answers, before the call
# goes out with the local address.
_STUN_LIMIT_S = 3


@dataclass(frozen=True)
class CallState:
    """The state of a call, one of the PJSIP_INV_STATE values.

    `status` and `reason` come from the last SIP response. `has_audio` is
    false when the two sides have not agreed on a codec.
    """

    state: int
    status: int
    reason: str
    has_audio: bool


@dataclass(frozen=True)
class CallReports:
    """What the endpoint reports about a call, on the event loop.

    `on_state` gets a `CallState`. `on_media` runs when PJSIP has made or replaced the audio stream.
    `on_connection_lost` runs when the connection to the proxy closes.
    """

    on_state: Callable[[CallState], None]
    on_media: Callable[[], None]
    on_connection_lost: Callable[[], None]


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

class _LogWriter(pjsua2.LogWriter):
    """Passes the log of PJSIP to the log of the daemon."""

    def write(self, entry) -> None:
        """Log one message of PJSIP."""
        LOG.log(_LOG_LEVELS.get(entry.level, logging.DEBUG), "%s",
                entry.msg.rstrip())


class _Endpoint(pjsua2.Endpoint):
    """Passes the state of each connection, and the result of each check of
    the STUN server, to a function."""

    def __init__(self, on_transport: Callable[[int, int], None],
                 on_stun: Callable[[bool], None]) -> None:
        self._on_transport = on_transport
        self._on_stun = on_stun
        super().__init__()

    def onNatCheckStunServersComplete(self, prm) -> None:
        """Report whether the STUN server answers."""
        self._on_stun(prm.status == pjsua2.PJ_SUCCESS)

    def onTransportState(self, prm) -> None:
        """Report a connection that opens or closes."""
        self._on_transport(prm.hnd, prm.state)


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
    """One call of PJSIP. Only the command thread uses the object.

    A function for `PjsipEndpoint.call_run` or `PjsipEndpoint.call_post`
    takes the object as the first argument.
    """

    def __init__(self, account: pjsua2.Account,
                 on_state: Callable[[CallState], None],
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
        self._on_state(CallState(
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

# pylint: enable=invalid-name


class PjsipEndpoint:
    """The endpoint that places every SIP call of the daemon.

    A process can hold one endpoint at a time. Every public function belongs
    to the event loop.
    """

    # Whether pjsua2 holds an endpoint. Stays true when closing the endpoint
    # fails, and then only a restart of the daemon helps.
    _is_process_taken = False

    def __init__(self, settings: SipSettings) -> None:
        self.settings = settings

        self._loop: asyncio.AbstractEventLoop = None
        self._executor: ThreadPoolExecutor = None
        self._numbers = itertools.count(1)
        # The event loop uses these. The reports of a call stay until PJSIP
        # disconnects the call.
        self._reports: dict[int, CallReports] = {}
        self._is_idle = asyncio.Event()
        self._is_idle.set()
        # The connection that the INVITE of the first call opened. PJSIP
        # sends every request of every call over the connection.
        self._proxy_connection: int | None = None
        # Whether the STUN server answered the last check, and whether the
        # last check has ended.
        self._has_stun = False
        self._is_stun_checked = asyncio.Event()
        # The command thread uses these.
        self._endpoint: _Endpoint | None = None
        # The ID of the transport of each kind, TCP over IPv4 or over IPv6.
        self._transport_ids: dict[int, int] = {}
        self._account: pjsua2.Account | None = None
        # The password, the address of the proxy, and whether to ask the STUN
        # server, that the account has.
        self._account_state: tuple[str, str, bool] | None = None
        self._calls: dict[int, PjsipCall] = {}
        # The handles of the open connections. The threads of PJSIP change
        # the set, so that the command thread never closes a connection that
        # PJSIP has deleted.
        self._connections: set[int] = set()

    async def __aenter__(self) -> "PjsipEndpoint":
        self._loop = asyncio.get_running_loop()
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="pjsip")
        try:
            await self._run(self._open)
        except BaseException:
            self._executor.shutdown()
            raise
        return self

    async def __aexit__(self, *exc) -> None:
        for number in list(self._reports):
            self.call_end(number)
        try:
            # PJSIP disconnects a call when the other side confirms the BYE or
            # the CANCEL.
            async with asyncio.timeout(_CLOSE_LIMIT_S):
                await self._is_idle.wait()
        except TimeoutError:
            LOG.warning("Closing the endpoint, %d calls did not confirm the "
                        "end", len(self._reports))
        await self._run(self._close)
        self._executor.shutdown()

    def _config_create(self) -> pjsua2.EpConfig:
        settings = self.settings
        config = pjsua2.EpConfig()
        config.uaConfig.userAgent = "voice-agent"
        config.uaConfig.maxCalls = 16
        # The offer does not need the type of the router.
        config.uaConfig.natTypeInSdp = 0
        if settings.stun_server:
            # Starting PJSIP checks the server.
            config.uaConfig.stunServer.append(self._stun_address)
        config.logConfig.level = _LOG_LEVEL
        config.logConfig.consoleLevel = _LOG_LEVEL
        # A SIP message holds the digest response of the account.
        config.logConfig.msgLogging = 0
        config.logConfig.decor = pjsua2.PJ_LOG_HAS_SENDER \
            | pjsua2.PJ_LOG_HAS_SPACE
        # The endpoint deletes the writer.
        config.logConfig.writer = _LogWriter().__disown__()
        config.medConfig.clockRate = LINE_RATE
        config.medConfig.sndClockRate = LINE_RATE
        config.medConfig.audioFramePtime = round(FRAME_S * 1000)
        config.medConfig.ecTailLen = 0
        # Voice activity detection stops the packets during silence.
        config.medConfig.noVad = True
        # The jitter buffer starts empty, and grows only as far as the jitter
        # needs. A buffer that starts filled delays every reply.
        config.medConfig.jbInit = 0
        return config

    def _open(self) -> None:
        # The constructor of a second endpoint ends the whole process, because
        # pjsua2 does not turn the C++ exception into a Python exception.
        if PjsipEndpoint._is_process_taken:
            raise RuntimeError("PJSIP already runs in this process, restart "
                               "the daemon")
        config = self._config_create()
        self._endpoint = _Endpoint(
            self._transport_report, functools.partial(
                self._loop.call_soon_threadsafe, self._stun_take))
        PjsipEndpoint._is_process_taken = True
        try:
            self._endpoint.libCreate()
            self._endpoint.libInit(config)
            self._endpoint.audDevManager().setNullDev()
            self._endpoint.codecSetPriority("PCMU/8000/1", 255)
            self._endpoint.codecSetPriority("PCMA/8000/1", 254)
            self._endpoint.libStart()
        except BaseException:
            self._close()
            raise

    def _close(self) -> None:
        for call in self._calls.values():
            call.port_close()
        self._calls.clear()
        if self._account is not None:
            self._account.shutdown()
            self._account = None
        self._endpoint.libDestroy()
        # Another reference, such as the traceback of an exception, would keep
        # the endpoint alive, so the call deletes the endpoint by name.
        pjsua2.Endpoint.__swig_destroy__(self._endpoint)
        self._endpoint = None
        PjsipEndpoint._is_process_taken = False

    def _submit(self, function: Callable, *args) -> Future:
        return self._executor.submit(function, *args)

    async def _run(self, function: Callable, *args):
        return await asyncio.wrap_future(self._submit(function, *args))

    def call_open(self, reports: CallReports) -> int:
        """Return the number of a new call, which `call_make` places and
        `call_end` ends."""
        number = next(self._numbers)
        self._reports[number] = reports
        self._is_idle.clear()
        return number

    async def call_make(self, number: int, target: str, password: str,
                        proxy_address: str) -> None:
        """Place the call to a SIP URI, or raise `ValueError` with the reason
        that PJSIP gives for refusing the call. `proxy_address` is the IP
        address that the proxy answers at."""
        has_stun = await self._stun_wait()
        failure = await self._run(self._call_make, number, target, password,
                                  proxy_address, has_stun)
        if failure is not None:
            raise ValueError(failure)

    @property
    def _stun_address(self) -> str:
        return f"{self.settings.stun_server}:{self.settings.stun_port}"

    async def _stun_wait(self) -> bool:
        """Return whether the STUN server answers.

        `makeCall` must not run while a check is running, because `makeCall`
        then waits up to 13 seconds for the end of the check, and fails. A
        call that gets no result in time does not ask the STUN server.
        """
        if not self.settings.stun_server:
            return False
        if self._is_stun_checked.is_set() and not self._has_stun:
            # The server can answer again since the last check.
            self._is_stun_checked.clear()
            await self._run(self._stun_check)
        try:
            async with asyncio.timeout(_STUN_LIMIT_S):
                await self._is_stun_checked.wait()
        except TimeoutError:
            pass
        has_stun = self._is_stun_checked.is_set() and self._has_stun
        if not has_stun:
            LOG.warning("Offering the local address for the audio, the STUN "
                        "server %s did not answer. Check stun_server in "
                        "config.ini if the call has no sound",
                        self._stun_address)
        return has_stun

    def _stun_check(self) -> None:
        servers = pjsua2.StringVector()
        servers.append(self._stun_address)
        try:
            self._endpoint.natUpdateStunServers(servers, False)
        except pjsua2.Error as error:
            LOG.warning("Checking the STUN server failed, %s", error.reason)
            self._loop.call_soon_threadsafe(self._stun_take, False)

    def _stun_take(self, has_stun: bool) -> None:
        self._has_stun = has_stun
        self._is_stun_checked.set()

    def _call_make(self, number: int, target: str, password: str,
                   proxy_address: str, has_stun: bool) -> str | None:
        """Place a call, and return why PJSIP refused the call, or None.

        The function returns the reason, because the traceback of an exception
        would carry the objects of pjsua2 to the event loop.
        """
        report = self._loop.call_soon_threadsafe
        try:
            self._account_prepare(password, proxy_address, has_stun)
            self._calls[number] = PjsipCall(
                self._account, functools.partial(report, self._state_take,
                                                 number),
                functools.partial(report, self._media_take, number))
            parameters = pjsua2.CallOpParam(True)
            parameters.opt.videoCount = 0
            parameters.opt.textCount = 0
            self._calls[number].makeCall(target, parameters)
        except pjsua2.Error as error:
            return error.reason
        return None

    def _account_prepare(self, password: str, proxy_address: str,
                         has_stun: bool) -> None:
        """Make the account of the trunk, or change the account when one of
        the arguments has changed since the last call."""
        state = (password, proxy_address, has_stun)
        if state == self._account_state:
            return
        is_ipv6 = ":" in proxy_address
        kind = pjsua2.PJSIP_TRANSPORT_TCP6 if is_ipv6 \
            else pjsua2.PJSIP_TRANSPORT_TCP
        if kind not in self._transport_ids:
            self._transport_ids[kind] = self._endpoint.transportCreate(
                kind, pjsua2.TransportConfig())
        settings = self.settings
        # A URI holds an IPv6 address in brackets.
        proxy = f"[{proxy_address}]" if is_ipv6 else proxy_address
        config = pjsua2.AccountConfig()
        config.idUri = f"sip:{settings.username}@{settings.domain}"
        config.sipConfig.authCreds.append(pjsua2.AuthCredInfo(
            "digest", "*", settings.username, 0, password))
        # PJSIP sends the requests along a route with the parameter "hide",
        # and does not write the route in the requests.
        config.sipConfig.proxies.append(
            f"sip:{proxy}:{settings.port};transport=tcp;lr;hide")
        # The address of an answer can lack ";transport=tcp". The transport
        # of the account makes PJSIP use TCP all the same.
        config.sipConfig.transportId = self._transport_ids[kind]
        config.natConfig.sipOutboundUse = 0
        config.natConfig.mediaStunUse = pjsua2.PJSUA_STUN_USE_DEFAULT \
            if has_stun else pjsua2.PJSUA_STUN_USE_DISABLED
        config.callConfig.timerUse = pjsua2.PJSUA_SIP_TIMER_INACTIVE
        # An answer with both codecs makes PJSIP send a second INVITE, to settle
        # on one codec. The first codec of the answer is the codec of the call.
        config.mediaConfig.lockCodecEnabled = False
        # The operating system picks a free port for the audio of each call.
        config.mediaConfig.transportConfig.port = 0
        if self._account is None:
            account = pjsua2.Account()
            account.create(config)
            self._account = account
        else:
            self._account.modify(config)
        self._account_state = state

    def call_end(self, number: int) -> Future:
        """End a call, and return a future. Once the future is done, no
        callback of the audio runs any more. PJSIP sends the CANCEL or the
        BYE in the background."""
        return self._submit(self._call_end, number)

    def _call_end(self, number: int) -> None:
        call = self._calls.get(number)
        if call is not None and call.end():
            return
        # PJSIP has nothing to end, so PJSIP reports no end either.
        self._loop.call_soon_threadsafe(self._call_drop, number)

    async def call_run(self, number: int, function: Callable, *args):
        """Return `function(call, *args)`, run on the command thread, or None
        for a call that has ended."""
        return await self._run(self._call_apply, number, function, *args)

    def call_post(self, number: int, function: Callable, *args) -> None:
        """Run `function(call, *args)` on the command thread, unless the call
        has ended, and do not wait. Any thread can use the function."""
        self._submit(self._call_apply, number, function, *args) \
            .add_done_callback(_failure_log)

    def _call_apply(self, number: int, function: Callable, *args):
        call = self._calls.get(number)
        try:
            return None if call is None else function(call, *args)
        except pjsua2.Error as error:
            # The other side can end a call between two commands.
            LOG.warning("Skipping a command for a call, %s", error.reason)
            return None

    def _call_release(self, number: int) -> None:
        call = self._calls.pop(number, None)
        if call is not None:
            call.port_close()

    def _state_take(self, number: int, state: CallState) -> None:
        reports = self._reports.get(number)
        if reports is None:
            return
        reports.on_state(state)
        if state.state == pjsua2.PJSIP_INV_STATE_DISCONNECTED:
            self._call_drop(number)

    def _media_take(self, number: int) -> None:
        reports = self._reports.get(number)
        if reports is not None:
            reports.on_media()

    def _call_drop(self, number: int) -> None:
        """Forget a call that has ended."""
        if self._reports.pop(number, None) is None:
            return
        self._submit(self._call_release, number)
        if self._reports:
            return
        self._is_idle.set()
        if self._proxy_connection is not None:
            # The next call starts on a new connection. A connection that
            # stays open between calls can be dead, without an error, after
            # the computer changes networks.
            self._submit(self._connection_close, self._proxy_connection) \
                .add_done_callback(_failure_log)
            self._proxy_connection = None

    def _connection_close(self, handle: int) -> None:
        if handle in self._connections:
            self._endpoint.transportShutdown(handle)

    def _transport_report(self, handle: int, state: int) -> None:
        # Runs on a thread of PJSIP.
        if state == pjsua2.PJSIP_TP_STATE_CONNECTED:
            self._connections.add(handle)
        else:
            self._connections.discard(handle)
        self._loop.call_soon_threadsafe(self._transport_take, handle, state)

    def _transport_take(self, handle: int, state: int) -> None:
        if state == pjsua2.PJSIP_TP_STATE_CONNECTED:
            if self._reports and self._proxy_connection is None:
                self._proxy_connection = handle
        elif handle == self._proxy_connection:
            self._proxy_connection = None
            for reports in list(self._reports.values()):
                reports.on_connection_lost()


def _failure_log(future: Future) -> None:
    if future.exception() is not None:
        LOG.error("A command of PJSIP failed", exc_info=future.exception())
