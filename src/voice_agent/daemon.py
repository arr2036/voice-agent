"""The voice-agent daemon: runs every call, and serves the control socket.

The daemon loads the speech models once, and keeps the models for every
call. Programs connect to the control socket in `paths.SOCKET_PATH`.
When the configuration has a `[web]` section, browsers and programs on other
computers connect to a TLS port. Every client speaks the protocol that
docs/protocol.md describes. Every connection is asyncio, so nothing blocks and
nothing polls.

Run `voice-agent daemon` to start the daemon by hand.
"""

import argparse
import asyncio
import contextlib
import faulthandler
import logging
import signal
import sys

import anthropic

from .call import CallResources
from .config import ConfigError, sip_settings_load, web_settings_load
from .models import DEFAULT_MODEL, MODELS
from .paths import CALLS_PATH, SOCKET_PATH
from .pjsip_endpoint import PjsipEndpoint
from .registry import CallRegistry
from .server import TcpServer, UnixServer
from .speech import DEFAULT_VOICE, SpeechEngine
from .web import context_create, page_load, token_read

LOG = logging.getLogger("voice_agent.daemon")

# A daemon that takes longer than this to shut down prints where every
# thread is and exits. A thread stuck in the audio driver ignores signals.
SHUTDOWN_LIMIT_S = 10


async def _socket_prepare() -> None:
    """Refuse to start beside a running daemon, and remove a stale socket."""
    SOCKET_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not SOCKET_PATH.exists():
        return
    try:
        _, writer = await asyncio.open_unix_connection(SOCKET_PATH)
    except (ConnectionRefusedError, FileNotFoundError):
        # Nothing listens: a daemon that stopped without cleaning up left
        # the socket.
        SOCKET_PATH.unlink()
        return
    writer.close()
    raise SystemExit(f"Exiting, a daemon already answers on {SOCKET_PATH}")


async def _web_start(registry: CallRegistry) -> TcpServer | None:
    """Listen on the TLS port, when the configuration has a `[web]` section.
    A port that does not open does not stop the daemon, because the calls do
    not need the port."""
    try:
        settings = web_settings_load()
        if settings is None:
            return None
        server = TcpServer(registry, (settings.address, settings.port),
                           context_create(settings), token_read(),
                           page_load())
        await server.start()
    except (OSError, ConfigError) as error:
        LOG.error("Starting without the TLS port, %s", error)
        return None
    return server


async def _serve(args: argparse.Namespace) -> None:
    await _socket_prepare()
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for number in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(number, stopping.set)
    sip_settings = sip_settings_load()
    LOG.info("Loading the speech models")
    async with SpeechEngine(voice=args.voice,
                            openers=not args.no_openers) as speech, \
            anthropic.AsyncAnthropic(
            timeout=30.0,
            http_client=anthropic.DefaultAsyncHttpxClient(http2=True)) \
            as client, \
            (contextlib.nullcontext() if sip_settings is None
             else PjsipEndpoint(sip_settings)) as sip:
        registry = CallRegistry(CallResources(speech, client, CALLS_PATH,
                                              sip, args.model),
                                is_notified=not args.no_notify,
                                is_debug=args.debug)
        await registry.store.trash_erase_left()
        servers = [UnixServer(registry, SOCKET_PATH)]
        await servers[0].start()
        web = await _web_start(registry)
        if web is not None:
            servers.append(web)
        await stopping.wait()
        LOG.info("Stopping, %d calls running", registry.running_count)
        faulthandler.dump_traceback_later(SHUTDOWN_LIMIT_S, exit=True)
        for server in servers:
            server.stop()
        await registry.close()
        for server in servers:
            await server.close()


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run the daemon until SIGINT or SIGTERM."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help="speech model and voice, such as orpheus:leo or "
                             f"chatterbox (default: {DEFAULT_VOICE})")
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL,
                        help="the Claude model that holds the conversation, and "
                             "judges each call after the end "
                             f"(default: {DEFAULT_MODEL})")
    parser.add_argument("--no-openers", action="store_true",
                        help="render every piece, with no stored openers")
    parser.add_argument("--no-notify", action="store_true",
                        help="post no macOS notification for an assist "
                             "request")
    parser.add_argument("--debug", action="store_true",
                        help="let the clients offer practice calls and debug "
                             "events")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    # The media thread of PJSIP needs the GIL for each packet. Python hands
    # the GIL to a waiting thread only every 5 ms by default, and each wait
    # delays the packet.
    sys.setswitchinterval(0.001)
    asyncio.run(_serve(args))
    faulthandler.cancel_dump_traceback_later()
