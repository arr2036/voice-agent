"""The voice-agent daemon: runs every call, and serves the control socket.

The daemon loads the speech models once, and keeps the models for every
call. Clients connect to the control socket in `paths.SOCKET_PATH`, and
speak the protocol that docs/protocol.md describes. Everything on the socket
is asyncio: one reader coroutine per connection, one task per request, and
one writer task per connection that drains an outbox queue, so nothing
blocks and nothing polls.

Run `voice-agent daemon` to start the daemon by hand.
"""

import argparse
import asyncio
import contextlib
import faulthandler
import functools
import logging
import os
import signal
import sys

import anthropic

from .call import CallResources
from .config import sip_settings_load
from .connection import ClientConnection
from .conversation import DEFAULT_MODEL, MODELS
from .paths import CALLS_PATH, SOCKET_PATH
from .pjsip_endpoint import PjsipEndpoint
from .registry import CallRegistry
from .speech import DEFAULT_VOICE, SpeechEngine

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


async def _connection_serve(registry: CallRegistry,
                            connections: set[asyncio.Task],
                            reader: asyncio.StreamReader,
                            writer: asyncio.StreamWriter) -> None:
    # The server calls this function for each new connection. The set of
    # connection tasks lets a shutdown cancel every connection.
    task = asyncio.current_task()
    connections.add(task)
    try:
        await ClientConnection(registry, reader, writer).run()
    finally:
        connections.discard(task)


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
                                is_notified=not args.no_notify)
        await registry.store.trash_erase_left()
        connections: set[asyncio.Task] = set()
        server = await asyncio.start_unix_server(
            functools.partial(_connection_serve, registry, connections),
            path=str(SOCKET_PATH))
        os.chmod(SOCKET_PATH, 0o600)
        LOG.info("Listening on %s", SOCKET_PATH)
        async with server:
            await stopping.wait()
            LOG.info("Stopping, %d calls running", registry.running_count)
            faulthandler.dump_traceback_later(SHUTDOWN_LIMIT_S, exit=True)
            server.close()
            await registry.close()
            for task in list(connections):
                task.cancel()
        SOCKET_PATH.unlink(missing_ok=True)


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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    # The media thread of PJSIP needs the GIL for each packet. Python hands
    # the GIL to a waiting thread only every 5 ms by default, and each wait
    # delays the packet.
    sys.setswitchinterval(0.001)
    asyncio.run(_serve(args))
    faulthandler.cancel_dump_traceback_later()
