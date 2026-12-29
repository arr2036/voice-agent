"""Practice call: the agent calls you, through the microphone and speakers.

You play the other person. The agent follows the wrong-number brief from
`scenarios.py`. The live page shows the transcript and the timings, and takes
instructions for the agent.

Run with headphones: without headphones, the microphone hears the agent, so
pass --speakers, and the agent stops listening while the agent talks. The
microphone and the speaker open as one stream at 16 kHz, so that a Bluetooth
headset switches to the call profile once, before any sound plays.
--separate opens two streams instead, for a speaker at full quality, which
suits a microphone on another device.
`--simulate` replaces you with a scripted caller, for testing without a
microphone.
"""

import argparse
import asyncio
import faulthandler
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

import anthropic
from aiohttp import web

from .call import Call, CallResources
from .console import CallConsole
from .line import LineSpec
from .scenarios import WRONG_NUMBER
from .speech import DEFAULT_VOICE, SpeechEngine
from .web import app_create

DATA_PATH = Path.home() / "Library/Application Support/voice-agent"

# A call that takes longer than this to shut down prints where every thread
# is and exits. A thread stuck in the audio driver ignores Ctrl-C.
SHUTDOWN_LIMIT_S = 10


async def _call_run(args: argparse.Namespace) -> None:
    call_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    token = secrets.token_urlsafe(16)
    spec = LineSpec("simulated" if args.simulate else "local",
                    microphone=args.mic, speaker=args.speaker,
                    is_separate=args.separate, is_half_duplex=args.speakers)
    # --check reads the recordings, so --check saves the audio.
    is_audio_saved = args.audio_save or args.check
    print("Loading the speech models...", file=sys.stderr)
    async with SpeechEngine(voice=args.voice,
                            openers=not args.no_openers) as speech, \
            anthropic.AsyncAnthropic(
            timeout=30.0, http_client=anthropic.DefaultAsyncHttpxClient(
                http2=not args.http1)) as client, \
            Call(call_id, WRONG_NUMBER, spec,
                 CallResources(speech, client, DATA_PATH / "calls"),
                 is_audio_saved) as call:
        runner = web.AppRunner(app_create(call.conversation, call.events,
                                          token))
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", args.port).start()
        print(f"Live page: http://127.0.0.1:{args.port}/?token={token}\n"
              f"Log: {call.events.log_path}", file=sys.stderr)
        if not args.simulate:
            print("Say hello to start. Ctrl-C ends the call.",
                  file=sys.stderr)
        try:
            async with CallConsole(call.events, call.meter, call.line.names):
                await call.run()
        finally:
            faulthandler.dump_traceback_later(SHUTDOWN_LIMIT_S, exit=True)
            await runner.cleanup()
            print(f"Speaker dropouts: {call.line.underflows}",
                  file=sys.stderr)
    if is_audio_saved:
        log_path = call.events.log_path
        print(f"Agent audio: {log_path.with_suffix('.agent.wav')}\n"
              f"Their audio: {log_path.with_suffix('.them.wav')}",
              file=sys.stderr)


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run one practice call."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--speakers", action="store_true",
                        help="no headphones: stop listening while talking")
    parser.add_argument("--simulate", action="store_true",
                        help="a scripted caller instead of the microphone")
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help="speech model and voice, such as orpheus:leo or "
                             f"chatterbox (default: {DEFAULT_VOICE})")
    parser.add_argument("--check", action="store_true",
                        help="check the agent's speech after the call "
                             "(saves the audio)")
    parser.add_argument("--audio-save", action="store_true",
                        help="save both sides of the call as WAV files "
                             "beside the call log")
    parser.add_argument("--no-openers", action="store_true",
                        help="render every piece, with no stored openers")
    parser.add_argument("--mic", metavar="NAME",
                        help="microphone whose name contains NAME")
    parser.add_argument("--speaker", metavar="NAME",
                        help="speaker whose name contains NAME")
    parser.add_argument("--separate", action="store_true",
                        help="open the microphone and speaker as two streams, "
                             "with the speaker at full quality")
    parser.add_argument("--http1", action="store_true",
                        help="use HTTP/1.1 for the Claude API")
    parser.add_argument("--port", type=int, default=8765,
                        help="port of the live page (default: 8765)")
    args = parser.parse_args(argv)
    try:
        asyncio.run(_call_run(args))
    except KeyboardInterrupt:
        pass
    except LookupError as error:
        raise SystemExit(f"Exiting, {error}") from error
    faulthandler.cancel_dump_traceback_later()
    if args.check:
        # pylint: disable=import-outside-toplevel
        from .check import main as check_main
        check_main([], prog=prog and prog.replace("mictest", "check"))
