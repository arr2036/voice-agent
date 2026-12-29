"""Practice call: the agent calls you, through the microphone and speakers.

You play the other person. The agent follows the wrong-number brief from
`scenarios.py`. The terminal shows the transcript, the timings, and the
level meters.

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
import sys
from datetime import datetime, timezone

import anthropic

from .call import Call, CallResources, CallStart
from .console import CallConsole
from .paths import CALLS_PATH
from .scenarios import WRONG_NUMBER
from .settings import AudioSettings, CallSettings, RequestError
from .speech import DEFAULT_VOICE, SpeechEngine


# A call that takes longer than this to shut down prints where every thread
# is and exits. A thread stuck in the audio driver ignores Ctrl-C.
SHUTDOWN_LIMIT_S = 10


async def _call_run(args: argparse.Namespace) -> None:
    call_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # --check reads the recordings, so --check saves the audio.
    settings = CallSettings(AudioSettings(
        input_device=args.mic, output_device=args.speaker,
        separate_streams=args.separate, mute_while_speaking=args.speakers,
        save=args.audio_save or args.check), debug=args.debug)
    print("Loading the speech models...", file=sys.stderr)
    async with SpeechEngine(voice=args.voice,
                            openers=not args.no_openers) as speech, \
            anthropic.AsyncAnthropic(
            timeout=30.0, http_client=anthropic.DefaultAsyncHttpxClient(
                http2=not args.http1)) as client, \
            Call(call_id, CallStart(
                "simulated:" if args.simulate else "local:", WRONG_NUMBER,
                settings, "user"),
                 CallResources(speech, client, CALLS_PATH)) as call:
        print(f"Log: {call.events.log_path}", file=sys.stderr)
        if not args.simulate:
            print("Say hello to start. Ctrl-C ends the call.",
                  file=sys.stderr)
        try:
            async with CallConsole(call.events, call.meter, call.line.names):
                await call.run()
        finally:
            faulthandler.dump_traceback_later(SHUTDOWN_LIMIT_S, exit=True)
            print(f"Speaker dropouts: {call.line.underflows}",
                  file=sys.stderr)
    if settings.audio.save:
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
    parser.add_argument("--debug", action="store_true",
                        help="log the diagnostic events: speech detection, "
                             "gaps, and chunk arrivals")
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
    args = parser.parse_args(argv)
    try:
        asyncio.run(_call_run(args))
    except KeyboardInterrupt:
        pass
    except RequestError as error:
        raise SystemExit(f"Exiting, {error}") from error
    faulthandler.cancel_dump_traceback_later()
    if args.check:
        # pylint: disable=import-outside-toplevel
        from .check import main as check_main
        check_main([], prog=prog and prog.replace("mictest", "check"))
