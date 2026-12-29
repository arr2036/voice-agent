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
import json
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import numpy as np
from aiohttp import web
from scipy.io import wavfile

from .audio import LevelMeter, device_find, device_name
from .console import CallConsole
from .conversation import CallState, Conversation
from .events import EventBus
from .line import LocalLine, SimulatedLine
from .scenarios import WRONG_NUMBER
from .speech import DEFAULT_VOICE, HEARING_RATE, SPEAKING_RATE, SpeechEngine
from .web import app_create

DATA_PATH = Path.home() / "Library/Application Support/voice-agent"

# A call that takes longer than this to shut down prints where every thread
# is and exits. A thread stuck in the audio driver ignores Ctrl-C.
SHUTDOWN_LIMIT_S = 10


async def _simulated_call(conversation: Conversation,
                          line: SimulatedLine) -> None:
    agent = asyncio.create_task(conversation.run(line.frames()))
    await line.script_play()
    conversation.hang_up()
    await agent


async def _live_call(conversation: Conversation, line: LocalLine) -> None:
    print("Say hello to start. Ctrl-C ends the call.", file=sys.stderr)
    try:
        await conversation.run(line.frames())
    finally:
        conversation.debug("speaker", underflows=line.underflows)
        print(f"Speaker dropouts: {line.underflows}", file=sys.stderr)


async def _call_run(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    token = secrets.token_urlsafe(16)
    devices = (device_find(args.mic, "input"),
               device_find(args.speaker, "output"))
    device_names = ("simulated caller", "simulated speaker") \
        if args.simulate else (device_name(devices[0], "input"),
                               device_name(devices[1], "output"))
    meter = LevelMeter()
    # --check reads the recordings, so --check saves the audio.
    is_audio_saved = args.audio_save or args.check
    with EventBus(DATA_PATH / "calls" / f"{started}.jsonl") as events:
        print("Loading the speech models...", file=sys.stderr)
        async with SpeechEngine(voice=args.voice,
                                openers=not args.no_openers) as speech, \
                anthropic.AsyncAnthropic(
                timeout=30.0, http_client=anthropic.DefaultAsyncHttpxClient(
                    http2=not args.http1)) as client:
            conversation = Conversation(speech, client, WRONG_NUMBER, events,
                                        half_duplex=args.speakers)
            runner = web.AppRunner(app_create(conversation, events, token))
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", args.port).start()
            print(f"Live page: http://127.0.0.1:{args.port}/?token={token}\n"
                  f"Log: {events.log_path}", file=sys.stderr)
            line = SimulatedLine(conversation.on_speaker_drained, speech,
                                 events, is_audio_saved) if args.simulate \
                else LocalLine(conversation.on_speaker_drained, meter, devices,
                               args.separate, is_audio_saved)
            try:
                async with CallConsole(events, meter, device_names), line:
                    conversation.speaker = line
                    if args.simulate:
                        await _simulated_call(conversation, line)
                    else:
                        await _live_call(conversation, line)
            finally:
                faulthandler.dump_traceback_later(SHUTDOWN_LIMIT_S, exit=True)
                if conversation.state is not CallState.ENDED:
                    conversation.hang_up()
                await runner.cleanup()
                if is_audio_saved:
                    recording_save(conversation.recording, line.heard,
                                   events.log_path)


def recording_save(recording, heard: list[np.ndarray],
                   log_path: Path) -> None:
    """Save both sides of the call beside the call log.

    The agent's audio and its pieces go in `.agent.wav` and `.agent.json`.
    The microphone audio, as the speech detector received the audio, goes in
    `.them.wav`.
    """
    audio_path = log_path.with_suffix(".agent.wav")
    pieces_path = log_path.with_suffix(".agent.json")
    heard_path = log_path.with_suffix(".them.wav")
    wavfile.write(audio_path, SPEAKING_RATE, recording.audio())
    pieces_path.write_text(json.dumps(recording.pieces(), indent=1))
    wavfile.write(heard_path, HEARING_RATE,
                  np.concatenate(heard) if heard
                  else np.zeros(0, dtype=np.float32))
    for path in (audio_path, pieces_path, heard_path):
        path.chmod(0o600)
    print(f"Agent audio: {audio_path}\nTheir audio: {heard_path}",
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
    faulthandler.cancel_dump_traceback_later()
    if args.check:
        # pylint: disable=import-outside-toplevel
        from .check import main as check_main
        check_main([], prog=prog and prog.replace("mictest", "check"))
