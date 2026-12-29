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
from aiohttp import web
from scipy.io import wavfile

from .audio import (DuplexAudio, LevelMeter, Microphone, Speaker,
                    device_find, device_name)
from .console import CallConsole
from .conversation import CallState, Conversation
from .events import EventBus
from .scenarios import WRONG_NUMBER
from .simulate import CallerLine, SimulatedSpeaker
from .speech import (DEFAULT_VOICE, SPEAKING_RATE, SpeechEngine,
                     models_source_set)
from .web import app_create

DATA_PATH = Path.home() / "Library/Application Support/voice-agent"

# A call that takes longer than this to shut down prints where every thread
# is and exits. A thread stuck in the audio driver ignores Ctrl-C.
SHUTDOWN_LIMIT_S = 10


async def _simulated_call(conversation: Conversation, speech: SpeechEngine,
                          events: EventBus) -> None:
    conversation.speaker = SimulatedSpeaker(conversation.on_speaker_drained)
    line = CallerLine(speech, events)
    agent = asyncio.create_task(conversation.run(line.frames()))
    await line.play()
    conversation.hang_up()
    await agent


async def _live_call(conversation: Conversation, meter: LevelMeter,
                     devices: tuple[int | None, int | None],
                     separate: bool) -> None:
    print("Say hello to start. Ctrl-C ends the call.", file=sys.stderr)
    microphone_device, speaker_device = devices
    if separate:
        async with Microphone(meter, microphone_device) as microphone, \
                Speaker(conversation.on_speaker_drained, meter,
                        speaker_device) as speaker:
            await _audio_run(conversation, microphone.frames(), speaker)
    else:
        async with DuplexAudio(conversation.on_speaker_drained, meter,
                               microphone_device, speaker_device) as audio:
            await _audio_run(conversation, audio.frames(), audio)


async def _audio_run(conversation: Conversation, frames, speaker) -> None:
    conversation.speaker = speaker
    try:
        await conversation.run(frames)
    finally:
        conversation.debug("speaker", underflows=speaker.underflows)
        print(f"Speaker dropouts: {speaker.underflows}", file=sys.stderr)


async def _call_run(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    token = secrets.token_urlsafe(16)
    devices = (device_find(args.mic, "input"),
               device_find(args.speaker, "output"))
    device_names = ("simulated caller", "simulated speaker") \
        if args.simulate else (device_name(devices[0], "input"),
                               device_name(devices[1], "output"))
    meter = LevelMeter()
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
            try:
                async with CallConsole(events, meter, device_names):
                    if args.simulate:
                        await _simulated_call(conversation, speech, events)
                    else:
                        await _live_call(conversation, meter, devices,
                                         args.separate)
            finally:
                faulthandler.dump_traceback_later(SHUTDOWN_LIMIT_S, exit=True)
                if conversation.state is not CallState.ENDED:
                    conversation.hang_up()
                await runner.cleanup()
                recording_save(conversation.recording, events.log_path)


def recording_save(recording, log_path: Path) -> None:
    """Save the agent's audio and its pieces beside the call log."""
    audio_path = log_path.with_suffix(".agent.wav")
    pieces_path = log_path.with_suffix(".agent.json")
    wavfile.write(audio_path, SPEAKING_RATE, recording.audio())
    pieces_path.write_text(json.dumps(recording.pieces(), indent=1))
    for path in (audio_path, pieces_path):
        path.chmod(0o600)
    print(f"Agent audio: {audio_path}", file=sys.stderr)


def main() -> None:
    """Run one practice call."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--speakers", action="store_true",
                        help="no headphones: stop listening while talking")
    parser.add_argument("--simulate", action="store_true",
                        help="a scripted caller instead of the microphone")
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help="speech model and voice, such as orpheus:leo or "
                             f"chatterbox (default: {DEFAULT_VOICE})")
    parser.add_argument("--check", action="store_true",
                        help="check the agent's speech after the call")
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
    parser.add_argument("--models-update", action="store_true",
                        help="download new versions of the speech models, "
                             "and any model missing from the cache")
    args = parser.parse_args()
    models_source_set(args.models_update)
    try:
        asyncio.run(_call_run(args))
    except KeyboardInterrupt:
        pass
    faulthandler.cancel_dump_traceback_later()
    if args.check:
        # pylint: disable=import-outside-toplevel
        from .check import check_main
        check_main([])
