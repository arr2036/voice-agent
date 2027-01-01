"""Practice call: start a call on the daemon, and follow the call.

`voice-agent mictest` starts a `local:` call, in which you play the other
person: the terminal interface answers the call with the microphone and
speaker of this computer. `--simulate`
starts a call with the scripted caller instead. The agent follows the
wrong-number brief, `WRONG_NUMBER`. The terminal interface then shows
the call, and leaving the interface stops the call.

The daemon must run: start the daemon with `voice-agent daemon`.

Run with headphones: without headphones, the microphone hears the agent, so
pass --speakers, and the agent stops listening while the agent talks. The
microphone and the speaker open as one stream at 16 kHz, so that a Bluetooth
headset switches to the call profile once, before any sound plays.
--separate opens two streams instead, for a speaker at full quality, which
suits a microphone on another device.
"""

import argparse
import asyncio
import dataclasses
import sys

from .attach import AttachApp
from .brief import CallBrief
from .headsetsettings import ATTACH_SETTINGS_PATH, headset_settings_load
from .paths import CALLS_PATH, call_log_path
from .protocol import ControlClient, ControlError

# The name stays private: a debt collector must not link a name to the number.
WRONG_NUMBER = CallBrief(
    goal=("Get the phone number 555 0134 removed from their records, because "
          "their texts are meant for somebody else."),
    may_give_out={
        "the number that gets the texts": "555 0134",
        "why the texts should stop": "the texts are meant for somebody else",
    },
)


async def _start(request: dict) -> str:
    async with ControlClient("user") as client:
        return (await client.request("call.start", **request))["call_id"]


async def _stop(call_id: str) -> None:
    """Stop the call, and return once the call has closed, with the
    recordings saved."""
    async with ControlClient("user") as client:
        try:
            await client.request("call.stop", call_id=call_id,
                                 reason="the practice call ended")
        except ControlError:
            # The call ended before the interface closed.
            pass
        # The stream of an ended call ends once the call has closed.
        async for _ in client.subscribe(call_id):
            pass


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run one practice call."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--simulate", action="store_true",
                        help="a scripted caller instead of the microphone")
    parser.add_argument("--speakers", action="store_true",
                        help="no headphones: stop listening while talking")
    parser.add_argument("--mic", metavar="NAME",
                        help="microphone whose name contains NAME")
    parser.add_argument("--speaker", metavar="NAME",
                        help="speaker whose name contains NAME")
    parser.add_argument("--separate", action="store_true",
                        help="open the microphone and speaker as two streams, "
                             "with the speaker at full quality")
    parser.add_argument("--audio-save", action="store_true",
                        help="save both sides of the call as WAV files "
                             "beside the call log")
    parser.add_argument("--check", action="store_true",
                        help="check the agent's speech after the call "
                             "(saves the audio)")
    parser.add_argument("--debug", action="store_true",
                        help="log the diagnostic events: speech detection, "
                             "gaps, and chunk arrivals")
    args = parser.parse_args(argv)
    request = {
        "to": "simulated:" if args.simulate else "local:",
        "brief": dataclasses.asdict(WRONG_NUMBER),
        # --check reads the recordings, so --check saves the audio.
        "audio": {"save": args.audio_save or args.check},
        "debug": args.debug}
    # An option replaces the setting of attach for this call only.
    settings = headset_settings_load(ATTACH_SETTINGS_PATH)
    settings = dataclasses.replace(
        settings,
        input_device=args.mic or settings.input_device,
        output_device=args.speaker or settings.output_device,
        separate_streams=args.separate or settings.separate_streams,
        mute_while_speaking=args.speakers or settings.mute_while_speaking)
    try:
        call_id = asyncio.run(_start(request))
    except ControlError as error:
        raise SystemExit(f"Exiting, {error}") from error
    AttachApp(call_id, headset_settings=settings).run()
    asyncio.run(_stop(call_id))
    log_path = call_log_path(CALLS_PATH, call_id)
    print(f"Log: {log_path}", file=sys.stderr)
    if args.check:
        # pylint: disable=import-outside-toplevel
        from .check import main as check_main
        check_main([str(log_path)],
                   prog=prog and prog.replace("mictest", "check"))
