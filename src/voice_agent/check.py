"""Check what the agent said on a call against what the agent meant to say.

Speech recognition listens to each piece of the agent's recorded speech, and
the check compares the words heard with the words sent to the speech model. A
word that the speech model skipped or slurred shows as missing. The check
also reports gaps in the agent's speech and the reply times from the log.

Run `voice-agent check` to check the latest call, or pass the path of
a call log.
"""

import argparse
import asyncio
import difflib
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np
from num2words import num2words
import soundfile
from scipy.signal import resample_poly

from .paths import CALL_ID, CALL_LOG_NAME, CALLS_PATH
from .pcm import HEARING_RATE, SPEAKING_RATE
from .speech import SpeechEngine

_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven",
                "eight", "nine")
# Speech recognition writes "oh" for a spoken zero in some numbers.
_SAME_WORD = {"oh": "zero", "okay": "ok"}


def words_normalise(text: str) -> list[str]:
    """Return the words of the text, in a form that two transcripts share.

    Worked example: "Call 555 0134, OK?" -> call five five five zero one three
    four ok. A run of three or more digits becomes one word per digit, as the
    agent reads such a number, and a shorter number becomes words.
    """
    words = []
    for token in re.findall(r"[a-z']+|\d+", text.lower().replace("-", " ")):
        if token.isdigit():
            words += ([_DIGIT_WORDS[int(d)] for d in token] if len(token) >= 3
                      else num2words(int(token)).replace("-", " ").split())
        else:
            token = token.strip("'")
            words.append(_SAME_WORD.get(token, token))
    return [word for word in words if word]


def piece_compare(expected: str, heard: str,
                  interrupted: bool = False) -> tuple[list[str], list[str]]:
    """Return the words missing from `heard`, and the words added to it.

    For a piece that the other person interrupted, only the start of the
    piece played, so the words after the last word heard do not count.
    """
    want, got = words_normalise(expected), words_normalise(heard)
    if interrupted:
        want = _played_part(want, got)
    missing, added = [], []
    matcher = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    for tag, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            missing += want[a_start:a_end]
        if tag in ("insert", "replace"):
            added += got[b_start:b_end]
    return missing, added


def _played_part(want: list[str], got: list[str]) -> list[str]:
    # The played part ends at the last expected word that was heard.
    matcher = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    return want[:blocks[-1].a + blocks[-1].size] if blocks else []


def _latest_log() -> Path:
    logs = sorted(path for path in CALLS_PATH.glob(f"*/{CALL_LOG_NAME}")
                  if CALL_ID.fullmatch(path.parent.name))
    if not logs:
        raise SystemExit(f"Exiting, no call logs in {CALLS_PATH}")
    return logs[-1]


def _log_summary(log_path: Path) -> list[str]:
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    # A reply that only pressed keys or stayed silent made no sound.
    replies = [event["latency_ms"]["first_sound"] for event in events
               if event["type"] == "reply.latency"
               and event["latency_ms"]["first_sound"] is not None]
    gaps = [event["detail"]["gap_ms"] for event in events
            if event["type"] == "debug.detail"
            and event["code"] == "speaker.gap"]
    lines = []
    if replies:
        lines.append(f"Replies: {len(replies)}, first sound median "
                     f"{statistics.median(replies):.0f} ms, slowest "
                     f"{max(replies)} ms")
    lines.append(f"Gaps in the agent's speech: {len(gaps)}"
                 + (f", longest {max(gaps)} ms" if gaps else ""))
    return lines


async def _pieces_check(audio: np.ndarray, pieces: list[dict]) -> list[str]:
    lines = []
    problems = 0
    async with SpeechEngine(speaks=False) as speech:
        for piece in pieces:
            start = int(piece["start"] * SPEAKING_RATE)
            end = int(piece["end"] * SPEAKING_RATE)
            heard = await speech.transcribe(resample_poly(
                audio[start:end], HEARING_RATE, SPEAKING_RATE).astype(
                    np.float32))
            missing, added = piece_compare(piece["spoken"], heard,
                                           piece.get("interrupted", False))
            if piece.get("interrupted"):
                # The cut can end the piece mid-word, which recognition
                # hears as a different word.
                added = []
            if missing or added:
                problems += 1
                cut = " (interrupted)" if piece.get("interrupted") else ""
                lines.append(f'  PROBLEM at {piece["start"]:6.2f} s{cut}: '
                              f'"{piece["text"]}"\n'
                              f'          heard "{heard}"\n'
                              f'          missing {missing or "-"}, '
                              f'added {added or "-"}')
    lines.insert(0, f"Pieces: {len(pieces)}, with a problem: {problems}")
    return lines


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    """Check one call, and print the report."""
    parser = argparse.ArgumentParser(prog=prog,
                                     description=__doc__.splitlines()[0])
    parser.add_argument("log", nargs="?", type=Path,
                        help="call log (default: the latest call)")
    args = parser.parse_args(argv)
    log_path = args.log or _latest_log()
    pieces_path = log_path.parent / "agent.json"
    if not pieces_path.exists():
        raise SystemExit(f"Exiting, no recording beside {log_path}")
    # Calls recorded before the recordings moved to FLAC have WAV files.
    recording_path = log_path.parent / "agent.flac"
    if not recording_path.exists():
        recording_path = log_path.parent / "agent.wav"
    audio, rate = soundfile.read(recording_path, dtype="float32")
    if rate != SPEAKING_RATE:
        raise SystemExit(f"Exiting, recording is {rate} Hz, not {SPEAKING_RATE}")
    pieces = json.loads(pieces_path.read_text())
    print(f"Call {log_path.parent.name}")
    for line in (_log_summary(log_path)
                 + asyncio.run(_pieces_check(audio.astype(np.float32),
                                             pieces))):
        print(line)
    sys.stdout.flush()
