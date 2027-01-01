"""The recordings of one call, written as FLAC files.

The daemon writes one fragment for each `line.said` event, named after the `seq`
of the event, and the whole call, in the folder of the call that `paths.py`
lays out. FLAC at 16 bits keeps the speech whole in a fraction
of the space of 32-bit WAV files.

Encoding runs on a thread, so that the event loop of the call never waits
for the disk. The call waits for every write before the call reports that
the call has closed.
"""

import asyncio
import json
from pathlib import Path

import numpy as np
import soundfile

from .pronunciation import pronunciation_fix
from .settings import CallSettings
from .pcm import HEARING_RATE, SPEAKING_RATE


def flac_write(path: Path, audio: np.ndarray, rate: int) -> None:
    """Write `audio` to `path` as 16-bit FLAC, readable by the user only.

    A client can ask for the recording at any time, so `path` appears only
    once the file is whole.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.part")
    soundfile.write(part, np.clip(audio, -1.0, 1.0), rate, format="FLAC",
                    subtype="PCM_16")
    part.chmod(0o600)
    part.replace(path)


class AgentRecording:
    """Everything the agent said, placed at the time that each chunk played.

    Each chunk starts when the chunk before it ends, or when the chunk
    arrives if the speaker had run out, so that a gap stays as silence. The
    recording also notes which piece of text each chunk belongs to, so that a
    check can compare the speech of each piece with the text of the piece.
    """

    def __init__(self) -> None:
        self._chunks: list[tuple[float, np.ndarray]] = []
        self._pieces: list[dict] = []
        self._end = 0.0

    def add(self, chunk: np.ndarray, now: float, piece: str,
            said_seq: int) -> None:
        """Add a chunk of `piece` that the speaker received at time `now`.

        `said_seq` is the `seq` of the `line.said` event of the piece.
        """
        start = max(now, self._end)
        self._chunks.append((start, chunk))
        self._end = start + len(chunk) / SPEAKING_RATE
        if not self._pieces or self._pieces[-1]["said_seq"] != said_seq:
            self._pieces.append({"piece": piece, "said_seq": said_seq,
                                 "start": start, "end": 0.0,
                                 "interrupted": False})
        self._pieces[-1]["end"] = self._end

    def interrupt(self, now: float) -> tuple[int, int, list[int]] | None:
        """Cut the recording at `now`, where the other person cut in.

        Return the `said_seq` of the piece that was cut, how many
        milliseconds of the piece played, and the `said_seq` of each queued
        piece that never played. Return None when nothing was playing.
        """
        if not self._pieces or self._end <= now:
            return None
        # The speaker queues the later pieces of a reply behind the piece that
        # is playing at `now`. Because the `start` of a queued piece is after
        # `now`, the queued piece never plays. The loop marks the queued piece
        # as interrupted, with `end` equal to `start`.
        cut = None
        unplayed = []
        for piece in self._pieces:
            if piece["end"] <= now:
                continue
            piece["interrupted"] = True
            piece["end"] = max(now, piece["start"])
            if cut is None:
                cut = piece
            else:
                unplayed.append(piece["said_seq"])
        self._chunks = [(start, chunk) for start, chunk in self._chunks
                        if start < now]
        self._end = now
        return (cut["said_seq"], max(0, round((now - cut["start"]) * 1000)),
                unplayed)

    def pieces(self) -> list[dict]:
        """Return each piece with its text, the words sent to the speech
        model, and its start and end in seconds from the first sound."""
        if not self._chunks:
            return []
        origin = self._chunks[0][0]
        return [{"text": entry["piece"],
                 "spoken": pronunciation_fix(entry["piece"]),
                 "start": round(entry["start"] - origin, 3),
                 "end": round(entry["end"] - origin, 3),
                 "interrupted": entry["interrupted"]}
                for entry in self._pieces]

    def piece_audio(self, said_seq: int) -> np.ndarray:
        """Return the audio of one piece, cut where an interruption cut the
        piece."""
        entry = next(entry for entry in self._pieces
                     if entry["said_seq"] == said_seq)
        audio = np.zeros(int((entry["end"] - entry["start"]) * SPEAKING_RATE),
                         dtype=np.float32)
        for start, chunk in self._chunks:
            if entry["start"] <= start < entry["end"]:
                offset = int((start - entry["start"]) * SPEAKING_RATE)
                audio[offset:offset + len(chunk)] = \
                    chunk[:len(audio) - offset]
        return audio

    def audio(self) -> np.ndarray:
        """Return the recording, with the silence between chunks."""
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        origin = self._chunks[0][0]
        audio = np.zeros(int((self._end - origin) * SPEAKING_RATE) + 1,
                         dtype=np.float32)
        for start, chunk in self._chunks:
            offset = int((start - origin) * SPEAKING_RATE)
            if offset < len(audio):
                audio[offset:offset + len(chunk)] = chunk[:len(audio) - offset]
        return audio


class CallRecordings:
    """The recordings of one call: what the agent said, the fragments, and
    the whole-call files.

    `folder` is the folder of the call. `assist` can change `audio.save`
    during the call, so the recordings read `settings` at each write. Without
    `folder` and `settings`, nothing is written, and `agent` still keeps what
    the agent said in memory, which the call needs to find where an
    interruption cut the agent off.
    """

    def __init__(self, folder: Path | None = None,
                 settings: CallSettings | None = None) -> None:
        self.folder = folder
        self._settings = settings

        self.agent = AgentRecording()
        self._writes: set[asyncio.Task] = set()

    @property
    def is_kept(self) -> bool:
        """Whether the call writes recordings now."""
        return self.folder is not None and self._settings.audio.save

    def fragment_path(self, seq: int) -> Path | None:
        """Return the path of the fragment of the event `seq`, or None while
        the call keeps no recordings."""
        if not self.is_kept:
            return None
        return self.folder / f"{seq}.flac"

    def whole_save(self, heard: list[np.ndarray] | None,
                   sent: tuple[int, list[np.ndarray]] | None) -> None:
        """Write `agent.json`, and start writing the audio of both sides of
        the whole call. `wait()` returns once the audio files are complete.

        - `agent.flac` holds the audio of the agent.
        - `agent.json` holds the text and the times of each piece of the
          agent's audio.
        - `them.flac` holds `heard`, the audio of the other person as the
          speech detector received the audio. The line keeps the audio only
          when the call starts with `audio.save` on. Otherwise `heard` is
          None, and the file is empty.
        - `line.flac` holds `sent`, the rate and the audio that the line sent.
          Only a line that encodes the agent's audio, such as SIP, has `sent`.

        Each audio file holds silence in place of a private fact, and
        `agent.json` holds the label of the fact.
        """
        self.write(self.folder / "agent.flac", self.agent.audio(),
                   SPEAKING_RATE)
        pieces_path = self.folder / "agent.json"
        pieces_path.write_text(json.dumps(self.agent.pieces(), indent=1))
        pieces_path.chmod(0o600)
        for name, rate, chunks in (("them", HEARING_RATE, heard or []),
                                   ("line", *(sent or (0, None)))):
            if chunks is not None:
                self.write(self.folder / f"{name}.flac",
                           np.concatenate(chunks) if chunks
                           else np.zeros(0, dtype=np.float32), rate)

    def write(self, path: Path, audio: np.ndarray, rate: int) -> None:
        """Start writing `audio` to `path`, on a thread."""
        task = asyncio.create_task(
            asyncio.to_thread(flac_write, path, audio, rate))
        self._writes.add(task)
        task.add_done_callback(self._writes.discard)

    async def wait(self) -> None:
        """Return once every write has finished."""
        if self._writes:
            await asyncio.gather(*self._writes)
