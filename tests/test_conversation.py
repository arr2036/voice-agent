"""Tests of the conversation with fakes for the speech models and Claude."""

import asyncio
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile

from voice_agent.brief import CallBrief
from voice_agent.chunker import pause_after
from voice_agent.conversation import (CUT_MARK, END_MS, FALLBACK_MS, FRAME_MS,
                                      HANG_UP_PAD_S, HOLD_NOTICE,
                                      INTERRUPT_FRAMES,
                                      PAUSE_FRAMES,
                                      PREROLL_FRAMES,
                                      UNFINISHED_FALLBACK_MS, CallState,
                                      Conversation)
from voice_agent.events import EventBus
from voice_agent.reply import NOTHING_SAID, OPENER_GUARD_MS
from voice_agent.recordings import CallRecordings
from voice_agent.settings import CallSettings
from voice_agent.music import HoldTracker
from voice_agent.pcm import HEARING_RATE, SPEAKING_RATE
from voice_agent.speech import VAD_FRAME_SAMPLES


class FakeDetector:
    """Reports the speech decision that the test sets for each frame."""

    def __init__(self) -> None:
        self.is_speech = False
        self.has_changed = False
        self.probability = 0.0
        self.level_db = -60.0
        self.hold = HoldTracker(VAD_FRAME_SAMPLES)

    async def push(self, frame: np.ndarray) -> None:
        """Take the decision from the first sample of the frame."""
        self.hold.push(frame)
        is_speech = bool(frame[0] > 0)
        self.has_changed = is_speech != self.is_speech
        self.is_speech = is_speech
        self.probability = 1.0 if is_speech else 0.0


class FakeSpeech:
    """Records the audio of each turn, and speaks one chunk per piece."""

    def __init__(self, heard: str = "") -> None:
        # Stored openers, by the lower-case text of the opener.
        self.openers: dict[str, np.ndarray] = {}
        # Set by a test that holds the second chunk of every streamed piece.
        # The fake sets `at_second_chunk` when a piece reaches the hold.
        self.second_chunk_gate: asyncio.Event | None = None
        self.at_second_chunk = asyncio.Event()
        # How long a first chunk waits for the second. The default is longer
        # than any test, so the first chunk waits for the second chunk.
        self.hold_s = 60.0
        self.heard = heard
        self.turn_audio: list[np.ndarray] = []
        self.probability = 1.0
        # The music and speech scores of every window: speech by default.
        self.music = (0.0, 0.9)
        # Set by a test that holds the music model, as a slow model would.
        self.music_gate: asyncio.Event | None = None
        # Set by a test that holds every piece after the first.
        self.later_pieces_gate: asyncio.Event | None = None
        self._pieces = 0

    def detector_create(self, _threshold: float) -> FakeDetector:
        """Return a detector that the test drives through the frames."""
        return FakeDetector()

    async def turn_probability(self, audio: np.ndarray) -> float:
        """Record the audio of the turn, and return the probability that
        the test set."""
        self.turn_audio.append(audio)
        return self.probability

    async def music_score(self, _audio: np.ndarray) -> tuple[float, float]:
        """Return the scores for music and speech that the test set, once
        `music_gate`, when set by the test, opens."""
        if self.music_gate is not None:
            await self.music_gate.wait()
        return self.music

    async def transcribe(self, _audio: np.ndarray) -> str:
        """Return the words that the test set."""
        return self.heard

    @property
    def opener_words(self) -> frozenset[str]:
        """The openers, without punctuation, as the chunker matches them."""
        return frozenset(key.rstrip(",") for key in self.openers)

    def first_chunk_hold_s(self, _chunk_s: float) -> float:
        """Return the wait that the test set."""
        return self.hold_s

    def opener_audio(self, piece: str) -> np.ndarray | None:
        """Return the stored audio of an opener, or None."""
        return self.openers.get(piece.strip().lower())

    async def speak_stream(self, _text: str, _turn=None):
        """Yield one chunk of silence for the piece."""
        self._pieces += 1
        if self._pieces > 1 and self.later_pieces_gate is not None:
            await self.later_pieces_gate.wait()
        yield np.ones(240, dtype=np.float32)
        if self.second_chunk_gate is not None:
            self.at_second_chunk.set()
            await self.second_chunk_gate.wait()
            yield np.ones(240, dtype=np.float32)

    def turn_end(self, _turn) -> None:
        """Release nothing: the fake has no priorities."""


class FakeSpeaker:
    """Takes chunks and plays them at once, and notes each press of keys."""

    is_playing = False
    is_private = False
    underflows = 0

    def __init__(self) -> None:
        self.keys: list[str] = []

    def keys_press(self, keys: str) -> None:
        """Note the keys."""
        self.keys.append(keys)

    def private_set(self, _is_private: bool) -> None:
        """Keep nothing: the fake has no recordings."""

    def write(self, _chunk: np.ndarray) -> None:
        """Drop the chunk."""

    def clear(self) -> None:
        """Drop nothing."""


class DrainingSpeaker(FakeSpeaker):
    """Records each chunk, and reports the speaker drained after each
    chunk, as a line does once the line has sent the chunk."""

    def __init__(self, on_drained) -> None:
        super().__init__()
        self.chunks: list[np.ndarray] = []
        self._on_drained = on_drained

    def write(self, chunk: np.ndarray) -> None:
        self.chunks.append(chunk)
        asyncio.get_running_loop().call_soon(self._on_drained)


class FakeStream:
    """One streamed reply from Claude."""

    def __init__(self, text: str, tool_use: SimpleNamespace | None,
                 answer_gate: asyncio.Event | None = None) -> None:
        self._text = text
        self._tool_use = tool_use
        self._answer_gate = answer_gate

    async def __aenter__(self) -> "FakeStream":
        return self

    async def __aexit__(self, *_exc) -> None:
        return None

    @property
    async def text_stream(self):
        """Yield the reply in one piece."""
        if self._answer_gate is not None:
            await self._answer_gate.wait()
        yield self._text

    async def get_final_message(self) -> SimpleNamespace:
        """Return the reply, with the tool call that the test set."""
        if self._tool_use is None:
            return SimpleNamespace(stop_reason="end_turn", content=[])
        return SimpleNamespace(stop_reason="tool_use",
                               content=[self._tool_use])


class FakeClient:
    """Records the messages of each request, and replies with fixed text."""

    def __init__(self, text: str) -> None:
        self.requests: list[list[dict]] = []
        self._text = text
        self.tool_use: SimpleNamespace | None = None
        # Set at the first request.
        self.asked = asyncio.Event()
        # Set by a test that holds the answer of Claude.
        self.answer_gate: asyncio.Event | None = None

    def stream(self, **request) -> FakeStream:
        """Record the messages of the request, and start the reply."""
        self.requests.append(request["messages"])
        self.asked.set()
        return FakeStream(self._text, self.tool_use, self.answer_gate)


def frames_make(pattern: list[tuple[bool, int]]):
    """Return an async iterator of frames: each `(is_speech, count)` gives
    `count` frames."""
    async def frames():
        for is_speech, count in pattern:
            for _ in range(count):
                yield np.full(VAD_FRAME_SAMPLES, 0.1 if is_speech else 0.0,
                              dtype=np.float32)
    return frames()


class FrameFeed:
    """Frames that the test feeds to one `Conversation.run` while the call
    goes on, as a line does."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue = asyncio.Queue()
        self._is_taken = False

    def __aiter__(self) -> "FrameFeed":
        return self

    async def __anext__(self) -> np.ndarray:
        # The conversation asks for the next frame only after the
        # conversation has handled the frame before.
        if self._is_taken:
            self._queue.task_done()
        frame = await self._queue.get()
        self._is_taken = True
        return frame

    async def feed(self, pattern: list[tuple[bool, int]]) -> None:
        """Feed the frames of `pattern`, as `frames_make` describes, and
        return once the conversation has handled every frame."""
        async for frame in frames_make(pattern):
            self._queue.put_nowait(frame)
        await self._queue.join()

    def end(self) -> None:
        """Feed one frame, at which a conversation that has ended stops
        asking for frames."""
        self._queue.put_nowait(np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32))


class ConversationTest(unittest.IsolatedAsyncioTestCase):
    """Tests of turns and of replies that answer no turn."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.events = EventBus(Path(self._directory.name) / "call.jsonl")
        self.events.__enter__()
        self.speech = FakeSpeech()
        self.client = FakeClient("Thanks for waiting.")
        self.settings = CallSettings()
        self.conversation = Conversation(
            self.speech, self.client.stream, CallBrief(goal="Book a table."),
            self.events, self.settings)
        self.conversation.speaker = FakeSpeaker()

    def tearDown(self) -> None:
        self.events.__exit__(None, None, None)
        self._directory.cleanup()

    def _types(self) -> list[str]:
        return [event["type"] for event in self.events.backlog]

    async def test_silence_before_a_turn_is_dropped(self) -> None:
        await self.conversation.run(
            frames_make([(False, 100), (True, 20), (False, 2)]))
        # The pause started a reply, and the reply passes the audio of the
        # turn to the turn model.
        await asyncio.gather(*asyncio.all_tasks() - {asyncio.current_task()})
        self.assertEqual(len(self.speech.turn_audio), 1)
        self.assertEqual(len(self.speech.turn_audio[0]),
                         (PREROLL_FRAMES + 20 + 2) * VAD_FRAME_SAMPLES)

    async def test_a_requested_reply_answers_the_instructions(self) -> None:
        self.conversation.instruct("The table is booked.", "user")
        self.conversation.reply_request()
        self.assertIs(self.conversation.state, CallState.SPEAKING)
        await self.conversation.agent_silence(want_cut=False)
        messages = self.client.requests[0]
        self.assertEqual(messages[0], {"role": "user",
                                       "content": NOTHING_SAID})
        self.assertEqual(messages[1]["role"], "system")
        self.assertIn("The table is booked.", messages[1]["content"])
        said = [event for event in self.events.backlog
                if event["type"] == "line.said"]
        self.assertEqual([event["by"] for event in said], ["agent"])
        self.assertNotIn("reply.latency", self._types())
        self.assertIs(self.conversation.state, CallState.LISTENING)
        # The instructions reached Claude, so the next turn has none.
        self.assertEqual(
            self.conversation.request_for("Hello", [])["messages"][-1],
            {"role": "user", "content": "Hello"})

    async def test_no_reply_without_instructions(self) -> None:
        self.conversation.reply_request()
        self.assertIs(self.conversation.state, CallState.LISTENING)
        self.assertEqual(self.client.requests, [])

    async def test_a_turn_in_progress_carries_the_instructions(self) -> None:
        # The other person starts speaking, and has not paused yet.
        await self.conversation.run(frames_make([(True, 5)]))
        self.conversation.instruct("The table is booked.", "user")
        self.conversation.reply_request()
        self.assertIs(self.conversation.state, CallState.LISTENING)
        self.assertEqual(self.client.requests, [])


    async def test_the_agent_limits_the_wait_for_an_answer(self) -> None:
        for mode, given, timeout_s in (("take_over", 30, 30),
                                       ("text", None, None),
                                       ("text", 0, None),
                                       ("listen_in", 30, None)):
            with self.subTest(mode=mode, given=given):
                requests = asyncio.Queue()
                self.conversation.on_assist_request = requests.put_nowait
                self.client.tool_use = SimpleNamespace(
                    type="tool_use", id="toolu_1", name="assist_request",
                    input={"mode": mode, "reason": "They insist.",
                           "needed": [], "timeout_s": given})
                self.conversation.instruct("Ask.", "user")
                self.conversation.reply_request()
                async with asyncio.timeout(5):
                    request = await requests.get()
                self.assertEqual(request, {
                    "mode": mode, "reason": "They insist.", "needed": [],
                    "timeout_s": timeout_s})

    async def test_the_agent_hangs_up_after_the_silence_goes_out(self) -> None:
        speaker = DrainingSpeaker(self.conversation.on_speaker_drained)
        self.conversation.speaker = speaker
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="call_end",
            input={"code": "goal_result.completed", "reason": "Done."})
        self.conversation.instruct("Say goodbye.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)
        pad = speaker.chunks[-1]
        self.assertEqual(len(pad), int(HANG_UP_PAD_S * SPEAKING_RATE))
        self.assertFalse(pad.any())
        stop = [event for event in self.events.backlog
                if event["type"] == "call.stopped"]
        self.assertEqual([(event["by"], event["code"]) for event in stop],
                         [("agent", "goal_result.completed")])


    async def _event_wait(self, event_type: str, **fields) -> None:
        """Return once the call log holds an event of `event_type` with the
        values of `fields`."""
        queue = self.events.subscribe()
        try:
            while True:
                event = await queue.get()
                if event["type"] == event_type and all(
                        event.get(name) == value
                        for name, value in fields.items()):
                    return
        finally:
            self.events.unsubscribe(queue)

    async def _turn_feed(self, feed: "FrameFeed", run: asyncio.Task,
                         heard: str) -> None:
        """Feed one turn that transcribes to `heard`, and the silence that
        ends the turn, and wait for any reply to finish."""
        self.speech.heard = heard
        await feed.feed([(True, 10), (False, PAUSE_FRAMES)])
        await asyncio.gather(*asyncio.all_tasks()
                             - {asyncio.current_task(), run})
        await feed.feed([(False, math.ceil(END_MS / FRAME_MS))])
        await self.conversation.agent_silence(want_cut=False)

    def _said(self) -> list[tuple[str, str]]:
        return [(event["by"], event["text"]) for event in self.events.backlog
                if event["type"] == "line.said"]

    async def test_hold_music_on_hold_never_reaches_claude(self) -> None:
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1)])
        self.conversation._speech_detector.hold.note(0.6, 0.02)
        self.speech.music = (0.6, 0.02)
        await self._turn_feed(feed, run, "Mm.")
        self.assertEqual(self.client.requests, [])
        self.assertEqual(self._said(), [])
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_a_hold_is_a_state_of_listening(self) -> None:
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1)])
        self.conversation._speech_detector.hold.note(0.6, 0.02)
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run
        self.assertEqual([event["state"] for event in self.events.backlog
                          if event["type"] == "call.state"],
                         ["listening.speech", "listening.hold", "ended"])

    async def test_music_off_hold_drops_the_reply_and_starts_a_hold(
            self) -> None:
        """Off hold, Claude writes the reply while the music model runs, and
        music drops the reply before the reply plays."""
        self.settings.debug = True
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1)])
        # 1. Music that transcribes to words. The music model is still
        # running when the reply asks Claude.
        self.speech.music = (0.6, 0.02)
        self.speech.music_gate = asyncio.Event()
        self.speech.heard = "Oh."
        await feed.feed([(True, 10), (False, PAUSE_FRAMES)])
        await self.client.asked.wait()
        self.speech.music_gate.set()
        await asyncio.gather(*asyncio.all_tasks()
                             - {asyncio.current_task(), run})
        await feed.feed([(False, math.ceil(END_MS / FRAME_MS))])
        await self.conversation.agent_silence(want_cut=False)
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual(self._said(), [])
        music, = [event for event in self.events.backlog
                  if event["type"] == "debug.music"]
        self.assertEqual((music["is_music"], music["is_music_prob"],
                          music["is_speech_prob"]), (True, 0.6, 0.02))
        # 2. A person speaks during the hold. The turn reaches Claude with
        # the notice that the call waits on hold.
        self.speech.music = (0.02, 0.8)
        await self._turn_feed(feed, run, "Hi, this is Aileen.")
        messages = self.client.requests[-1]
        self.assertEqual(messages[-2],
                         {"role": "user", "content": "Hi, this is Aileen."})
        self.assertIn(HOLD_NOTICE, messages[-1]["content"])
        self.assertEqual(self._said(), [("other", "Hi, this is Aileen."),
                                        ("agent", "Thanks for waiting.")])
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_a_turn_that_transcribes_to_nothing_keeps_the_frames(
            self) -> None:
        """A pause in the middle of speech does not lose the start of the
        turn when the start transcribes to nothing."""
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1)])
        # 1. The start of a greeting, then a pause too short to end the
        # turn. The start transcribes to nothing.
        self.speech.heard = ""
        await feed.feed([(True, 10), (False, PAUSE_FRAMES)])
        await asyncio.gather(*asyncio.all_tasks()
                             - {asyncio.current_task(), run})
        await feed.feed([(False, 1)])
        # 2. The greeting goes on, and the reply at the next pause hears the
        # whole greeting.
        self.speech.heard = "Hi, thank you for calling."
        await feed.feed([(True, 10), (False, PAUSE_FRAMES)])
        self.assertGreaterEqual(len(self.speech.turn_audio[-1]),
                                (10 + PAUSE_FRAMES + 1 + 10)
                                * VAD_FRAME_SAMPLES)
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_speech_before_the_answer_keeps_the_words_of_the_turn(
            self) -> None:
        """The other person carries on after a pause long enough to end
        the turn, while Claude has not answered yet."""
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1)])
        # 1. A turn ends, and Claude does not answer yet.
        self.client.answer_gate = asyncio.Event()
        self.speech.heard = "Your call is important to us."
        await feed.feed([(True, 10), (False, PAUSE_FRAMES)])
        await self.client.asked.wait()
        await feed.feed([(False, math.ceil(END_MS / FRAME_MS))])
        self.assertIs(self.conversation.state, CallState.SPEAKING)
        # 2. More speech cuts off the reply before any of the reply plays.
        await feed.feed([(True, INTERRUPT_FRAMES)])
        self.assertIs(self.conversation.state, CallState.LISTENING)
        self.assertEqual(self._said(),
                         [("other", "Your call is important to us.")])
        latency, = [event["latency_ms"] for event in self.events.backlog
                    if event["type"] == "reply.latency"]
        self.assertIsNone(latency["claude"])
        self.client.answer_gate.set()
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_noise_that_cuts_off_a_reply_repeats_the_reply(self) -> None:
        self.client = FakeClient("Yes, sleep sounds good. When do you usually go to bed?")
        self.conversation.claude_stream = self.client.stream
        self.speech.later_pieces_gate = asyncio.Event()
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        # The call starts listening before the reply.
        await feed.feed([(False, 1)])
        self.conversation.instruct("Answer them.", "user")
        self.conversation.reply_request()
        await self._event_wait("line.said", by="agent")
        # 1. Noise interrupts the reply after the first piece. The noise
        # transcribes to nothing.
        await feed.feed([(True, INTERRUPT_FRAMES), (False, PAUSE_FRAMES)])
        self.assertIs(self.conversation.state, CallState.LISTENING)
        await asyncio.gather(*asyncio.all_tasks()
                             - {asyncio.current_task(), run})
        # 2. The silence after the noise ends the turn of the noise, and the
        # agent says the reply again.
        self.speech.later_pieces_gate.set()
        await feed.feed([(False, math.ceil(END_MS / FRAME_MS))])
        await self.conversation.agent_silence(want_cut=False)
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run
        self.assertEqual(len(self.client.requests), 2)
        self.assertIn("cut off your last reply",
                      self.client.requests[1][-1]["content"])

    async def test_noise_without_a_cut_reply_gets_no_reply(self) -> None:
        await self.conversation.run(frames_make([(True, 5), (False, 2)]))
        await asyncio.gather(*asyncio.all_tasks() - {asyncio.current_task()})
        await self.conversation.run(frames_make([(False, 1)]))
        self.assertEqual(self.client.requests, [])


    async def _silence_before_reply_ms(self, probability: float,
                                       heard: str) -> float:
        """Return the silence after which the reply to a turn plays."""
        self.speech.probability = probability
        self.speech.heard = heard
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(True, 10), (False, PAUSE_FRAMES)])
        await asyncio.gather(*asyncio.all_tasks()
                             - {asyncio.current_task(), run})
        quiet_frames = PAUSE_FRAMES
        while self.conversation.state is CallState.LISTENING:
            await feed.feed([(False, 1)])
            quiet_frames += 1
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run
        return quiet_frames * FRAME_MS

    async def test_a_finished_turn_ends_soon(self) -> None:
        silence_ms = await self._silence_before_reply_ms(0.9, "That's all.")
        self.assertGreaterEqual(silence_ms, END_MS)
        self.assertLess(silence_ms, END_MS + FRAME_MS)

    async def test_an_unsure_turn_waits_for_the_fallback(self) -> None:
        silence_ms = await self._silence_before_reply_ms(0.3, "Maybe")
        self.assertGreaterEqual(silence_ms, FALLBACK_MS)
        self.assertLess(silence_ms, FALLBACK_MS + FRAME_MS)

    async def test_a_turn_mid_sentence_waits_longer(self) -> None:
        silence_ms = await self._silence_before_reply_ms(0.01, "It might")
        self.assertGreaterEqual(silence_ms, UNFINISHED_FALLBACK_MS)
        self.assertLess(silence_ms, UNFINISHED_FALLBACK_MS + FRAME_MS)

    async def test_a_question_ends_the_turn_whatever_the_score(self) -> None:
        silence_ms = await self._silence_before_reply_ms(0.01, "Are you there?")
        self.assertLess(silence_ms, END_MS + FRAME_MS)

    async def _said_wait(self, text: str) -> None:
        async with asyncio.timeout(5):
            await self._event_wait("line.said", text=text)

    async def test_a_piece_after_an_opener_plays_without_the_hold(self) -> None:
        speaker = DrainingSpeaker(self.conversation.on_speaker_drained)
        self.conversation.speaker = speaker
        self.speech.openers = {"okay,": np.ones(240, dtype=np.float32)}
        self.speech.second_chunk_gate = asyncio.Event()
        self.client = FakeClient("Okay, that sounds fine.")
        self.conversation.claude_stream = self.client.stream
        self.conversation.instruct("Agree.", "user")
        self.conversation.reply_request()
        # The second chunk does not exist yet, and the first chunk plays.
        await self._said_wait("that sounds fine.")
        pause = (pause_after("Okay,") + OPENER_GUARD_MS) \
            * SPEAKING_RATE // 1000
        first_chunk = speaker.chunks[1]
        self.assertFalse(first_chunk[:pause].any())
        self.assertTrue(first_chunk[pause:].all())
        self.speech.second_chunk_gate.set()
        await self.conversation.agent_silence(want_cut=False)

    async def _turn_answer(self, text: str) -> tuple[FrameFeed, asyncio.Task]:
        """Start a call whose other person asks a question and goes quiet
        long enough to end the turn, and whose reply is `text`."""
        self.conversation.speaker = DrainingSpeaker(
            self.conversation.on_speaker_drained)
        self.speech.openers = {"okay,": np.ones(240, dtype=np.float32)}
        self.speech.heard = "Is eight o'clock all right?"
        self.client = FakeClient(text)
        self.conversation.claude_stream = self.client.stream
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1), (True, 10), (False, PAUSE_FRAMES)])
        await asyncio.wait_for(self.client.asked.wait(), timeout=5)
        # The line keeps delivering silence, and the silence ends the turn.
        await feed.feed([(False, 30)])
        return feed, run

    def _latencies(self) -> list[dict]:
        return [event["latency_ms"] for event in self.events.backlog
                if event["type"] == "reply.latency"]

    async def test_the_latency_times_the_voice_after_an_opener(self) -> None:
        """The latency goes out once the voice plays, while the rest of the
        reply still renders, and times the voice, not the stored opener."""
        self.speech.second_chunk_gate = asyncio.Event()
        feed, run = await self._turn_answer("Okay, that sounds fine.")
        await self._said_wait("that sounds fine.")
        latencies = self._latencies()
        self.assertEqual(len(latencies), 1)
        self.assertIsNotNone(latencies[0]["speech"])
        self.speech.second_chunk_gate.set()
        await self.conversation.agent_silence(want_cut=False)
        self.assertEqual(len(self._latencies()), 1)
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_a_take_over_cuts_the_agent_off_in_the_sentence(
            self) -> None:
        # The voice still renders the sentence, and the first chunk plays.
        self.speech.second_chunk_gate = asyncio.Event()
        feed, run = await self._turn_answer("Okay, that sounds fine.")
        await self._said_wait("that sounds fine.")
        self.settings.audio.output_mode = "user"
        with mock.patch.object(self.conversation.speaker, "clear") as clear:
            await self.conversation.agent_silence(want_cut=True)
        clear.assert_called_once_with()
        cut, = [event for event in self.events.backlog
                if event["type"] == "line.interrupted"]
        said = [event["seq"] for event in self.events.backlog
                if event["type"] == "line.said" and event["by"] == "agent"]
        self.assertIn(cut["said_seq"], said)
        # The history marks the reply as cut, and the agent listens.
        content = self.conversation.request_for("Hi", [])["messages"][1]
        self.assertTrue(content["content"][0]["text"].endswith(CUT_MARK))
        self.assertEqual([event["state"] for event in self.events.backlog
                          if event["type"] == "call.state"][-1],
                         "listening.user")
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_a_pause_lets_the_sentence_finish(self) -> None:
        self.speech.second_chunk_gate = asyncio.Event()
        feed, run = await self._turn_answer("Okay, that sounds fine.")
        await self._said_wait("that sounds fine.")
        self.settings.audio.output_mode = "none"
        silence = asyncio.create_task(
            self.conversation.agent_silence(want_cut=False))
        self.speech.second_chunk_gate.set()
        await asyncio.wait_for(silence, 5)
        self.assertNotIn("line.interrupted", self._types())
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_a_take_over_during_the_goodbye_keeps_the_call(
            self) -> None:
        self.conversation.speaker = DrainingSpeaker(
            self.conversation.on_speaker_drained)
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="call_end",
            input={"code": "goal_result.completed", "reason": "Done."})
        self.conversation.instruct("Say goodbye.", "user")
        self.conversation.reply_request()
        await self._said_wait("Thanks for waiting.")
        self.settings.audio.output_mode = "user"
        await self.conversation.agent_silence(want_cut=True)
        self.assertNotIn("call.stopped", self._types())

    async def test_a_reply_that_only_presses_keys_has_a_latency(
            self) -> None:
        self.conversation.speaker = DrainingSpeaker(
            self.conversation.on_speaker_drained)
        self.speech.heard = "For English, press 1."
        self.client = FakeClient("")
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="keys_press",
            input={"keys": "1", "reason": "English"})
        self.conversation.claude_stream = self.client.stream
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1), (True, 10), (False, PAUSE_FRAMES)])
        await asyncio.wait_for(self.client.asked.wait(), timeout=5)
        await feed.feed([(False, 30)])
        await self.conversation.agent_silence(want_cut=False)
        latency = [event for event in self.events.backlog
                   if event["type"] == "reply.latency"]
        self.assertEqual(len(latency), 1)
        self.assertIsNone(latency[0]["said_seq"])
        self.assertIsNone(latency[0]["latency_ms"]["first_sound"])
        self.assertIsNotNone(latency[0]["latency_ms"]["keys"])
        self.assertIsNotNone(latency[0]["latency_ms"]["claude"])
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_a_reply_of_an_opener_alone_has_no_speech_step(
            self) -> None:
        feed, run = await self._turn_answer("Okay,")
        await self._said_wait("Okay,")
        await self.conversation.agent_silence(want_cut=False)
        latencies = self._latencies()
        self.assertEqual(len(latencies), 1)
        self.assertIsNone(latencies[0]["speech"])
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def test_a_piece_without_an_opener_waits_for_the_second_chunk(
            self) -> None:
        self.speech.second_chunk_gate = asyncio.Event()
        self.client = FakeClient("That sounds fine.")
        self.conversation.claude_stream = self.client.stream
        self.conversation.instruct("Agree.", "user")
        self.conversation.reply_request()
        await self.speech.at_second_chunk.wait()
        self.assertNotIn("line.said", self._types())
        self.speech.second_chunk_gate.set()
        await self._said_wait("That sounds fine.")
        await self.conversation.agent_silence(want_cut=False)


    async def test_a_first_chunk_long_enough_plays_before_the_second(
            self) -> None:
        """A first chunk that outlasts the time to the second chunk plays
        without the second chunk."""
        speaker = DrainingSpeaker(self.conversation.on_speaker_drained)
        self.conversation.speaker = speaker
        self.speech.second_chunk_gate = asyncio.Event()
        self.speech.hold_s = 0.0
        self.client = FakeClient("That sounds fine.")
        self.conversation.claude_stream = self.client.stream
        self.conversation.instruct("Agree.", "user")
        self.conversation.reply_request()
        await self._said_wait("That sounds fine.")
        self.assertFalse(self.speech.second_chunk_gate.is_set())
        self.assertEqual(len(speaker.chunks), 1)
        # The second chunk, fetched while the first waited, still plays.
        self.speech.second_chunk_gate.set()
        await self.conversation.agent_silence(want_cut=False)
        self.assertEqual(len(speaker.chunks), 2)

    async def test_each_said_event_names_a_recording_of_the_event(
            self) -> None:
        self.settings.audio.save = True
        recordings = CallRecordings(self.events.log_path.parent,
                                    self.settings)
        self.conversation.recordings = recordings
        self.speech.heard = "Hello?"
        self.client = FakeClient("Hi, this is a test. How are you?")
        self.conversation.claude_stream = self.client.stream
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(True, 10), (False, PAUSE_FRAMES)])
        await asyncio.gather(*asyncio.all_tasks()
                             - {asyncio.current_task(), run})
        while self.conversation.state is CallState.LISTENING:
            await feed.feed([(False, 1)])
        await self.conversation.agent_silence(want_cut=False)
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run
        await recordings.wait()
        said = [event for event in self.events.backlog
                if event["type"] == "line.said"]
        self.assertEqual([event["by"] for event in said],
                         ["other", "agent", "agent"])
        for event in said:
            path = Path(event["audio_path"])
            self.assertEqual(path, recordings.fragment_path(event["seq"]))
            self.assertTrue(path.exists(), path)
        # The turn of the other person holds the frames of the turn, up to
        # the pause. The call starts with speech, so the turn has no quiet
        # lead-in.
        turn = soundfile.info(said[0]["audio_path"])
        self.assertEqual(turn.frames, (10 + PAUSE_FRAMES) * VAD_FRAME_SAMPLES)
        self.assertEqual(turn.samplerate, HEARING_RATE)

    async def test_dropped_music_names_a_recording_of_the_turn(
            self) -> None:
        self.settings.debug = True
        self.settings.audio.save = True
        recordings = CallRecordings(self.events.log_path.parent,
                                    self.settings)
        self.conversation.recordings = recordings
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1)])
        self.conversation._speech_detector.hold.note(0.6, 0.02)
        self.speech.music = (0.6, 0.02)
        await self._turn_feed(feed, run, "Oh.")
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run
        await recordings.wait()
        dropped, = [event for event in self.events.backlog
                    if event.get("code") == "music.dropped"]
        self.assertEqual(dropped["detail"]["heard"], "Oh.")
        path = Path(dropped["detail"]["audio_path"])
        self.assertEqual(path, recordings.fragment_path(dropped["seq"]))
        self.assertEqual(soundfile.info(path).samplerate, HEARING_RATE)

    async def test_a_call_without_recordings_names_no_recording(self) -> None:
        self.conversation.instruct("Say hello.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)
        said = [event for event in self.events.backlog
                if event["type"] == "line.said"]
        self.assertTrue(said)
        self.assertTrue(all(event["audio_path"] is None for event in said))


    async def test_the_agent_presses_keys_after_the_words(self) -> None:
        speaker = FakeSpeaker()
        self.conversation.speaker = speaker
        self.client = FakeClient("I'll choose English.")
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="keys_press",
            input={"keys": "1", "reason": "English"})
        self.conversation.claude_stream = self.client.stream
        self.conversation.instruct("Choose English.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)
        self.assertEqual(speaker.keys, ["1"])
        keys = [event for event in self.events.backlog
                if event["type"] == "line.keys"]
        self.assertEqual([(event["by"], event["keys"]) for event in keys],
                         [("agent", "1")])
        # The history holds the key press as a tool call of the agent, and
        # the next turn starts with the result of the tool call.
        self.assertEqual(self.conversation._history.messages[-1]["content"], [
            {"type": "text", "text": "I'll choose English."},
            {"type": "tool_use", "id": "toolu_1", "name": "keys_press",
             "input": {"keys": "1", "reason": "English"}}])
        self.assertEqual(
            self.conversation.request_for("For billing, press 2.",
                                          [])["messages"][-1],
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1",
                 "content": "Pressed the keys 1."},
                {"type": "text", "text": "For billing, press 2."}]})

    async def test_keys_outside_the_keypad_are_not_pressed(self) -> None:
        self.settings.debug = True
        speaker = FakeSpeaker()
        self.conversation.speaker = speaker
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="keys_press",
            input={"keys": "1x", "reason": "English"})
        self.conversation.instruct("Choose English.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)
        self.assertEqual(speaker.keys, [])
        # The tool result tells Claude why, so that Claude can press keys
        # that the daemon accepts.
        results = [block["content"]
                   for message in self.conversation.request_for(
                       "Hello", [])["messages"]
                   if isinstance(message["content"], list)
                   for block in message["content"]
                   if block.get("type") == "tool_result"]
        self.assertEqual(results, [
            "The keys 1x were not pressed: press at most 32 keys at a time, "
            "each a digit, *, #, or A to D."])
        # The call log records the tool call as Claude sent the call.
        tool, = [event["detail"] for event in self.events.backlog
                 if event["type"] == "debug.detail"
                 and event["code"] == "claude.tool"]
        self.assertEqual((tool["name"], tool["input"]),
                         ("keys_press", {"keys": "1x", "reason": "English"}))


    async def test_keys_go_out_when_the_menu_cuts_the_agent_off(
            self) -> None:
        # The speaker never runs dry, so the reply plays when the
        # interruption comes, with the words and the tool call received.
        speaker = FakeSpeaker()
        speaker.is_playing = True
        self.conversation.speaker = speaker
        self.client = FakeClient("Pressing one.")
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="keys_press",
            input={"keys": "1", "reason": "English"})
        self.conversation.claude_stream = self.client.stream
        feed = FrameFeed()
        run = asyncio.create_task(self.conversation.run(feed))
        await feed.feed([(False, 1)])
        self.conversation.instruct("Choose English.", "user")
        self.conversation.reply_request()
        await self._event_wait("line.said", by="agent")
        await asyncio.gather(*[task for task in asyncio.all_tasks()
                               if task.get_coro().__name__ == "_run"])
        await feed.feed([(True, INTERRUPT_FRAMES)])
        self.assertEqual(speaker.keys, ["1"])
        self.conversation.stop("user", "client.requested")
        feed.end()
        await run

    async def _menu_enter(self, speaker: "FakeSpeaker") -> None:
        """Make the agent stay silent for a recording, which puts the call
        in a menu."""
        self.conversation.speaker = speaker
        self.client = FakeClient("")
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="silence",
            input={"reason": "A recording"})
        self.conversation.claude_stream = self.client.stream
        self.conversation.instruct("A recording plays.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)

    async def test_in_a_menu_a_reply_that_presses_keys_says_nothing(
            self) -> None:
        speaker = FakeSpeaker()
        await self._menu_enter(speaker)
        # Claude writes a note to itself before the tool call.
        self.client._text = "None of the options match, so"
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_2", name="keys_press",
            input={"keys": "4", "reason": "Anything else"})
        self.conversation.instruct("For anything else, press 4.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)
        self.assertNotIn("line.said", self._types())
        self.assertEqual(speaker.keys, ["4"])

    async def test_in_a_menu_a_reply_of_words_is_spoken(self) -> None:
        await self._menu_enter(FakeSpeaker())
        # A person answers, and the agent answers in words.
        self.client._text = "Hi, I'm calling about an order."
        self.client.tool_use = None
        self.conversation.instruct("A person says hello.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)
        said = [event["text"] for event in self.events.backlog
                if event["type"] == "line.said" and event["by"] == "agent"]
        self.assertEqual(" ".join(said), "Hi, I'm calling about an order.")

    async def test_a_silent_reply_is_not_a_cut_reply(self) -> None:
        self.client = FakeClient("")
        self.client.tool_use = SimpleNamespace(
            type="tool_use", id="toolu_1", name="silence",
            input={"reason": "A recording"})
        self.conversation.claude_stream = self.client.stream
        self.conversation.instruct("Hold music plays.", "user")
        self.conversation.reply_request()
        await self.conversation.agent_silence(want_cut=False)
        self.assertNotIn("line.said", self._types())
        # The silence is a tool call, never text that the agent could copy
        # and speak.
        self.assertEqual(self.conversation._history.messages[-1], {
            "role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "silence",
                 "input": {"reason": "A recording"}}]})
        # The instructions reached Claude, so the next reply has none.
        self.assertEqual(self.conversation._instructions, [])


if __name__ == "__main__":
    unittest.main()
