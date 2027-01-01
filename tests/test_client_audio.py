"""Tests for the audio of a call between the daemon and its clients, over the
control socket, with real calls and a fake speech model. No test opens an
audio device: the tests speak and listen on the streams."""

import asyncio
import io
import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import soundfile

from voice_agent import line, microphone
from voice_agent.abstract_line import AbstractLine
from voice_agent.call import CallResources
from voice_agent.registry import CallRegistry
from voice_agent.pcm import HEARING_FRAME_SAMPLES, SPEAKING_FRAME_SAMPLES
from voice_agent.protocol import ControlClient, ControlError
from voice_agent.server import UnixServer
from voice_agent.transport import UnixTransport

from test_conversation import FakeClient
from test_conversation import FakeSpeech as ConversationSpeech
from test_daemon import (ENDED_CALL, ENDED_CALL_ID, VERDICT, judged)

LOUD = np.full(HEARING_FRAME_SAMPLES, 0.3, dtype=np.float32)


class FakeSpeech(ConversationSpeech):
    """Hears speech in every loud frame of the user, and transcribes each
    turn as the same words."""

    async def transcribe(self, audio: np.ndarray) -> str:
        return "Sam Jones speaking."


class OpenLine(AbstractLine):
    """A line whose other person the test speaks for. The line keeps what the
    other person heard."""

    opened: "OpenLine | None" = None

    def __init__(self, context) -> None:
        self.heard_by_other: list[np.ndarray] = []
        self._spoken: asyncio.Queue = asyncio.Queue()
        self._on_drained = context.on_drained
        super().__init__(is_audio_kept=False)
        OpenLine.opened = self

    async def __aenter__(self) -> "OpenLine":
        return self

    async def __aexit__(self, *exc) -> None:
        pass

    def speak(self, frame: np.ndarray) -> None:
        """Speak one frame as the other person."""
        self._spoken.put_nowait(frame)

    async def _spoken_read(self):
        while True:
            yield await self._spoken.get()

    def _frames(self):
        return self._spoken_read()

    @property
    def is_playing(self) -> bool:
        return False

    @property
    def underflows(self) -> int:
        return 0

    def write(self, chunk: np.ndarray) -> None:
        self.heard_by_other.append(chunk)
        asyncio.get_running_loop().call_soon(self._on_drained)

    def clear(self) -> None:
        pass


class AbstractCallsTest(unittest.IsolatedAsyncioTestCase):
    """A daemon that runs real calls, on a line that the test speaks for."""

    async def asyncSetUp(self) -> None:
        # The cleanups run last in, first out: the clients leave, the calls
        # stop, and then the server closes.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.socket_path = self.folder / "daemon.sock"
        patch = unittest.mock.patch.dict(line._LINE_CREATE,
                                         {"simulated": OpenLine})
        patch.start()
        self.addCleanup(patch.stop)
        self.speech = FakeSpeech()
        self.registry = CallRegistry(CallResources(
            self.speech, _Claude("Thanks for waiting."), self.folder))
        server = UnixServer(self.registry, self.socket_path)
        await server.start()
        self.addAsyncCleanup(server.close)
        self.addAsyncCleanup(self.registry.close)

    async def _connect(self, party: str = "user") -> ControlClient:
        client = ControlClient(party, UnixTransport(self.socket_path))
        await client.__aenter__()
        self.addAsyncCleanup(client.__aexit__, None, None, None)
        return client

    async def _start(self, client: ControlClient,
                     to: str = "simulated:") -> str:
        reply = await client.request("call.start", to=to,
                                     brief={"goal": "Book a table."})
        return reply["call_id"]

    async def _events_until(self, client: ControlClient, call_id: str,
                            kind: str, **fields) -> dict:
        """Return the first logged event of a type that holds the fields."""
        seq_pos = 0
        async with asyncio.timeout(5):
            while True:
                reply = await client.request("call.wait", call_id=call_id,
                                             seq_pos=seq_pos,
                                             event={kind: {}})
                for event in reply["event"]:
                    if all(event[name] == value
                           for name, value in fields.items()):
                        return event
                self.assertGreater(reply["seq_pos"], seq_pos,
                                   f"the call ended without {kind}")
                seq_pos = reply["seq_pos"]

    async def _audio_event(self, client: ControlClient, call_id: str,
                           input_mode: str, output_mode: str) -> dict:
        return await self._events_until(
            client, call_id, "audio.modify",
            audio={"input_mode": input_mode, "output_mode": output_mode,
                   "save": False})


class ClientAudioTest(AbstractCallsTest):
    """Listening in, taking over, and local: calls, on one daemon."""

    async def test_two_clients_hear_the_same_frames(self) -> None:
        clients = [await self._connect(), await self._connect()]
        call_id = await self._start(clients[0])
        streams = [(await client.audio_open(call_id)).voices()
                   for client in clients]
        OpenLine.opened.speak(LOUD)
        for voices in streams:
            other, agent = await asyncio.wait_for(anext(voices), 5)
            np.testing.assert_allclose(other, LOUD, atol=1e-4)
            self.assertEqual(len(agent), SPEAKING_FRAME_SAMPLES)
        # One client stops listening, and the other still hears the call.
        await clients[0].request("audio.close", call_id=call_id)
        self.assertIsNone(await asyncio.wait_for(anext(streams[0], None), 5))
        OpenLine.opened.speak(LOUD)
        await asyncio.wait_for(anext(streams[1]), 5)
        call, = self.registry._calls.values()
        self.assertEqual(call.start.settings.audio.input_mode, "agent+user")
        # The last client resets the mode.
        await clients[1].request("audio.close", call_id=call_id)
        event = await self._audio_event(clients[0], call_id, "agent", "agent")
        self.assertEqual((event["by"], event["assist_seq"]), ("user", None))

    async def test_a_take_over_reaches_the_line_and_the_transcript(
            self) -> None:
        # The test sends more than a second of audio at once, which the
        # daemon would take for audio that arrives late.
        patch = unittest.mock.patch.object(microphone, "_BACKLOG_S", 60)
        patch.start()
        self.addCleanup(patch.stop)
        client = await self._connect()
        call_id = await self._start(client)
        reply = await client.request("call.assist", call_id=call_id,
                                     audio={"output_mode": "user"})
        event = await self._audio_event(client, call_id, "agent", "user")
        self.assertEqual(event["assist_seq"], reply["seq"])
        audio = await client.audio_open(call_id)
        quiet = np.zeros_like(LOUD)
        for frame in [LOUD] * 10 + [quiet] * 25:
            audio.microphone_write(frame)
        said = await self._events_until(client, call_id, "line.said",
                                        by="user")
        self.assertEqual(said["text"], "Sam Jones speaking.")
        heard = np.concatenate(OpenLine.opened.heard_by_other)
        self.assertAlmostEqual(float(np.abs(heard).max()), 0.3, places=1)
        # The call goes back to the agent, and the client keeps listening.
        await client.request("call.assist", call_id=call_id,
                             audio={"output_mode": "agent"})
        await self._audio_event(client, call_id, "agent+user", "agent")

    async def test_a_second_client_cannot_take_over(self) -> None:
        first, second = await self._connect(), await self._connect()
        call_id = await self._start(first)
        await first.request("call.assist", call_id=call_id,
                            audio={"output_mode": "user"})
        with self.assertRaisesRegex(ControlError,
                                    "another client has taken over") as raised:
            await second.request("call.assist", call_id=call_id,
                                 audio={"output_mode": "user"})
        self.assertEqual(raised.exception.code, -32006)
        # The second client can listen, and its microphone goes nowhere.
        audio = await second.audio_open(call_id)
        audio.microphone_write(LOUD)
        OpenLine.opened.speak(LOUD)
        await asyncio.wait_for(anext(audio.voices()), 5)
        self.assertEqual(OpenLine.opened.heard_by_other, [])

    async def test_losing_the_client_that_took_over_ends_the_call(
            self) -> None:
        first, second = await self._connect(), await self._connect()
        call_id = await self._start(first)
        await first.request("call.assist", call_id=call_id,
                            audio={"output_mode": "user"})
        await first.__aexit__(None, None, None)
        stopped = await self._events_until(second, call_id, "call.stopped")
        self.assertEqual((stopped["by"], stopped["code"]),
                         ("daemon", "client.lost"))

    async def test_losing_a_listener_keeps_the_call(self) -> None:
        first, second = await self._connect(), await self._connect()
        call_id = await self._start(first)
        await first.audio_open(call_id)
        await first.__aexit__(None, None, None)
        event = await self._audio_event(second, call_id, "agent", "agent")
        self.assertEqual(event["by"], "daemon")
        self.assertEqual(self.registry.running_count, 1)

    async def test_claude_cannot_hear_a_call(self) -> None:
        claude = await self._connect("claude")
        call_id = await self._start(claude)
        with self.assertRaises(ControlError) as raised:
            await claude.audio_open(call_id)
        self.assertEqual(raised.exception.code, -32007)

    async def test_a_stream_needs_an_audio_session(self) -> None:
        client = await self._connect()
        call_id = await self._start(client)
        for method, path in (("GET", f"/audio/{call_id}/other"),
                             ("GET", "/audio/20990101T000000Z/other"),
                             ("GET", "/nothing")):
            with self.subTest(path=path):
                stream = client._http.request(method, client._path + path,
                                              is_ended=True)
                self.assertEqual(await client._status_wait(stream), 404)
        await client.audio_open(call_id)
        for method, path in (("POST", f"/audio/{call_id}/other"),
                             ("GET", f"/audio/{call_id}/speaker")):
            with self.subTest(path=path):
                stream = client._http.request(method, client._path + path)
                self.assertEqual(await client._status_wait(stream), 404)

    async def test_a_client_answers_a_local_call(self) -> None:
        client = await self._connect()
        call_id = await self._start(client, "local:")
        audio = await client.audio_open(call_id)
        await self._events_until(client, call_id, "call.state",
                                 state="listening.speech")
        # The agent speaks, and the microphone sets the pace: each frame from
        # the client takes one frame of the speech.
        await client.request("call.assist", call_id=call_id, text="Say hi.")
        await self._events_until(client, call_id, "line.said", by="agent")
        voices = audio.voices()
        audio.microphone_write(LOUD)
        other, agent = await asyncio.wait_for(anext(voices), 5)
        np.testing.assert_array_equal(other, 0)
        self.assertGreater(float(np.abs(agent).max()), 0.9)
        # A second client only listens, and cannot answer again.
        listener = await self._connect()
        heard = (await listener.audio_open(call_id)).voices()
        audio.microphone_write(LOUD)
        other, _ = await asyncio.wait_for(anext(heard), 5)
        np.testing.assert_allclose(other, LOUD, atol=1e-4)
        # The client hangs up.
        await client.request("audio.close", call_id=call_id)
        stopped = await self._events_until(client, call_id, "call.stopped")
        self.assertEqual((stopped["by"], stopped["code"]),
                         ("other", "call.hung_up"))

    async def test_a_local_call_that_nobody_answers_ends(self) -> None:
        client = await self._connect()
        with unittest.mock.patch.object(line, "_LOCAL_RING_S", 0):
            call_id = await self._start(client, "local:")
            stopped = await self._events_until(client, call_id,
                                               "call.stopped")
        self.assertEqual(stopped["code"], "call.no_answer")


class _Claude:
    """Stands for the client of the Claude API."""

    def __init__(self, text: str) -> None:
        self.beta = self
        self.messages = self
        self._client = FakeClient(text)

    def stream(self, **request):
        """Answer a request, without the settings of the model."""
        return self._client.stream(**{
            name: request[name] for name in ("system", "messages", "tools")})

    async def create(self, **_request):
        """Return a verdict on a call that has ended."""
        return judged(VERDICT)


class RecordingTest(unittest.IsolatedAsyncioTestCase):
    """The recordings that the daemon returns."""

    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "calls"
        self.call_folder = self.folder / ENDED_CALL_ID
        self.call_folder.mkdir(parents=True)
        (self.call_folder / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in ENDED_CALL))
        socket_path = Path(folder.name) / "daemon.sock"
        registry = CallRegistry(CallResources(None, None, self.folder))
        server = UnixServer(registry, socket_path)
        await server.start()
        self.addAsyncCleanup(server.close)
        self.client = ControlClient("user", UnixTransport(socket_path))
        await self.client.__aenter__()
        self.addAsyncCleanup(self.client.__aexit__, None, None, None)

    async def _status(self, path: str) -> int:
        stream = self.client._http.request("GET", self.client._path + path,
                                           is_ended=True)
        return await self.client._status_wait(stream)

    async def test_a_recording_arrives_whole(self) -> None:
        file = io.BytesIO()
        # Noise does not compress, so the file passes one window of a stream.
        noise = np.random.default_rng(1).uniform(-1, 1, 800_000)
        soundfile.write(file, noise, 24000, format="FLAC", subtype="PCM_16")
        (self.call_folder / "3.flac").write_bytes(file.getvalue())
        self.assertGreater(len(file.getvalue()), 1024 * 1024)
        self.assertEqual(await self.client.recording_read(ENDED_CALL_ID, 3),
                         file.getvalue())

    async def test_a_recording_that_does_not_exist_is_none(self) -> None:
        self.assertIsNone(await self.client.recording_read(ENDED_CALL_ID, 9))
        self.assertIsNone(
            await self.client.recording_read("20990101T000000Z", 3))

    async def test_only_the_recordings_of_a_call_are_served(self) -> None:
        outside = self.folder.parent / "3.flac"
        outside.write_bytes(b"secret")
        (self.folder / "3.flac").write_bytes(b"secret")
        for path in ("/recording/../3", "/recording/..%2f/3",
                     f"/recording/{ENDED_CALL_ID}/../3",
                     f"/recording/{ENDED_CALL_ID}/agent",
                     f"/recording/{ENDED_CALL_ID}/-3",
                     f"/recording/{ENDED_CALL_ID}/3.flac",
                     f"/recording/{ENDED_CALL_ID}/\u0663",
                     "/recording/2026/3"):
            with self.subTest(path=path):
                self.assertEqual(await self._status(path), 404)

    async def test_no_symlink_leads_outside_the_folder(self) -> None:
        outside = self.folder.parent / "outside"
        outside.mkdir()
        (outside / "3.flac").write_bytes(b"secret")
        # 1. The recording is a symlink.
        (self.call_folder / "3.flac").symlink_to(outside / "3.flac")
        self.assertIsNone(await self.client.recording_read(ENDED_CALL_ID, 3))
        # 2. The folder of the call is a symlink.
        (self.folder / "20261228T000000Z").symlink_to(
            outside, target_is_directory=True)
        self.assertIsNone(
            await self.client.recording_read("20261228T000000Z", 3))
        # 3. The recording is not a regular file.
        os.mkfifo(self.call_folder / "4.flac")
        self.assertIsNone(await self.client.recording_read(ENDED_CALL_ID, 4))


if __name__ == "__main__":
    unittest.main()
