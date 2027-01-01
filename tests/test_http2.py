"""Tests for the HTTP/2 connection, on a Unix socket, with the daemon side
and the client side in one process."""

import asyncio
import tempfile
import unittest
from pathlib import Path

from voice_agent.http2 import (_STREAM_WINDOW_BYTES, Http2Connection,
                               Http2Error, Http2Stream)


class Http2Test(unittest.IsolatedAsyncioTestCase):
    """Streams of both directions on one connection."""

    async def asyncSetUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # Each request that the daemon side receives.
        self.requests: asyncio.Queue[Http2Stream] = asyncio.Queue()
        self.served: asyncio.Future = \
            asyncio.get_running_loop().create_future()
        path = Path(folder.name) / "test.sock"
        self._server = await asyncio.start_unix_server(self._serve, str(path))
        self.reader, self.writer = await asyncio.open_unix_connection(path)
        self._run: asyncio.Task | None = None

    async def asyncTearDown(self) -> None:
        self.writer.close()
        if self._run is not None:
            await self._run
        self._server.close()
        await self._server.wait_closed()

    def _client(self) -> Http2Connection:
        client = Http2Connection(self.reader, self.writer)
        self._run = asyncio.create_task(client.run())
        return client

    async def _serve(self, reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter) -> None:
        connection = Http2Connection(reader, writer,
                                     self.requests.put_nowait)
        try:
            await connection.run()
            self.served.set_result(None)
        except ConnectionError as error:
            self.served.set_result(error)

    async def _request(self, client: Http2Connection, method: str, path: str,
                       is_ended: bool = False) -> tuple:
        stream = client.request(method, path, is_ended)
        peer = await asyncio.wait_for(self.requests.get(), 5)
        self.assertEqual((peer.headers[":method"], peer.headers[":path"]),
                         (method, path))
        return stream, peer

    async def test_data_goes_both_ways_on_one_stream(self) -> None:
        stream, peer = await self._request(self._client(), "POST", "/rpc")
        peer.respond(200, "text/plain")
        self.assertEqual((await stream.response_wait())[":status"], "200")
        stream.write(b"one\ntw")
        stream.write(b"o\n")
        lines = peer.lines()
        self.assertEqual([await anext(lines), await anext(lines)],
                         [b"one", b"two"])
        peer.write(b"three\n")
        peer.end()
        self.assertEqual([line async for line in stream.lines()], [b"three"])

    async def test_more_data_than_the_window_arrives_whole(self) -> None:
        stream, peer = await self._request(self._client(), "GET", "/big",
                                           is_ended=True)
        peer.respond(200)
        data = bytes(range(256)) * (3 * _STREAM_WINDOW_BYTES // 256)
        peer.write(data)
        peer.end()
        received = bytearray()
        async for chunk in stream.chunks():
            received += chunk
        self.assertEqual(bytes(received), data)

    async def test_a_stream_that_nobody_reads_holds_up_no_other(self) -> None:
        client = self._client()
        stalled, stalled_peer = await self._request(client, "GET", "/a",
                                                    is_ended=True)
        other, other_peer = await self._request(client, "GET", "/b",
                                                is_ended=True)
        stalled_peer.respond(200)
        other_peer.respond(200)
        stalled_peer.write(bytes(2 * _STREAM_WINDOW_BYTES))
        # The peer sends one window, and the rest waits in the stream.
        self.assertGreaterEqual(stalled_peer.unsent_bytes,
                                _STREAM_WINDOW_BYTES)
        other_peer.write(b"through")
        self.assertEqual(await asyncio.wait_for(anext(other.chunks()), 5),
                         b"through")
        # Giving the stalled stream up drops the rest of the data.
        stalled.reset()
        self.assertNotIn(stalled.stream_id, client._streams)

    async def test_a_reset_ends_the_stream_for_the_peer(self) -> None:
        stream, peer = await self._request(self._client(), "POST", "/up")
        stream.write(b"x")
        stream.reset()
        # The data before the reset still counts, and the stream then ends.
        async with asyncio.timeout(5):
            self.assertEqual([chunk async for chunk in peer.chunks()], [b"x"])
        # Writing to a stream that the peer dropped does nothing.
        peer.respond(200)
        peer.write(b"y")

    async def test_closing_the_connection_ends_every_stream(self) -> None:
        client = self._client()
        stream, peer = await self._request(client, "POST", "/rpc")
        client.close()
        async with asyncio.timeout(5):
            self.assertEqual([chunk async for chunk in peer.chunks()], [])
            with self.assertRaises(Http2Error):
                await stream.response_wait()
            self.assertIsNone(await self.served)
        with self.assertRaises(Http2Error):
            client.request("GET", "/late")

    async def test_a_finished_stream_is_forgotten(self) -> None:
        client = self._client()
        stream, peer = await self._request(client, "GET", "/a", is_ended=True)
        peer.respond(200)
        peer.write(b"all")
        peer.end()
        self.assertEqual([chunk async for chunk in stream.chunks()], [b"all"])
        self.assertEqual(client._streams, {})
        self.assertEqual(peer._connection._streams, {})

    async def test_a_peer_without_http2_is_an_error(self) -> None:
        self.writer.write(b"This is not the start of an HTTP/2 connection.\n")
        self.assertIsInstance(await asyncio.wait_for(self.served, 5),
                              Http2Error)


if __name__ == "__main__":
    unittest.main()
