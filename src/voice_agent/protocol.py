"""The client side of the daemon protocol that docs/protocol.md describes.

`ControlClient` is the one client that the terminal interface, the MCP
server, and the practice call use. The client is asyncio throughout: one
reader task takes every message from the daemon, resolves the future of the
request that a reply answers, and puts each stream message on the queue of
the call that the message belongs to. Nothing blocks and nothing polls.
"""

import asyncio
import contextlib
import itertools
import json
from collections.abc import AsyncIterator
from pathlib import Path

from .paths import SOCKET_PATH

# A stream message line can hold a whole `call` event, which stays well
# below this limit.
_LINE_LIMIT_BYTES = 4 * 1024 * 1024


# The version of the messages that the daemon and its clients exchange.
# Raise the version when a message changes so that a peer that is one
# version behind would misread the message, such as a field that a client
# needs and an older daemon leaves out. A daemon before the version sends
# no `protocol` in the reply to `ping`, which a client reads as 0.
PROTOCOL_VERSION = 1


class ControlError(Exception):
    """The daemon refused a request. The message is the daemon's error."""


class DaemonAbsentError(ControlError):
    """No daemon listens on the control socket."""


class ControlClient:
    """One connection to the daemon, as one party: "user" or "claude".

    `async with ControlClient("user") as client:` connects, and sends the
    `ping` that the protocol requires first.
    """

    def __init__(self, party: str, socket_path: Path = SOCKET_PATH) -> None:
        self._party = party
        self._socket_path = socket_path

        self._reader: asyncio.StreamReader = None
        self._writer: asyncio.StreamWriter = None
        self._reader_task: asyncio.Task = None
        self._request_ids = itertools.count(1)
        self._replies: dict[int, asyncio.Future] = {}
        self._streams: dict[str, asyncio.Queue] = {}
        # The stream of every call, while `calls_follow` runs.
        self._all_calls: asyncio.Queue | None = None
        self.version: str | None = None
        self.protocol: int | None = None
        # Set once the daemon has closed the connection.
        self.closed = asyncio.Event()

    async def __aenter__(self) -> "ControlClient":
        try:
            self._reader, self._writer = await asyncio.open_unix_connection(
                self._socket_path, limit=_LINE_LIMIT_BYTES)
        except (FileNotFoundError, ConnectionRefusedError) as error:
            raise DaemonAbsentError(
                f"no daemon answers on {self._socket_path}, start the "
                "daemon with voice-agent daemon") from error
        self._reader_task = asyncio.create_task(self._read_run())
        reply = await self.request("ping", client=self._party)
        self.version = reply["version"]
        self.protocol = reply.get("protocol", 0)
        return self

    async def __aexit__(self, *exc) -> None:
        self._writer.close()
        self._reader_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, ConnectionError):
            await self._reader_task

    async def _read_run(self) -> None:
        try:
            async for line in self._reader:
                message = json.loads(line)
                if "response_id" in message:
                    future = self._replies.pop(message["response_id"], None)
                    if future is not None and not future.done():
                        future.set_result(message)
                elif message.get("call_id") in self._streams:
                    self._streams[message["call_id"]].put_nowait(message)
                elif "call_id" in message and self._all_calls is not None:
                    self._all_calls.put_nowait(message)
        finally:
            self.closed.set()
            # The daemon went away: every waiting request fails, and every
            # stream ends.
            for future in self._replies.values():
                if not future.done():
                    future.set_exception(ControlError(
                        "the daemon closed the connection"))
            for queue in self._streams.values():
                queue.put_nowait({"end": True})
            if self._all_calls is not None:
                self._all_calls.put_nowait({"closed": True})

    async def request(self, command: str, **fields) -> dict:
        """Send one request, and return the reply.

        A reply with `response` "error" raises `ControlError`.
        """
        request_id = next(self._request_ids)
        future = asyncio.get_running_loop().create_future()
        self._replies[request_id] = future
        self._writer.write(json.dumps({"request_id": request_id,
                                       "command": command, **fields}).encode()
                           + b"\n")
        await self._writer.drain()
        reply = await future
        if reply["response"] == "error":
            raise ControlError(reply["error"])
        return reply

    @contextlib.asynccontextmanager
    async def calls_follow(self, types: list[str] | None = None) \
            -> AsyncIterator[AsyncIterator[dict]]:
        """Follow every call, from now on, while the context lasts.

        `async with client.calls_follow(types) as messages:` subscribes
        before the body runs, so a `list` request in the body misses no
        call. `messages` yields each stream message, which holds `call_id`,
        and `event` or `end`, until the daemon closes the connection.
        `types` keeps only the events of those types. A connection that
        follows every call cannot also follow one call.
        """
        self._all_calls = asyncio.Queue()
        try:
            await self.request("subscribe",
                               **({} if types is None else {"event": types}))
            yield self._all_calls_read()
            if not self._writer.is_closing():
                with contextlib.suppress(ControlError, ConnectionError):
                    await self.request("unsubscribe")
        finally:
            self._all_calls = None

    async def _all_calls_read(self) -> AsyncIterator[dict]:
        while True:
            message = await self._all_calls.get()
            if message.get("closed"):
                return
            yield message

    async def subscribe(self, call_id: str, seq_pos: int = 0,
                        levels: dict | None = None) -> AsyncIterator[dict]:
        """Yield the events of a call, from the event after `seq_pos`, until
        the daemon ends the stream.

        `levels`, such as `{}` for the defaults, asks for `levels` events.
        Leaving the loop early sends `unsubscribe`.
        """
        queue: asyncio.Queue = asyncio.Queue()
        # The queue exists before the request goes out, so no event that
        # follows the reply can arrive before the queue.
        self._streams[call_id] = queue
        fields = {"call_id": call_id, "seq_pos": seq_pos}
        if levels is not None:
            fields["levels"] = levels
        is_subscribed = False
        try:
            await self.request("subscribe", **fields)
            is_subscribed = True
            while True:
                message = await queue.get()
                if message.get("end"):
                    is_subscribed = False
                    return
                yield message["event"]
        finally:
            if is_subscribed and not self._writer.is_closing():
                with contextlib.suppress(ControlError, ConnectionError):
                    await self.request("unsubscribe", call_id=call_id)
            self._streams.pop(call_id, None)
