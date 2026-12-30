"""The client side of the daemon protocol that docs/protocol.md describes.

`ControlClient` is the one client that the terminal interface, the MCP
server, and the practice call use. The client is asyncio throughout: one
reader task takes every message from the daemon, resolves the future of the
request that a reply answers, and puts each notification on the queue of
the call that the notification belongs to. Nothing blocks and nothing
polls. The client checks each result and each notification against the
OpenRPC documents, as the daemon checks each request.
"""

import asyncio
import contextlib
import itertools
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path

from .paths import SOCKET_PATH
from .settings import RequestError
from .validation import params_check, result_check

LOG = logging.getLogger("voice_agent.protocol")

# A notification can hold a whole `call.started` event, which stays well
# below this limit.
_LINE_LIMIT_BYTES = 4 * 1024 * 1024


# The version of the messages that the daemon and its clients exchange.
# Raise the version when a message changes so that a peer that is one
# version behind would misread the message, such as a field that a client
# needs and an older daemon leaves out. Protocol 2 is JSON-RPC 2.0. A daemon
# of protocol 1 answers with `response_id` in place of `id`.
PROTOCOL_VERSION = 2


class ControlError(Exception):
    """The daemon refused a request. The message is the daemon's error, and
    `code` the JSON-RPC error code."""

    def __init__(self, message: str, code: int | None = None) -> None:
        self.code = code
        super().__init__(message)


class DaemonAbsentError(ControlError):
    """No daemon listens on the control socket."""


class _ProtocolOneError(ControlError):
    """The daemon speaks protocol 1, which has no JSON-RPC."""


def _event_from(method: str, params: dict) -> dict:
    """Return the event of a notification in the form of the call log: the
    method as `type`, without `call_id`."""
    return {"type": method, **{name: value for name, value in params.items()
                               if name != "call_id"}}


class ControlClient:
    """One connection to the daemon, as one party: "user" or "claude".

    `async with ControlClient("user") as client:` connects, and sends a
    `ping`. A daemon of an older protocol leaves `protocol` below
    `PROTOCOL_VERSION`, and answers no request.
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
        try:
            reply = await self.request("ping", client=self._party)
        except _ProtocolOneError:
            self.protocol = 1
            return self
        self.version = reply["version"]
        self.protocol = reply["protocol"]
        return self

    async def __aexit__(self, *exc) -> None:
        self._writer.close()
        self._reader_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, ConnectionError):
            await self._reader_task

    async def _read_run(self) -> None:
        try:
            async for line in self._reader:
                self._message_take(json.loads(line))
        finally:
            self.closed.set()
            # The daemon went away: every waiting request fails, and every
            # stream ends.
            for future in self._replies.values():
                if not future.done():
                    future.set_exception(ControlError(
                        "the daemon closed the connection"))
            for queue in self._streams.values():
                queue.put_nowait(None)
            if self._all_calls is not None:
                self._all_calls.put_nowait(None)

    def _message_take(self, message: dict) -> None:
        """Pass a reply to the request that waits for the reply, and a
        notification to the stream of the call."""
        if "response_id" in message:
            for future in self._replies.values():
                if not future.done():
                    future.set_exception(_ProtocolOneError(
                        "the daemon speaks protocol 1"))
            return
        if "id" in message:
            future = self._replies.pop(message["id"], None)
            if future is not None and not future.done():
                future.set_result(message)
            return
        method, params = message["method"], message["params"]
        try:
            params_check("events.json", method, params)
        except RequestError as error:
            # An exception here would end the reader, and every call of the
            # connection with the reader, so the one bad event goes.
            LOG.warning("Dropping a %s notification, %s", method, error)
            return
        call_id = params["call_id"]
        if call_id in self._streams:
            self._streams[call_id].put_nowait(
                None if method == "subscription.ended"
                else _event_from(method, params))
        elif self._all_calls is not None:
            match method:
                case "call.deleted":
                    self._all_calls.put_nowait({"call_id": call_id,
                                                "deleted": True})
                case "subscription.ended":
                    pass
                case _:
                    self._all_calls.put_nowait(
                        {"call_id": call_id,
                         "event": _event_from(method, params)})

    async def request(self, method: str, **params) -> dict:
        """Send one request, and return the `result` of the reply.

        An `error` reply raises `ControlError`, and so does a `result` that
        does not match the schema of the method in requests.json.
        """
        request_id = next(self._request_ids)
        future = asyncio.get_running_loop().create_future()
        self._replies[request_id] = future
        self._writer.write(json.dumps({"jsonrpc": "2.0", "id": request_id,
                                       "method": method, "params": params})
                           .encode() + b"\n")
        await self._writer.drain()
        reply = await future
        if "error" in reply:
            raise ControlError(reply["error"]["message"],
                               reply["error"]["code"])
        try:
            result_check(method, reply["result"])
        except RequestError as error:
            raise ControlError(str(error)) from error
        return reply["result"]

    @contextlib.asynccontextmanager
    async def calls_follow(self, types: list[str] | None = None) \
            -> AsyncIterator[AsyncIterator[dict]]:
        """Follow every call, from now on, while the context lasts.

        `async with client.calls_follow(types) as messages:` subscribes
        before the body runs, so a `call.list` request in the body misses no
        call. `messages` yields `{"call_id", "event"}` for each event, in the
        form of the call log, and `{"call_id", "deleted": True}` for each
        deleted call, until the daemon closes the connection. `types` keeps
        only the events of those types. A connection that follows every
        call cannot also follow one call.
        """
        self._all_calls = asyncio.Queue()
        try:
            await self.request("call.subscribe", **(
                {} if types is None
                else {"event": {kind: {} for kind in types}}))
            yield self._all_calls_read()
            if not self._writer.is_closing():
                with contextlib.suppress(ControlError, ConnectionError):
                    await self.request("call.unsubscribe")
        finally:
            self._all_calls = None

    async def _all_calls_read(self) -> AsyncIterator[dict]:
        while (message := await self._all_calls.get()) is not None:
            yield message

    async def subscribe(self, call_id: str, seq_pos: int | None = 0,
                        event: dict | None = None) -> AsyncIterator[dict]:
        """Yield the events of a call, in the form of the call log, from the
        event after `seq_pos`, until the daemon ends the subscription.

        `seq_pos` None yields only the events from now on.

        `event` is the filter of `call.subscribe`. Without `event`, every
        type arrives, `audio.levels` included. Leaving the loop early sends
        `call.unsubscribe`.
        """
        queue: asyncio.Queue = asyncio.Queue()
        # The queue exists before the request goes out, so no event that
        # follows the reply can arrive before the queue.
        self._streams[call_id] = queue
        params = {"call_id": call_id}
        if seq_pos is not None:
            params["seq_pos"] = seq_pos
        if event is not None:
            params["event"] = event
        is_subscribed = False
        try:
            await self.request("call.subscribe", **params)
            is_subscribed = True
            while (message := await queue.get()) is not None:
                yield message
            is_subscribed = False
        finally:
            if is_subscribed and not self._writer.is_closing():
                with contextlib.suppress(ControlError, ConnectionError):
                    await self.request("call.unsubscribe", call_id=call_id)
            self._streams.pop(call_id, None)
