"""SIP signalling for one outbound call through a SIP trunk.

The module holds three layers:

1. `SipMessage` parses and writes one SIP request or response.
2. `SipConnection` keeps one TCP connection to the proxy of the trunk. One
   reader task frames each message by `Content-Length`, hands each response
   to the transaction that sent the request, and hands each request from the
   proxy to the dialog that the request belongs to. Nothing blocks and
   nothing polls.
3. `SipCall` places one call: INVITE with digest authentication, ACK, and
   BYE or CANCEL to end the call, and answers a BYE from the other side.

The RTP media of the call lives in `rtp.py`. A `SipCall` only carries the
session description that sets the media up.
"""

import asyncio
import hashlib
import re
import secrets
from dataclasses import dataclass, field

_CRLF = "\r\n"

# Final responses that end an outbound call before the call connects, and
# the `call.stopped` code of each. Any other failure is `call.dropped`. A
# 487 answers our CANCEL of a ringing call, so the client that sent
# `call.stop` ended the call.
FAILURE_CODES = {404: "call.bad_number", 484: "call.bad_number",
                 410: "call.bad_number", 408: "call.no_answer",
                 480: "call.no_answer", 486: "call.busy", 600: "call.busy",
                 603: "call.rejected", 403: "call.rejected",
                 487: "client.requested"}


class SipError(Exception):
    """A call that failed. `code` is the `stop` code of the failure."""

    def __init__(self, code: str, reason: str) -> None:
        self.code = code
        super().__init__(reason)


@dataclass
class SipMessage:
    """One SIP request or response.

    `start` is the first line, such as "INVITE sip:a@b SIP/2.0" or
    "SIP/2.0 200 OK". `headers` keeps the order and the names as sent.
    """

    start: str
    headers: list[tuple[str, str]] = field(default_factory=list)
    body: bytes = b""

    @classmethod
    def parse(cls, head: bytes, body: bytes) -> "SipMessage":
        """Return the message whose header section is `head`, without the
        blank line that ends the section."""
        lines = head.decode("utf-8", "replace").split(_CRLF)
        headers = []
        for line in lines[1:]:
            if line[:1] in (" ", "\t") and headers:
                # A line that starts with white space continues the header
                # before the line.
                name, value = headers[-1]
                headers[-1] = (name, value + " " + line.strip())
            elif ":" in line:
                name, _, value = line.partition(":")
                headers.append((name.strip(), value.strip()))
        return cls(lines[0], headers, body)

    def to_bytes(self) -> bytes:
        """Return the message as sent, with a correct `Content-Length`."""
        headers = [(name, value) for name, value in self.headers
                   if name.lower() not in ("content-length", "l")]
        headers.append(("Content-Length", str(len(self.body))))
        lines = [self.start] + [f"{name}: {value}" for name, value in headers]
        return (_CRLF.join(lines) + _CRLF + _CRLF).encode() + self.body

    def header(self, name: str) -> str | None:
        """Return the first value of a header, or None. Names compare
        without case, and the compact form of a name counts too."""
        names = {name.lower(), _COMPACT.get(name.lower(), "")}
        for header_name, value in self.headers:
            if header_name.lower() in names:
                return value
        return None

    def header_all(self, name: str) -> list[str]:
        """Return every value of a header, in order."""
        names = {name.lower(), _COMPACT.get(name.lower(), "")}
        return [value for header_name, value in self.headers
                if header_name.lower() in names]

    @property
    def is_response(self) -> bool:
        """Whether the message is a response."""
        return self.start.startswith("SIP/2.0 ")

    @property
    def status(self) -> int:
        """The status code of a response."""
        return int(self.start.split(" ", 2)[1])

    @property
    def method(self) -> str:
        """The method of a request, or the method that the CSeq of a
        response names."""
        if self.is_response:
            return self.header("CSeq").split()[1]
        return self.start.split(" ", 1)[0]

    @property
    def transaction_key(self) -> tuple[str, str, str]:
        """The Via branch, the Call-ID, and the CSeq method, which match a
        response to the request that the response answers."""
        via = self.header("Via") or ""
        branch = re.search(r";branch=([^;,\s]+)", via)
        method = (self.header("CSeq") or " ").split()[-1]
        # A CANCEL shares the branch of the INVITE, so the method keeps the
        # two transactions apart.
        return (branch.group(1) if branch else "",
                self.header("Call-ID") or "", method)


# The compact forms of header names that RFC 3261 section 7.3.3 defines.
_COMPACT = {"call-id": "i", "contact": "m", "content-length": "l",
            "content-type": "c", "from": "f", "to": "t", "via": "v"}


def digest_response(challenge: str, method: str, uri: str,
                    account: "SipAccount", cnonce: str | None = None) -> str:
    """Return the Authorization value that answers a digest challenge.

    `challenge` is the value of a WWW-Authenticate or Proxy-Authenticate
    header. The answer uses MD5, with `qop=auth` when the challenge offers
    `auth`, as RFC 2617 describes.
    """
    # Worked example: Digest realm="sip.example.com", nonce="abc", qop="auth"
    # params: realm: sip.example.com, nonce: abc, qop: auth
    params = {name: quoted or bare for name, quoted, bare in
              re.findall(r'(\w+)=(?:"([^"]*)"|([^,\s]+))', challenge)}
    realm, nonce = params.get("realm", ""), params.get("nonce", "")
    username = account.username
    ha1 = _md5(f"{username}:{realm}:{account.password}")
    ha2 = _md5(f"{method}:{uri}")
    fields = [f'username="{username}"', f'realm="{realm}"',
              f'nonce="{nonce}"', f'uri="{uri}"', "algorithm=MD5"]
    if "auth" in params.get("qop", "").split(","):
        cnonce = cnonce or secrets.token_hex(8)
        response = _md5(f"{ha1}:{nonce}:00000001:{cnonce}:auth:{ha2}")
        fields += [f'cnonce="{cnonce}"', "qop=auth", "nc=00000001"]
    else:
        response = _md5(f"{ha1}:{nonce}:{ha2}")
    fields.insert(4, f'response="{response}"')
    if "opaque" in params:
        fields.append(f'opaque="{params["opaque"]}"')
    return "Digest " + ", ".join(fields)


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _token() -> str:
    return secrets.token_hex(8)


class SipConnection:
    """One TCP connection to the proxy of a SIP trunk.

    `request()` sends a request and returns a queue that receives every
    response to the request. `on_request` receives each request that the
    proxy sends, such as a BYE from the other side.
    """

    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port

        self._reader: asyncio.StreamReader = None
        self._writer: asyncio.StreamWriter = None
        self._reader_task: asyncio.Task = None
        self._transactions: dict[tuple, asyncio.Queue] = {}
        self.on_request = None
        self.local_address: tuple[str, int] = None
        self.closed = asyncio.Event()

    async def __aenter__(self) -> "SipConnection":
        self._reader, self._writer = await asyncio.open_connection(
            self._host, self._port)
        self.local_address = self._writer.get_extra_info("sockname")[:2]
        self._reader_task = asyncio.create_task(self._read_run())
        return self

    async def __aexit__(self, *exc) -> None:
        self._reader_task.cancel()
        self._writer.close()

    async def _read_run(self) -> None:
        try:
            while True:
                # Keep-alive CRLFs from the proxy come between messages.
                head = await self._reader.readuntil(b"\r\n\r\n")
                head = head.lstrip(b"\r\n")[:-4]
                if not head:
                    continue
                message = SipMessage.parse(head, b"")
                length = int(message.header("Content-Length") or 0)
                if length:
                    message.body = await self._reader.readexactly(length)
                self._dispatch(message)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self.closed.set()

    def _dispatch(self, message: SipMessage) -> None:
        if message.is_response:
            queue = self._transactions.get(message.transaction_key)
            if queue is not None:
                queue.put_nowait(message)
        elif self.on_request is not None:
            self.on_request(message)

    def send(self, message: SipMessage) -> None:
        """Send a message without waiting for a response."""
        self._writer.write(message.to_bytes())

    def request(self, message: SipMessage) -> asyncio.Queue:
        """Send a request, and return the queue of the responses to it."""
        queue = asyncio.Queue()
        self._transactions[message.transaction_key] = queue
        self.send(message)
        return queue

    def transaction_end(self, message: SipMessage) -> None:
        """Forget the transaction of a request."""
        self._transactions.pop(message.transaction_key, None)


@dataclass(frozen=True)
class SipAccount:
    """The trunk account that places calls."""

    proxy: str
    port: int
    domain: str
    username: str
    password: str


class SipCall:
    """One outbound call, from INVITE to BYE.

    `invite()` returns once the other side answers, with the session
    description of the answer, or raises `SipError` with the `stop` code of
    the failure. `hung_up` is set when the other side sends BYE.
    """

    def __init__(self, connection: SipConnection, account: SipAccount,
                 target: str) -> None:
        self._connection = connection
        self._account = account
        self._target = target

        self._call_id = f"{_token()}@voice-agent"
        self._local_tag = _token()
        self._remote_tag: str | None = None
        self._remote_target = target
        self._route: list[str] = []
        self._cseq = 0
        self._invite: SipMessage | None = None
        self.hung_up = asyncio.Event()
        self.is_ringing = asyncio.Event()
        connection.on_request = self._request_handle

    def _request_create(self, method: str, uri: str,
                        headers: list[tuple[str, str]] | None = None,
                        body: bytes = b"") -> SipMessage:
        host, port = self._connection.local_address
        account = self._account
        if method != "ACK":
            self._cseq += 1
        to = f"<{self._target}>" + (f";tag={self._remote_tag}"
                                    if self._remote_tag else "")
        message = SipMessage(f"{method} {uri} SIP/2.0", [
            ("Via", f"SIP/2.0/TCP {host}:{port};rport;"
                    f"branch=z9hG4bK{_token()}"),
            ("Max-Forwards", "70"),
            ("From", f"<sip:{account.username}@{account.domain}>"
                     f";tag={self._local_tag}"),
            ("To", to),
            ("Call-ID", self._call_id),
            ("CSeq", f"{self._cseq} {method}"),
            ("Contact", f"<sip:{account.username}@{host}:{port}"
                        ";transport=tcp>"),
            ("User-Agent", "voice-agent"),
            *[("Route", route) for route in self._route],
            *(headers or [])], body)
        return message

    async def invite(self, sdp: bytes, ring_timeout_s: float) -> bytes:
        """Place the call, and return the session description of the
        answer."""
        headers = [("Content-Type", "application/sdp"),
                   ("Allow", "INVITE, ACK, CANCEL, BYE, OPTIONS")]
        self._invite = self._request_create("INVITE", self._target, headers,
                                            sdp)
        has_authenticated = False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + ring_timeout_s
        while True:
            responses = self._connection.request(self._invite)
            try:
                response = await self._final_wait(responses, deadline)
            except TimeoutError as error:
                await self.cancel()
                raise SipError("call.no_answer", "nobody answered") from error
            finally:
                self._connection.transaction_end(self._invite)
            if response.status in (401, 407) and not has_authenticated:
                self._error_ack(response)
                has_authenticated = True
                self._invite = self._authenticate(response, headers, sdp)
                continue
            if response.status >= 300:
                self._error_ack(response)
                raise SipError(FAILURE_CODES.get(response.status,
                                                 "call.dropped"),
                               f"SIP {response.start[8:]}")
            self._answer_take(response)
            return response.body

    async def _final_wait(self, responses: asyncio.Queue,
                          deadline: float) -> SipMessage:
        loop = asyncio.get_running_loop()
        while True:
            response = await asyncio.wait_for(responses.get(),
                                              max(deadline - loop.time(), 0))
            if response.status >= 200:
                return response
            if response.status in (180, 183):
                self.is_ringing.set()

    def _authenticate(self, response: SipMessage,
                      headers: list[tuple[str, str]],
                      sdp: bytes) -> SipMessage:
        is_proxy = response.status == 407
        challenge = response.header("Proxy-Authenticate" if is_proxy
                                    else "WWW-Authenticate") or ""
        authorization = digest_response(challenge, "INVITE", self._target,
                                        self._account)
        return self._request_create(
            "INVITE", self._target,
            headers + [("Proxy-Authorization" if is_proxy
                        else "Authorization", authorization)], sdp)

    def _error_ack(self, response: SipMessage) -> None:
        # The ACK of a failure belongs to the INVITE transaction: the same
        # branch and CSeq number, with the To tag of the response.
        invite = self._invite
        to = response.header("To")
        ack = SipMessage(f"ACK {self._target} SIP/2.0", [
            ("Via", invite.header("Via")), ("Max-Forwards", "70"),
            ("From", invite.header("From")), ("To", to),
            ("Call-ID", self._call_id),
            ("CSeq", f"{invite.header('CSeq').split()[0]} ACK")])
        self._connection.send(ack)

    def _answer_take(self, response: SipMessage) -> None:
        to = response.header("To") or ""
        tag = re.search(r";tag=([^;\s]+)", to)
        self._remote_tag = tag.group(1) if tag else None
        contact = re.search(r"<([^>]+)>", response.header("Contact") or "")
        if contact:
            self._remote_target = contact.group(1)
        # The route set is the Record-Route of the answer, in reverse.
        self._route = list(reversed(response.header_all("Record-Route")))
        # An ACK keeps the CSeq number of the INVITE.
        self._connection.send(self._request_create("ACK",
                                                   self._remote_target))

    async def cancel(self) -> None:
        """Cancel the INVITE of a call that nobody has answered yet."""
        invite = self._invite
        cancel = SipMessage(f"CANCEL {self._target} SIP/2.0", [
            ("Via", invite.header("Via")), ("Max-Forwards", "70"),
            ("From", invite.header("From")), ("To", invite.header("To")),
            ("Call-ID", self._call_id),
            ("CSeq", f"{invite.header('CSeq').split()[0]} CANCEL")])
        self._connection.request(cancel)

    def bye(self) -> None:
        """End an answered call."""
        self._connection.send(self._request_create("BYE",
                                                   self._remote_target))

    def _request_handle(self, request: SipMessage) -> None:
        # Every request from the proxy gets a response, or the proxy
        # retransmits the request.
        response = SipMessage("SIP/2.0 200 OK", [
            (name, value) for name, value in request.headers
            if name.lower() in ("via", "from", "to", "call-id", "cseq",
                                "v", "f", "t", "i")])
        if request.method == "BYE" \
                and request.header("Call-ID") == self._call_id:
            self.hung_up.set()
        elif request.method not in ("OPTIONS", "BYE", "ACK"):
            response.start = "SIP/2.0 501 Not Implemented"
        if request.method != "ACK":
            self._connection.send(response)
