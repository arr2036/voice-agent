# The voice-agent daemon protocol

The voice-agent daemon runs every call. Clients start, follow, guide, and stop calls through the control socket of the daemon, or over TCP. The terminal interface (`voice-agent attach`), the web page, and the Model Context Protocol (MCP) server (`voice-agent mcp`) are clients of the daemon.

The protocol is JSON-RPC 2.0. Two OpenRPC documents, a JSON format that describes JSON-RPC methods, describe every message, field by field:

- [`src/voice_agent/openrpc/requests.json`](../src/voice_agent/openrpc/requests.json) describes the methods that a client calls, with the parameters, the result, and the errors of each method.
- [`src/voice_agent/openrpc/events.json`](../src/voice_agent/openrpc/events.json) describes the notifications that the daemon sends, one method for each type of event.

[protocol-reference.md](protocol-reference.md) renders the two OpenRPC documents: every method, notification, schema, and error code. `rpc.discover` returns `requests.json`, and `events.discover` returns `events.json`.

The daemon checks the parameters of every request against `requests.json`. The terminal interface and the MCP server check every result and every notification against the two OpenRPC documents. This document covers what the two OpenRPC documents cannot say: the terms, the connection, the parties, and how the methods work together.

## Terms

| Term | Meaning |
|---|---|
| line | The audio path between the agent and the other person: a Session Initiation Protocol (SIP) call, the headset of a client, or the simulated caller. The scheme of the `to` parameter of `call.start` selects the line. |
| headset | The microphone and the speaker of the computer that runs a client. The daemon does not open an audio device. |
| audio session | The audio streams that one connection holds for one call. |
| audio frame | 32 milliseconds (ms) of audio. An HTTP/2 DATA frame is not an audio frame. |
| voice | The speech model that turns the text of the agent into speech. |
| stored opener | A short phrase, such as "Sure," or "Hi there,", that the voice renders when the daemon starts, so that a reply that starts with the phrase plays at once. |
| turn model | The model that judges, from the audio of a turn, whether the other person has finished speaking. |
| speech detector | The model that judges, frame by frame, whether the other person speaks. A gate drops speech far quieter than the loudest speech of the call, such as a television behind the other person. |
| music model | The model that scores the last 3 seconds before each pause as music or speech. A window that the music model scores as music puts the call on hold. |
| call log | The log of one call, with one event per line. The daemon writes the call log to `calls/<call_id>/events.jsonl` in `~/Library/Application Support/voice-agent/`. |
| call folder | The folder `~/Library/Application Support/voice-agent/calls/<call_id>/`, which holds the call log and every recording of the call. |
| daemon log | The log of the daemon itself, separate from the call logs. |

## Connection

The daemon listens on a Unix socket:

```
~/Library/Application Support/voice-agent/daemon.sock
```

Because the socket has mode 600, and the directory that holds the socket has mode 700, only the user who runs the daemon can connect.

When the configuration has a `[web]` section, the daemon also listens on a TCP port, with Transport Layer Security (TLS). A client on the TCP port sends the token of the daemon in the header `authorization: Bearer <token>` with each request. Without the token, the daemon returns the status 401. Only a `GET` request for a file of the web page does not need the token. The socket does not need a token.

The daemon uses HTTP/2 on the socket and on the TCP port. The socket uses HTTP/2 without TLS and without an upgrade request (h2c with prior knowledge, RFC 9113, section 3.3). A client sends the same requests on the socket and on the TCP port:

| Request | Content |
|---|---|
| `POST /session` | Opens a session. The `x-session` header of the response names the session. The body of the response starts with an empty line, which a client skips, and then carries every message from the daemon, for as long as the session lasts. |
| `POST /session/<id>/rpc` | The requests of the client, in the body. |
| `GET /session/<id>/audio/<call_id>/other`, `GET /session/<id>/audio/<call_id>/agent` | The two voices of a call, after `audio.open` (see [Hear a call](#hear-a-call)). |
| `POST /session/<id>/microphone/<call_id>/<number>` | The microphone of the client, after `audio.open`. |
| `GET /session/<id>/recording/<call_id>/<seq>` | The recording of one event (see [Play a recording](#play-a-recording)). |

A client can send one `rpc` request, and keep writing to the request until the session ends. A client can also send each message in an `rpc` request of its own. A browser must send each message in a request of its own, because a browser cannot read the response to a request before the browser has sent the whole request. The replies always arrive in the response to `POST /session`.

The daemon returns the status 404 in these cases:

1. The session, the path, or the recording does not exist.
2. The client requests a voice, or sends a microphone, without an audio session on the call.
3. The client requests a voice that the audio session already sends.
4. The client sends a microphone request with a number that the daemon has already passed.

Every message is one JSON object on one line, in UTF-8, ended by a newline. This document pretty-prints the examples for reading. On the stream, each example is a single line.

A session ends when the client drops the response to `POST /session`, or when the connection closes. The end of a session ends every subscription and every audio session of the session. The end of a session does not affect a call, except a call that the session has taken over (see [Take a call over](#take-a-call-over)). One connection can carry several sessions. For example, several tabs of a browser can share one connection, and each tab has a session.

In the sections below, and in the table under 'Terms', 'connection' means a session, not an HTTP/2 connection.

## Messages

A connection carries three kinds of message:

| Kind | Direction | Identified by |
|---|---|---|
| Request | Client to daemon | `id` and `method` |
| Reply | Daemon to client | `id`, with `result` or `error` |
| Notification | Daemon to client | `method`, without `id` |

A request names the parameters of the method in `params`, by name only. Every request carries an integer `id`, and the daemon sends exactly one reply, with the same `id`. A client can send several requests without waiting for the replies, and matches each reply to a request by `id`. A method with nothing to return returns `{}`.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "ping",
  "params": {"client": "user"}
}
```
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {"version": "0.2.0", "protocol": 6, "debug": false}
}
```

The daemon does not reply to a request without an `id`, and does not handle the request. The daemon writes a warning to the daemon log instead. The daemon refuses a batch, a JSON array of requests, with one error.

An error reply carries `code` and `message`. The `code` is one of the codes of [protocol-reference.md](protocol-reference.md#errors), and the `message` names the cause, such as the parameter that failed the check:

```json
{
  "jsonrpc": "2.0",
  "id": 7,
  "error": {"code": -32006, "message": "another client has taken over the call"}
}
```

A notification carries the event in `params`: the `call_id` of the call, `time`, `seq` for a logged event, then the fields of the event. The `method` of a notification is the type of the event:

```json
{
  "jsonrpc": "2.0",
  "method": "line.said",
  "params": {
    "call_id": "20261229T014508Z",
    "time": "2026-12-29T01:45:10.000Z",
    "seq": 3,
    "by": "other",
    "text": "Hello?",
    "audio_path": null
  }
}
```

## Identifiers

| Field | Identifies | Chosen by |
|---|---|---|
| `id` | One request and the reply to the request | The client, as any integer |
| `call_id` | One call | The daemon, at `call.start`. The `call_id` is the Coordinated Universal Time (UTC) start time of the call, for example `20261229T014508Z`, with a suffix such as `-2` when two calls start in the same second. The daemon keeps every file of the call in the call folder `calls/<call_id>/`. |
| `assist_id` | One assist request from the agent | The daemon, numbered from 1 within each call |
| `seq` | One event in the call log of a call | The daemon, numbered from 1 within each call, with no gaps |

## Parties

A client declares the party of the connection in the `client` parameter of `ping`: `user` for the terminal interface and the web page, or `claude` for the MCP server. A connection can send `ping` at any time. A later `ping` must name the same client. `call.start`, `call.assist`, `call.stop`, `call.delete`, `audio.open`, and `audio.close` need a `ping` first, because each of the six methods needs the party. Every other method works without a `ping`.

The `by` field of an event names who did something on the call, from one set of actors:

| `by` | Actor |
|---|---|
| `agent` | The voice agent on the call |
| `other` | The person at the other end of the line |
| `user` | The user, through the terminal interface or the web page |
| `claude` | Claude, through the MCP server |
| `daemon` | The daemon itself, for an event that no other actor caused |

Each event narrows the set to the actors that can cause the event, as `events.json` lists. The daemon sets `by` to the party of the connection on every event that a request from the connection causes.

## Times and units

Every time is an International Organization for Standardization (ISO) 8601 string in UTC, to the millisecond: `2026-12-29T01:45:08.512Z`.

The name of a field or object that holds a quantity contains the unit of the quantity: `resolution_db`, `max_refresh_hz`, `latency_ms`, `played_ms`.

## Compatibility

Because the daemon refuses a request with a parameter that the method does not take, a misspelt parameter fails with error -32602 instead of being ignored.

`ping` returns `protocol`, the version of the messages. When `protocol` is higher than the version of the terminal interface, the terminal interface restarts itself. When `protocol` is lower, the terminal interface asks the user to restart the daemon.

Later versions of the daemon add event types, `code` values, and event fields. Because of those additions, a client must handle three cases:

1. Show an event type that the client does not know in a generic form.
2. Treat a `code` that the client does not know as a generic stop or error.
3. Ignore an event field that the client does not know.

## Methods

[protocol-reference.md](protocol-reference.md#methods) lists the methods, with the parameters, the result, and the errors of each method. The sections below describe how the methods work together.

### Start a call

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "call.start",
  "params": {
    "to": "tel:+15555550134",
    "brief": {
      "goal": "Ask Acme Recovery to stop texting this number.",
      "may_give_out": {"account reference": "AB 1234"},
      "principal_name": "Sam Jones",
      "assist_request_allowed": true
    },
    "audio": {"save": true}
  }
}
```
```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {"call_id": "20261229T014508Z"}
}
```

`private_fact` in the brief names the facts whose values the agent gives out but never sees:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "call.start",
  "params": {
    "to": "tel:+15555550134",
    "brief": {
      "goal": "Ask Acme Insurance for the payment day of the policy.",
      "private_fact": {
        "account PIN": {"source": "keychain"},
        "date of birth": {"source": "text", "value": "1980-02-03"}
      }
    }
  }
}
```

For `source` `keychain`, the daemon reads the macOS keychain item of the service `voice_agent_fact` whose account is the name of the fact. Only the user can send `source` `text`. Because the daemon takes each `value` out of the request before the daemon logs the request, the `brief` in an event never holds a `value`. A `line.said` event can still hold a part of a value that the other person says, such as one digit. The daemon logs the `keys` of a `call.assist` as sent.

The scheme of `to` selects the line:

- `tel:` dials a phone number in the international format (E.164), such as `+15555550134`, through the SIP provider (the SIP trunk).
- `sip:` dials a SIP address.
- `local:` calls the user of a client (see [Answer a local call](#answer-a-local-call)).
- `simulated:` plays a scripted test caller.

Every call starts with `audio.input_mode` `agent` and `audio.output_mode` `agent`.

### Follow a call

After `call.subscribe` with a `call_id`, the daemon sends the events of the call as notifications. With `seq_pos`, the daemon first replays the logged events after `seq_pos`. The result then holds the newest `seq` of the call when the subscription started. Without `seq_pos`, only new events arrive, and the result holds `seq_pos` null.

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "call.subscribe",
  "params": {
    "call_id": "20261229T014508Z",
    "seq_pos": 0,
    "event": {"line.said": {}, "assist.request": {}, "call.stopped": {}}
  }
}
```
```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {"seq_pos": 4}
}
```

`event` is an object keyed by event type, and `{}` selects an event type with the defaults of the event type. Without `event`, every event type arrives, `audio.levels` included. The `audio.levels` event type takes the settings in the value of the `audio.levels` key:

```json
{
  "jsonrpc": "2.0",
  "id": 4,
  "method": "call.subscribe",
  "params": {
    "call_id": "20261229T014508Z",
    "event": {"call.state": {}, "audio.levels": {"resolution_db": 3, "max_refresh_hz": 10}}
  }
}
```

The daemon logs every event except `audio.levels`. Because `audio.levels` events are not logged, `call.get` and a replay never return `audio.levels` events. A client that reads slowly loses `audio.levels` events, and never loses a logged event.

When the call has closed, with the recordings saved, the daemon sends `subscription.ended`:

```json
{
  "jsonrpc": "2.0",
  "method": "subscription.ended",
  "params": {"call_id": "20261229T014508Z", "time": "2026-12-29T01:47:02.311Z"}
}
```

For an ended call, the daemon replays the call log, then sends `subscription.ended`. `call.unsubscribe` ends a subscription early. The daemon sends `subscription.ended` before the result of `call.unsubscribe`, so that no notification of the subscription follows the result. Unsubscribing when no such subscription exists succeeds.

To read a call once, without following the call, send `call.get`. `call.get` returns at once, for a running call or an ended call. With `event` `{}`, the result holds the summary of the call alone.

A client that cannot hold a subscription, such as an MCP client without the events extension, follows a call with `call.wait`. `call.wait` returns the matching logged events after `seq_pos` as soon as at least one exists, when the call ends, or when `timeout_s` passes. The result holds `seq_pos`, the last event that the daemon read, matching or not. Pass that `seq_pos` in the next `call.wait`, so that the daemon does not read the same events again.

Every subscription to a running call, and every `call.wait` on a running call, ends at the latest at the `call.state` event with `ended`. Only the `call.verdict` event follows `ended` in the call log (see [Read the verdict](#read-the-verdict)).

### Read the verdict

The agent on the call chooses the `goal_result` code of `call.stopped`, and so grades its own work. Once the call has closed, the daemon sends the transcript to Claude in one separate request, with the goal, `may_give_out`, the names in `private_fact`, and `principal_name` of the brief. The transcript leaves out the words that the other person never heard. The daemon adds the answer to the call log as a `call.verdict` event. Claude does not see the `goal_result` code, and the verdict can differ from the code.

Claude usually needs a few seconds to judge a call. Because nobody should have to wait for the verdict to see the end of the call, every subscription to the call ends before the verdict. To get the verdict as soon as the verdict exists, send `call.wait` for `call.verdict` after the call has ended:

```json
{
  "jsonrpc": "2.0",
  "id": 8,
  "method": "call.wait",
  "params": {"call_id": "20261229T014508Z", "seq_pos": 12, "event": {"call.verdict": {}}}
}
```
```json
{
  "jsonrpc": "2.0",
  "id": 8,
  "result": {
    "seq_pos": 13,
    "event": [
      {
        "type": "call.verdict",
        "time": "2026-12-29T01:47:06.120Z",
        "seq": 13,
        "outcome": "partly_met",
        "summary": "Acme Recovery will stop the texts, but only from January 14.",
        "fact": [{"description": "reference number", "value": "QX 42"}],
        "next_step": "Check for new texts after January 14."
      }
    ]
  }
}
```

`call.get`, `call.search`, and the replay of an ended call also return the event. On a running call, `call.wait` returns when the call ends, without the verdict. Send the request again to wait for the verdict.

A call gets one of the following results:

- When the other person said something, Claude judges the call. Claude judges a call that the user took over in the same way.
- When the other person did not say a word, the outcome is `nobody_reached`, and the daemon does not send a request to Claude.
- When the daemon stops before the verdict arrives, the request to Claude fails, or Claude declines, the call has no `call.verdict` event. `call.wait` then returns an empty `event` before `timeout_s` passes. The daemon log names the reason, and the daemon does not try again.

### Follow every call

A subscription without a `call_id` follows every call: the new events of each running call, and every event of each call that starts later. When the user deletes a call, the daemon sends `call.deleted`.

To build a list of calls, send `call.subscribe` first, then `call.list`, then apply each event to the `call.list` entry of the call. Because the subscription starts before `call.list`, the client does not miss a call that starts between the two requests. Applying an event that the `call.list` entry already holds does not change the entry.

The notifications of a subscription to every call and of a subscription to one call are the same. Because a client cannot tell the two kinds of subscription apart, a connection follows either every call or single calls, one subscription for each call. To follow every call and a single call at once, use two connections.

### Answer an assist request

When `brief.assist_request_allowed` is true, the agent asks for help with the `assist_request` tool, and the daemon publishes `assist.request`:

```json
{
  "jsonrpc": "2.0",
  "method": "assist.request",
  "params": {
    "call_id": "20261229T014508Z",
    "time": "2026-12-29T01:45:12.000Z",
    "seq": 4,
    "assist_id": 1,
    "mode": "text",
    "reason": "They ask for the callback number.",
    "needed": ["callback number"],
    "timeout_s": null
  }
}
```

`call.assist` with the `assist_id` answers the request. The agent replies to `text` as soon as the other person is not speaking:

```json
{
  "jsonrpc": "2.0",
  "id": 5,
  "method": "call.assist",
  "params": {
    "call_id": "20261229T014508Z",
    "assist_id": 1,
    "text": "Give them the callback number.",
    "brief": {"may_give_out": {"callback number": "555 0134"}}
  }
}
```
```json
{
  "jsonrpc": "2.0",
  "id": 5,
  "result": {"seq": 9}
}
```

The agent can also ask the user to take the call over, with `mode` `take_over`, or to listen in, with `mode` `listen_in`. Neither request changes an audio mode. The agent continues to run the call, and the user decides:

- To accept a take-over, a client of the user sends `call.assist` with the `assist_id` and `audio.output_mode` `user`.
- To decline a take-over, a client sends `call.assist` with the `assist_id` and a `text` that tells the agent to continue.
- To listen in, a client sends `audio.open`. A `listen_in` request does not need an answer.

The agent can limit the time that a request waits. When `timeout_s` is not null, and nobody answers within that many seconds, the daemon publishes `assist.timeout` with the `assist_id`. The daemon then tells the agent that nobody answered, and the agent continues without the answer. An answer after the time limit fails with error -32011.

An assist request takes one answer. `call.assist` with `assist_id` null guides the agent unprompted. The daemon records each `call.assist` as an `assist.action` event.

### Hear a call

`audio.open` starts an audio session, and returns the path and the rate of three streams. Only a client with the party `user` can start an audio session.

```json
{
  "jsonrpc": "2.0",
  "id": 6,
  "method": "audio.open",
  "params": {"call_id": "20261229T014508Z"}
}
```
```json
{
  "jsonrpc": "2.0",
  "id": 6,
  "result": {
    "other": {"path": "/audio/20261229T014508Z/other", "rate": 16000},
    "agent": {"path": "/audio/20261229T014508Z/agent", "rate": 24000},
    "microphone": {"path": "/microphone/20261229T014508Z", "rate": 16000}
  }
}
```

Add each path to the end of the path of the session, as in `/session/<id>/audio/20261229T014508Z/other`. The client then opens the streams:

1. Open `other` and `agent` with `GET`. The daemon starts to send audio when both streams are open.
2. Send the microphone with `POST`, if the user can talk. Add a number to the path. The number starts at 0 and counts up with each request. The daemon plays the requests in the order of the numbers. When a number is missing and more than 8 later requests wait, the daemon skips the missing number. A client can send the whole microphone in request 0, or a short piece in each request. The client can start the microphone at any time during the audio session. While the user only listens, the client does not need to send the microphone.

The daemon drops microphone audio while more than 0.4 seconds of earlier microphone audio waits to play. Without the limit, the audio that arrives together after a pause of the network would delay every later word of the user. A client must send the microphone at the speed of the recording.

Each stream holds signed 16-bit little-endian samples of one channel (pulse-code modulation, PCM), without a header. Because an HTTP/2 DATA frame can end in the middle of a sample, a client must join the bytes before the client reads the samples.

`other` and `agent` cover the same time. For every 2 samples of `other`, the daemon sends 3 samples of `agent`, and sends silence for a voice that is silent. A client mixes the two voices by position, without timestamps. The client also sets the gain, and buffers the audio against uneven arrival.

When a client falls more than 0.5 seconds behind, the daemon drops audio from both streams together. Any number of clients can hear one call.

`audio.close` ends the audio session of the connection. The daemon sets `audio.input_mode` to `agent+user` when the first client starts an audio session, and back to `agent` when the last audio session ends. `call.assist` with `audio.input_mode` `agent` ends every audio session of the call, for every client.

While a client does not hear the call, `audio.levels` events are enough to draw level meters.

### Take a call over

To take a call over, a client with the party `user` sends `call.assist` with `audio.output_mode` `user`:

1. The daemon mutes the agent in the middle of the sentence. A `line.interrupted` event records how much of the sentence the other person heard.
2. The daemon publishes an `audio.modify` event, and tells the agent about the take-over.
3. The other person hears the `microphone` stream of the connection that sent the request.

The take-over does not wait for an audio session, and does not end when the audio session ends. A user whose headset fails has still stopped the agent, and can press keys or hand the call back.

The take-over belongs to the connection. One connection at a time can hold a take-over, and the daemon refuses a second connection with error -32006. To hand the call back, any client sends `call.assist` with `audio.output_mode` `agent`. The agent then replies as soon as the other person is not speaking. When the connection that holds the take-over closes, for any reason, the daemon ends the call with the code `client.lost`, because the other person would not hear anybody.

During a take-over, the daemon transcribes the `microphone` stream, and publishes each turn of the user as a `line.said` event with `by` set to `user`. The user needs headphones, or a client that mutes the microphone while the speaker plays. Otherwise the microphone records the voice of the other person from the speaker, and the other person hears an echo.

Claude cannot take a call over. `call.assist` from Claude with `audio.output_mode` `user` does not change a mode. The `assist.action` event tells the clients of the user about the request, and the user decides.

### Pause the agent

`call.assist` with `audio.output_mode` `none` pauses the agent, once the sentence that plays has finished. Because the agent finishes the sentence, the other person does not hear half a sentence and then silence. `audio.output_mode` `agent` resumes the agent.

### The audio modes

`audio.input_mode` and `audio.output_mode` show who is on the call:

| Modes | Meaning |
|---|---|
| `agent` / `agent` | The agent runs the call alone. |
| `agent+user` / `agent` | The user listens in. The agent continues to run the call. |
| `agent` / `user`, or `agent+user` / `user` | The user has taken over. The other person hears only the user. The agent hears the call and stays silent. |
| `agent` / `none`, or `agent+user` / `none` | A client has paused the agent. Nobody speaks to the other person. |

While `audio.output_mode` is not `agent`, the daemon does not start a reply. The daemon still transcribes each turn of the other person and publishes the turn as a `line.said` event. The daemon also passes the turn to the agent, so that the agent has the whole conversation when a client sets `audio.output_mode` back to `agent`. The `call.state` value shows what the agent listens to: `listening.paused` while `audio.output_mode` is `none`, and `listening.user` while the user has taken over.

### Answer a local call

On a `local:` call, the user of a client is the other person:

1. The call rings until a client sends `audio.open`. The first client to send `audio.open` answers the call.
2. The call starts when the client that answered the call sends the first request of the microphone.
3. For each audio frame that arrives on the `microphone` stream, the daemon sends the client the audio frame of the agent for the same time. A client must send audio without a pause, and must send silence for a muted microphone.
4. The call ends with `call.hung_up` when the audio session of the client ends.

The call ends with `call.no_answer` when no client answers within 60 seconds.

### Play a recording

While `audio.save` is true, the daemon records each `line.said` event. `GET /recording/<call_id>/<seq>` returns the recording of the event with that `seq`, as a file in the Free Lossless Audio Codec (FLAC). The daemon returns the status 404 until the recording exists. The recording of a turn exists shortly after the event. The recording of agent speech exists once the speech of the event has played. `audio_path` in an event is a path on the computer that runs the daemon. A client uses `audio_path` only to see that the event has a recording.

### Search the transcripts

`call.search` finds the lines of the running and the ended calls that hold every word of `text`. The summary, each fact, and the next step of a verdict count as lines:

```json
{
  "jsonrpc": "2.0",
  "id": 6,
  "method": "call.search",
  "params": {"text": "callback number", "limit": 20}
}
```
```json
{
  "jsonrpc": "2.0",
  "id": 6,
  "result": {
    "match": [
      {
        "call_id": "20261229T014508Z",
        "seq": 4,
        "type": "assist.request",
        "by": null,
        "text": "They ask for the callback number.",
        "highlight": [[17, 25], [26, 32]]
      }
    ],
    "more": false
  }
}
```

The newest call comes first. `seq` names the event that holds the text, so a client can open the transcript at the line. `highlight` holds the start and the end of each part of `text` that matches.

The daemon keeps the index in memory only. Because each search adds the new events first, a search also finds the words that a party has just said.

### End and delete a call

`call.stop` ends a call at once, and returns the `seq` of the `call.stopped` event. `call.stop` on a SIP call that still rings cancels the call. Stopping an ended call succeeds, and returns the `seq` of the `call.stopped` event in the call log.

The daemon ends a call that is stuck. A line that stays silent for 75 seconds after the answer, or for 10 minutes later in the call, ends with `call.silent`. Hold music is not silence. A call that lasts 2 hours ends with `call.too_long`, and the agent gets one minute before that to say goodbye. While the user has taken the call over, no limit ends the call.

`call.delete` deletes the call folder of an ended call, with the call log and every recording. Only the user can delete a call. Claude can read every call log, and cannot delete a call. Deleting a call that does not exist succeeds.

## Events

[protocol-reference.md](protocol-reference.md#notifications) lists every event, with the fields of each event. In the call log, each event has `type`, the method of the notification, in place of `call_id`. `subscription.ended` and `call.deleted` are notifications of a subscription, not events of a call, and the daemon does not log them.

## The tools of the agent

The agent on a call has up to five tools. The tools are Claude tool schemas that the daemon passes to Claude, separate from the OpenRPC documents.

| Tool | Input | Effect |
|---|---|---|
| `call_end` | `code` (`goal_result.completed`, `goal_result.not_completed`, or `goal_result.voicemail`), and `reason` | Ends the call, with a `call.stopped` event that has `by` set to `agent`. |
| `keys_press` | `keys`, and `reason` | Presses `keys` on the phone keypad after the words of the same reply have played. The daemon publishes a `line.keys` event with `by` set to `agent`. |
| `fact_send` | `name`, and `by` (`voice` or `keys`) | Gives out a private fact. With `voice`, the daemon says the value after the words of the same reply, and publishes a `line.said` event with the name of the fact in square brackets. With `keys`, the daemon enters the value on the keypad, and publishes a `line.keys` event with `keys` null and the name in `fact`. The agent has the tool only when the brief has a `private_fact`. |
| `silence` | `reason` | Says nothing for the turn. The agent calls `silence` for a recording, an automated menu, or hold music. The daemon does not publish an event. |
| `assist_request` | `mode` (`text`, `listen_in`, or `take_over`), `reason`, `needed`, and `timeout_s` (seconds, or null for no limit) | Asks the user for help. The daemon publishes an `assist.request` event. The agent has the tool only when `brief.assist_request_allowed` is true. |

The call is in a menu while the last reply of the agent called `keys_press`, `silence`, or `fact_send` with `keys`, or while the call is on hold. In a menu, a reply that makes one of these calls does not say any words, because an automated menu takes any words as an answer.
