# The voice-agent daemon protocol

The voice-agent daemon runs every call. Clients start, follow, guide, and stop calls through the control socket of the daemon. The terminal interface (`voice-agent attach`) and the Model Context Protocol (MCP) server (`voice-agent mcp`) are both clients of the daemon.

The protocol is JSON-RPC 2.0. Two OpenRPC documents, a JSON format that describes JSON-RPC methods, describe every message, field by field:

- [`src/voice_agent/openrpc/requests.json`](../src/voice_agent/openrpc/requests.json) describes the methods that a client calls, with the parameters, the result, and the errors of each method.
- [`src/voice_agent/openrpc/events.json`](../src/voice_agent/openrpc/events.json) describes the notifications that the daemon sends, one method for each type of event.

[protocol-reference.md](protocol-reference.md) renders the two OpenRPC documents: every method, notification, schema, and error code. `rpc.discover` returns `requests.json`, and `events.discover` returns `events.json`.

The daemon checks the parameters of every request against `requests.json`. The terminal interface and the MCP server check every result and every notification against the two OpenRPC documents. This document covers what the two OpenRPC documents cannot say: the terms, the connection, the parties, and how the methods work together.

## Terms

| Term | Meaning |
|---|---|
| line | The audio path between the agent and the other person: a Session Initiation Protocol (SIP) call, the local audio, or the simulated caller. The scheme of the `to` parameter of `call.start` selects the line. |
| local audio | The microphone and the speaker of the computer that runs the daemon. |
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

The daemon speaks HTTP/2 on the socket, without TLS and without an upgrade request (h2c with prior knowledge, RFC 9113, section 3.3). The client opens one stream with `POST /rpc`, and keeps the stream open for as long as the client stays connected. The client writes its messages in the body of the request, and the daemon writes its messages in the body of the response. Any other path returns the status 404.

Every message is one JSON object on one line, in UTF-8, ended by a newline. This document pretty-prints the examples for reading. On the stream, each example is a single line.

Closing the connection ends every subscription that the connection holds. Closing the connection does not affect any call.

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
  "result": {"version": "0.2.0", "protocol": 3}
}
```

The daemon does not reply to a request without an `id`, and does not handle the request. The daemon writes a warning to the daemon log instead. The daemon refuses a batch, a JSON array of requests, with one error.

An error reply carries `code` and `message`. The `code` is one of the codes of [protocol-reference.md](protocol-reference.md#errors), and the `message` names the cause, such as the parameter that failed the check:

```json
{
  "jsonrpc": "2.0",
  "id": 7,
  "error": {"code": -32006, "message": "the local audio is in use by call 20261229T013708Z"}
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

A client declares the party of the connection in the `client` parameter of `ping`: `user` for the terminal interface, or `claude` for the MCP server. A connection can send `ping` at any time. A later `ping` must name the same client. `call.start`, `call.assist`, `call.stop`, and `call.delete` need a `ping` first, because each of the four methods needs the party. Every other method works without a `ping`.

The `by` field of an event names who did something on the call, from one set of actors:

| `by` | Actor |
|---|---|
| `agent` | The voice agent on the call |
| `other` | The person at the other end of the line |
| `user` | The user, through the terminal interface |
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

The scheme of `to` selects the line:

- `tel:` dials a phone number in the international format (E.164), such as `+15555550134`, through the SIP provider (the SIP trunk).
- `sip:` dials a SIP address.
- `local:` uses the local audio.
- `simulated:` plays a scripted test caller.

Because the user is the other person on a `local:` call, `audio.input_mode` must be `agent`. Every call starts with `audio.output_mode` `agent`.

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
    "needed": ["callback number"]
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

An assist request takes one answer. `call.assist` with `assist_id` null guides the agent unprompted. The daemon records each `call.assist` as an `assist.action` event.

### Change the audio modes

`audio.input_mode` and `audio.output_mode` route the audio of the call:

| Modes | Use |
|---|---|
| `agent` / `agent` | The agent runs the call alone. |
| `agent+user` / `agent` | The user listens in. The agent continues to run the call. |
| `agent+user` / `user` | The user takes over. The other person hears only the user. The agent hears the call and stays silent. |
| `agent` / `none`, or `agent+user` / `none` | A client has paused the call. Nobody speaks to the other person. |

A mode change takes effect in four steps:

1. When a change moves the output from the agent to `none` or `user`, the daemon waits until the agent finishes the sentence that is playing. Because of the wait, the other person does not hear half a sentence and then another voice. The daemon applies any other change at once.
2. The daemon switches the audio.
3. The daemon publishes an `audio.modify` event.
4. The daemon tells the agent about the new modes in an instruction from the daemon.

While `audio.output_mode` is not `agent`, the daemon does not start a reply. The daemon still transcribes each turn of the other person and publishes the turn as a `line.said` event. The daemon also passes the turn to the agent, so that the agent has the whole conversation when a client sets `audio.output_mode` back to `agent`. The `call.state` value shows what the agent listens to: `listening.paused` while `audio.output_mode` is `none`, and `listening.user` while the user has taken over.

During a take-over, the daemon also transcribes the local microphone, and publishes each turn of the user as a `line.said` event with `by` set to `user`. Use headphones during a take-over. Without headphones, the local microphone records the voice of the other person from the local speaker, and the daemon sends the recorded voice back to the other person.

When `audio.output_mode` is `agent` again, the agent replies as soon as the other person is not speaking, without waiting for a turn of the other person.

The local audio serves one call at a time. A mode that includes `user` needs the local audio, and a `local:` call holds the local audio whatever the modes are. `audio.input_device`, `audio.output_device`, and `audio.separate_streams` cannot change during a call.

### End and delete a call

`call.stop` ends a call at once, and returns the `seq` of the `call.stopped` event. `call.stop` on a SIP call that still rings cancels the call. Stopping an ended call succeeds, and returns the `seq` of the `call.stopped` event in the call log.

`call.delete` deletes the call folder of an ended call, with the call log and every recording. Only the user can delete a call. Claude can read every call log, and cannot delete a call. Deleting a call that does not exist succeeds.

## Events

[protocol-reference.md](protocol-reference.md#notifications) lists every event, with the fields of each event. In the call log, each event has `type`, the method of the notification, in place of `call_id`. `subscription.ended` and `call.deleted` are notifications of a subscription, not events of a call, and the daemon does not log them.

## The tools of the agent

The agent on a call has four tools. The tools are Claude tool schemas that the daemon passes to Claude, separate from the OpenRPC documents.

| Tool | Input | Effect |
|---|---|---|
| `call_end` | `code` (`goal_result.completed`, `goal_result.not_completed`, or `goal_result.voicemail`), and `reason` | Ends the call, with a `call.stopped` event that has `by` set to `agent`. |
| `keys_press` | `keys`, and `reason` | Presses `keys` on the phone keypad after the words of the same reply have played. The daemon publishes a `line.keys` event with `by` set to `agent`. |
| `silence` | `reason` | Says nothing for the turn. The agent calls `silence` for a recording, an automated menu, or hold music. The daemon does not publish an event. |
| `assist_request` | `mode` (`text`, `listen_in`, or `take_over`), `reason`, and `needed` | Asks the user for help. The daemon publishes an `assist.request` event. The agent has the tool only when `brief.assist_request_allowed` is true. |

The call is in a menu while the last reply of the agent called `keys_press` or `silence`, or while the call is on hold. In a menu, a reply that calls `keys_press` or `silence` does not say any words, because an automated menu takes any words as an answer.
