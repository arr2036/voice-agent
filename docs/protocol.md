# The voice-agent daemon protocol

The voice-agent daemon runs every call. Clients start, follow, guide, and stop calls through the control socket of the daemon. The terminal interface (`voice-agent attach`) and the Model Context Protocol (MCP) server (`voice-agent mcp`) are both clients of the daemon. Each of the two clients uses every command in the protocol.

## Terms

| Term | Meaning |
|---|---|
| line | The audio path between the agent and the other person: a Session Initiation Protocol (SIP) call, the local audio, or the simulated caller. The scheme of `to` selects the line. |
| local audio | The microphone and the speaker of the computer that runs the daemon. |
| voice | The speech model that turns the text of the agent into speech. |
| stored opener | A short phrase, such as "Sure," or "Hi there,", that the voice renders when the daemon starts, so that a reply that starts with the phrase plays at once. |
| turn model | The model that judges, from the audio of a turn, whether the other person has finished speaking. |
| speech detector | The model that judges, frame by frame, whether the other person speaks. A gate drops speech far quieter than the loudest speech of the call, such as a television behind the other person. |
| call log | The log of one call, with one event per line. The daemon writes the call log to `calls/<call_id>/events.jsonl`. |
| call folder | The folder `calls/<call_id>/`, which holds the call log and every recording of the call. |
| daemon log | The log of the daemon itself, separate from the call logs. |

## Connection

The daemon listens on a Unix socket:

```
~/Library/Application Support/voice-agent/daemon.sock
```

Because the socket has mode 600, and the directory that holds the socket has mode 700, only the user who runs the daemon can connect.

Every message is one JSON object on one line, in UTF-8, ended by a newline. This document pretty-prints the examples for reading. On the socket, each example is a single line.

The first message on a connection must be `ping`. Closing the connection ends every subscription that the connection holds. Closing the connection does not affect any call.

## Messages

A connection carries three kinds of message:

| Kind | Direction | Identified by |
|---|---|---|
| Request | Client to daemon | `request_id` and `command` |
| Reply | Daemon to client | `response_id` and `response` |
| Stream message | Daemon to client | `call_id`, then `event` or `end` |

The daemon sends exactly one reply to every request. Every request carries a `request_id`. The `response_id` of the reply equals the `request_id` of the request. A client can send several requests without waiting for the replies. The client then matches each reply to a request by `response_id`.

A reply's `response` is `ok` or `error`. An error reply also carries `error`, which states the cause as text:

```json
{
  "response_id": 10,
  "response": "error",
  "error": "the local audio is in use by call 20261229T013708Z"
}
```

Every command can return these errors:

| `error` | `response_id` | Cause |
|---|---|---|
| `the request is not JSON` | `null` | The line does not parse as JSON. |
| `the request is not a JSON object` | `null` | The line is JSON, but not an object. |
| `request_id is required` | `null` | The request has no `request_id`. |
| `request_id must be an integer` | `null` | `request_id` is not an integer. |
| `ping must be the first command` | the `request_id` | Another command arrived before the first `ping`. |
| `unknown command "<name>"` | the `request_id` | `command` is missing, or names no command. |
| `unknown field "<name>"` | the `request_id` | The request has a field that the command does not take. |
| `the daemon failed, see the daemon log` | the `request_id` | The daemon failed while handling the request. |

The daemon sends stream messages on a connection that sent `subscribe`. Because a stream message does not reply to any one request, a stream message does not carry a `response_id`.

## Identifiers

| Field | Identifies | Chosen by |
|---|---|---|
| `request_id` | One request and the reply to the request | The client, as any integer |
| `response_id` | The request that a reply answers | The daemon, copied from `request_id` |
| `call_id` | One call | The daemon, at `start`. The `call_id` is the Coordinated Universal Time (UTC) start time of the call, for example `20261229T014508Z`. The daemon keeps every file of the call in the call folder `calls/<call_id>/`. |
| `assist_id` | One assist request from the agent | The daemon, numbered from 1 within each call |
| `seq` | One event in the call log of a call | The daemon, numbered from 1 within each call, with no gaps |

## Parties

The `by` field of an event always names one of five parties:

| `by` | Party |
|---|---|
| `agent` | The voice agent on the call |
| `other` | The person at the other end of the line |
| `user` | The user, through the terminal interface |
| `claude` | Claude, through the MCP server |
| `daemon` | The daemon itself, for an event that no other party caused |

A client declares the party of the connection in the `client` field of `ping`. The daemon sets `by` to the declared party on every event that a command from the connection causes.

## Times and units

Every time is an ISO 8601 string in UTC, to the millisecond: `2026-12-29T01:45:08.512Z`.

The name of a field or object that holds a quantity contains the unit of the quantity: `timeout_s`, `resolution_db`, `max_refresh_hz`, `latency_ms`.

## Compatibility

When a request holds a field that the daemon does not know, the daemon rejects the request with `unknown field "<name>"`. Because the daemon rejects an unknown field, the daemon does not ignore a misspelt field.

Later versions of the daemon add event types, `code` values, and event fields. Because of those additions, a client must handle three cases:

1. Show an event type that the client does not know in a generic form.
2. Treat a `code` that the client does not know as a generic stop or error.
3. Ignore an event field that the client does not know.

## Commands

| Command | Purpose |
|---|---|
| [`ping`](#ping) | Declare the party of the connection, and check that the daemon answers |
| [`start`](#start) | Start a call |
| [`list`](#list) | List the running calls and the recent calls |
| [`subscribe`](#subscribe) | Stream the events of a call |
| [`unsubscribe`](#unsubscribe) | End a subscription |
| [`wait_for_event`](#wait_for_event) | Wait for events of chosen types |
| [`assist`](#assist) | Guide the agent, add to the brief, change the audio modes, or turn `debug` on or off |
| [`stop`](#stop) | End a call |
| [`delete`](#delete) | Delete an ended call: the call folder, with the call log and every recording |

### ping

A `ping` request declares the party of the connection. `ping` must be the first command on a connection. A client can send `ping` again at any time to check that the daemon answers.

```json
{
  "request_id": 1,
  "command": "ping",
  "client": "user"
}
```
```json
{
  "response_id": 1,
  "response": "ok",
  "version": "0.2.0",
  "protocol": 1
}
```

| Request field | Type | Meaning |
|---|---|---|
| `client` | string | `user` (the terminal interface) or `claude` (the MCP server). Required. |

| Reply field | Type | Meaning |
|---|---|---|
| `version` | string | The version of the daemon. A client that needs a newer daemon can report that the daemon is too old, instead of failing on an `unknown field` error. |
| `protocol` | integer | The version of the messages that the daemon sends and takes. The daemon raises `protocol` when a message changes so that a client one version behind would misread the message. A daemon that sends no `protocol` speaks protocol 0. `voice-agent attach` restarts itself when the daemon speaks a newer protocol than `attach`, and waits for a restart of the daemon when the daemon speaks an older protocol. |

| `error` | Cause |
|---|---|
| `client is required` | The request has no `client`. |
| `unknown client "<name>"` | `client` is not `user` or `claude`. |
| `client is already "<name>"` | A later `ping` names a different party from the first `ping`. |

### start

A `start` request starts a call. The reply holds the `call_id` of the call.

```json
{
  "request_id": 2,
  "command": "start",
  "to": "tel:+18005550100",
  "brief": {
    "goal": "Ask them to stop texting this number",
    "may_give_out": {
      "the number that gets the texts": "555 0134",
      "reason": "the number belongs to someone else"
    },
    "principal_name": null,
    "agent_request_user_assist": true
  },
  "audio": {
    "input_device": null,
    "output_device": null,
    "separate_streams": false,
    "mute_while_speaking": false,
    "input_mode": "agent",
    "output_mode": "agent",
    "save": false,
    "headset_gain_db": 0
  },
  "debug": false
}
```
```json
{
  "response_id": 2,
  "response": "ok",
  "call_id": "20261229T014508Z"
}
```

| Request field | Type | Meaning |
|---|---|---|
| `to` | string | Who to call, as a Uniform Resource Identifier (URI). Required. The scheme of the URI selects the line. The table after the request fields lists the schemes. |
| `brief.goal` | string | What the agent calls to achieve. Required. |
| `brief.may_give_out` | object | Facts that the agent may tell the other person. Write each key as a description of the value, because the agent learns what each fact is from the key. The agent keeps private every fact that `may_give_out` does not list. Default: empty. |
| `brief.principal_name` | string or null | The name of the person that the agent calls for. Null keeps the name private. Default: null. |
| `brief.agent_request_user_assist` | boolean | When true, the daemon gives the agent the `user_assist_request` tool. The agent uses the tool to ask the user for help, or to add the user to the call. Default: false. |
| `audio.input_device` | string or null | Part of the name of the local microphone, for example `Razer`. Null selects the system default. |
| `audio.output_device` | string or null | Part of the name of the local speaker. Null selects the system default. |
| `audio.separate_streams` | boolean | When true, the daemon opens the microphone and the speaker as two separate audio streams. Separate audio streams keep the speaker at full quality. Do not set `separate_streams` with a Bluetooth headset. A Bluetooth headset switches to the call profile of the headset when a program opens the microphone. With two streams, the switch happens while the speaker plays, and the switch garbles the sound. Default: false. |
| `audio.mute_while_speaking` | boolean | When true, the agent stops listening while the agent speaks. Set `mute_while_speaking` when the microphone records the sound from the speaker, for example when the user does not wear headphones. Default: false. |
| `audio.input_mode` | string | Who hears the other person: `agent`, `user`, or `agent+user`. Default: `agent`. |
| `audio.output_mode` | string | Whose voice the other person hears: `agent`, `user`, `agent+user`, or `none`. Default: `agent`. |
| `audio.headset_gain_db` | number | The gain, in decibels, on the voice of the other person in the headset of the user, from -20 to 30. The gain applies while the user listens in or has taken over. The gain changes only what the user hears. The agent, the meters, and the recordings receive the audio of the line unchanged. A limiter keeps a loud burst of the voice of the other person below the loudest level that the audio output can play, at every gain. Default: 0. |
| `audio.save` | boolean | When true, the daemon saves a recording of each `said` event (see `audio_path` in [said](#said)), and saves each side of the whole call as a Free Lossless Audio Codec (FLAC) file in the call folder, for example `calls/<call_id>/agent.flac`. Default: false. |
| `debug` | boolean | When true, the daemon publishes and logs the diagnostic events `speech` and `debug`. Default: false. |

Every field of `brief` and `audio` is optional, except `brief.goal`. A request can also leave out the whole `audio` object.

| `to` scheme | Line |
|---|---|
| `tel:` | A phone number in international (E.164) form, dialled through the SIP trunk, for example `tel:+18005550100`. |
| `sip:` | A SIP address, for example `sip:alice@example.com`. |
| `local:` | The local audio, which is the microphone and the speaker of the computer that runs the daemon. The user is the other person. |
| `simulated:` | A scripted test caller. |

The configuration of the daemon holds the settings of the SIP trunk: the registrar, the credentials, and the number that the daemon calls from.

The audio fields `input_device`, `output_device`, `separate_streams`, and `mute_while_speaking` configure the local audio. The daemon uses the four fields on a `local:` call, and on any call where `input_mode` or `output_mode` includes `user`.

The daemon refuses two combinations in a `start` request:

1. `local:` with an `input_mode` other than `agent`, because on a `local:` call the user is already the other person.
2. An `output_mode` of `user` or `none`, because the agent must open the conversation.

| `error` | Cause |
|---|---|
| `unknown scheme "<scheme>", choose one of: tel, sip, local, simulated` | `to` has a scheme that the daemon does not know. The daemon does not offer `sips:`, because the SIP trunk does not offer TLS. |
| `SIP is not configured, add a [sip] section to ~/.config/voice-agent/config.ini` | `to` is a `tel:` or `sip:` URI, and the configuration of the daemon has no SIP trunk. |
| `audio.output_mode agent+user is not supported yet` | The request sets `output_mode` to `agent+user`. The line takes one voice at a time, and the daemon cannot mix two voices. |
| `no input device matches "<name>", choose one of: ...` | `audio.input_device` does not match any device. `audio.output_device` produces the same error, with "output" in place of "input". |
| `the local audio is in use by call <call_id>` | The call needs the local audio, and another call holds the local audio. |
| `<field> is required` | `to` or `brief.goal` is missing or empty. |
| `unknown field "<name>"` | The request holds a field that the daemon does not know. |

### list

A `list` request returns the running calls and the recent calls, so that a client can choose a call to follow.

```json
{
  "request_id": 3,
  "command": "list",
  "include_ended": true,
  "limit": 20,
  "before": "20261229T020000Z"
}
```
```json
{
  "response_id": 3,
  "response": "ok",
  "call": [
    {
      "call_id": "20261229T014508Z",
      "to": "tel:+18005550100",
      "state": "speaking",
      "start_time": "2026-12-29T01:45:08.000Z",
      "end_time": null,
      "goal": "Ask them to stop texting this number",
      "audio": {
        "input_mode": "agent",
        "output_mode": "agent"
      },
      "assist_open": [
        {
          "assist_id": 3,
          "mode": "text",
          "reason": "They need a callback number to remove the number",
          "needed": ["callback number"]
        }
      ],
      "last_said": {
        "by": "agent",
        "text": "One moment, let me check that for you."
      }
    }
  ],
  "more": true,
  "total": 85
}
```

| Request field | Type | Meaning |
|---|---|---|
| `include_ended` | boolean | When true, the reply also lists ended calls. The daemon reads the ended calls from the call logs. Default: true. |
| `limit` | integer | The largest number of calls in the reply. Running calls count towards the limit. Default: 20. |
| `before` | string | A call ID, usually the ID of the oldest call that the client already shows. When the request sets `before`, the reply holds only the ended calls older than the call that `before` names. Without `before`, the reply starts with the running calls and the newest ended calls. |

| Reply field | Type | Meaning |
|---|---|---|
| `call` | array | One entry for each call, as the table below describes. |
| `more` | boolean | True when calls older than the call in the last entry exist. To get the next page of older calls, send `list` again with `before` set to the `call_id` of the last entry. |
| `total` | integer | When `include_ended` is true, `total` counts every running call and every ended call. When `include_ended` is false, `total` counts only the running calls. |

| Field of each `call` entry | Type | Meaning |
|---|---|---|
| `call_id` | string | The ID of the call. |
| `to` | string or null | The URI from `start`. Null when the call log has no `call` event. |
| `state` | string | `listening`, `speaking`, or `ended`. |
| `start_time` | string | When the call started. |
| `end_time` | string or null | When the call ended, or null while the call runs. |
| `goal` | string or null | `brief.goal` from `start`. Null when the call log has no `call` event. |
| `audio.input_mode`, `audio.output_mode` | string | The audio modes in force. A client reads the modes to find which call holds the local audio. |
| `assist_open` | array | The assist requests that have no answer yet, each with `assist_id`, `mode`, `reason`, and `needed`. Empty for an ended call. |
| `last_said.by` | string | `agent`, `user`, or `other`. |
| `last_said.text` | string or null | The text of the latest `said` event of the call. Null before any party speaks. |

The reply to a `list` request without `before` (the first page) lists the running calls before the ended calls. The reply lists each group newest first. The reply to a `list` request with `before` lists only ended calls, because the first page already listed every running call. Because a call ID holds the start time of the call, `before` stays correct while calls start and the user deletes calls. A count of calls to skip would not stay correct while calls start and the user deletes calls.

The daemon skips a call log that the daemon cannot read, so that one damaged call log does not fail the whole `list` request. The daemon names each skipped call log in the daemon log.

| `error` | Cause |
|---|---|
| `limit must be at least 1` | `limit` is 0 or negative. |
| `before must be a call ID` | `before` does not have the form of a call ID, such as `20261229T014508Z`. |
| `unknown field "<name>"` | The request holds a field that the daemon does not know. |

### subscribe

A `subscribe` request with a `call_id` starts a subscription to the events of one call. The daemon first sends the logged events after `seq_pos`, then sends each new event. A `subscribe` request without a `call_id` starts a subscription to the events of every call (see [Follow every call](#follow-every-call)).

```json
{
  "request_id": 4,
  "command": "subscribe",
  "call_id": "20261229T014508Z",
  "seq_pos": 0,
  "levels": {
    "resolution_db": 1.0,
    "max_refresh_hz": 20
  }
}
```
```json
{
  "response_id": 4,
  "response": "ok",
  "seq_pos": 61
}
```

The daemon then sends one stream message for each event:

```json
{
  "call_id": "20261229T014508Z",
  "event": {
    "type": "said",
    "time": "2026-12-29T01:45:24.512Z",
    "seq": 14,
    "by": "other",
    "text": "Hello, Acme Recovery, this is Denise speaking."
  }
}
```

The last stream message of a subscription is:

```json
{
  "call_id": "20261229T014508Z",
  "end": true
}
```

| Request field | Type | Meaning |
|---|---|---|
| `call_id` | string | The call to follow. Without `call_id`, the subscription follows every call. |
| `seq_pos` | integer | The `seq` that the client has read up to. The daemon sends the events with a higher `seq`, then each new event. A client that reconnects passes the highest `seq` that the client received before the connection closed. Default: 0. |
| `levels` | object or null | Asks the daemon to send `levels` events. When `levels` is null or absent, the daemon does not send `levels` events. |
| `levels.resolution_db` | number | The smallest change in `from_line` or `to_line`, in decibels (dB), that makes the daemon send a `levels` event. Default: 1.0. |
| `levels.max_refresh_hz` | number | The largest number of `levels` events that the daemon sends in one second. Default: 20. |
| `event` | array of strings | The event types to send, as values of the `type` field of an event. The daemon does not send an event of any other type. Without `event`, the daemon sends every event. |

| Reply field | Type | Meaning |
|---|---|---|
| `seq_pos` | integer | The `seq` of the newest event of the call when the subscription started. The replay of the call log ends with the event whose `seq` equals the returned `seq_pos`. |

| Stream message | Meaning |
|---|---|
| `{"call_id", "event"}` | One event. Logged events arrive in `seq` order, with no gaps. |
| `{"call_id", "end": true}` | The daemon does not send any more events on the subscription. The daemon sends `end` when the call ends, or when the client sends `unsubscribe`. |

A connection holds at most one subscription to each call. Subscriptions on different connections are independent, and each subscription receives every event.

For an ended call, the daemon replays the call log after `seq_pos`, then sends `end`. `levels` has no effect on an ended call.

The daemon sends a `levels` event on a subscription only when both of the following conditions hold:

1. `is_speech` changed, or `from_line` or `to_line` changed by at least `resolution_db` since the previous `levels` event to the subscriber.
2. At least `1 / max_refresh_hz` seconds passed since the previous `levels` event to the subscriber. When a change arrives before the interval has passed, the daemon holds the change until the interval ends. The `levels` event then carries the peak levels of the whole interval.

When both `from_line` and `to_line` fall below -60 dB, the daemon sends one `levels` event with the low values, so that a level meter in the client does not stay at the last loud reading. The daemon then does not send another `levels` event until the levels change.

When a client reads the connection more slowly than the daemon sends stream messages, the daemon drops `levels` events instead of queueing the events. The daemon never drops a logged event.

| `error` | Cause |
|---|---|
| `unknown call "<call_id>"` | Neither a running call nor a call log has the `call_id`. |
| `seq_pos must be 0 or more` | `seq_pos` is negative. |
| `already subscribed to call "<call_id>" on this connection` | The connection already holds a subscription to the call. To start again from another `seq`, send `unsubscribe` before the new `subscribe`. |
| `levels.resolution_db must be between 0.1 and 60` | `levels.resolution_db` is outside the range. |
| `unknown event type "<type>"` | A name in `event` is not an event type. |
| `this connection follows every call, and follows one call only on another connection` | The request has a `call_id`, and the connection already follows every call. Send the request on another connection. |
| `levels.max_refresh_hz must be between 1 and 31` | `levels.max_refresh_hz` is outside the range. Because one frame of audio lasts 32 ms, the daemon measures the levels about 31 times in one second. |

#### Follow every call

A `subscribe` request without a `call_id` starts a subscription to the events of every call that runs when the daemon receives the request, and of every call that starts later. A client that shows a list of calls uses the subscription to keep the list up to date without sending `list` again.

```json
{
  "request_id": 3,
  "command": "subscribe",
  "event": ["call", "state", "said", "audio", "assist_request", "assist"]
}
```
```json
{
  "response_id": 3,
  "response": "ok"
}
```

The daemon then sends the same stream messages as for one call:

1. For a call that runs when the daemon receives the request, the daemon sends each event that the daemon publishes after the daemon receives the request.
2. For a call that starts later, the daemon sends every event of the call, starting with the `call` event.
3. When a call ends, the daemon sends the `end` stream message of the call.
4. When the user deletes a call, the daemon sends `{"call_id": "<call_id>", "deleted": true}`. A client that shows a list of calls then removes the call from the list.

To build a list of calls, send the `subscribe` request first, then a `list` request, then apply each event to the `list` entry of the call. Because the subscription starts before the `list` request, the client does not miss a call that starts between the two requests. The `list` reply can already hold an event that arrives on the subscription. Applying the event to the `list` entry again does not change the entry.

The stream messages of a subscription to every call and of a subscription to one call are the same. Because of that, a connection follows either every call or single calls, never both. Use one connection to follow every call, and another connection to follow one call.

Because `seq_pos` and `levels` apply to one call, a request with `seq_pos` or `levels` needs a `call_id`.

| `error` | Cause |
|---|---|
| `already subscribed to every call on this connection` | The request has no `call_id`, and the connection already follows every call. |
| `this connection follows single calls, and follows every call only on another connection` | The request has no `call_id`, and the connection holds a subscription to one call. |
| `seq_pos and levels need a call_id` | The request has `seq_pos` or `levels`, and no `call_id`. |

### unsubscribe

An `unsubscribe` request with a `call_id` ends the subscription of the connection to one call. An `unsubscribe` request without a `call_id` ends the subscription of the connection to every call. The daemon sends the `end` stream message of each running call before the reply.

```json
{
  "request_id": 5,
  "command": "unsubscribe",
  "call_id": "20261229T014508Z"
}
```
```json
{
  "response_id": 5,
  "response": "ok"
}
```

Because the daemon sends the `end` stream message before the reply, the client does not receive any event from the call after the reply.

| `error` | Cause |
|---|---|
| `not subscribed to call "<call_id>"` | The connection has no subscription to the call. |
| `not subscribed to every call` | The request has no `call_id`, and the connection does not follow every call. |

### wait_for_event

A `wait_for_event` request returns the events of one call after `seq_pos`. When no event after `seq_pos` matches the `event` list, the daemon holds the reply until a matching event exists or the time limit passes. Because one MCP tool call returns one result, the MCP server uses `wait_for_event`, one bounded wait for each tool call, instead of `subscribe`.

```json
{
  "request_id": 6,
  "command": "wait_for_event",
  "call_id": "20261229T014508Z",
  "seq_pos": 61,
  "timeout_s": 60,
  "event": ["assist_request", "stop"]
}
```
```json
{
  "response_id": 6,
  "response": "ok",
  "seq_pos": 64,
  "event": [
    {
      "type": "assist_request",
      "time": "2026-12-29T01:46:41.950Z",
      "seq": 64,
      "assist_id": 3,
      "mode": "text",
      "reason": "They need a callback number to remove the number",
      "needed": ["callback number"]
    }
  ]
}
```

| Request field | Type | Meaning |
|---|---|---|
| `call_id` | string | The call to wait on. Required. |
| `seq_pos` | integer | The highest `seq` that the client has received. The daemon returns events with a higher `seq`. Required. |
| `timeout_s` | number | The longest wait, in seconds. With 0, the daemon replies at once. Default: 60. |
| `event` | array or null | The event types to wait for. Null matches every event type. Default: null. |

| Reply field | Type | Meaning |
|---|---|---|
| `seq_pos` | integer | The `seq` that the daemon scanned to, whether or not an event matched. Pass the returned `seq_pos` as `seq_pos` in the next request, so that the daemon does not scan the skipped events again. |
| `event` | array | The matching events, oldest first. Empty when the time limit passed before any event matched. A passed time limit is not an error. |

In a request, `event` lists event types. In a reply, `event` holds the events themselves.

`wait_for_event` on an ended call returns at once, with any matching events after `seq_pos`. `levels` events never appear in a reply, because the daemon does not log `levels` events.

| `error` | Cause |
|---|---|
| `unknown call "<call_id>"` | Neither a running call nor a call log has the `call_id`. |
| `seq_pos must be 0 or more` | `seq_pos` is negative. |
| `timeout_s must be between 0 and 300` | `timeout_s` is outside the range. |
| `unknown event type "<type>"` | A name in `event` is not an event type. |

### assist

An `assist` request guides the agent, adds to the brief, changes the audio modes, or turns `debug` on or off. An `assist` request either answers an `assist_request` event from the agent, or arrives unprompted.

```json
{
  "request_id": 7,
  "command": "assist",
  "call_id": "20261229T014508Z",
  "assist_id": 3,
  "text": "There is no account holder: the number isn't ours.",
  "brief": {
    "may_give_out": {
      "callback number": "555 0134"
    }
  },
  "audio": {
    "input_mode": "agent+user",
    "output_mode": "user"
  }
}
```
```json
{
  "response_id": 7,
  "response": "ok",
  "seq": 66
}
```

| Request field | Type | Meaning |
|---|---|---|
| `call_id` | string | The ID of the call. Required. |
| `assist_id` | integer or null | The `assist_id` of the `assist_request` event that the `assist` request answers. Null for an unprompted `assist`. Default: null. When `assist_id` and `text` are both set, the agent replies to `text` as soon as the other person is not speaking, without waiting for a turn of the other person. |
| `text` | string | Guidance for the agent. The other person never hears the guidance. |
| `brief` | object | A partial update of the brief from `start`, with the same field names. |
| `audio` | object | A partial update of the audio settings from `start`, with the same field names. |
| `debug` | boolean | Turns the diagnostic events on or off. |
| `keys` | string | Keys that the daemon presses on the phone keypad on behalf of the agent, such as `1` for an automated menu. `keys` holds 1 to 32 keys, each a digit, `*`, `#`, or a letter from `A` to `D`. |

An `assist` request must hold at least one of `text`, `brief`, `audio`, `debug`, or `keys`.

| Reply field | Type | Meaning |
|---|---|---|
| `seq` | integer | The `seq` of the `assist` event that records the command. |

The following table lists what an `assist` does to each field from `start` during a call:

| Field | During a call |
|---|---|
| `brief.goal` | Replaces the goal. The daemon tells the agent that the goal changed. |
| `brief.may_give_out` | Merges into the facts: a new key adds a fact, an existing key replaces the fact, and a key set to null withdraws the fact. |
| `brief.principal_name` | Replaces the name. After the change, null keeps the name private. Null does not withdraw a name that the agent already said. |
| `brief.agent_request_user_assist` | Gives or withdraws the `user_assist_request` tool. |
| `audio.input_mode`, `audio.output_mode` | Change the modes. See [audio mode changes](#audio-mode-changes). |
| `audio.mute_while_speaking` | Takes effect on the next frame of audio. |
| `audio.headset_gain_db` | Takes effect at once, even in an `assist` that also changes a mode. The daemon publishes an `audio` event at once, unless a change of mode still waits. The `audio` event of the change of mode then holds the new gain. |
| `audio.save` | Starts or stops saving when the daemon applies the change. |
| `debug` | Takes effect at once. When an `assist` turns `debug` on, the daemon publishes one `speech` event with the current state of the speech detector. |
| `audio.input_device`, `audio.output_device`, `audio.separate_streams` | Cannot change, because a change would make the daemon reopen the local audio during the call. |

The daemon sends `text`, and any change to `brief`, to the agent as one system message. The daemon sends a change of the audio modes to the agent as a separate system message. The daemon writes the separate system message from the new modes.

| `error` | Cause |
|---|---|
| `unknown call "<call_id>"` | No running call has the ID. |
| `call "<call_id>" has ended` | The call exists only as a log. |
| `unknown assist "<assist_id>"` | The call has no `assist_request` with the ID. |
| `assist needs text, brief, audio, debug, or keys` | The request does not hold any of the five fields. |
| `keys must be 1 to 32 of 0123456789*#ABCD` | `keys` is empty, holds more than 32 keys, or holds a character outside `0123456789*#ABCD`. |
| `<field> cannot change during a call` | The request changes `audio.input_device`, `audio.output_device`, or `audio.separate_streams`. |
| `the local audio is in use by call <call_id>` | The new modes need the local audio, and another call holds the local audio. |

#### Audio mode changes

`input_mode` and `output_mode` route the audio of the call:

| Modes | Use |
|---|---|
| `agent` / `agent` | The agent runs the call alone. |
| `agent+user` / `agent` | The user listens in. The agent continues to run the call. |
| `agent+user` / `user` | The user takes over. The other person hears only the user. The agent hears the call and stays silent. |
| `agent+user` / `none`, or `agent` / `none` | A client has paused the call. Nobody speaks to the other person. |

A mode change takes effect in two steps:

1. When a change moves the output from the agent to `none` or `user`, the daemon waits until the agent finishes the sentence that is playing. Because of the wait, the other person does not hear half a sentence and then another voice. The daemon applies any other change at once.
2. The daemon switches the audio, publishes an `audio` event, and tells the agent about the new modes in an instruction from the daemon. The agent reads the instruction with the next reply of the agent.

While `output_mode` does not include `agent`, the daemon does not start a reply, whatever Claude would return. The instruction about the new modes explains the silence to the agent. The daemon enforces the silence. The daemon still transcribes each turn of the other person, publishes the turn as a `said` event, and passes the turn to the agent, so that the agent has the transcript of each turn when `output_mode` includes `agent` again.

During a take-over, the daemon also transcribes the local microphone, publishes each turn of the user as a `said` event with `by` set to `user`, and passes each turn to the agent. The user needs headphones. Without headphones, the local microphone records the voice of the other person from the local speaker, and the daemon sends the recorded voice back to the other person.

When `output_mode` includes `agent` again, the agent replies as soon as the other person is not speaking, without waiting for a turn of the other person.

The local audio serves one call at a time. A mode that includes `user` needs the local audio, and a `local:` call holds the local audio whatever the modes are.

### stop

A `stop` request ends a call.

```json
{
  "request_id": 8,
  "command": "stop",
  "call_id": "20261229T014508Z",
  "reason": "they agreed to remove the number"
}
```
```json
{
  "response_id": 8,
  "response": "ok",
  "seq": 71
}
```

| Request field | Type | Meaning |
|---|---|---|
| `call_id` | string | The ID of the call. Required. |
| `reason` | string | Why the call ended, for the log and for the clients that follow the call. Default: empty. |

| Reply field | Type | Meaning |
|---|---|---|
| `seq` | integer | The `seq` of the `stop` event that records the end of the call. |

`stop` takes effect in three steps:

1. The daemon stops the agent at once. Because a stop must not wait for a sentence to finish, the daemon cuts off any reply that is playing.
2. The daemon closes the line. On a SIP call, the daemon sends a SIP BYE request to close the line.
3. The daemon saves the recordings if `audio.save` is true, closes the log, and sends `end` to every subscription to the call.

The daemon sends the reply after the daemon logs the `stop` event. The `end` stream message marks the moment that the daemon has fully closed the call.

| `error` | Cause |
|---|---|
| `unknown call "<call_id>"` | Neither a running call nor a call log has the `call_id`. |
| `call "<call_id>" has already ended` | The call exists only as a log. |

### delete

A `delete` request deletes the call folder of an ended call. The call folder holds the call log and every recording of the call. Only the user can delete a call. Claude can read every call log and recording, and cannot delete a call log or a recording.

```json
{
  "request_id": 9,
  "command": "delete",
  "call_id": "20261229T014508Z"
}
```
```json
{
  "response_id": 9,
  "response": "ok",
  "path": "/Users/me/Library/Application Support/voice-agent/calls/20261229T014508Z"
}
```

| Request field | Type | Meaning |
|---|---|---|
| `call_id` | string | The ended call to delete. Required. |

| Reply field | Type | Meaning |
|---|---|---|
| `path` | string | The call folder that the daemon deleted. |

The daemon deletes a call in two steps:

1. The daemon renames the call folder to a name that starts with `.deleting-`. Because the rename happens in one step, `list` and `subscribe` stop showing the call at once. No request sees a call with only some of the files deleted.
2. The daemon deletes the renamed folder, and then sends the reply.

The daemon never follows a symbolic link while the daemon deletes a call. A daemon that stops between the two steps deletes every `.deleting-` folder when the daemon next starts.

| `error` | Cause |
|---|---|
| `only the user can delete a call` | The connection declared the party `claude` in `ping`. |
| `call "<call_id>" is running, stop the call first` | The call has not ended. |
| `unknown call "<call_id>"` | No call folder has the `call_id`. |

## Events

Every event has `type` and `time`. Every logged event also has `seq`:

| Field | Type | Meaning |
|---|---|---|
| `type` | string | What happened. |
| `time` | string | When the event happened. |
| `seq` | integer | The position of the event in the log of the call. `levels` events have no `seq`. |

The fields of an event nest in the same way as the fields of the command that caused the event. For example, the `brief` and `audio` objects of `start` and `assist` appear as the same objects in the `call` and `assist` events.

| `type` | Published when |
|---|---|
| [`call`](#call) | The call starts. Always the first event. |
| [`state`](#state) | The agent starts or stops speaking, or the call ends. |
| [`said`](#said) | A party says something. |
| [`keys`](#keys) | A party presses keys on the phone keypad. |
| [`interrupt`](#interrupt) | The other person cuts the agent off. |
| [`latency`](#latency) | A reply starts to play, or a reply that says nothing ends. |
| [`hold`](#hold) | The other side starts or stops playing hold music. |
| [`assist_request`](#assist_request) | The agent asks for help. |
| [`assist`](#assist-event) | An `assist` command arrives. |
| [`audio`](#audio) | The audio modes or the headset gain change. |
| [`stop`](#stop-event) | The call ends. |
| [`error`](#error) | Something fails without ending the call. |
| [`levels`](#levels) | The levels change, for a subscriber that asked for `levels`. The daemon does not log `levels` events. |
| [`speech`](#speech) | The speech detector switches between speech and quiet. Only with `debug`. |
| [`debug`](#debug) | The daemon records a diagnostic detail. Only with `debug`. |

### call

The `call` event records the settings that the call started with. The `call` event is always the first event of a call, with `seq` 1.

```json
{
  "type": "call",
  "time": "2026-12-29T01:45:08.000Z",
  "seq": 1,
  "by": "claude",
  "to": "tel:+18005550100",
  "brief": {
    "goal": "Ask them to stop texting this number",
    "may_give_out": {
      "the number that gets the texts": "555 0134",
      "reason": "the number belongs to someone else"
    },
    "principal_name": null,
    "agent_request_user_assist": true
  },
  "audio": {
    "input_device": null,
    "output_device": null,
    "separate_streams": false,
    "mute_while_speaking": false,
    "input_mode": "agent",
    "output_mode": "agent",
    "save": false,
    "headset_gain_db": 0
  },
  "debug": false
}
```

| Field | Type | Meaning |
|---|---|---|
| `by` | string | The party that started the call: `user` or `claude`. |
| `to` | string | The URI from `start`. |
| `brief` | object | The whole brief from `start`, with every default filled in. |
| `audio` | object | All the audio settings from `start`, with every default filled in. |
| `debug` | boolean | The `debug` setting from `start`. |

Because the daemon fills in every default, the `call` event records the settings that the call ran with, even if a later version of the daemon changes a default. The daemon never changes the `call` event. Each later `assist` event records a change to the settings.

### state

The `state` event records whether the agent listens or speaks, and when the call ends.

```json
{
  "type": "state",
  "time": "2026-12-29T01:45:21.340Z",
  "seq": 9,
  "state": "speaking"
}
```

| `state` | Meaning |
|---|---|
| `ringing` | A SIP call rings, and nobody has answered yet. The first state of a SIP call. |
| `listening` | The agent waits for the other person to finish a turn. The first state of a call that does not ring. |
| `speaking` | The agent plays a reply. |
| `ended` | The call is over. Always the last event, after the `stop` event. |

While the call is paused, or while the user has taken over, the agent is in the `listening` state. The latest `audio` event shows the modes that keep the agent silent.

### said

The `said` event records something that a party said.

```json
{
  "type": "said",
  "time": "2026-12-29T01:45:25.633Z",
  "seq": 16,
  "by": "agent",
  "text": "Hi Denise,",
  "audio_path": "/Users/me/Library/Application Support/voice-agent/calls/20261229T014508Z/16.flac"
}
```

| Field | Type | Meaning |
|---|---|---|
| `by` | string | `other`, `agent`, or `user`. |
| `text` | string | What the party said. |
| `audio_path` | string or null | The path of the FLAC file that holds the recording of what the party said. The daemon names the file `calls/<call_id>/<seq>.flac`, as in the example above. Null while `audio.save` is false. |

| `by` | Granularity | Source of `text` |
|---|---|---|
| `other` | One turn, published when the turn ends | Speech recognition of the audio from the line |
| `agent` | One piece, a sentence or a clause, published when the piece starts to play | The text that the agent sent to the voice. |
| `user` | One turn | Speech recognition of the local microphone, during a take-over only |

The file at `audio_path` holds:

| `by` | Audio | When the file exists |
|---|---|---|
| `other` | The audio of the turn that speech recognition received, at 16 kHz | Shortly after the event, once the daemon has written the file |
| `agent` | The piece as the voice rendered the piece, at 24 kHz, ending where the other person interrupted the piece | Once the piece has finished playing, or once the other person has interrupted the piece. Because the daemon publishes the event when the piece starts to play, the file follows the event by about the length of the piece. |
| `user` | The turn from the local microphone, at 16 kHz | Shortly after the event, once the daemon has written the file |

### keys

The `keys` event records keys that a party pressed on the phone keypad. The agent presses keys with the `press_keys` tool, and a client presses keys with an `assist` request.

```json
{
  "type": "keys",
  "time": "2026-12-29T17:03:58.120Z",
  "seq": 41,
  "by": "agent",
  "keys": "1"
}
```

| Field | Type | Meaning |
|---|---|---|
| `by` | string | Who pressed the keys: `agent` for the `press_keys` tool, or `user` or `claude` for the client that sent the `assist` request. |
| `keys` | string | The keys, in order. |

The daemon sends each key as a Real-time Transport Protocol (RTP) event, as RFC 4733 defines, when both of these conditions hold:

1. The call is a SIP call, and the Session Description Protocol (SDP) answer of the other side offers `telephone-event/8000`.
2. The `[sip]` section of `~/.config/voice-agent/config.ini` does not set `keys_as_tones` to `true`.

In every other case, including every `local:` and `simulated:` call, the daemon plays the tones of the keys in the audio.

The agent presses keys only after the words of the same reply have played, so that a key never cuts a sentence short.

### interrupt

The `interrupt` event records that the other person interrupted the agent.

```json
{
  "type": "interrupt",
  "time": "2026-12-29T01:45:41.287Z",
  "seq": 23,
  "said_seq": 21,
  "played_ms": 1180
}
```

| Field | Type | Meaning |
|---|---|---|
| `said_seq` | integer | The `seq` of the `said` event of the piece that the interruption cut off. |
| `played_ms` | integer | How much of the piece played before the interruption, in milliseconds. |

### latency

The `latency` event records how long the agent took to reply, step by step. The daemon publishes one `latency` event for each reply to a turn of the other person, as soon as the reply plays and the voice has rendered the first audio of the reply. The voice renders each stored opener when the daemon starts, not during the reply. For a reply made only of stored openers, such as "Sure,", the daemon publishes the event when the reply ends. A reply that only presses keys, or stays silent, also publishes the event when the reply ends. A reply that answers no turn, such as the reply to an `assist` answer, has no `latency` event.

```json
{
  "type": "latency",
  "time": "2026-12-29T01:45:26.102Z",
  "seq": 17,
  "said_seq": 16,
  "turn_probability": 0.92,
  "latency_ms": {
    "first_sound": 1104,
    "turn": 34,
    "transcribe": 125,
    "wait": 0,
    "claude": 732,
    "speech": 198
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `said_seq` | integer or null | The `seq` of the first `said` event of the reply. Null for a reply that said nothing. |
| `turn_probability` | number | How likely the turn model judged the turn to be finished, from 0 to 1. The reply to a turn of 0.5 or more plays after 600 ms of silence, to a turn from 0.1 to 0.5 after 1200 ms, and to a turn below 0.1 after 2000 ms. The reply to a turn whose transcript ends with a question mark plays after 600 ms, whatever the probability. |
| `latency_ms.first_sound` | integer or null | From the end of the other person's speech to the first sound of the reply. The other person hears the `first_sound` delay. |
| `latency_ms.turn` | integer or null | The time that the turn model took to decide whether the other person finished the turn. |
| `latency_ms.transcribe` | integer or null | The time that speech recognition took on the turn of the other person. |
| `latency_ms.wait` | integer or null | The time that the ready reply waited for the daemon to confirm the end of the turn. |
| `latency_ms.claude` | integer or null | From the request to Claude to the first word of the reply. For a reply without words, from the request to the end of the reply from Claude. |
| `latency_ms.speech` | integer or null | From the first word of the reply to the first audio that the voice renders for the reply. The voice renders a stored opener when the daemon starts, so the step skips any stored opener. |
| `latency_ms.keys` | integer or null | From the end of the other person's speech to the keys that the reply pressed. |

A step that did not happen is null. For example, a reply made only of stored openers, such as "Sure,", has no `speech` step. Because the agent starts a reply at every pause, and drops the reply if the other person resumes speaking, the steps overlap. Because the steps overlap, the steps do not add up to `first_sound`. The daemon does not publish a `latency` event for a reply that the agent dropped, or for a turn of hold music that never reached Claude.

### hold

The `hold` event records that the other side started or stopped playing hold music. The music model scores 3 seconds of the other side at each pause in the call. A call waits on hold until 60 seconds pass without a window of music, so that the announcements between the music do not end the hold. While the call waits on hold, a turn reaches Claude only when the music model hears speech.

```json
{
  "type": "hold",
  "time": "2026-12-30T15:30:12.441Z",
  "seq": 52,
  "state": "started"
}
```

| Field | Type | Meaning |
|---|---|---|
| `state` | string | `started` when the first window of music starts a hold. `ended` at the first window that the music model scores after 60 seconds without music. |

Because nothing scores the audio between the pauses of the call, the `ended` event can arrive some time after the music stopped.

### assist_request

The `assist_request` event records that the agent asked for help with the `user_assist_request` tool. The agent has the tool only when `brief.agent_request_user_assist` is true.

```json
{
  "type": "assist_request",
  "time": "2026-12-29T01:46:41.950Z",
  "seq": 64,
  "assist_id": 3,
  "mode": "text",
  "reason": "They need the account holder's name and a callback number to remove the number",
  "needed": ["account holder name", "callback number"]
}
```

| Field | Type | Meaning |
|---|---|---|
| `assist_id` | integer | The number of the assist request within the call, counting from 1. An `assist` command answers the request by passing the `assist_id`. |
| `mode` | string | `text`, `listen_in`, or `take_over`. |
| `reason` | string | Why the agent asks, in the agent's words. |
| `needed` | array | The facts that the agent asks for, in the form of `may_give_out` keys. Only the `text` mode uses `needed`. Empty for a question that does not ask for facts. |

| `mode` | What happens | Audio modes after |
|---|---|---|
| `text` | The agent keeps the other person talking until an `assist` answers. | Unchanged |
| `listen_in` | The daemon switches the modes at once, and publishes an `audio` event. | `input_mode: agent+user` |
| `take_over` | The agent says a handover line, then the daemon switches the modes, and publishes an `audio` event. | `input_mode: agent+user`, `output_mode: user` |

Because the user may not have a client attached, the daemon also posts a macOS notification with the reason for every assist request. `voice-agent daemon --no-notify` turns the notifications off.

A `listen_in` or `take_over` request fails when another call holds the local audio. When the request fails:

1. The daemon does not publish an `assist_request` event.
2. The daemon tells the agent why the request failed, and to ask in the `text` mode instead.

Each mode has a different answer:

1. An `assist` that names the `assist_id` answers a `text` request.
2. The switch of the modes answers a `listen_in` or `take_over` request.

When the call ends before a request has an answer, the request stays unanswered in the call log.

### assist event

The `assist` event records an `assist` command exactly as the client sent the command.

```json
{
  "type": "assist",
  "time": "2026-12-29T01:46:52.118Z",
  "seq": 66,
  "by": "claude",
  "assist_id": 3,
  "text": "There is no account holder: the number isn't ours.",
  "brief": {
    "may_give_out": {
      "callback number": "555 0134"
    }
  },
  "audio": {
    "input_mode": "agent+user",
    "output_mode": "user"
  },
  "debug": null,
  "keys": null
}
```

| Field | Type | Meaning |
|---|---|---|
| `by` | string | The party that sent the command: `user` or `claude`. |
| `assist_id` | integer or null | The `assist_request` that the command answers, or null. |
| `text` | string or null | The guidance, as sent. |
| `brief` | object or null | The partial brief update, as sent. |
| `audio` | object or null | The audio change, as sent. |
| `debug` | boolean or null | The `debug` change, as sent. |
| `keys` | string or null | The keys, as sent. |

Because the daemon sets each field that the command did not hold to null, every `assist` event has the same fields.

### audio

The `audio` event records that the audio modes or the headset gain changed. The daemon publishes the `audio` event when the change takes effect. For a take-over, the change takes effect after the agent finishes the sentence that is playing.

```json
{
  "type": "audio",
  "time": "2026-12-29T01:46:54.407Z",
  "seq": 68,
  "by": "claude",
  "assist_seq": 66,
  "audio": {
    "input_mode": "agent+user",
    "output_mode": "user",
    "headset_gain_db": 0
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `by` | string | The party that asked for the change: `user` or `claude` through `assist`, or `agent` through a `listen_in` or `take_over` request. |
| `assist_seq` | integer or null | The `seq` of the `assist` event that asked for the change. Null when the agent asked. |
| `audio.input_mode` | string | The input mode now in force. |
| `audio.output_mode` | string | The output mode now in force. |
| `audio.headset_gain_db` | number | The headset gain now in force, in decibels. |

Every `audio` event holds both modes and the headset gain, even when only one of the three settings changed.

| Case | Result |
|---|---|
| The call ends before the agent finishes the sentence that is playing | The daemon does not publish an `audio` event. The `assist` event stays in the call log, and the daemon does not apply the change of the modes. A change of the headset gain in the same `assist` has already taken effect. |
| A second `assist` changes the modes before the daemon applies the first `assist` | The daemon applies only the second `assist`, and publishes one `audio` event with `assist_seq` set to the `seq` of the second `assist` event. |
| A second `assist` changes only the headset gain before the daemon applies the first `assist` | The gain takes effect at once. The daemon publishes one `audio` event, when the change of the modes takes effect, and the event holds the new gain. |

### stop event

The `stop` event records that the call ended. The only event after a `stop` event is a `state` event with `state` set to `ended`.

```json
{
  "type": "stop",
  "time": "2026-12-29T01:47:30.006Z",
  "seq": 71,
  "by": "other",
  "code": "busy",
  "reason": "SIP 486 Busy Here"
}
```

| Field | Type | Meaning |
|---|---|---|
| `by` | string | The party that ended the call. |
| `code` | string | Why the call ended. |
| `reason` | string | The detail as text. `reason` can be empty. |

| `code` | `by` | Meaning |
|---|---|---|
| `completed` | `agent` | The agent ended the call with the goal met. |
| `not_completed` | `agent` | The agent ended the call without meeting the goal. |
| `voicemail` | `agent` | The agent reached voicemail or an answering machine. |
| `hung_up` | `other` | The other person hung up during the call. |
| `no_answer` | `other` | Nobody answered before the ring time ran out. |
| `busy` | `other` | The line was busy. |
| `rejected` | `other` | The other person declined the call. |
| `bad_number` | `daemon` | The number or address does not exist, or cannot be dialled. |
| `call_dropped` | `daemon` | The connection was lost during the call: the SIP connection, or a local audio device. |
| `requested` | `user`, `claude` | A client sent a `stop` command. |
| `shutdown` | `daemon` | The daemon stopped. |

The agent's `end_call` tool requires a `code` of `completed`, `not_completed`, or `voicemail`. With `no_answer`, `busy`, `rejected`, or `bad_number`, the call did not connect. For those four codes, `reason` holds the SIP status.

### error

The `error` event records a failure that did not end the call. The daemon records a failure that ends the call as a `stop` event with `by` set to `daemon`.

```json
{
  "type": "error",
  "time": "2026-12-29T01:46:12.880Z",
  "seq": 52,
  "code": "claude_timeout",
  "text": "Retrying the reply, the Claude API request timed out after 30 s"
}
```

| Field | Type | Meaning |
|---|---|---|
| `code` | string | What failed. |
| `text` | string | What the daemon did and why: the action first, then the cause. |

| `code` | Meaning |
|---|---|
| `claude_timeout` | A request to Claude timed out. |
| `claude_refusal` | Claude declined to reply, even after the daemon retried with the fallback model. |
| `claude_failed` | A request to Claude failed for a reason other than a timeout or a refusal. |
| `transcribe_failed` | Speech recognition failed on a turn. |
| `speech_failed` | The voice failed to render a piece. |
| `simulated_no_reply` | The simulated caller got no reply from the agent within the caller's time limit. |

The daemon reports each failure once. The daemon does not publish an event for a retry that succeeds. The `said` events after the error show that the call continued.

### levels

The `levels` event reports the peak levels of both sides of the call, for level meters in a client. The daemon sends `levels` events only to a subscriber that set `levels` in `subscribe`, and never logs `levels` events. A `levels` event has no `seq`.

```json
{
  "type": "levels",
  "time": "2026-12-29T01:45:22.050Z",
  "from_line": 0.031,
  "to_line": 0.0,
  "is_speech": true
}
```

| Field | Type | Meaning |
|---|---|---|
| `from_line` | number | The loudest sample from the line, the voice of the other person, since the previous `levels` event to the subscriber, from 0 to 1. |
| `to_line` | number | The loudest sample sent to the line since the previous `levels` event to the subscriber, from 0 to 1. During a take-over, `to_line` measures the user's voice. |
| `is_speech` | boolean | Whether the speech detector counts the latest frame from the other person as speech. |

Because `from_line` and `to_line` are linear values, a client can convert the values to any scale. [`subscribe`](#subscribe) describes when the daemon sends `levels` events.

### speech

The `speech` event records that the speech detector switched between speech and quiet, on the audio from the other person. The daemon publishes `speech` events only while `debug` is on.

```json
{
  "type": "speech",
  "time": "2026-12-29T01:45:22.004Z",
  "seq": 11,
  "is_speech": true,
  "probability": 0.73,
  "level_db": -26.4
}
```

| Field | Type | Meaning |
|---|---|---|
| `is_speech` | boolean | True when a frame counts as speech after quiet. A frame counts as speech when the frame reaches the speech threshold of 0.5 and the gate of the speech detector passes the frame. False when a frame stops counting as speech. |
| `probability` | number | The score of the speech detector for the frame, from 0 to 1, rounded to 2 decimals, before the gate. |
| `level_db` | number | The level of the frame, in dB below full scale, rounded to 1 decimal. |

Because the daemon publishes only the switches, and not every 32 ms frame, a minute of steady talk adds two events. A run of `speech` events with probabilities close to 0.5 shows audio from the other person that is too quiet for the speech detector, for example a quiet microphone on a `local:` call.

### debug

The `debug` event records a diagnostic detail of the audio or the timing of the agent. The daemon publishes `debug` events only while `debug` is on.

```json
{
  "type": "debug",
  "time": "2026-12-29T01:45:26.731Z",
  "seq": 19,
  "code": "gap",
  "detail": {
    "said_seq": 18,
    "gap_ms": 206
  }
}
```

| Field | Type | Meaning |
|---|---|---|
| `code` | string | What the event reports. |
| `detail` | object | The fields that the `code` defines. |

| `code` | `detail` | Meaning |
|---|---|---|
| `gap` | `said_seq`, `gap_ms` | The audio output had no audio to play inside a reply, before the piece with the `seq` in `said_seq`. The other person heard the gap. |
| `audio_chunk` | `said_seq`, `elapsed_ms` | A rendered chunk of speech arrived from the voice. `elapsed_ms` is the time from the start of the reply to the arrival. |
| `speaker_underflows` | `count` | How many times the audio output had no audio to play during playback. The daemon publishes `speaker_underflows` when the call ends. |
| `heard_nothing` | `audio_ms` | Because speech recognition returned no words for a turn of `audio_ms` milliseconds, the agent does not reply to the turn. |
| `music` | `music`, `speech` | The music model scored the 3 seconds before a pause. `music` and `speech` are probabilities from 0 to 1. A window that scores at least 0.25 for music and less than 0.2 for speech is music, and puts the call on hold for 60 seconds. |
| `music_dropped` | `heard` | Because the 3 seconds before the pause were music, the agent does not reply to the turn, and `heard` holds the words that speech recognition made from the music. While the call is on hold, the agent does not ask Claude for a reply to music. |
| `menu_text_dropped` | `text` | Because the call is in a menu and the reply called `press_keys` or `stay_silent`, the agent did not say `text`. Claude wrote `text` before the tool call. An automated menu takes any words as an answer. The call is in a menu while the last reply of the agent called `press_keys` or `stay_silent`, or while the call is on hold. |
| `reply_dropped` | `stage` | Because the other person resumed speaking, the agent dropped the reply that the agent had started at the pause. `stage` names the last step that the reply reached. |
| `claude_text` | `text`, `at` | A piece of text arrived from Claude, `at` milliseconds after the pause that started the reply. |
| `piece_start` | `text`, `at` | The voice started to render a piece, `at` milliseconds after the pause that started the reply. |

Because the daemon publishes the `said` event of each piece before any audio of the piece plays, a `debug` event can always refer to the piece by `said_seq`.

## The tools of the agent

The agent on a call has four tools. When the agent calls `end_call`, `press_keys`, or `user_assist_request`, the daemon publishes the event that the table names.

| Tool | Input | Effect |
|---|---|---|
| `end_call` | `code` (`completed`, `not_completed`, or `voicemail`), and `reason` | Ends the call, with a `stop` event that has `by` set to `agent`. |
| `press_keys` | `keys`, and `reason` | Presses `keys` on the phone keypad after the words of the same reply have played. The daemon publishes a `keys` event with `by` set to `agent`. [`keys`](#keys) describes how the daemon sends the keys. |
| `stay_silent` | `reason` | Says nothing for the turn. The agent calls `stay_silent` for a recording, an automated menu, or hold music. The daemon does not publish an event. |
| `user_assist_request` | `mode` (`text`, `listen_in`, or `take_over`), `reason`, and `needed` | Asks the user for help. The daemon publishes an `assist_request` event. The agent has the tool only when `brief.agent_request_user_assist` is true. |

The call is in a menu while the last reply of the agent called `press_keys` or `stay_silent`, or while the call is on hold. In a menu, a reply that calls `press_keys` or `stay_silent` does not say any words, because an automated menu takes any words as an answer.
