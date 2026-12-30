# Protocol 2: JSON-RPC 2.0 and OpenRPC

Protocol 2 moves the daemon protocol to JSON-RPC 2.0, described by two OpenRPC documents:

- `src/voice_agent/openrpc/requests.json`: the methods that the daemon serves. Reviewed and complete.
- `src/voice_agent/openrpc/events.json`: the notifications that the daemon sends, one method for each event type. Not written yet.

The daemon ships both documents in the package, and returns them from `rpc.discover` and `events.discover`.

## Review status

1. Methods: done. `rpc.discover`, `events.discover`, `ping`, `call.start`, `call.list`, `call.get`, `call.subscribe`, `call.unsubscribe`, `call.assist`, `call.stop`, `call.delete`.
2. Events: one at a time, in the order of `docs/protocol.md`. Done: `call`, `state` (one field with substates of listening; the `hold` event goes), `said` (unchanged: absolute `audio_path`, no recorded event, one event per piece), `keys` (adds `assist_seq`, null for the agent), `interrupt` (adds `unplayed_said_seq`: AgentRecording.interrupt() returns the queued pieces it marks never played; attach and the history drop them), `latency` (the documentation review's wording), `assist.request`, `assist.action` (the request as sent; covers answers, guidance, pauses, and keys). `audio.modify` (carries all five live audio settings: the modes, the headset gain, `mute_while_speaking`, and `save`; published for a change to any of them). To do: `stop`, `error`, `levels`, `speech`, `debug`, then the notifications `end` and `deleted`.
3. The tools of the agent: to do.

## Decisions

1. Envelope: `jsonrpc`, `id`, `method`, `params`; a reply holds `result`, or `error` with `code` and `message`. A method with nothing to return returns `{}`. Parameters go by name only; a `params` array gets -32602 `params must be an object`.
2. A request without `id` is a notification: the daemon does not reply, and writes a warning naming the method to the daemon log. A batch (a JSON array) gets one -32600 error.
3. `id` must be an integer.
4. Error codes: -32700, -32600, -32601, -32602, -32603 as JSON-RPC defines, then -32001 ping required, -32002 client already set, -32003 unknown call, -32004 call running, -32005 call ended, -32006 audio busy, -32007 not permitted, -32008 line unavailable (SIP not configured, SIP proxy unreachable), -32009 already subscribed, -32011 unknown assist.
5. `ping` can come at any time, and a later `ping` must name the same client. Only `call.start`, `call.assist`, `call.stop`, and `call.delete` need a `ping` first (-32001), because each needs the party. `client is required` for a missing client.
6. `rpc.discover` and `events.discover` need no `ping`, take no parameters, and return the two documents.
7. Method names: `call.` before every method about calls; `ping` and the two discover methods keep their names.
8. `call.start`: `brief` is required; `audio.output_mode` takes `agent`, `user`, or `none` (`agent+user` and its "not supported yet" error go); `brief.may_give_out` values take strings or numbers. The document lists every error the code can return.
9. `call.list`: `call` stays singular; `limit` from 1 to 100 (attach pages with `before`: `_DELETE_PAGE` becomes 100, and the table page is at most 100); `assist_open` holds the assist requests still waiting for an answer: text requests until a `call.assist` answers, and a take_over during its handover line (listen_in requests are answered as they are published); `state` includes `ringing`; `last_said` is null before anyone speaks.
10. `call.subscribe`: `call_id` optional, without it every call; one subscription per call per connection, and a connection follows either every call or single calls (-32009). `seq_pos` is an integer, only with `call_id` (`seq_pos needs a call_id`). The result is `{seq_pos}`, null without a replay. No subscription ID. `event` is an object keyed by event type; `{}` selects a type with its defaults; `levels` settings sit directly under `event.levels` (`resolution_db`, `max_refresh_hz`). `levels` is an ordinary event type. No daemon events for now.
11. Notifications: the method is the event type; `params` hold `call_id` and the fields of the event, without `type`. `end` and `deleted` become notifications with `call_id`.
12. `call.unsubscribe`: `call_id` optional, without it every call. Unsubscribing when no such subscription exists succeeds. The daemon sends `end` for each followed call before the `{}` result.
13. `call.get` replaces `wait_for_event`: returns `{call, seq_pos, event}` at once, where `call` is the `call.list` entry. `seq_pos` defaults to 0; the `event` filter is the same object as `call.subscribe`; leaving `event` out returns every logged event, and `{}` returns the summary alone. `levels` in the filter gets `levels events are not logged`. The result field stays `event`.
14. `call.assist`: a second answer to the same `assist_request` gets -32011 `assist "<id>" is already answered`; `text` must not be empty; the daemon checks `audio.input_device`, `audio.output_device`, and `audio.separate_streams` before the schema, to keep `audio.<field> cannot change during a call`.
15. `call.stop`: stopping an ended call succeeds and returns the `seq` of the `stop` event in the call log. A stop while a SIP call rings cancels the call.
16. `call.delete`: deleting a call that does not exist succeeds, and returns the path that the call folder would have.
17. The MCP server drops the `wait_for_event` tool and implements the MCP events extension (`io.modelcontextprotocol/events`) on the `mcp` SDK 2.x, holding a daemon `call.subscribe` for each call that Claude watches. No fallback: the README and the server instructions tell users to set `CLAUDE_CODE_EXPERIMENTAL_MCP_EVENTS=1` (Claude Code 2.1.345 or later). Claude Code stops after 20 responses without a user message, so a watch subscribes to few event types, or batches the transcript.
18. The daemon validates `params` against the schemas in `requests.json`, and a test checks every example in `docs/protocol.md` against the schemas. `docs/protocol.md` keeps the narrative (terms, connection, parties, flows), and links to the OpenRPC documents for each message.
19. `PROTOCOL_VERSION` becomes 2.
20. Examples, tests, and fixtures never hold real people, numbers, addresses, accounts, or companies.
21. Events: `by` names who did something on the call, from one set of actors (`agent`, `user`, `claude`, `other`, `daemon`), and each event narrows the set: `call` and `assist` take `user` or `claude`, `said` takes `agent`, `user`, or `other`, `keys` takes `agent`, `user`, or `claude`. `ping` keeps `client`, because `ping` names the connection. Every notification carries `call_id` and `time`, and `seq` when logged. The `call` event fills in every default of `brief` and `audio`.
22. `state` values: `ringing`, `listening.speech`, `listening.hold`, `listening.paused`, `listening.user`, `speaking`, `ended`; `call.list` uses the same values. The `hold` event goes: a hold starts with a change to `listening.hold` and ends with a change from `listening.hold` to `listening.speech`. `listening.paused` while `audio.output_mode` is `none`, `listening.user` while the user has taken over. attach reads ON HOLD and PAUSED from the state.
23. Dotted event names, grouped by subject, past tense for what happened: `call.started`, `call.state`, `call.stopped`, `call.deleted`, `call.error`, `line.said`, `line.keys`, `line.interrupted`, `reply.latency`, `assist.request`, `assist.action`, `audio.modify`, `audio.levels`, `debug.speech`, `debug.detail`, and `subscription.end` for the end of a subscription. The `call.subscribe` filter and the `type` of logged events use the same names. The agent's tool `user_assist_request` becomes `assist_request`, and the brief flag `agent_request_user_assist` becomes `assist_request_allowed`.
