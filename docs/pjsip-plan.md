# The SIP line on PJSIP

voice-agent places telephone calls with the Session Initiation Protocol (SIP), and carries the audio with the Real-time Transport Protocol (RTP). PJSIP implements both protocols, and pjsua2 is the Python interface of PJSIP. `PjsipLine` joins PJSIP to the voice-agent background service (the daemon). `PjsipLine` implements `AbstractLine`, the class that defines the audio of one call for the rest of the daemon.

`sip.py`, `rtp.py`, and `g711.py` hold an earlier implementation, which the daemon does not use. The three modules stay in the repository until a call through the SIP trunk (the account with a telephone provider) has succeeded.

## Modules

| Module | Content |
|---|---|
| `pjsip_endpoint.py` | `PjsipEndpoint`: the one PJSIP endpoint of the daemon, the command thread, the account, and the PJSIP log. |
| `pjsip_call.py` | `PjsipCall`: one call of PJSIP, with the audio port and the measurements of the call. Outside the callbacks, only the command thread uses a `PjsipCall`. |
| `pjsip_media.py` | `PjsipMedia`: the audio queues of one call, between the media thread and the event loop. The module does not import pjsua2. |
| `pjsip_line.py` | `PjsipLine`: one call, as an `AbstractLine`. |
| `packaging/pjsua2/` | The build script, the compile-time settings, and the two patches of the pjsua2 wheel. |

## The wheel

PyPI has no pjsua2 wheel. The 'pjsua2 wheel' workflow builds the wheel, and attaches the wheel and the complete source to a GitHub release. `pyproject.toml` names the wheel by the URL of the release. The wheel works with Python 3.14 on a Mac with Apple silicon.

`config_site.h` explains each compile-time setting. The wheel carries two patches:

- `proxy-route.patch` makes PJSIP send every request of a call to the proxy. Without the patch, PJSIP sends the ACK and the BYE to the address in the `Record-Route` or `Contact` header of the answer, and the address can be unreachable. The daemon log shows both headers of each answer, in the line that starts with "The answer names".
- `transport-handle.patch` makes `transportShutdown()` accept the handle that pjsua2 passes to Python. The endpoint calls `transportShutdown()` to close the TCP connection to the proxy when no call is in progress.

A test in `tests/test_pjsip_line.py` fails when the wheel lacks either patch.

## Threads

A pjsua2 function must run on a thread that PJSIP knows, and some pjsua2 functions block. Because the event loop must not block, the event loop never calls pjsua2.

| Thread | Work | How the work reaches the event loop |
|---|---|---|
| Event loop | Everything outside pjsua2 | |
| Command thread, `pjsip_0` | Every call of a pjsua2 function, in order. The command thread creates the endpoint, and PJSIP knows the thread that creates the endpoint. | A future |
| PJSIP worker thread | Receives SIP messages and RTP packets, and calls the callbacks of the call and of the endpoint | `call_soon_threadsafe` |
| PJSIP media thread | Calls `onFrameReceived` and `onFrameRequested` every 20 ms, for every call | `call_soon_threadsafe` |

The command thread is a `ThreadPoolExecutor` with one thread. During a callback, PJSIP can hold a lock that the command thread waits for. To avoid a deadlock, a callback does not call pjsua2, except `getInfo` in `onCallState`, as the PJSIP examples do. The command thread does not poll. The command thread waits on the queue of the executor.

Deleting a pjsua2 object also calls PJSIP. Because the event loop must not call PJSIP, only the command thread and the PJSIP threads hold the pjsua2 objects. The event loop names a call by a number instead of by the pjsua2 object.

## The endpoint

When `config.ini` has a `[sip]` section, the daemon opens one `PjsipEndpoint` at the start. When the daemon stops, the daemon ends the calls in progress, and then closes the endpoint.

- Sound: the null sound device. The PJSIP media thread gives the 20 ms clock.
- Codecs: PCMU first, then PCMA (the two forms of G.711), and the keypad events of RFC 4733 (`telephone-event`). The wheel does not have any other codec.
- Because voice activity detection is off, the line sends a packet every 20 ms during silence too.
- Account: `sip:<username>@<domain>`, without registration. The first call creates the account, because the daemon reads the password from the keychain when a call starts. PJSIP answers the 401 and 407 challenges.
- Route: every request goes over TCP to the address that `__aenter__` of `PjsipLine` finds when `__aenter__` checks the proxy (see [One call](#one-call)). Because the route has the PJSIP parameter `hide`, PJSIP does not write the route in the requests.
- Log: a `LogWriter` passes the PJSIP messages of levels 1 to 3 to the logger `voice_agent.pjsip`. The log does not hold SIP messages, because a SIP message holds the digest response.

In one process, the constructor of a second pjsua2 `Endpoint` raises a C++ exception. pjsua2 does not turn the C++ exception into a Python exception, and the C++ exception ends the whole process. Because a second `Endpoint` ends the process, `PjsipEndpoint` refuses to open while the process holds an endpoint. When a start fails, `PjsipEndpoint` deletes the endpoint, and the process can then open a new endpoint. When deleting the endpoint fails, `PjsipEndpoint` refuses to open until the daemon restarts, and the error message says to restart the daemon.

## One call

1. `__aenter__` opens and closes a TCP connection to the proxy. When the proxy does not answer, the daemon refuses `call.start` with the error -32008 (line unavailable), before the call exists.
2. `answer_wait` reads the password, waits for the check of the STUN server, and calls `makeCall` on the command thread.
3. `onCallState` passes each state to the event loop. The state `CONFIRMED` (the other side answered) ends the wait for the answer. An answer without G.711 makes `answer_wait` raise `LineFailure` with the code `call.dropped`. When the state `DISCONNECTED` (the call ended) comes before `CONFIRMED`, `answer_wait` also raises `LineFailure`, and `FAILURE_CODES` maps the last SIP status to the code.
4. After the answer, the command thread creates the audio port of the call, and connects the port to the call in both directions. PJSIP receives early media (a 183 response) before the answer. Because the line does not connect early media, the agent does not hear the ringing tone or an announcement.
5. PJSIP replaces the audio stream when the other side changes the session. PJSIP then calls `onCallMediaState`, and the command thread connects the port to the new stream.
6. `hang_up_wait` returns at `DISCONNECTED`, or when the TCP connection to the proxy closes. Without the connection, a BYE from the other side cannot arrive.
7. `__aexit__` first detaches the callbacks of the port. No audio callback runs after the line has closed. The command thread then calls `hangup`. PJSIP sends CANCEL to a call that rings, and BYE to an answered call. The line does not wait for the response.
8. When no other call is in progress, the endpoint closes the TCP connection. The next call starts on a new connection, because a connection that stays open between calls can be dead without an error.

## The public address

The offer is the description of the audio that PJSIP sends in the call request. The offer names the address that the other side sends audio to. The Session Traversal Utilities for Network Address Translation (STUN) server tells PJSIP the public address of the audio socket.

1. PJSIP checks the STUN server when the daemon starts. Until the server answers, PJSIP sends the request again after 0.1 s, and then after twice as long each time, for about 8 s.
2. While a check runs, a `makeCall` that uses STUN waits up to 13 s and then fails. Because of that failure, a call waits at most 3 s for the result of the check before `makeCall`. Without a result, the call does not use STUN and goes out with the local address, and the daemon logs a warning.
3. During `makeCall`, PJSIP asks the server for the address of the two audio sockets. When the server does not answer, PJSIP sends the request again every 0.5 s, up to four requests in all. After 2 s without an answer, the call goes out with the local address.
4. When the last check failed, the next call checks the server again.

PJSIP sends the two requests for the audio sockets in the format of RFC 3489, without the magic cookie of RFC 5389. 'stun.l.google.com' answers requests in the older format. 'stun.cloudflare.com' does not answer requests in the older format.

Because STUN measures a UDP socket, STUN cannot give the public port of the TCP connection. The `Contact` header holds the local address and port of the TCP connection instead.

## The audio

Audio from the other person:

1. `onFrameReceived` copies the 20 ms frame, and passes the frame and the time to the event loop.
2. The event loop resamples the frame from 8 kHz to `HEARING_RATE` (16 kHz), and cuts the result into frames of 512 samples.
3. The event loop reports each frame to the `LevelMeter`, and queues the frame for `frames()`.

Audio to the other person:

1. `write()` resamples the speech from `SPEAKING_RATE` (24 kHz) to 8 kHz, and queues the speech.
2. `onFrameRequested` takes 20 ms of speech from the queue, or sends silence when the queue is empty. Every frame carries the noise floor `COMFORT_NOISE_DB`.
3. When a frame empties the queue, the event loop runs `on_drained`.

The line sends each keypad key with `dialDtmf` when both conditions are true:

1. The answer offers `telephone-event`.
2. `keys_as_tones` is false.

Otherwise, `keypad.py` makes tones, and the tones go through the queue as speech does.

Because PJSIP does not pause between two keys, `onFrameRequested` sets the time of each key. `onFrameRequested` counts the frames of the key, and then adds 5 frames of silence. `onFrameRequested` does not send speech until the silence after the last key has ended. To start a key, `onFrameRequested` passes the key to the command thread, and the command thread calls `dialDtmf`.

The jitter buffer of PJSIP starts empty, and grows as far as the jitter needs. In a test, the other side held the packets back for 300 ms, three times. The delay rose from 38 ms to about 130 ms, and came back to 40 ms within about 10 s.

## Behaviour and tests

Every test is in `tests/test_pjsip_line.py`, except the tests of `PjsipMediaTest`, which are in `tests/test_pjsip_media.py`.

| Behaviour | Test, or how the behaviour was measured |
|---|---|
| Digest authentication for 401 and for 407, and no registration | `test_each_challenge_is_answered` |
| Every request over one TCP connection to the proxy | `test_requests_stay_on_the_connection_to_the_proxy` |
| CANCEL of a ringing call | `test_closing_a_ringing_line_sends_cancel` |
| No answer within `ring_timeout_s` cancels the call, `call.no_answer` | `test_a_ring_timeout_cancels_the_call` |
| BYE sent, and BYE received | `test_closing_an_answered_line_sends_bye`, `test_a_bye_from_the_other_side_ends_the_call` |
| A lost TCP connection ends the call | `test_a_lost_connection_ends_the_call` |
| Early media is not heard | `test_early_media_is_not_heard` |
| `FAILURE_CODES`, and `call.dropped` for any other failure | `test_each_failure_raises_with_the_stop_code` |
| An answer without G.711 is `call.dropped` | `test_an_answer_without_g711_drops_the_call` |
| The public address in the offer | `test_the_offer_carries_the_stun_address`, `test_a_lost_stun_request_is_sent_again` |
| The local address when the STUN server does not answer | `test_the_call_goes_on_without_an_answer_from_stun` |
| Audio goes to the address that the audio comes from (symmetric RTP), after 10 packets | `test_audio_goes_to_where_the_audio_comes_from` |
| Keypad events only when the answer offers keypad events | `test_keys_go_out_as_events`, `test_keys_go_out_as_tones_without_events` |
| `keys_as_tones` | `test_keys_as_tones_wins_over_events` |
| Keys before queued speech | `PjsipMediaTest.test_speech_waits_for_the_keys` |
| Audio both ways, `sent`, `heard`, `underflows`, `is_playing` | `test_audio_goes_both_ways`, `test_two_lines_hear_each_other` |
| `on_drained`, and `clear` for an interruption | `PjsipMediaTest.test_drained_once_the_queue_empties`, `PjsipMediaTest.test_clear_drops_the_speech` |
| The level meter, `line.flac`, and the noise floor | `PjsipMediaTest.test_the_meter_gets_both_sides`, `PjsipMediaTest.test_sent_audio_is_kept`, `PjsipMediaTest.test_silence_carries_the_noise_floor` |
| Four calls at once | `test_four_calls_run_at_once` |
| A proxy by host name, and by IPv6 address | `test_the_proxy_can_have_a_name_or_an_ipv6_address` |
| The log and the errors never hold the password | `test_the_log_never_holds_the_password` |
| A new endpoint after a failed start, and no second endpoint | `test_an_endpoint_that_fails_to_start_leaves_nothing`, `test_a_second_endpoint_is_refused` |
| The daemon stops with a call in progress | `test_the_daemon_stops_with_a_call_in_progress`, `test_closing_the_endpoint_ends_a_call_in_progress` |
| A call of ten minutes | Measured on one computer: 30,999 packets, none lost. The median delay to the other side stayed at 19.8 ms. The median delay from the other side was 29.9 ms in the first two minutes, and 39.2 ms in the last two minutes. A compiler ran on the computer for a part of the call. |

When packets stop and neither side closes the TCP connection, the call continues until the agent or the user ends the call.

## Measurements

While a call has `debug` on, the line publishes the event `debug.line` after every 50 received frames, which is one second of audio. The line counts the received frames to measure the second, and does not use a timer.

- `jitter_ms`, `packets_received`, `packets_lost`, `packets_lost_by_other`, `round_trip_ms`, and `buffer_ms` come from the statistics of the stream. The command thread reads the statistics.
- `handoff_ms` is the time from `onFrameReceived` on the media thread until the event loop takes the frame.
- `frame_late_ms` is the time between one frame and the next frame, minus 20 ms. A frame that comes early counts as 0.

The table below gives `handoff_ms` and `frame_late_ms`, in milliseconds, of a call on one computer. In the rows 'no other work', the computer ran only the call. In the rows 'with the speech models', Orpheus (the speech synthesis model) spoke and Parakeet (the speech recognition model) transcribed during the call, both without a pause.

| | Median | 99th percentile of the worst second | Maximum |
|---|---|---|---|
| `handoff_ms`, no other work | 0.08 | 1.22 | 1.45 |
| `handoff_ms`, with the speech models | 0.04 | 17.11 | 24.29 |
| `frame_late_ms`, no other work | 0.01 | 2.75 | 3.23 |
| `frame_late_ms`, with the speech models | 0.00 | 24.86 | 42.68 |

The next table gives the median delay in milliseconds on one computer, for `rtp.py` and for the PJSIP line.

| | `rtp.py` | PJSIP |
|---|---|---|
| From the other side, no jitter | 0.5 | 22.3 |
| From the other side, 0 to 20 ms of jitter | 16.8 | 49.9 |
| To the other side, no jitter | 19.8 | 19.9 |
| To the other side, 0 to 20 ms of jitter | 13.5 | 20.0 |

`rtp.py` has no jitter buffer, and drops a late packet.

## Why not baresip-python

baresip-python 0.8.4 has wheels on PyPI for macOS and for Linux, and needs no patch. In a trial, the library sent audio only to the address in the answer, never to the address that the audio came from. The library also lost keypad keys without an error when the answer did not offer keypad events. The library did not report received audio, and did not report an empty queue. Because of the missing reports, the daemon would have to poll the library for both.
