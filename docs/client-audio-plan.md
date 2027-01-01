# Client audio: HTTP/2, and the headset in the client

The user may run the daemon on one computer and a client on another computer in a later version. The daemon listens only on a Unix socket today. A daemon that opens the headset works only when both programs run on the same computer. For that reason, the client opens the headset, and the audio of a call travels over the connection between the daemon and the client.

HTTP/2 carries many independent streams on one connection. Because the JSON-RPC messages and each direction of the audio have a stream each, the audio does not need Base64 encoding.

[protocol.md](protocol.md) describes the protocol for the author of a client. This note describes the design decisions, and the code that implements each decision.

## Terms

| Term | Meaning |
|---|---|
| audio session | The audio streams that one connection holds for one call. |
| audio frame | 32 ms of audio: 512 samples at 16 kHz, or 768 samples at 24 kHz. An HTTP/2 DATA frame is not an audio frame. |
| headset | The microphone and the speaker that the client opens. |
| take-over | The state in which the other person hears the user in place of the agent. |

## Modules

| Module | Side | Purpose |
|---|---|---|
| `http2.py` | Both | Joins the `h2` library to an asyncio reader and writer. |
| `pcm.py` | Both | The sample format and the rates of the audio streams. |
| `audio_session.py` | Daemon | The audio streams of one connection on one call. |
| `operator_audio.py` | Daemon | Sends both voices to every audio session, and sends the microphone of the user who took over to the line. |
| `callaudio.py` | Client | The audio streams of one audio session. |
| `audio.py`, `headset.py` | Client | The devices, the mix, the gain, and the buffer. |
| `callheadset.py` | Client | Joins one audio session to the headset. |
| `useraudio.py` | Client | What the user does on the calls: listen in, take over, or answer. |

`audio.py` is the only module that opens devices through `sounddevice`. `headset.py` imports `sounddevice` only for an error class. The daemon does not import `audio.py` or `headset.py`.

## Transport

The client starts HTTP/2 without TLS and without an upgrade request (h2c with prior knowledge). `Http2Stream.write()` never waits. The stream queues the data that the flow control of the peer does not cover yet, and `unsent_bytes` tells the sender how many bytes are in the queue.

Each side returns flow control credit only when the program reads the data. A slow reader then stops the sender of one stream, and the other streams continue.

`h2` does not reject a server that speaks another protocol. `h2` reads the first bytes as the length of a frame, and waits for the rest of the frame. Because of that wait, `Http2Connection` checks that the first frame from the server is a SETTINGS frame. For any other first frame, `Http2Connection` raises `Http2Error` at once.

## The pace of the audio

The line plays the speech of the agent at the pace of the call, and the audio frames of the other person arrive at the same pace. `OperatorAudio.other_hear()` takes the same length of agent speech for each audio frame of the other person, and sends the agent speech and the audio frame together. The daemon does not need a timer, and the two streams stay aligned without timestamps.

On a `local:` call, the microphone of the client sets the pace in the same way. The clock of the headset then drives both directions.

Because the clock of the headset and the clock of the line differ slightly on any other call, the buffer of the headset fills or drains slowly. `PlayQueue` holds back 3 audio frames (96 ms) before playing, and drops the oldest audio when the queue holds more than 10 audio frames. The drop also ends the delay that a stall of the connection leaves.

An audio session drops audio for a client that falls more than 0.5 seconds behind. Live audio that arrives more than 0.5 seconds late is not useful.

## Who is on the call

Two facts decide the audio modes:

- `input_mode` includes the user while at least one audio session exists.
- `output_mode` is `user` while one connection holds the take-over.

The take-over belongs to the connection, and not to the audio session, for two reasons:

1. A user who takes over wants to stop the agent. The agent must stop even when the headset of the user fails.
2. When the connection closes, nobody is left to talk, and the user stopped the agent on purpose. The daemon ends the call with `client.lost` instead of handing the call back to the agent.

`Call` keeps the connection that holds the take-over in `_talker`. When a connection closes, the connection calls `Call.client_leave()` for each call that the connection joined.

`attach` sends the request for the take-over first, and opens the headset second. To listen in, `attach` opens the headset first, so that no other client sees the user listen before the user can hear.

A request from the agent or from Claude for a take-over does not change a mode. The user may be away from the computer, and the other person would then hear silence. `attach` shows the request in the transcript, with a button for each answer, instead of changing a mode. Because the buttons never take the focus, and the two keys do not type a character in a text box, a user who types guidance cannot answer by accident.

## Recordings

`GET /recording/<call_id>/<seq>` returns the file. The daemon checks the form of `call_id` and `seq` before the daemon builds a path. `_recording_read()` then opens each folder relative to the descriptor of the folder above, and refuses a symbolic link at each step. A change to the folders during the read cannot lead to a file outside the call folder.

`attach` plays a recording on the speaker alone, because opening the microphone switches a Bluetooth headset to the lower quality that the headset uses for calls.

## Latency

The table compares the daemon that opened the headset (commit 450164d) with the client that opens the headset. For the client, the daemon and the client ran as two processes on one Mac. Each figure comes from 96 marked audio frames. Because a clock replaced the audio driver, the figures do not include the buffers of the hardware. Both designs open the devices with the same buffer settings.

| Path | Daemon headset, median (range) | Client headset, median (range) |
|---|---|---|
| Line to speaker | 81.6 ms (63.8 to 96.6) | 80.7 ms (63.5 to 96.9) |
| Microphone to line | 0.7 ms (0.2 to 1.6) | 0.9 ms (0.3 to 3.1) |

The 96 ms buffer of the headset causes almost all of the delay from the line to the speaker.
