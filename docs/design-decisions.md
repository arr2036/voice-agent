# Design decisions

This page lists the decisions that a developer could mistake for an oversight or for stale code. Read the decision before you change or remove the code that the decision covers. Two notes describe larger designs: [client-audio-plan.md](client-audio-plan.md) for the audio of the client, and [pjsip-plan.md](pjsip-plan.md) for the telephone line.

## The Voice Agent app holds the microphone permission

**Decision:** Keep the launcher (`launcher.c`) and `Voice Agent.app`. Every program that opens the microphone must start through the app. The programs that open the microphone are `voice-agent attach` and `voice-agent mictest`.

**Reason:** macOS grants the microphone to the app that is responsible for a process. For a command that a user types in a terminal, the responsible app is the terminal program. Permission for the terminal program lets every other command in the terminal use the microphone. The launcher limits the permission to Voice Agent.

**Consequence:** Keep the launcher even when a program works with the permission of the terminal program.

**Limit:** The launcher calls `responsibility_spawnattrs_setdisclaim()`, which no macOS header declares. If a release of macOS lacks the function, the program runs with the permission of the terminal program.

## Chatterbox stays as a second voice

**Decision:** Keep the Chatterbox voice beside Orpheus, which is the default voice.

**Reason:** Chatterbox can speak in a voice taken from a short recording. voice-agent runs Orpheus only with fixed voices. voice-agent does not use voice cloning yet.

**Consequence:** Chatterbox needs `SentenceRenderer` in `synthesis.py`. Keep `SentenceRenderer`, although Orpheus does not use the class.

## Take-over mutes the agent at once

**Decision:** When a user takes a call over, the daemon mutes the agent at once, even if the headset of the user fails to open. If the connection of that user is lost, the daemon ends the call, and the agent does not get the call back.

**Reason:** A user who takes a call over wants to interrupt the agent.

## The agent gives out a fact without asking the user

**Decision:** The agent does not ask the user for approval before the agent gives out a fact, public or private. The agent sees only the name of a private fact, and the daemon sends the value.

## Only a user can delete a call

**Decision:** The Model Context Protocol (MCP) server does not have a tool that deletes a call, and the daemon refuses `call.delete` from Claude. A user deletes calls in `attach`.

## Each concern has a thread, and the threads exchange messages

**Decision:** The daemon gives each concern a thread of its own:

| Thread | Work |
|---|---|
| Event loop | The call server: the HTTP/2 connections, and the coordination of every call |
| Recognition (`recognition.py`) | The words of each turn, and the end of the turn |
| Synthesis (`synthesis.py`) | The speech of every reply. When the agent speaks with Chatterbox, the simulated caller has a second synthesis thread |
| PJSIP | The telephone calls. See [Threads](pjsip-plan.md#threads) |
| Voice activity, and music | One thread for each model, on the CPU |

The recognition and synthesis threads take messages from an inbox, and answer through the future or the callback in each message. The threads do not share other data.

**Reason:** Turns that arrive while the recognition thread is busy wait together, and then run as one batch. The synthesis thread does not stop while the recognition thread works. A model can later move to another process or another graphics processing unit (GPU) without a change to the calls.

**Cost:** On an M2 Max, both threads share one GPU, and a transcript takes longer while a reply renders. With four calls, the median transcript took about 80 ms, compared with about 55 ms when one thread ran both models. The time to the first sound of a reply did not change measurably.

## The control socket and the TCP port have the same server

**Decision:** `AbstractClientServer` in `server.py` serves every request of the protocol. `UnixServer` adds the control socket. `TcpServer` adds TLS, the token, and the files of the web page. On the client side, `UnixTransport` and `TcpTransport` in `transport.py` open the connection. `TcpTransport` also adds the token to each request, and `UnixTransport` also watches for a daemon that starts. Apart from the files of the web page, do not add a request that only `UnixServer` or only `TcpServer` serves.

**Reason:** The daemon will move to a server, and every client must then work over TCP. With one set of requests, each test of the requests runs on the control socket and on the TCP port. Because a browser cannot read a response before the browser has sent the whole request, the daemon sends the replies in the response to `POST /session`. Programs receive the replies in the same way.

## The web page does not share code with attach

**Decision:** The web page is a client of the protocol, written in TypeScript with Solid 2, a library for user interfaces, in the folder `web`. Two files hold the wording that describes each event in the transcript: `transcript.py` and `web/src/lib/words.ts`. When you change the wording in one file, change the wording in the other file too.

**Reason:** A browser draws the page and runs the audio, and the code of `attach` needs a terminal and the audio devices of the computer. The web page and `attach` have only the protocol in common.

## Library choices

The measurements in this section come from an M2 Max Mac.

### Telephone calls: PJSIP

**Decision:** pjsua2, the Python interface of PJSIP, carries the Session Initiation Protocol (SIP) and the audio of a telephone call.

**Reason:** PJSIP includes the jitter buffer, the jitter and loss statistics, Session Traversal Utilities for NAT (STUN), and the keypad events. PJSIP is written in C, and sends and receives the audio on threads of its own.

**Rejected:**

- Python libraries on asyncio, such as sipx, sipai, and opensip. The libraries that we found were young or not maintained. The daemon does not need an asyncio library for calls, because PJSIP runs on threads of its own.
- baresip-python. See [Why not baresip-python](pjsip-plan.md#why-not-baresip-python).

**Cost:** PJSIP makes the license of voice-agent GPL-3.0-or-later. Because PyPI does not have a pjsua2 wheel, the project patches PJSIP and builds the wheel (see [The wheel](pjsip-plan.md#the-wheel)).

### Speech models: MLX and onnxruntime

**Decision:** `mlx-audio` runs speech recognition, turn detection, and the voices on the GPU. `mlx-lm` runs the batch of Orpheus speeches. `onnxruntime` runs the voice activity model and the music model on the CPU.

**Reason:** The voice activity model must score each frame within 32 ms. When MLX ran the voice activity model at the same time as Chatterbox, a Chatterbox render slowed from 0.3 s to 29 s.

| Job | Model | Reason |
|---|---|---|
| Speech recognition | Parakeet | Whisper took about 315 ms for a turn, and Parakeet took about 90 ms. Nemotron, a streaming model, did not save useful time, and made more mistakes on bad lines. |
| Voice | Orpheus | We chose the voice `leo` by ear, over Chatterbox. Chatterbox stays as the second voice. |
| Music detection | Audio Spectrogram Transformer (AST) | Because AST scores music and speech separately, a voice over music still counts as speech. |

### Batched speech: mlx-lm at one version

**Decision:** `pyproject.toml` names one exact version of `mlx-lm`.

**Reason:** `orpheus.py` overrides an internal method of `mlx-lm`, because the original method is too slow for four speeches in real time. Another version can change the method. Read the docstring of `orpheus.py` before you update `mlx-lm`.

### Control socket: h2 and jsonschema

**Decision:** `h2` carries the messages and the audio, and `jsonschema` checks the parameters of each request and notification, and each result, against the OpenRPC documents. The project does not use a JSON-RPC library.

**Reason:** Because `h2` does not do input or output, `http2.py` can join `h2` to asyncio on a Unix socket. The JSON-RPC envelope is a small part of `session.py` and `protocol.py`. Much of the code in the two modules handles subscriptions and `call.wait`. `validation.py` holds the checks against the OpenRPC documents.

### Code that the project keeps instead of a library

| Module | Reason |
|---|---|
| `resample.py` | `scipy.signal.resample_poly` damages the joins when audio arrives in pieces. We have not tried `soxr`. |
| `music.py`, the audio features | The feature extractor in `transformers` needs PyTorch. `music.py` computes the same features with numpy. |
| `folderwatch.py` | The watch must start before the constructor returns, so that the program does not miss a new file. We have not checked whether `watchfiles` gives the same guarantee. |
