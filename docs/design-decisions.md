# Design decisions

This page lists the decisions that a developer could mistake for an oversight or for stale code. Read the decision before you change or remove the code that the decision covers. Two notes describe larger designs: [client-audio-plan.md](client-audio-plan.md) for the audio of the client, and [pjsip-plan.md](pjsip-plan.md) for the telephone line.

## The Voice Agent app holds the microphone permission

**Decision:** Keep the launcher (`launcher.c`) and `Voice Agent.app`. Every program that opens the microphone must start through the app. The programs that open the microphone are `voice-agent attach` and `voice-agent mictest`.

**Reason:** macOS grants the microphone to the app that is responsible for a process. For a command that a user types in a terminal, the responsible app is the terminal program. Permission for the terminal program lets every other command in the terminal use the microphone. The launcher limits the permission to Voice Agent.

**Consequence:** Keep the launcher even when a program works with the permission of the terminal program.

**State:** `voice-agent attach` and `voice-agent mictest` do not start through the app yet, and use the permission of the terminal program. `voice-agent setup` starts the daemon through the app, although the daemon does not open the microphone.

## Chatterbox stays as a second voice

**Decision:** Keep the Chatterbox voice beside Orpheus, which is the default voice.

**Reason:** Chatterbox can speak in a voice taken from a short recording. voice-agent runs Orpheus only with fixed voices. voice-agent does not use voice cloning yet.

**Consequence:** Chatterbox needs `_whole_chunks()` in `speech.py` and the crossfade in `ChunkJoiner`. Keep both, although Orpheus uses neither.

## Take-over mutes the agent at once

**Decision:** When a user takes a call over, the daemon mutes the agent at once, even if the headset of the user fails to open. If the connection of that user is lost, the daemon ends the call, and the agent does not get the call back.

**Reason:** A user who takes a call over wants to interrupt the agent.

## The agent gives out a fact without asking the user

**Decision:** The agent does not ask the user for approval before the agent gives out a fact, public or private. The agent sees only the name of a private fact, and the daemon sends the value.

## Only a user can delete a call

**Decision:** The Model Context Protocol (MCP) server does not have a tool that deletes a call, and the daemon refuses `call.delete` from Claude. A user deletes calls in `attach`.
