# voice-agent

voice-agent makes telephone calls on your behalf. You give the agent a goal and the facts that the agent may give out, and the agent holds the conversation. Speech recognition and the voice of the agent run on your Mac. Claude decides what the agent says.

You can follow a call as the call happens, steer the agent with text, listen to the call, or take over the call from the agent and then return the call to the agent. Claude Code can start and steer calls through the Model Context Protocol (MCP) server.

![A simulated call in voice-agent attach. The agent asks a collections agency to stop texting a wrong number, reads the number out one digit at a time, and shows the latency of each reply.](docs/images/attach-call.svg)

In the call above, the agent asks a debt collector to stop texting a number that is not the debtor's. The agent stays silent through the recordings, presses 5 when the menu offers the operator, and then talks to the representative. The lines in grey show how long the agent took to answer. The screenshot blanks out the phone number and the names of private people.

![The form for a new call in voice-agent attach, with a number, a goal, and the facts that the agent may give out.](docs/images/attach-new-call.svg)

A new call starts from a form: the number to call, the goal, and the facts that the agent may give out.

## Requirements

- A Mac with Apple silicon. The speech models run on the graphics processor (GPU) of the Mac, through MLX, the machine learning framework of Apple.
- Python 3.14. voice-agent installs a prebuilt package of PJSIP, the library that places the telephone calls. The prebuilt package does not work with any other version of Python.
- The Xcode command line tools, for `voice-agent setup`. Install the Xcode command line tools with `xcode-select --install`.
- Access to the Claude API.
- A Session Initiation Protocol (SIP) trunk, for calls to telephone numbers. A SIP trunk is an account with a telephone provider that connects internet calls to the telephone network. Calls through the microphone and speakers of the Mac do not need a SIP trunk.

## Install

Install voice-agent from the GitHub repository of voice-agent:

```sh
pip install git+https://github.com/arr2036/voice-agent.git
```

Then give the voice-agent background service (the daemon) access to Claude:

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

The daemon loads the speech models only from a cache on the Mac, so that a new version of a model cannot change the voice between two calls. Download the models once. The download takes a few minutes:

```sh
voice-agent --models-update daemon
```

When the daemon writes `Listening on` and the path of the control socket, press Ctrl-C. Run the same command later to download newer versions of the models.

## Configure the SIP trunk

Write the settings of the SIP trunk to `~/.config/voice-agent/config.ini`:

```ini
[sip]
proxy = sip.example.net
port = 5060
domain = sip.example.net
username = 5551234567
keychain_service = voice_agent_sip
```

Store the password of the trunk in the macOS keychain, never in `config.ini`. The `security` command below prompts for the password:

```sh
security add-generic-password -s voice_agent_sip -a 5551234567 -w
```

The value of `-s` must match `keychain_service`, and the value of `-a` must match `username`.

| Key | Meaning | Default |
|---|---|---|
| `proxy` | The host name of the SIP server of the provider. The daemon sends every call to this server over TCP. | None, required |
| `port` | The TCP port of the SIP server. | 5060 |
| `domain` | The domain of your SIP account, as in `5551234567@sip.example.net`. | None, required |
| `username` | The user name of your SIP account. | None, required |
| `keychain_service` | The keychain item that holds the password. | `voice_agent_sip` |
| `stun_server` | The Session Traversal Utilities for Network Address Translation (STUN) server. The STUN server tells the daemon the public address of the Mac, and the other side sends the audio of the call to the public address. The STUN server must answer requests in the format of RFC 3489. 'stun.cloudflare.com' does not answer requests in the format of RFC 3489. Without an answer, the daemon offers the local address of the Mac. On a network with a router, the audio of the other person can then fail to reach the Mac. | `stun.l.google.com` |
| `stun_port` | The port of the STUN server. | 19302 |
| `ring_timeout_s` | How long a call rings before the daemon gives up, in seconds. | 60 |
| `keys_as_tones` | When `true`, the daemon plays keypad keys as tones in the audio of the call, instead of sending the keys as keypad events. Set `keys_as_tones` to `true` when the provider accepts keypad events but does not pass the events on, so that an automated menu does not hear the keys. | `false` |

Without a `[sip]` section, the daemon refuses calls to `tel:` and `sip:` addresses.

## Run the daemon

The daemon runs every call. To start the daemon each time that you log in, run:

```sh
voice-agent setup
```

`voice-agent setup` also builds `~/Applications/Voice Agent.app`. The app holds the microphone permission of `voice-agent attach` and `voice-agent mictest`, so that your terminal program does not need the permission. To build the app without starting the daemon at login, run `voice-agent setup --app-only`.

The daemon does not use the microphone or the speaker of the Mac. The daemon writes the daemon log to `~/Library/Application Support/voice-agent/daemon.log`.

`voice-agent setup --remove` stops the daemon, deletes the app, and deletes the login item. To run the daemon in a terminal instead of at login, run `voice-agent daemon`.

With `voice-agent daemon --debug`, the form for a new call also offers the debug events. On the web page, the form also offers practice calls with a simulated person, or with you as the other person.

## Commands

Claude Code starts calls to telephone numbers, through the MCP server (see [Use the agent from Claude Code](#use-the-agent-from-claude-code)). The commands below follow and steer calls, and hold practice calls.

| Command | What the command does |
|---|---|
| `voice-agent attach` | Choose a call, follow the transcript and the audio levels, and steer the call. Listen to a call, or talk on a call, with your headset. |
| `voice-agent web` | Print the address of the web page (see [Use the web page](#use-the-web-page)). |
| `voice-agent mictest` | Hold a practice call through the microphone and speakers of the Mac. |
| `voice-agent check` | Transcribe the recorded speech of the agent in a call, to check the voice for mistakes. |
| `voice-agent mcp` | Run the MCP server, so that Claude Code can start and steer calls. |

Pass `--help` after a subcommand for the options of the subcommand.

`voice-agent attach` keeps the list of calls up to date as calls start, change, and end. The list shows as many calls as fit the window, and the total number of calls. Scroll to the end of the list to load older calls.

To start a new call, press Ctrl-N on the list, or Enter while the list is empty. Fill in the number, the goal, and the facts that the agent may give out. Then press Ctrl-S. Tick Private for a fact that Claude must not see (see [Give out a private fact](#give-out-a-private-fact)).

To call again, select a call. Then press Ctrl-E to open the form filled from the call, or Ctrl-Y to redial the call at once with the same details. If you were listening on your last call, a redial starts with you listening in, at the headset gain that you set last. Otherwise, a redial starts with the agent alone. When you quit `attach`, `attach` does not save whether you were listening, or the headset gain. Ctrl-E and Ctrl-Y work on a call too.

Press Ctrl-F on the list to search every call. The matches show while you type: what each party said, the goals, the numbers, your guidance, why each call ended, and the verdicts. Every word must be in the same line, and double quotes keep words together, such as `"reference number"`. Use the arrow keys to select a match, and press Enter to open the call at that line. Escape goes back to the matches.

Press Backspace or Delete to delete the selected ended call, the transcript of the call, and every recording of the call. Because you cannot restore a deleted call, `attach` asks for confirmation before `attach` deletes the call. Press Enter to delete the call, or Escape to keep the call.

On a call, press:

| Key | Action |
|---|---|
| Ctrl-L | Listen in. You hear the call, and the agent keeps talking. Press Ctrl-L again to stop listening. On a call that you have taken over, Ctrl-L hands the call back to the agent, and you keep listening. |
| Ctrl-T | Take over. The agent stops in the middle of the sentence. You talk on your headset, and the agent stays silent and follows the call. Press Ctrl-T again to hand the call back to the agent. |
| Ctrl-U, Ctrl-D | Ctrl-U makes the voice of the other person in your headset louder by 3 decibels (dB). Ctrl-D makes the voice of the other person quieter by 3 dB. The call header shows the headset gain. |
| Ctrl-P | Pause the agent, or resume a paused agent. The call header shows PAUSED while the agent is paused. |
| Ctrl-C | End the call. Press Ctrl-C twice within a second, on any screen, to quit `attach`. |
| Ctrl-R | Replay the recording of every line of the transcript, in order, on your speaker. Press Ctrl-R again to stop the replay. Click a line to play the recording of the line. |
| Ctrl-O | Choose the microphone and the speaker. |
| Escape | Go back to the list of calls. |

To press keys on the phone keypad, for example to answer an automated menu, click the keys of the keypad in the bottom right of a running call, or type a digit, `*`, or `#` while the guidance box does not have the focus. While you have the call, each key goes out at once. While the agent has the call, the keypad collects the keys, and passes the keys to the agent after 2 seconds without a key. The agent also presses keys without help when an automated menu asks for a key.

`attach` shows each shortcut only while the shortcut would change the call.

### Give out a private fact

A private fact, such as the PIN of an account, reaches the other person without reaching Claude. Claude gets only the name of the fact. When the other person asks for the fact, Claude tells the daemon which fact to send. The daemon then says the value or enters the value on the keypad. Before a number plays, the daemon checks that the voice says every digit correctly. The agent does not ask you first.

To use a private fact, tick Private beside the fact in the form for a new call. Then choose where the value comes from:

- Text: type the value in the box. The daemon keeps the value in memory only, and never writes the value to a file. To redial the call, type the value again.
- Keychain: the daemon reads the value from your keychain. The name of the fact must match the account of the keychain item, which is the name after `-a` in the command below. The row has no box for the value.

To add a keychain item, run the command below with the name of the fact. The command asks for the value.

```
security add-generic-password -s voice_agent_fact -a "account PIN" -w
```

Claude Code can start a call with a private fact from the keychain, such as `{"account PIN": {"source": "keychain"}}`. Claude Code can name only the keychain items of the service `voice_agent_fact`. The daemon does not send the value of a keychain item to Claude Code.

The transcript shows the name of the fact in square brackets, such as `[account PIN]`, and the recordings are silent while the value plays. When the other person reads the value back, the transcript shows `[account PIN]` too, and the recording of that turn is silent. `[part of account PIN]` marks a part of the value, and `[account PIN, wrong]` marks a value with a small mistake, such as one wrong digit.

A value, or a part of a value, can still get out in these cases:

- You hear the value when you listen in.
- When you type the value in the goal, or press the value on the keypad yourself, Claude and the transcript get the value.
- When the other person says only one or two digits in a sentence, such as "the last digit is 1", or a word of up to three letters, Claude and the transcript get that part.
- When the other person says the value with several mistakes, or speech recognition writes the value in a form that the daemon does not recognize, Claude, the transcript, and the recordings get what the other person said.
- When the telephone network echoes the tones of the keypad, the recording of the next turn can hold the echo.
- When you say the value yourself after you take over, the recording of the audio that the daemon sent (`line.flac`) keeps your voice.

### Read the verdict

A few seconds after a call ends, a verdict appears at the end of the transcript. Claude reads the goal and the whole transcript, and says whether the call met the goal. The agent on the call does not take part in the verdict. The verdict can differ from the result that the agent gave when the agent hung up. The verdict shows:

- The outcome: goal met, goal partly met, goal not met, reached voicemail, or nobody reached.
- A summary, which names each difference between the goal and what happened, such as another date.
- The facts worth keeping, such as a reference number, a name, or a price.
- The next step, when you have something left to do.

Claude judges the words of the transcript, and speech recognition can write a wrong word. To check an important detail, click the line to play the recording.

A call has no verdict when the daemon stops before the verdict arrives, or when the request to Claude fails. The daemon log names the reason.

### Choose the headset

`attach` uses the microphone and the speaker of the computer that runs `attach`. The first time that you listen in or take over, macOS asks you to give Voice Agent access to the microphone. If you have not run `voice-agent setup`, macOS asks for your terminal program instead. Press Ctrl-O, on the list or on a call, to choose the devices. `attach` keeps the choice in `~/.config/voice-agent/attach.ini`:

| Setting | Meaning | Default |
|---|---|---|
| Microphone, Speaker | The devices. `attach` opens the devices when you listen in or take over, and a change applies to a call at once. | The system default |
| Open the microphone and the speaker as two streams | Keeps the speaker at full quality. Use the setting when the microphone is a separate device. Do not use the setting with a Bluetooth headset, because the headset changes the audio quality while the speaker plays. | Off |
| No headphones | Mutes the microphone while the speaker plays a voice. Without headphones, and with the setting off, the microphone sends the voice of the other person back to the other person. | Off |

### Listen in and take over

More than one `attach` can listen to a call, and each `attach` has a separate headset gain. One `attach` at a time can take a call over. You stay on the call when you press Escape to go back to the list.

If the headset does not open when you take over, the agent still stops. You can press keys on the keypad, choose another device with Ctrl-O, or hand the call back with Ctrl-T.

To skip a phone menu and a queue, let the agent wait for you. End the goal with a sentence such as "Bring me on when a person answers", and keep 'The agent may ask for help' selected. The agent gets through the menu and the hold, and asks you to take the call over when a person answers.

The daemon hangs up when a call is stuck: when the line stays silent for 75 seconds after the answer, or for 10 minutes later in the call, and when a call has lasted 2 hours. Hold music does not count as silence. A call that you have taken over has no limits.

**If you quit `attach`, or `attach` loses the connection to the daemon, while you have taken a call over, the daemon ends the call.** Without you on the call, the other person would not hear anybody.

When the agent or Claude asks you to take a call over, the transcript of the call shows the request with the reason and two buttons. Click a button, or press Ctrl-T to take the call over or Ctrl-F to decline. On any other screen, `attach` shows a notification, and the request waits in the transcript. The agent can set a time limit for a request, such as 30 seconds when the other person does not want to wait. After that time, the agent carries on without you. The agent continues to run the call until you answer, and `attach` does not open the microphone before you accept.

## Use the web page

With the web page, you can start, follow, steer, and take over calls in a browser on the Mac, on a phone, or on another computer.

A package that you install from the GitHub repository with `pip` does not contain the page. To get the page, install Node.js and pnpm. Then run the commands below in a copy of the repository, to build the page and install voice-agent with the page:

```sh
pnpm --dir web install
pnpm --dir web build
pip install .
```

The daemon serves the page only when `~/.config/voice-agent/config.ini` has a `[web]` section:

```ini
[web]
host = mac.example.net
address = 127.0.0.1
certificate = ~/.config/voice-agent/web.crt
key = ~/.config/voice-agent/web.key
```

| Key | Meaning | Default |
|---|---|---|
| `host` | The host name in the address of the page. The certificate must name `host`. | None, required |
| `certificate`, `key` | The files with the certificate and the private key, in the Privacy-Enhanced Mail (PEM) format. Use a certificate that the browser trusts, because a browser can refuse the microphone to a page with an untrusted certificate. The daemon reads a renewed certificate without a restart. | None, required |
| `address` | The address of the Mac that the daemon listens on. The default accepts connections only from the Mac. To use the page on a phone, set `address` to the address of the Mac on a private network, such as a virtual private network (VPN). | `127.0.0.1` |
| `port` | The TCP port. | 8642 |

To restart the daemon, run `voice-agent setup` again. Then run `voice-agent web` to print the address of the page. Open the address once in each browser. The browser then stores the token.

**The address contains a secret token. Anyone who has the address, and who can reach the port, can run your calls and hear your recordings.** To replace the token, delete `~/Library/Application Support/voice-agent/web-token`, and restart the daemon. Then open the new address in each browser, and store the new token in the keychain of each Mac that has a `[daemon]` section.

On a phone, the speaker button moves the sound between the speaker, the earpiece, and a headset. The speaker button is on the form for a new call and on every call. The page remembers the output that you choose, and sets the output before the page plays a call.

To play on an output other than the speaker, the page opens the microphone while you listen. The page does not send any sound from the microphone until you take the call over. After you hand a call back, the microphone stays open until you stop listening or the call ends. The open microphone keeps the sound on the same output. Safari asks for the microphone once per page load, unless the Safari settings for the site allow the microphone.

When the page closes, or loses the connection, while you have taken a call over, the daemon ends the call. While you listen or talk, the page asks the browser to keep the screen of a phone on, because a phone that locks can close the connection. If the browser does not keep the screen on, do not let the phone lock.

## Connect to a daemon on another computer

`attach`, `mictest`, and the MCP server connect to the daemon on the same Mac. To connect to a daemon on another computer instead:

1. On the other computer, add a `[web]` section (see [Use the web page](#use-the-web-page)). The other computer does not need the files of the page.
2. In the `[web]` section, set `address` to an address of the other computer that the Mac can reach. The default accepts connections only from the other computer itself.
3. Restart the daemon on the other computer.
4. On the Mac, add a `[daemon]` section to `~/.config/voice-agent/config.ini`:

```ini
[daemon]
host = server.example.net
```

| Key | Meaning | Default |
|---|---|---|
| `host` | The `host` of the `[web]` section on the other computer. | None, required |
| `port` | The `port` of the `[web]` section on the other computer. | 8642 |
| `keychain_service` | The keychain item that holds the token. | `voice_agent_daemon` |
| `authority` | A file with the certificate of the authority that signed the certificate of the daemon. Set `authority` when the Mac does not trust the authority. | The authorities that the Mac trusts |

Run `voice-agent web --token` on the other computer to print the token. Then store the token in the keychain of the Mac:

```sh
security add-generic-password -s voice_agent_daemon -a server.example.net -w
```

The value of `-s` must match `keychain_service`, and the value of `-a` must match `host`.

With a `[daemon]` section, `attach` does not connect again without your help. When `attach` loses the connection, press Enter to connect again.

## Use the agent from Claude Code

Register the MCP server once:

```sh
claude mcp add --scope user voice-agent -- voice-agent mcp
```

Claude Code then has the tools `start`, `list`, `search`, `get`, `wait`, `assist`, and `stop`. Ask Claude Code to make a call, or to find something in an earlier call. Claude Code then starts the call, follows the call, answers the questions of the agent, and reads the verdict after the call.

To let Claude follow a call as the call happens, the server offers the MCP event `call.event`, through the MCP events extension. The extension is a beta of Claude Code 2.1.345 and later, and Claude Code offers the extension only when Claude Code starts with the variable set:

```sh
CLAUDE_CODE_EXPERIMENTAL_MCP_EVENTS=1 claude
```

Claude subscribes to an event when you ask, such as "Subscribe to call.event for the call, for assist requests and the end of the call", and after you approve the permission prompt. Claude then wakes for each event of the subscription, without a tool call that waits. Claude stops reacting to events after 20 responses without a message from you. Without the extension, Claude follows a call with `wait`, which returns as soon as an event of the chosen types arrives.

## Files

The daemon writes the following files to `~/Library/Application Support/voice-agent`:

- `calls/<call_id>/` is the call folder, the folder that holds every file of one call. `<call_id>` is the start time of the call in Coordinated Universal Time (UTC), for example `20261229T014508Z`.
- `calls/<call_id>/events.jsonl` is the call log, with one event per line.
- `calls/<call_id>/agent.flac` and `calls/<call_id>/them.flac` are the recordings of the whole call, one file for the agent and one file for the other person. For a call through the SIP trunk, the daemon also writes `calls/<call_id>/line.flac`, the audio exactly as the telephone line sent the audio.
- `calls/<call_id>/<seq>.flac` is the recording of one thing that a party said, named after the `seq` of the `line.said` event: the `line.said` event with `seq` 16 writes `calls/<call_id>/16.flac`. With debug events on, a turn that the music model drops as music has a recording too, named after the `seq` of the `music.dropped` event. To play the recording of one line, click the line in the transcript of `voice-agent attach`.
- `daemon.log` is the daemon log, when `voice-agent setup` runs the daemon.
- `daemon.sock` is the control socket, the file through which a program sends commands to the daemon. Only your user account can open the control socket.

The daemon records a call while `audio.save` is true, and records a practice call from `voice-agent mictest --audio-save`. A `call.assist` request can set `audio.save` during the call.

[docs/protocol.md](docs/protocol.md) describes the commands of the control socket. Read the protocol description before you write a program that starts or steers calls.

## Conduct

The agent does not volunteer that the agent is an artificial intelligence (AI). When the other person sincerely asks whether the agent is an AI, the agent says that the agent is an AI. Do not use the agent to pretend to be a real person or a real company.

## License

voice-agent is free software under the GNU General Public License (GPL), version 3 or any later version. [LICENSE](LICENSE) holds the text of the license. The reason for the GPL is [PJSIP](https://www.pjsip.org), the library that places the telephone calls. PJSIP is under the GPL, version 2 or any later version.
