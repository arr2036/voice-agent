// How the page words the events of a call. The wording matches the terminal
// interface, `transcript.py` in the daemon.
import type { AudioSettings, Call, CallEvent, Party } from "./protocol";

export type Tone =
  | "other"
  | "agent"
  | "user"
  | "assist"
  | "hold"
  | "quiet"
  | "bad"
  | "good"
  | "strong";

/** One line of the transcript. `speaker` is set for words that a party said,
 * and `more` holds the further lines of a verdict. */
export interface Line {
  text: string;
  tone: Tone;
  speaker?: string;
  label?: string;
  more?: { label: string; text: string }[];
}

const SPEAKERS: Partial<Record<Party, { name: string; tone: Tone }>> = {
  other: { name: "Them", tone: "other" },
  agent: { name: "Agent", tone: "agent" },
  user: { name: "You", tone: "user" },
};

const LATENCY_STEPS: [string, string][] = [
  ["first sound", "first_sound"],
  ["turn", "turn"],
  ["transcribe", "transcribe"],
  ["Claude", "claude"],
  ["speech", "speech"],
  ["keys", "keys"],
];

function latencyText(latency: Record<string, number | null>): string {
  const steps = LATENCY_STEPS.filter(([, name]) => latency[name] != null)
    .map(([label, name]) => `${label} ${latency[name]} ms`)
    .join(", ");
  let outcome = "interrupted before Claude answered";
  if (latency.first_sound != null) outcome = "spoke";
  else if (latency.keys != null) outcome = "pressed keys";
  else if (latency.claude != null) outcome = "stayed silent";
  return `${outcome}: ${steps}`;
}

type AudioMode = "paused" | "take_over" | "listen_in" | "agent";

function audioMode(audio: AudioSettings): AudioMode {
  if (audio.output_mode === "none") return "paused";
  if (audio.output_mode === "user") return "take_over";
  return audio.input_mode.includes("user") ? "listen_in" : "agent";
}

/** The line for a change of the audio settings. */
export function audioChangeText(
  before: AudioSettings,
  after: AudioSettings,
): string {
  const old = audioMode(before);
  const now = audioMode(after);
  if (old === now) {
    if (before.input_mode !== after.input_mode) {
      return after.input_mode.includes("user")
        ? "User began listening"
        : "User stopped listening";
    }
    if (before.save !== after.save) {
      return after.save ? "Started recording" : "Stopped recording";
    }
    return "Changed audio";
  }
  if (now === "paused") return "Call paused";
  if (now === "take_over") return "User took over";
  if (old === "paused") {
    return now === "listen_in"
      ? "Call resumed, user listening"
      : "Call resumed";
  }
  if (old === "take_over") {
    return now === "listen_in"
      ? "User handed the call back and kept listening"
      : "User handed the call back";
  }
  return now === "listen_in"
    ? "User began listening"
    : "User stopped listening";
}

/** Whether the agent or Claude asks the user to take the call over. */
export function takeOverIsAsked(event: CallEvent): boolean {
  if (event.type === "assist.request") return event.mode === "take_over";
  return (
    event.type === "assist.action" &&
    event.by === "claude" &&
    event.audio?.output_mode === "user"
  );
}

/** Whether the agent or Claude asks the user to listen. */
export function listenInIsAsked(event: CallEvent): boolean {
  if (event.type === "assist.request") return event.mode === "listen_in";
  return (
    event.type === "assist.action" &&
    event.by === "claude" &&
    !takeOverIsAsked(event) &&
    (event.audio?.input_mode ?? "").includes("user")
  );
}

const ASKS: Record<string, string> = {
  text: "Agent asks for help",
  listen_in: "Agent asks you to listen in",
  take_over: "Agent asks you to take over",
};

const OUTCOMES: Record<string, { label: string; tone: Tone }> = {
  met: { label: "Goal met", tone: "good" },
  partly_met: { label: "Goal partly met", tone: "assist" },
  not_met: { label: "Goal not met", tone: "bad" },
  voicemail: { label: "Reached voicemail", tone: "assist" },
  nobody_reached: { label: "Nobody reached", tone: "assist" },
};

/** The line for an event, or null for an event that the page does not show.
 * `before` and `isOnHold` are the state of the call before the event. */
export function eventLine(
  event: CallEvent,
  before: AudioSettings,
  isOnHold: boolean,
): Line | null {
  switch (event.type) {
    case "line.said": {
      const speaker = SPEAKERS[event.by];
      return {
        speaker: speaker?.name ?? event.by,
        tone: speaker?.tone ?? "quiet",
        text: event.text,
      };
    }
    case "line.keys":
      // The event names a private fact instead of the keys.
      return {
        tone: SPEAKERS[event.by]?.tone ?? "assist",
        text: `Keys pressed by ${event.by}: ${event.keys ?? `[${event.fact}]`}`,
      };
    case "line.interrupted":
      return { tone: "quiet", text: `Cut off after ${event.played_ms} ms` };
    case "reply.latency":
      return { tone: "quiet", text: latencyText(event.latency_ms) };
    case "debug.detail":
      return event.code === "music.dropped"
        ? { tone: "hold", text: `Dropped as music: ${event.detail.heard}` }
        : null;
    case "call.state":
      if (event.state === "listening.hold" && !isOnHold) {
        return { tone: "hold", text: "On hold: music started" };
      }
      if (isOnHold && ["listening.speech", "ended"].includes(event.state)) {
        return { tone: "hold", text: "Off hold" };
      }
      return null;
    case "assist.timeout":
      return { tone: "assist", text: "Nobody answered the agent in time" };
    case "assist.request": {
      const wait =
        event.timeout_s === null ? "" : ` (waits ${event.timeout_s} s)`;
      return {
        tone: "assist",
        text: `${ASKS[event.mode]}${wait}: ${event.reason}`,
      };
    }
    case "assist.action": {
      if (takeOverIsAsked(event)) {
        return {
          tone: "assist",
          text: `Claude asks you to take over: ${event.text || "no reason given"}`,
        };
      }
      const changed = (["brief", "audio", "debug", "keys"] as const)
        .filter((name) => event[name] != null)
        .join(", ");
      return {
        tone: "assist",
        text: `Assist from ${event.by}: ${event.text || `changed ${changed}`}`,
      };
    }
    case "audio.modify":
      return { tone: "assist", text: audioChangeText(before, event.audio) };
    case "call.stopped":
      return {
        tone: "strong",
        text: `Stopped by ${event.by} (${event.code}): ${event.reason}`,
      };
    case "call.error":
      return { tone: "bad", text: `Error (${event.code}): ${event.reason}` };
    case "call.verdict": {
      const outcome = OUTCOMES[event.outcome];
      return {
        tone: outcome?.tone ?? "strong",
        label: outcome?.label ?? event.outcome,
        text: event.summary,
        more: [
          ...event.fact.map((fact) => ({
            label: fact.description,
            text: fact.value,
          })),
          ...(event.next_step === null
            ? []
            : [{ label: "Next step", text: event.next_step }]),
        ],
      };
    }
    default:
      return null;
  }
}

/** The party whose voice the recording of an event holds, or null. */
export function recordedBy(event: CallEvent): Party | null {
  if (event.type === "debug.detail") {
    return event.detail.audio_path ? "other" : null;
  }
  return event.type === "line.said" && event.audio_path ? event.by : null;
}

/** The time since the start of the call, such as 01:05. */
export function elapsedText(start: string, time: string): string {
  const seconds = Math.max(
    0,
    Math.floor((Date.parse(time) - Date.parse(start)) / 1000),
  );
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${pad(Math.floor(seconds / 60))}:${pad(seconds % 60)}`;
}

/** The state of a call, for a person. */
export function stateText(state: string): string {
  const names: Record<string, string> = {
    ringing: "Ringing",
    "listening.speech": "Listening",
    "listening.hold": "On hold",
    "listening.paused": "Paused",
    "listening.user": "You have the call",
    speaking: "Speaking",
    ended: "Ended",
  };
  return names[state] ?? state;
}

/** What happens on a call, and whether the user hears it. */
export function statusText(state: string, audio: AudioSettings): string {
  const isListening =
    audio.input_mode.includes("user") && audio.output_mode !== "user";
  return (
    stateText(state) +
    (isListening && state !== "ended" ? ", you are listening in" : "")
  );
}

/** Whom a new call reaches. */
export type CalleeKind = "phone" | "address" | "simulated" | "local";

/** The kind of the `to` of an earlier call, or of a new call without one. */
export function calleeKind(to: string | null | undefined): CalleeKind {
  if (to?.startsWith("simulated:")) return "simulated";
  if (to?.startsWith("local:")) return "local";
  return !to || to.startsWith("tel:") ? "phone" : "address";
}

/** The `to` of a `call.start` request for the text of the To box. Worked
 * example: "+1 (613) 555-0142" becomes "tel:+16135550142". */
export function toAddress(text: string): string {
  const trimmed = text.trim();
  if (trimmed.includes(":")) return trimmed;
  return `tel:${trimmed.replace(/[^\d+]/g, "")}`;
}

/** The text of the To box for the `to` of a call. */
export function addressText(to: string | null | undefined): string {
  return to?.startsWith("tel:") ? to.slice("tel:".length) : (to ?? "");
}

/** Applies an event to an entry of the list, as `summary.py` does. */
export function callUpdate(call: Call, event: CallEvent): void {
  call.start_time ??= event.time;
  switch (event.type) {
    case "call.started":
      call.to = event.to;
      call.goal = event.brief.goal;
      call.audio = event.audio;
      break;
    case "call.state":
      call.state = event.state;
      if (event.state === "ended") {
        call.end_time = event.time;
        call.assist_open = [];
      }
      break;
    case "audio.modify":
      call.audio = event.audio;
      if (event.audio.output_mode === "user") {
        // The take-over answers every request for a take-over.
        call.assist_open = call.assist_open.filter(
          (request) => request.mode !== "take_over",
        );
      }
      break;
    case "assist.request":
      if (event.mode !== "listen_in") {
        const { assist_id, mode, reason, needed } = event;
        call.assist_open = [
          ...call.assist_open,
          { assist_id, mode, reason, needed },
        ];
      }
      break;
    case "assist.action":
    case "assist.timeout":
      call.assist_open = call.assist_open.filter(
        (request) => request.assist_id !== event.assist_id,
      );
      break;
    case "line.said":
      call.last_said = { by: event.by, text: event.text };
      break;
  }
}

/** A call that the list has only just heard of. */
export function callCreate(callId: string): Call {
  return {
    call_id: callId,
    to: null,
    state: "listening.speech",
    start_time: null,
    end_time: null,
    goal: null,
    audio: { input_mode: "agent", output_mode: "agent" },
    last_said: null,
    assist_open: [],
  };
}

/** Running calls first, then the newest first. A call ID is the start time. */
export function callsSort(calls: Call[]): Call[] {
  const isEnded = (call: Call) => (call.state === "ended" ? 1 : 0);
  return calls.toSorted(
    (a, b) => isEnded(a) - isEnded(b) || (a.call_id < b.call_id ? 1 : -1),
  );
}
