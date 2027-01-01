// The messages of the daemon that the page reads. `openrpc/requests.json` and
// `openrpc/events.json` in the daemon define every message.

export const PROTOCOL_VERSION = 5;

export type Party = "other" | "agent" | "user" | "claude" | "daemon";

export interface AudioSettings {
  input_mode: string;
  output_mode: "agent" | "user" | "none";
  save?: boolean;
}

export interface Brief {
  goal: string;
  may_give_out?: Record<string, string | number>;
  private_fact?: Record<string, { source: "text" | "keychain" }>;
  principal_name?: string | null;
  assist_request_allowed?: boolean;
}

export interface AssistOpen {
  assist_id: number;
  mode: string;
  reason: string;
  needed: string[];
}

/** One entry of `call.list`. */
export interface Call {
  call_id: string;
  to: string | null;
  state: string;
  start_time: string | null;
  end_time: string | null;
  goal: string | null;
  audio: AudioSettings;
  last_said: { by: Party; text: string } | null;
  assist_open: AssistOpen[];
}

interface EventBase {
  time: string;
  seq: number;
}

export type CallEvent = EventBase &
  (
    | {
        type: "call.started";
        to: string;
        brief: Brief;
        audio: AudioSettings;
        debug: boolean;
      }
    | { type: "call.state"; state: string }
    | { type: "call.stopped"; by: Party; code: string; reason: string }
    | { type: "call.error"; code: string; reason: string }
    | {
        type: "call.verdict";
        outcome: string;
        summary: string;
        fact: { description: string; value: string }[];
        next_step: string | null;
      }
    | {
        type: "line.said";
        by: Party;
        text: string;
        audio_path: string | null;
      }
    | {
        type: "line.keys";
        by: Party;
        keys: string | null;
        fact: string | null;
      }
    | {
        type: "line.interrupted";
        said_seq: number;
        played_ms: number;
        unplayed_said_seq: number[];
      }
    | { type: "reply.latency"; latency_ms: Record<string, number | null> }
    | {
        type: "assist.request";
        assist_id: number;
        mode: string;
        reason: string;
        needed: string[];
        timeout_s: number | null;
      }
    | { type: "assist.timeout"; assist_id: number }
    | {
        type: "assist.action";
        by: Party;
        assist_id: number | null;
        text: string | null;
        brief: unknown;
        audio: Partial<AudioSettings> | null;
        debug: boolean | null;
        keys: string | null;
      }
    | { type: "audio.modify"; by: Party; audio: AudioSettings }
    | {
        type: "audio.levels";
        from_line: number;
        to_line: number;
        is_speech: boolean;
      }
    | {
        type: "debug.detail";
        code: string;
        detail: { heard?: string; audio_path?: string | null };
      }
  );

export type EventOf<Type extends CallEvent["type"]> = Extract<
  CallEvent,
  { type: Type }
>;
