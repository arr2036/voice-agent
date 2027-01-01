// The events of one call, as the lines of the transcript.
import { createSignal, createStore } from "solid-js";
import type { App } from "./app";
import { recordingPlay } from "./audio";
import type { AudioSettings, CallEvent, EventOf, Party } from "./protocol";
import { Session } from "./session";
import {
  elapsedText,
  eventLine,
  type Line,
  recordedBy,
  takeOverIsAsked,
} from "./words";

// The daemon sends the levels this often, which a phone network can carry.
const LEVELS = { resolution_db: 2, max_refresh_hz: 10 };
const AGENT_ALONE: AudioSettings = {
  input_mode: "agent",
  output_mode: "agent",
};
// Longer than the daemon waits for Claude.
const VERDICT_LIMIT_S = 180;

export interface FeedLine extends Line {
  seq: number;
  time: string;
  recorded: Party | null;
}

/** A request to take the call over that waits for an answer. Claude takes no
 * answer, so a request from Claude has no `assistId`. */
export interface TakeOverRequest {
  seq: number;
  assistId: number | null;
}

export function createFeed(app: App, callId: string) {
  const [store, setStore] = createStore<{ lines: FeedLine[] }>({ lines: [] });
  const [started, setStarted] = createSignal<EventOf<"call.started"> | null>(
    null,
  );
  const [state, setState] = createSignal("");
  const [audio, setAudio] = createSignal(AGENT_ALONE);
  const [levels, setLevels] = createSignal({ from: 0, to: 0, isSpeech: false });
  const [asked, setAsked] = createSignal<TakeOverRequest | null>(null);
  const [playingSeq, setPlayingSeq] = createSignal<number | null>(null);
  const [isReplaying, setIsReplaying] = createSignal(false);
  const [isLoaded, setIsLoaded] = createSignal(false);

  let startTime = "";
  let settings = AGENT_ALONE;
  let isLocal = false;
  let isOnHold = false;
  let isEnded = false;
  let lastSeq = 0;
  // The newest event when the page subscribed. Unknown until the reply.
  let replayEnd = Number.POSITIVE_INFINITY;
  let stateNow = "";
  let request: TakeOverRequest | null = null;
  let playback: AbortController | null = null;
  // Lines wait here until the daemon has replayed the log, so that a long
  // call does not draw line by line.
  let waiting: FeedLine[] = [];

  const session = new Session(app.token(), (_callId, event) => {
    if (event) take(event);
    else void verdictWait();
  });

  function requestSet(next: TakeOverRequest | null): void {
    request = next;
    setAsked(next);
  }

  function isAnswer(event: CallEvent): boolean {
    if (event.type === "assist.action" || event.type === "assist.timeout") {
      return request?.assistId != null && event.assist_id === request.assistId;
    }
    return (
      (event.type === "audio.modify" && event.audio.output_mode === "user") ||
      (event.type === "call.state" && event.state === "ended")
    );
  }

  function take(event: CallEvent): void {
    if (event.type === "audio.levels") {
      setLevels({
        from: event.from_line,
        to: event.to_line,
        isSpeech: event.is_speech,
      });
      return;
    }
    const before = settings;
    const wasOnHold = isOnHold;
    lastSeq = event.seq;
    switch (event.type) {
      case "call.started":
        startTime = event.time;
        isLocal = event.to.startsWith("local:");
        settings = event.audio;
        setStarted(event);
        setAudio(event.audio);
        break;
      case "call.state":
        stateNow = event.state;
        setState(event.state);
        // The agent can speak during a hold, and the call stays on hold until
        // the agent listens for speech again.
        if (
          ["listening.hold", "listening.speech", "ended"].includes(event.state)
        ) {
          isOnHold = event.state === "listening.hold";
        }
        if (event.state === "ended") {
          isEnded = true;
          setLevels({ from: 0, to: 0, isSpeech: false });
        }
        break;
      case "audio.modify":
        settings = event.audio;
        setAudio(event.audio);
        break;
      case "line.interrupted": {
        // Nobody heard the queued pieces.
        const unplayed = new Set(event.unplayed_said_seq);
        waiting = waiting.filter((line) => !unplayed.has(line.seq));
        setStore((draft) => {
          draft.lines = draft.lines.filter((line) => !unplayed.has(line.seq));
        });
        break;
      }
    }
    if (takeOverIsAsked(event) && settings.output_mode !== "user") {
      requestSet({
        seq: event.seq,
        assistId: event.type === "assist.request" ? event.assist_id : null,
      });
    } else if (request !== null && isAnswer(event)) {
      requestSet(null);
    }
    const line = eventLine(event, before, wasOnHold);
    if (line) {
      waiting.push({
        ...line,
        seq: event.seq,
        time: elapsedText(startTime || event.time, event.time),
        recorded: recordedBy(event),
      });
    }
    if (event.seq >= replayEnd) linesShow();
  }

  function linesShow(): void {
    const lines = waiting;
    waiting = [];
    setStore((draft) => {
      draft.lines.push(...lines);
    });
    setIsLoaded(true);
    // A `local:` call rings until the page that looks at the call answers.
    if (isLocal && stateNow === "ringing" && app.audio.callId() !== callId) {
      void app.audio.answer(callId);
    }
  }

  /** The subscription of a call ends before Claude has judged the call. */
  async function verdictWait(): Promise<void> {
    linesShow();
    try {
      const reply = await session.request<{ event: CallEvent[] }>("call.wait", {
        call_id: callId,
        seq_pos: lastSeq,
        event: { "call.verdict": {} },
        timeout_s: VERDICT_LIMIT_S,
      });
      for (const event of reply.event) take(event);
    } catch {
      // The page has left the call, or the daemon has stopped.
    }
  }

  async function play(seq: number, signal: AbortSignal): Promise<void> {
    const response = await session.get(`/recording/${callId}/${seq}`);
    if (!response.ok) {
      app.notify("The recording of the line is not written yet");
      return;
    }
    const recording = await response.arrayBuffer();
    if (signal.aborted) return;
    const isOther =
      store.lines.find((line) => line.seq === seq)?.recorded === "other";
    setPlayingSeq(seq);
    await recordingPlay(
      recording,
      app.audio.devices(),
      (level) => {
        // A live call keeps the meters.
        if (!isEnded) return;
        setLevels({
          from: isOther ? level : 0,
          to: isOther ? 0 : level,
          isSpeech: false,
        });
      },
      signal,
    );
  }

  /** Plays the recordings of the events in turn, in place of what plays. */
  async function playAll(seqs: number[], isReplay: boolean): Promise<void> {
    playback?.abort();
    const mine = new AbortController();
    playback = mine;
    setIsReplaying(isReplay);
    try {
      for (const seq of seqs) {
        if (mine.signal.aborted) break;
        await play(seq, mine.signal);
      }
    } catch (error) {
      if (!mine.signal.aborted) app.fail(error);
    } finally {
      if (playback === mine) {
        playback = null;
        setPlayingSeq(null);
        setIsReplaying(false);
      }
    }
  }

  return {
    callId,
    lines: () => store.lines,
    started,
    state,
    audio,
    levels,
    asked,
    playingSeq,
    isReplaying,
    isLoaded,

    async open(): Promise<void> {
      try {
        await session.open();
        const reply = await session.request<{ seq_pos: number }>(
          "call.subscribe",
          {
            call_id: callId,
            seq_pos: 0,
            event: {
              ...Object.fromEntries(
                [
                  "call.started",
                  "call.state",
                  "call.stopped",
                  "call.error",
                  "call.verdict",
                  "line.said",
                  "line.keys",
                  "line.interrupted",
                  "reply.latency",
                  "assist.request",
                  "assist.action",
                  "assist.timeout",
                  "audio.modify",
                  "debug.detail",
                ].map((name) => [name, {}]),
              ),
              "audio.levels": LEVELS,
            },
          },
        );
        replayEnd = reply.seq_pos;
        if (lastSeq >= replayEnd) linesShow();
      } catch (error) {
        app.fail(error);
      }
    },

    close(): void {
      playback?.abort();
      session.close();
    },

    lineToggle(seq: number): void {
      if (playingSeq() === seq) playback?.abort();
      else void playAll([seq], false);
    },

    replayToggle(): void {
      if (isReplaying()) {
        playback?.abort();
        return;
      }
      void playAll(
        store.lines.filter((line) => line.recorded).map((line) => line.seq),
        true,
      );
    },

    /** Hides the request, for a request that takes no answer. */
    askedClose: () => requestSet(null),
  };
}

export type Feed = ReturnType<typeof createFeed>;
