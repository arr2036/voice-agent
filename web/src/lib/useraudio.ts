// What the user of this page does on the calls: listen in, take over, or
// answer a `local:` call. One call at a time has the audio of the page.
import { createSignal } from "solid-js";
import { type AudioDevices, CallAudio, type Levels } from "./audio";
import type { CallEvent } from "./protocol";
import { DaemonError, type Session } from "./session";

export type UserMode = "agent" | "listen_in" | "take_over";

export const GAIN_STEP_DB = 3;
export const GAIN_MIN_DB = -20;
export const GAIN_MAX_DB = 30;

const DEVICES_KEY = "voice-agent.devices";

function devicesLoad(): AudioDevices {
  const defaults: AudioDevices = { input: "", output: "", isMuteOn: false };
  try {
    return {
      ...defaults,
      ...JSON.parse(localStorage.getItem(DEVICES_KEY) ?? "{}"),
    };
  } catch {
    return defaults;
  }
}

export function createUserAudio(fail: (error: unknown) => void) {
  const [callId, setCallId] = createSignal<string | null>(null);
  const [takenId, setTakenId] = createSignal<string | null>(null);
  const [levels, setLevels] = createSignal<Levels>([0, 0]);
  const [gainDb, setGainDb] = createSignal(0);
  const [devices, setDevices] = createSignal(devicesLoad());
  const [isChanging, setIsChanging] = createSignal(false);

  // A signal changes only after the current step, so the steps below read
  // these.
  let session: Session | null = null;
  let audio: CallAudio | null = null;
  let taken: string | null = null;
  let takenSeq = 0;
  let gain = 0;
  let chosen = devicesLoad();
  let wantsListen = false;
  let wakeLock: WakeLockSentinel | null = null;
  // One change at a time opens or closes the audio.
  let queue: Promise<unknown> = Promise.resolve();

  function show(): void {
    setCallId(audio?.callId ?? null);
    setTakenId(taken);
  }

  /** Keeps the screen of a phone on. A phone that locks drops the connection,
   * and the daemon then ends a call that the user has taken over. */
  async function screenHold(): Promise<void> {
    if (audio === null) {
      await wakeLock?.release().catch(() => undefined);
      wakeLock = null;
    } else if (wakeLock === null || wakeLock.released) {
      wakeLock =
        (await navigator.wakeLock?.request("screen").catch(() => null)) ?? null;
    }
  }

  async function close(): Promise<void> {
    const old = audio;
    audio = null;
    if (old === null) return;
    old.close();
    setLevels([0, 0]);
    await session
      ?.request("audio.close", { call_id: old.callId })
      .catch(() => undefined);
  }

  async function open(id: string, isCallee: boolean): Promise<void> {
    if (audio?.callId === id) return;
    await close();
    if (session === null) throw new DaemonError("not connected to the daemon");
    const opened = new CallAudio({
      session,
      callId: id,
      isCallee,
      devices: chosen,
      gainDb: gain,
      onLevels: setLevels,
      onEnded: () => {
        if (audio !== opened) return;
        void change(close);
      },
    });
    try {
      await opened.open();
    } catch (error) {
      opened.close();
      throw error;
    }
    audio = opened;
  }

  async function handBack(): Promise<void> {
    const id = taken;
    taken = null;
    audio?.microphoneClose();
    await session?.request("call.assist", {
      call_id: id,
      audio: { output_mode: "agent" },
    });
  }

  function change(step: () => Promise<void>): Promise<void> {
    const next = queue.then(async () => {
      setIsChanging(true);
      try {
        await step();
      } catch (error) {
        fail(error);
      } finally {
        show();
        setIsChanging(false);
        await screenHold();
      }
    });
    queue = next;
    return next;
  }

  const mode = (id: string): UserMode => {
    if (takenId() === id) return "take_over";
    return callId() === id ? "listen_in" : "agent";
  };

  return {
    callId,
    takenId,
    levels,
    gainDb,
    devices,
    isChanging,
    mode,
    wantsListen: () => wantsListen,

    /** Changes what the user does on a call. A take-over mutes the agent
     * before the microphone opens, because the user wants to stop the agent
     * even when the microphone then fails to open. */
    modeSet(id: string, target: UserMode, assistId?: number): Promise<void> {
      wantsListen = target !== "agent";
      return change(async () => {
        if (target === "take_over") {
          if (taken !== null && taken !== id) await handBack();
          const reply = await session?.request<{ seq: number }>("call.assist", {
            call_id: id,
            audio: { output_mode: "user" },
            ...(assistId === undefined ? {} : { assist_id: assistId }),
          });
          taken = id;
          takenSeq = reply?.seq ?? 0;
          show();
          await open(id, false);
          await audio?.microphoneOpen();
          return;
        }
        if (taken === id) await handBack();
        if (target === "agent") await close();
        else await open(id, false);
      });
    },

    answer(id: string): Promise<void> {
      return change(() => open(id, true));
    },

    gainStep(stepDb: number): void {
      gain = Math.max(GAIN_MIN_DB, Math.min(GAIN_MAX_DB, gain + stepDb));
      audio?.gainSet(gain);
      setGainDb(gain);
    },

    devicesSet(next: AudioDevices): Promise<void> {
      chosen = next;
      setDevices(next);
      localStorage.setItem(DEVICES_KEY, JSON.stringify(next));
      return change(async () => {
        const open_ = audio;
        // Another client would become the other person of a `local:` call that
        // the page leaves, so the devices of such a call stay.
        if (open_ === null || open_.isCallee) return;
        await close();
        await open(open_.callId, false);
        if (taken === open_.callId) await audio?.microphoneOpen();
      });
    },

    /** Another client can pause a call that this page has taken over, or hand
     * the call back. */
    eventTake(id: string, event: CallEvent): void {
      if (id !== taken) return;
      const isOver =
        (event.type === "audio.modify" &&
          event.seq > takenSeq &&
          event.audio.output_mode !== "user") ||
        (event.type === "call.state" && event.state === "ended");
      if (!isOver) return;
      taken = null;
      audio?.microphoneClose();
      show();
    },

    sessionSet(next: Session | null): void {
      session = next;
      if (next !== null) return;
      // The end of the session ended the audio and the take-over.
      taken = null;
      audio?.close();
      audio = null;
      setLevels([0, 0]);
      show();
      void screenHold();
    },
  };
}

export type UserAudio = ReturnType<typeof createUserAudio>;
