// The microphone and the speaker of the browser on a call, and the player of
// recordings.
import { isPhone, Output } from "./output";
import { limit, PcmFramer, pcmFrom, peakOf, Resampler } from "./resample";
import { DaemonError, type Session } from "./session";
import type { PlayerOptions } from "./worklet";
import workletUrl from "./worklet.ts?worker&url";

// One frame of a voice is 32 ms at either rate.
const OTHER_FRAME = 512;
const AGENT_FRAME = 768;
const MICROPHONE_RATE = 16000;
// Each piece of the microphone is one request, so a piece is longer than a
// frame.
const PIECE_SAMPLES = 1024;
// Pieces that wait for the network. A network that stalls for longer loses
// audio, because late words would reach the other person far too late.
const PIECES_WAITING_MAX = 12;
// A phone network delivers audio less evenly than a cable.
const PREBUFFER_S = 0.13;
const LIMIT_S = 0.6;
// A voice louder than about -40 dB mutes the microphone of a user without
// headphones, until this long after the voice.
const MUTE_LEVEL = 0.01;
const MUTE_TAIL_MS = 300;
// How long the audio of the browser can take to start after a tap.
const START_LIMIT_MS = 3000;

export interface AudioDevices {
  input: string;
  output: string;
  /** The name of the chosen output of a phone, or "" for the default. */
  outputLabel: string;
  /** Mutes the microphone while the speaker plays a voice. */
  isMuteOn: boolean;
}

export type Levels = [fromLine: number, toLine: number];

let context: AudioContext | undefined;
let output: Output | undefined;
let worklet: Promise<void> | undefined;
let audioType: "playback" | "play-and-record" = "playback";

/** Tells an iPhone what the page does with audio. A page that says nothing
 * goes silent with the Silent switch as soon as the microphone closes:
 * https://github.com/WebKit/WebKit/blob/86b56ec50b12315889a7b8594dde13fba683647a/Source/WebCore/platform/audio/cocoa/MediaSessionManagerCocoa.mm#L188-L204 */
function audioTypeSet(type: typeof audioType): void {
  audioType = type;
  const { audioSession } = navigator as Navigator & {
    audioSession?: { type: string };
  };
  if (audioSession) audioSession.type = type;
}

/** Starts the audio of the page. A browser plays audio only after a tap, so
 * each button that can lead to audio calls the function at once. */
export function audioUnlock(): void {
  context ??= contextCreate();
  output ??= new Output(context);
  worklet ??= context.audioWorklet.addModule(workletUrl);
  worklet.catch(() => undefined);
  if (context.state !== "running") context.resume().catch(() => undefined);
}

function contextCreate(): AudioContext {
  audioTypeSet("playback");
  const created = new AudioContext({ latencyHint: "interactive" });
  // A phone interrupts the audio, for example for another phone call.
  created.addEventListener("statechange", () => {
    if (created.state !== "running") created.resume().catch(() => undefined);
  });
  return created;
}

/** Plays on the chosen output, or on the default output when the chosen
 * output is gone. An iPhone has the earpiece only while the page has the
 * microphone. */
async function outputApply(devices: AudioDevices): Promise<void> {
  const isDefault = isPhone() && audioType === "playback";
  // Safari takes the id of an output only after the page has read the list.
  const all = (await navigator.mediaDevices?.enumerateDevices()) ?? [];
  const deviceId =
    !isDefault && all.some((one) => one.deviceId === devices.output)
      ? devices.output
      : "";
  try {
    await output?.choose(deviceId);
  } catch {
    throw new DaemonError("the speaker did not open, choose another");
  }
}

async function contextReady(): Promise<{
  audio: AudioContext;
  speaker: AudioNode;
}> {
  audioUnlock();
  if (!context || !output) throw new DaemonError("this browser has no audio");
  await worklet;
  await started(context);
  return { audio: context, speaker: output.input };
}

/** Waits until the audio runs. Safari takes a moment to start the audio after
 * the tap, and never starts the audio without a tap. */
function started(audio: AudioContext): Promise<void> {
  return new Promise((resolve, reject) => {
    const check = () => {
      if (audio.state !== "running") return;
      clearTimeout(timer);
      audio.removeEventListener("statechange", check);
      resolve();
    };
    const timer = setTimeout(() => {
      audio.removeEventListener("statechange", check);
      reject(new DaemonError("the browser blocks the audio, tap again"));
    }, START_LIMIT_MS);
    audio.addEventListener("statechange", check);
    audio.resume().then(check, () => undefined);
    check();
  });
}

export interface CallAudioOptions {
  session: Session;
  callId: string;
  /** The user is the other person of a `local:` call. */
  isCallee: boolean;
  devices: AudioDevices;
  gainDb: number;
  onLevels: (levels: Levels) => void;
  /** Runs when the audio goes on, but not on the chosen output. */
  onProblem: (error: unknown) => void;
  /** Runs when the daemon ends the audio. */
  onEnded: () => void;
}

/** The audio of the user on one call. */
export class CallAudio {
  readonly callId: string;
  readonly isCallee: boolean;
  private gain = 1;
  private player?: AudioWorkletNode;
  private microphone?: { stop: () => void };
  private isSending = false;
  private microphonePath = "";
  private piecesSent = 0;
  private piecesWaiting = 0;
  private played: Levels = [0, 0];
  private spoken = 0;
  private mutedUntil = 0;
  private isMuted = false;
  private isClosed = false;

  constructor(private options: CallAudioOptions) {
    this.callId = options.callId;
    this.isCallee = options.isCallee;
    this.gainSet(options.gainDb);
  }

  async open(): Promise<void> {
    const { audio, speaker } = await contextReady();
    // Ask for the microphone before the call hears that the user answers.
    if (this.isCallee) await this.microphoneOpen();
    else if (isPhone() && this.options.devices.outputLabel) {
      await this.captureOpen().catch(this.options.onProblem);
    }
    await outputApply(this.options.devices);
    const { session, callId } = this.options;
    const paths = await session.request<
      Record<"other" | "agent" | "microphone", { path: string }>
    >("audio.open", { call_id: callId });
    this.microphonePath = paths.microphone.path;
    const options: PlayerOptions = {
      prebufferSamples: PREBUFFER_S * audio.sampleRate,
      limitSamples: LIMIT_S * audio.sampleRate,
    };
    this.player = new AudioWorkletNode(audio, "player", {
      numberOfInputs: 0,
      processorOptions: options,
    });
    this.player.port.onmessage = ({ data }: MessageEvent<Levels>) => {
      this.played = data;
      if (Math.max(...data) > MUTE_LEVEL) {
        this.mutedUntil = performance.now() + MUTE_TAIL_MS;
      }
      this.levelsReport();
    };
    this.player.connect(speaker);
    // Safari reports the response of a voice only once the voice has sound,
    // which a call that rings does not have yet, so nothing waits here.
    void this.voicesPlay(
      [session.get(paths.other.path), session.get(paths.agent.path)],
      audio.sampleRate,
    );
  }

  /** Starts to send the microphone to the other person. */
  async microphoneOpen(): Promise<void> {
    await this.captureOpen();
    this.isSending = true;
  }

  /** Stops sending the microphone. A phone moves the sound to another speaker
   * when a page closes the microphone, so on a phone the microphone stays open
   * until the audio of the call closes, and the page drops what it hears. */
  microphoneStop(): void {
    this.isSending = false;
    this.spoken = 0;
    if (!isPhone()) this.captureClose();
  }

  /** Opens the microphone, and sends nothing yet. */
  async captureOpen(): Promise<void> {
    if (this.microphone) return;
    const { audio } = await contextReady();
    const { input } = this.options.devices;
    audioTypeSet("play-and-record");
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: input ? { exact: input } : undefined,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (error) {
      audioTypeSet("playback");
      const isRefused =
        error instanceof DOMException && error.name === "NotAllowedError";
      throw new DaemonError(
        isRefused
          ? "the browser may not use the microphone, allow the microphone for this page"
          : "the microphone did not open, choose another",
      );
    }
    if (this.isClosed) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    const source = audio.createMediaStreamSource(stream);
    const recorder = new AudioWorkletNode(audio, "recorder", {
      numberOfOutputs: 0,
    });
    const resampler = new Resampler(audio.sampleRate, MICROPHONE_RATE);
    let piece = new Float32Array(PIECE_SAMPLES);
    let filled = 0;
    recorder.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
      if (!this.isSending) return;
      for (const sample of resampler.push(data)) {
        piece[filled++] = sample;
        if (filled < PIECE_SAMPLES) continue;
        this.pieceSend(piece);
        piece = new Float32Array(PIECE_SAMPLES);
        filled = 0;
      }
    };
    source.connect(recorder);
    this.microphone = {
      stop: () => {
        recorder.port.onmessage = null;
        source.disconnect();
        for (const track of stream.getTracks()) track.stop();
      },
    };
    await outputApply(this.options.devices);
  }

  /** Moves the sound of a phone to the output of `devices`. */
  async outputMove(devices: AudioDevices): Promise<void> {
    const isOtherMicrophone = devices.input !== this.options.devices.input;
    // The speaker of a phone plays without the microphone.
    const isNeeded = devices.outputLabel !== "" || this.microphone;
    this.options = { ...this.options, devices };
    if (isOtherMicrophone) this.captureClose();
    if (isNeeded) await this.captureOpen();
    await outputApply(devices);
  }

  private captureClose(): void {
    this.microphone?.stop();
    this.microphone = undefined;
  }

  muteSet(isMuted: boolean): void {
    this.isMuted = isMuted;
  }

  gainSet(gainDb: number): void {
    this.gain = 10 ** (gainDb / 20);
  }

  close(): void {
    this.isClosed = true;
    this.captureClose();
    this.player?.disconnect();
    audioTypeSet("playback");
  }

  private pieceSend(piece: Float32Array): void {
    // The daemon numbers the microphone from the start of the audio session.
    if (!this.microphonePath || this.piecesWaiting >= PIECES_WAITING_MAX) {
      return;
    }
    const isEchoMuted =
      this.options.devices.isMuteOn && performance.now() < this.mutedUntil;
    // Silence goes out in place of the voice, because the microphone sets the
    // pace of a `local:` call.
    if (this.isMuted || isEchoMuted) piece.fill(0);
    this.spoken = peakOf(piece);
    this.levelsReport();
    this.piecesWaiting++;
    this.options.session
      .microphoneSend(
        `${this.microphonePath}/${this.piecesSent++}`,
        pcmFrom(piece),
      )
      .catch(() => undefined)
      .finally(() => this.piecesWaiting--);
  }

  private async voicesPlay(
    responses: Promise<Response>[],
    rate: number,
  ): Promise<void> {
    const upOther = new Resampler(16000, rate);
    const upAgent = new Resampler(24000, rate);
    // The two resamplers can end a frame a sample apart.
    let otherRest = new Float32Array(0);
    let agentRest = new Float32Array(0);
    try {
      const [others, agents] = (await Promise.all(responses)).map(
        (response, index) => {
          // The daemon refuses the voices of a call that has just ended.
          if (!response.ok || !response.body) throw new DaemonError("no voice");
          return framesRead(response.body, index ? AGENT_FRAME : OTHER_FRAME);
        },
      );
      // The two voices cover the same time, frame by frame.
      for await (const otherFrame of others) {
        const { done, value: agentFrame } = await agents.next();
        if (done) break;
        otherRest = joined(otherRest, upOther.push(otherFrame));
        agentRest = joined(agentRest, upAgent.push(agentFrame));
        const count = Math.min(otherRest.length, agentRest.length);
        if (count === 0) continue;
        const samples = new Float32Array(count);
        for (let index = 0; index < count; index++) {
          samples[index] = Math.max(
            -1,
            Math.min(1, limit(otherRest[index] * this.gain) + agentRest[index]),
          );
        }
        otherRest = otherRest.slice(count);
        agentRest = agentRest.slice(count);
        this.player?.port.postMessage(
          { samples, levels: [peakOf(otherFrame), peakOf(agentFrame)] },
          [samples.buffer],
        );
      }
    } catch {
      // The session has ended.
    }
    if (!this.isClosed) this.options.onEnded();
  }

  private levelsReport(): void {
    const [other, agent] = this.played;
    if (this.isCallee) this.options.onLevels([this.spoken, agent]);
    else if (this.isSending) this.options.onLevels([other, this.spoken]);
    else this.options.onLevels([other, agent]);
  }
}

function joined(
  first: Float32Array,
  second: Float32Array,
): Float32Array<ArrayBuffer> {
  const both = new Float32Array(first.length + second.length);
  both.set(first);
  both.set(second, first.length);
  return both;
}

async function* framesRead(
  stream: ReadableStream<Uint8Array>,
  frameSamples: number,
): AsyncGenerator<Float32Array> {
  const framer = new PcmFramer(frameSamples);
  const reader = stream.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      yield* framer.push(value);
    }
  } finally {
    reader.cancel().catch(() => undefined);
  }
}

/** Plays a recording, and returns once the recording has played, or once
 * `signal` stops the recording. */
export async function recordingPlay(
  recording: ArrayBuffer,
  devices: AudioDevices,
  onLevel: (level: number) => void,
  signal: AbortSignal,
): Promise<void> {
  const { audio, speaker } = await contextReady();
  await outputApply(devices);
  const buffer = await audio.decodeAudioData(recording);
  if (signal.aborted) return;
  const source = audio.createBufferSource();
  source.buffer = buffer;
  const meter = audio.createAnalyser();
  meter.fftSize = 1024;
  source.connect(meter);
  meter.connect(speaker);
  const samples = new Float32Array(meter.fftSize);
  let frame = 0;
  const measure = () => {
    meter.getFloatTimeDomainData(samples);
    onLevel(peakOf(samples));
    frame = requestAnimationFrame(measure);
  };
  await new Promise<void>((resolve) => {
    source.onended = () => resolve();
    signal.addEventListener("abort", () => source.stop(), { once: true });
    source.start();
    measure();
  });
  cancelAnimationFrame(frame);
  onLevel(0);
  source.disconnect();
  meter.disconnect();
}
