// Where the page plays its sound: the speaker of a computer, or the speaker or
// the earpiece of a phone.

interface SinkContext extends AudioContext {
  setSinkId?: (id: string) => Promise<void>;
}

const has = (type: unknown) =>
  typeof type === "function" && "setSinkId" in type.prototype;

/** Whether the browser lets a page choose the output. Chrome does on the
 * audio context, and Safari 26 on an audio element. */
export const canChooseOutput =
  has(globalThis.AudioContext) || has(globalThis.HTMLAudioElement);

const isAndroid = () => /Android/.test(navigator.userAgent);

export const isPhone = () => matchMedia("(pointer: coarse)").matches;

/** Whether this is a phone on which the page can move the sound. */
export const canMoveSound = () => isPhone() && (isAndroid() || canChooseOutput);

/** The output of an audio context. Everything that plays connects to
 * `input`. */
export class Output {
  readonly input: GainNode;
  private element?: HTMLAudioElement;
  private stream?: MediaStreamAudioDestinationNode;
  private chosen = "";

  constructor(private readonly context: SinkContext) {
    this.input = context.createGain();
    this.input.connect(context.destination);
  }

  /** Plays on a device from now on, or on the default device for "". */
  async choose(deviceId: string): Promise<void> {
    if (deviceId === this.chosen) return;
    if (this.context.setSinkId) await this.context.setSinkId(deviceId);
    else if (canChooseOutput) await this.elementChoose(deviceId);
    this.chosen = deviceId;
  }

  private async elementChoose(deviceId: string): Promise<void> {
    if (!deviceId) {
      this.element?.pause();
      this.input.disconnect();
      this.input.connect(this.context.destination);
      return;
    }
    const { element, stream } = this.elementReady();
    await element.setSinkId(deviceId);
    await element.play();
    this.input.disconnect();
    this.input.connect(stream);
  }

  private elementReady() {
    if (!this.element || !this.stream) {
      this.stream = this.context.createMediaStreamDestination();
      // Safari 26 says that the output of a stream with one track has changed,
      // and plays on the old output: https://webkit.org/b/320087. A second,
      // silent track avoids the defect.
      const silence = this.context.createMediaStreamDestination();
      this.element = new Audio();
      this.element.srcObject = new MediaStream([
        ...this.stream.stream.getAudioTracks(),
        ...silence.stream.getAudioTracks(),
      ]);
    }
    return { element: this.element, stream: this.stream };
  }
}

/** A place where a phone or a computer can play the sound. */
export interface OutputDevice {
  id: string;
  label: string;
  /** Chrome on Android pairs each output with a microphone, and the choice of
   * the microphone moves the sound too. */
  isMicrophone: boolean;
}

// The names that Chrome on Android gives the pairs, in every language, from
// `CommunicationDeviceSelector.java` in Chromium.
const ANDROID_PAIRS = [
  "Speakerphone",
  "Headset earpiece",
  "Wired headset",
  "Bluetooth headset",
  "USB audio",
];

/** The outputs that the browser names, the output in use by default first.
 * Safari names the outputs once the page may use the microphone. */
export async function outputsRead(): Promise<OutputDevice[]> {
  const devices = (await navigator.mediaDevices?.enumerateDevices()) ?? [];
  const hasPairs = isAndroid();
  return devices
    .filter((device) =>
      hasPairs
        ? device.kind === "audioinput" && ANDROID_PAIRS.includes(device.label)
        : canChooseOutput &&
          device.kind === "audiooutput" &&
          device.label !== "" &&
          device.deviceId !== "default",
    )
    .map((device) => ({
      id: device.deviceId,
      label: device.label,
      isMicrophone: hasPairs,
    }));
}
