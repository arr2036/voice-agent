// The audio thread of the page: plays the mix of a call, and passes on the
// microphone.

declare const registerProcessor: (name: string, processor: unknown) => void;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
}

interface Chunk {
  samples: Float32Array;
  levels: [number, number];
}

export interface PlayerOptions {
  prebufferSamples: number;
  limitSamples: number;
}

/** Plays chunks, and reports the levels of each chunk as the chunk plays. */
class Player extends AudioWorkletProcessor {
  private readonly chunks: Chunk[] = [];
  private offset = 0;
  private queued = 0;
  private isPlaying = false;

  constructor(options: { processorOptions: PlayerOptions }) {
    super();
    const { prebufferSamples, limitSamples } = options.processorOptions;
    this.port.onmessage = ({ data }: MessageEvent<Chunk>) => {
      this.chunks.push(data);
      this.queued += data.samples.length;
      // The wait absorbs audio that arrives late.
      if (this.queued >= prebufferSamples) this.isPlaying = true;
      // Too much queued audio means that the page has fallen behind the call.
      while (this.queued > limitSamples && this.chunks.length > 1) {
        this.queued -= (this.chunks.shift()?.samples.length ?? 0) - this.offset;
        this.offset = 0;
      }
    };
  }

  process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const channels = outputs[0];
    if (!this.isPlaying) return true;
    for (let index = 0; index < channels[0].length; index++) {
      const chunk = this.chunks[0];
      if (!chunk) {
        this.isPlaying = false;
        this.port.postMessage([0, 0]);
        break;
      }
      if (this.offset === 0) this.port.postMessage(chunk.levels);
      for (const channel of channels) {
        channel[index] = chunk.samples[this.offset];
      }
      this.queued--;
      if (++this.offset === chunk.samples.length) {
        this.chunks.shift();
        this.offset = 0;
      }
    }
    return true;
  }
}

/** Passes on the microphone in blocks of about 20 ms. */
class Recorder extends AudioWorkletProcessor {
  private block = new Float32Array(1024);
  private filled = 0;

  process(inputs: Float32Array[][]): boolean {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    for (const sample of samples) {
      this.block[this.filled++] = sample;
      if (this.filled === this.block.length) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(1024);
        this.filled = 0;
      }
    }
    return true;
  }
}

registerProcessor("player", Player);
registerProcessor("recorder", Recorder);
