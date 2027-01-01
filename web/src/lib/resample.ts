// Changes the sample rate of audio that arrives in pieces, without a click
// where two pieces meet.

/** How many input samples on each side make one output sample. */
const REACH = 16;
// The filter is worked out once, at this many points for each input sample. A
// phone has no time for a sine for each sample of a live call.
const POINTS = 512;

export class Resampler {
  private readonly step: number;
  private readonly cutoff: number;
  private readonly reach: number;
  private readonly filter: Float32Array;
  // The input that the next output still needs, and the place of the next
  // output in that input.
  private kept: Float32Array;
  private position: number;

  constructor(from: number, to: number) {
    this.step = from / to;
    // Going down, a filter takes out what the lower rate cannot hold.
    this.cutoff = Math.min(1, to / from);
    this.reach = Math.ceil(REACH / this.cutoff);
    this.filter = filterCreate(this.reach, this.cutoff);
    this.kept = new Float32Array(this.reach);
    this.position = this.reach;
  }

  push(samples: Float32Array): Float32Array {
    if (this.step === 1) return samples;
    const input = new Float32Array(this.kept.length + samples.length);
    input.set(this.kept);
    input.set(samples, this.kept.length);
    const end = input.length - this.reach;
    const count = Math.max(0, Math.ceil((end - this.position) / this.step));
    const output = new Float32Array(count);
    for (let index = 0; index < count; index++) {
      output[index] = this.sample(input, this.position + index * this.step);
    }
    this.position += count * this.step;
    const used = Math.floor(this.position) - this.reach;
    this.kept = input.slice(used);
    this.position -= used;
    return output;
  }

  private sample(input: Float32Array, place: number): number {
    const { filter, reach } = this;
    const first = Math.floor(place) - reach + 1;
    const last = Math.min(first + 2 * reach, input.length);
    let sum = 0;
    for (let index = Math.max(0, first); index < last; index++) {
      sum +=
        input[index] * filter[Math.round(Math.abs(index - place) * POINTS)];
    }
    return sum;
  }
}

/** The weight of an input sample, by the distance from the output sample. */
function filterCreate(reach: number, cutoff: number): Float32Array {
  const filter = new Float32Array((reach + 1) * POINTS + 1);
  for (let point = 0; point < filter.length; point++) {
    const distance = point / POINTS;
    const angle = Math.PI * distance * cutoff;
    const sinc = distance === 0 ? 1 : Math.sin(angle) / angle;
    const window = 0.5 + 0.5 * Math.cos((Math.PI * distance) / (reach + 1));
    filter[point] = sinc * window * cutoff;
  }
  return filter;
}

/** Joins the bytes of a stream into frames of 16-bit samples. */
export class PcmFramer {
  private pending = new Uint8Array(0);

  constructor(private readonly frameSamples: number) {}

  push(data: Uint8Array): Float32Array[] {
    const bytes = new Uint8Array(this.pending.length + data.length);
    bytes.set(this.pending);
    bytes.set(data, this.pending.length);
    const view = new DataView(bytes.buffer);
    const frameBytes = this.frameSamples * 2;
    const frames: Float32Array[] = [];
    let start = 0;
    for (; start + frameBytes <= bytes.length; start += frameBytes) {
      const frame = new Float32Array(this.frameSamples);
      for (let index = 0; index < this.frameSamples; index++) {
        frame[index] = view.getInt16(start + index * 2, true) / 32767;
      }
      frames.push(frame);
    }
    this.pending = bytes.slice(start);
    return frames;
  }
}

/** The bytes of samples, as 16-bit little-endian integers. */
export function pcmFrom(samples: Float32Array): ArrayBuffer {
  const view = new DataView(new ArrayBuffer(samples.length * 2));
  for (const [index, sample] of samples.entries()) {
    view.setInt16(
      index * 2,
      Math.round(Math.max(-1, Math.min(1, sample)) * 32767),
      true,
    );
  }
  return view.buffer;
}

export function peakOf(samples: Float32Array): number {
  let peak = 0;
  for (const sample of samples) peak = Math.max(peak, Math.abs(sample));
  return peak;
}

// Compresses a loud sample smoothly towards full scale, so that a gain above
// 0 dB does not clip the voice of the other person.
const KNEE = 0.7;
export function limit(sample: number): number {
  const size = Math.abs(sample);
  if (size <= KNEE) return sample;
  return (
    Math.sign(sample) *
    (KNEE + (1 - KNEE) * Math.tanh((size - KNEE) / (1 - KNEE)))
  );
}
