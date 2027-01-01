import { expect, test } from "vite-plus/test";
import { limit, PcmFramer, pcmFrom, peakOf, Resampler } from "./resample";

function tone(hertz: number, rate: number, seconds: number): Float32Array {
  return Float32Array.from({ length: rate * seconds }, (_, index) =>
    Math.sin((2 * Math.PI * hertz * index) / rate),
  );
}

/** Resamples in pieces of an awkward size. */
function resampled(input: Float32Array, from: number, to: number) {
  const resampler = new Resampler(from, to);
  const output: number[] = [];
  for (let start = 0; start < input.length; start += 441) {
    output.push(...resampler.push(input.subarray(start, start + 441)));
  }
  return Float32Array.from(output);
}

test.each([
  [16000, 48000],
  [24000, 48000],
  [24000, 44100],
  [48000, 16000],
  [44100, 16000],
])("a tone keeps its pitch and its level from %d to %d", (from, to) => {
  const output = resampled(tone(440, from, 0.5), from, to);
  expect(output.length / to).toBeCloseTo(0.5, 2);
  const middle = output.subarray(output.length / 4, (output.length * 3) / 4);
  // The best fit of a 440 Hz tone leaves almost nothing: no click where two
  // pieces meet, and no change of speed.
  let sine = 0;
  let cosine = 0;
  for (const [index, sample] of middle.entries()) {
    sine += sample * Math.sin((2 * Math.PI * 440 * index) / to);
    cosine += sample * Math.cos((2 * Math.PI * 440 * index) / to);
  }
  sine *= 2 / middle.length;
  cosine *= 2 / middle.length;
  expect(Math.hypot(sine, cosine)).toBeCloseTo(1, 1);
  const rest = middle.map(
    (sample, index) =>
      sample -
      sine * Math.sin((2 * Math.PI * 440 * index) / to) -
      cosine * Math.cos((2 * Math.PI * 440 * index) / to),
  );
  expect(peakOf(rest)).toBeLessThan(0.03);
});

test("a tone that the lower rate cannot hold goes away", () => {
  const output = resampled(tone(12000, 48000, 0.25), 48000, 16000);
  expect(peakOf(output.subarray(400, output.length - 400))).toBeLessThan(0.05);
});

test("frames survive any split of the bytes", () => {
  const samples = tone(300, 16000, 0.064);
  const bytes = new Uint8Array(pcmFrom(samples));
  const framer = new PcmFramer(512);
  const frames = [
    ...framer.push(bytes.subarray(0, 333)),
    ...framer.push(bytes.subarray(333, 1500)),
    ...framer.push(bytes.subarray(1500)),
  ];
  expect(frames.length).toBe(2);
  expect(frames[1][100]).toBeCloseTo(samples[612], 3);
});

test("the limiter leaves quiet sound alone and never reaches full scale", () => {
  expect(limit(0.5)).toBe(0.5);
  expect(limit(-2)).toBeGreaterThan(-1);
  expect(limit(-2)).toBeLessThan(-0.9);
});
