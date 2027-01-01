import { expect, test } from "vite-plus/test";
import type { AudioSettings, CallEvent } from "./protocol";
import {
  addressText,
  calleeKind,
  audioChangeText,
  callCreate,
  callsSort,
  callUpdate,
  elapsedText,
  eventLine,
  listenInIsAsked,
  recordedBy,
  takeOverIsAsked,
  toAddress,
} from "./words";

const AGENT: AudioSettings = { input_mode: "agent", output_mode: "agent" };
const LISTEN: AudioSettings = { ...AGENT, input_mode: "agent+user" };
const TAKEN: AudioSettings = { ...LISTEN, output_mode: "user" };
const PAUSED: AudioSettings = { ...AGENT, output_mode: "none" };

const event = (fields: object) =>
  ({ time: "2026-12-29T01:45:08.000Z", seq: 1, ...fields }) as CallEvent;

test("a number becomes a tel address, and an address stays", () => {
  expect(toAddress("+1 (613) 555-0142")).toBe("tel:+16135550142");
  expect(toAddress(" sip:alice@example.com ")).toBe("sip:alice@example.com");
  expect(addressText("tel:+16135550142")).toBe("+16135550142");
  expect(addressText(null)).toBe("");
});

test.each([
  [null, "phone"],
  ["tel:+16135550142", "phone"],
  ["sip:alice@example.com", "address"],
  ["simulated:", "simulated"],
  ["local:", "local"],
])("the form knows whom %s reaches", (to, kind) => {
  expect(calleeKind(to)).toBe(kind);
});

test.each([
  [AGENT, LISTEN, "User began listening"],
  [LISTEN, AGENT, "User stopped listening"],
  [LISTEN, TAKEN, "User took over"],
  [TAKEN, LISTEN, "User handed the call back and kept listening"],
  [TAKEN, AGENT, "User handed the call back"],
  [AGENT, PAUSED, "Call paused"],
  [PAUSED, AGENT, "Call resumed"],
  [PAUSED, LISTEN, "Call resumed, user listening"],
  [AGENT, { ...AGENT, save: true }, "Started recording"],
])("a change of the audio has words (%#)", (before, after, text) => {
  expect(audioChangeText(before, after)).toBe(text);
});

test("only a change of hold gets a line", () => {
  const line = (state: string, isOnHold: boolean) =>
    eventLine(event({ type: "call.state", state }), AGENT, isOnHold)?.text;
  expect(line("listening.hold", false)).toBe("On hold: music started");
  expect(line("listening.hold", true)).toBeUndefined();
  expect(line("speaking", true)).toBeUndefined();
  expect(line("listening.speech", true)).toBe("Off hold");
  expect(line("listening.speech", false)).toBeUndefined();
});

test("keys that hold a private fact show the name of the fact", () => {
  const keys = event({
    type: "line.keys",
    by: "agent",
    keys: null,
    fact: "account PIN",
  });
  expect(eventLine(keys, AGENT, false)?.text).toBe(
    "Keys pressed by agent: [account PIN]",
  );
});

test("the agent and Claude can each ask for the user", () => {
  const request = { type: "assist.request", reason: "", timeout_s: null };
  const action = { type: "assist.action", by: "claude", text: null };
  expect(takeOverIsAsked(event({ ...request, mode: "take_over" }))).toBe(true);
  expect(takeOverIsAsked(event({ ...action, audio: TAKEN }))).toBe(true);
  expect(takeOverIsAsked(event({ ...action, by: "user", audio: TAKEN }))).toBe(
    false,
  );
  expect(listenInIsAsked(event({ ...request, mode: "listen_in" }))).toBe(true);
  expect(
    listenInIsAsked(event({ ...action, audio: { input_mode: "agent+user" } })),
  ).toBe(true);
  expect(listenInIsAsked(event({ ...action, audio: TAKEN }))).toBe(false);
});

test("only words with a recording can play", () => {
  const said = { type: "line.said", by: "other", text: "Hello" };
  expect(recordedBy(event({ ...said, audio_path: "/x/4.flac" }))).toBe("other");
  expect(recordedBy(event({ ...said, audio_path: null }))).toBeNull();
});

test("the list follows the events of a call", () => {
  const call = callCreate("20261229T014508Z");
  callUpdate(
    call,
    event({
      type: "call.started",
      to: "tel:+16135550142",
      brief: { goal: "Book a table" },
      audio: AGENT,
    }),
  );
  const ask = { type: "assist.request", reason: "", needed: [] };
  callUpdate(call, event({ ...ask, assist_id: 1, mode: "text" }));
  callUpdate(call, event({ ...ask, assist_id: 2, mode: "take_over" }));
  callUpdate(call, event({ ...ask, assist_id: 3, mode: "listen_in" }));
  expect(call.assist_open.map((open) => open.assist_id)).toEqual([1, 2]);
  callUpdate(call, event({ type: "audio.modify", by: "user", audio: TAKEN }));
  expect(call.assist_open.map((open) => open.assist_id)).toEqual([1]);
  callUpdate(call, event({ type: "call.state", state: "ended" }));
  expect(call.assist_open).toEqual([]);
  expect(call.goal).toBe("Book a table");
});

test("running calls come first, then the newest", () => {
  const ended = (id: string) => ({ ...callCreate(id), state: "ended" });
  const sorted = callsSort([ended("2"), callCreate("1"), ended("3")]);
  expect(sorted.map((call) => call.call_id)).toEqual(["1", "3", "2"]);
});

test("the time counts from the start of the call", () => {
  expect(
    elapsedText("2026-12-29T01:45:08.000Z", "2026-12-29T01:46:13.900Z"),
  ).toBe("01:05");
});
