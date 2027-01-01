import { afterEach, expect, test, vi } from "vite-plus/test";
import type { CallEvent } from "./protocol";
import { DaemonError, Session, TokenError } from "./session";

/** A daemon that answers each request on the long response, in two parts. */
function daemonFake(answer: (method: string) => object) {
  const encoder = new TextEncoder();
  let messages: ReadableStreamDefaultController<Uint8Array>;
  const sent: { path: string; token: string | null }[] = [];
  vi.stubGlobal("fetch", async (path: string, options: RequestInit) => {
    sent.push({
      path,
      token: new Headers(options.headers).get("authorization"),
    });
    if (path === "/session") {
      const body = new ReadableStream<Uint8Array>({
        start: (controller) => {
          messages = controller;
          controller.enqueue(encoder.encode("\n"));
        },
      });
      return new Response(body, { headers: { "x-session": "abc" } });
    }
    const { id, method } = JSON.parse(String(options.body));
    write({ id, ...answer(method) });
    return new Response(null, { status: 204 });
  });
  function write(message: object): void {
    const line = encoder.encode(`${JSON.stringify(message)}\n`);
    messages.enqueue(line.slice(0, 5));
    messages.enqueue(line.slice(5));
  }
  return { sent, write, end: () => messages.close() };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

test("a reply finds its request, and every request holds the token", async () => {
  const daemon = daemonFake(() => ({ result: { protocol: 6, debug: false } }));
  const session = new Session("secret", () => undefined);
  expect((await session.open()).protocol).toBe(6);
  await expect(session.request("call.list")).resolves.toEqual({
    protocol: 6,
    debug: false,
  });
  expect(daemon.sent.map((request) => request.path)).toEqual([
    "/session",
    "/session/abc/rpc",
    "/session/abc/rpc",
  ]);
  expect(new Set(daemon.sent.map((request) => request.token))).toEqual(
    new Set(["Bearer secret"]),
  );
});

test("an error reply rejects the request", async () => {
  daemonFake((method) =>
    method === "ping"
      ? { result: { protocol: 6, debug: false } }
      : { error: { code: -32003, message: "unknown call" } },
  );
  const session = new Session("secret", () => undefined);
  await session.open();
  await expect(session.request("call.stop")).rejects.toThrow("unknown call");
});

test("events carry the call, and the end of a subscription is null", async () => {
  const daemon = daemonFake(() => ({ result: { protocol: 6, debug: false } }));
  const seen: [string, CallEvent | null][] = [];
  const deleted: string[] = [];
  const session = new Session(
    "secret",
    (callId, event) => seen.push([callId, event]),
    (callId) => deleted.push(callId),
  );
  await session.open();
  daemon.write({
    method: "call.state",
    params: { call_id: "c", seq: 2, time: "t", state: "ended" },
  });
  daemon.write({ method: "subscription.ended", params: { call_id: "c" } });
  daemon.write({ method: "call.deleted", params: { call_id: "c" } });
  await session.request("call.list");
  expect(seen).toEqual([
    ["c", { type: "call.state", seq: 2, time: "t", state: "ended" }],
    ["c", null],
  ]);
  expect(deleted).toEqual(["c"]);
});

test("the end of the session rejects what waits", async () => {
  const daemon = daemonFake((method) =>
    method === "ping"
      ? { result: { protocol: 6, debug: false } }
      : { method: "ignored" },
  );
  const session = new Session("secret", () => undefined);
  const { closed } = await session.open();
  // The daemon takes the request, and goes away before the reply.
  vi.stubGlobal("fetch", async () => new Response(null, { status: 204 }));
  const waiting = session.request("call.wait");
  daemon.end();
  await closed;
  await expect(waiting).rejects.toBeInstanceOf(DaemonError);
});

test("a refused token is an error of its own", async () => {
  vi.stubGlobal("fetch", async () => new Response(null, { status: 401 }));
  await expect(
    new Session("wrong", () => undefined).open(),
  ).rejects.toBeInstanceOf(TokenError);
});
