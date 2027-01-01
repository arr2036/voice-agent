// One session with the daemon.
//
// The messages from the daemon arrive on one long response. Because a browser
// cannot write a request while the browser reads the response, each request
// goes out in a `POST` of its own, and the reply arrives on the long response.
import type { CallEvent } from "./protocol";

// How long the daemon can take to open a session.
const OPEN_LIMIT_MS = 10_000;

export class DaemonError extends Error {
  constructor(
    message: string,
    readonly code?: number,
  ) {
    super(message);
  }
}

/** The daemon refused the token. */
export class TokenError extends DaemonError {}

/** The connection has ended. The page shows the end of the connection, so no
 * request needs to. */
export class ConnectionError extends DaemonError {}

interface Message {
  id?: number;
  result?: unknown;
  error?: { code: number; message: string };
  method?: string;
  params?: Record<string, unknown> & { call_id: string };
}

/** Yields each line of a response, as the line arrives. */
export async function* linesRead(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      const lines = (pending + decoder.decode(value, { stream: true })).split(
        "\n",
      );
      pending = lines.pop() ?? "";
      yield* lines;
    }
  } finally {
    // Leaving the loop early tells the daemon that the page has left.
    reader.cancel().catch(() => undefined);
  }
}

export class Session {
  private path = "";
  private nextId = 1;
  private readonly replies = new Map<
    number,
    { resolve: (result: unknown) => void; reject: (error: Error) => void }
  >();
  private readonly abort = new AbortController();

  /** `onEvent` gets each event of each followed call, or null when the
   * subscription of a call ends. `onDeleted` gets each deleted call. */
  constructor(
    private readonly token: string,
    private readonly onEvent: (callId: string, event: CallEvent | null) => void,
    private readonly onDeleted: (callId: string) => void = () => undefined,
  ) {}

  /** Opens the session. The promise `closed` resolves when the session ends. */
  async open(): Promise<{
    closed: Promise<void>;
    protocol: number;
    debug: boolean;
  }> {
    // A network that drops everything would leave the page waiting.
    const timer = setTimeout(() => this.abort.abort(), OPEN_LIMIT_MS);
    const response = await this.fetch("/session", { method: "POST" }).finally(
      () => clearTimeout(timer),
    );
    const name = response.headers.get("x-session");
    if (!response.ok || !name || !response.body) {
      throw new DaemonError(`the daemon answered with ${response.status}`);
    }
    this.path = `/session/${name}`;
    const closed = this.read(response.body);
    const reply = await this.request<{ protocol: number; debug: boolean }>(
      "ping",
      {
        client: "user",
      },
    );
    return { closed, ...reply };
  }

  close(): void {
    this.abort.abort();
  }

  async request<Result = Record<string, unknown>>(
    method: string,
    params: object = {},
  ): Promise<Result> {
    const id = this.nextId++;
    const reply = new Promise<unknown>((resolve, reject) => {
      this.replies.set(id, { resolve, reject });
    });
    // The session can end while the request is on the way.
    reply.catch(() => undefined);
    const body = JSON.stringify({ jsonrpc: "2.0", id, method, params });
    try {
      const response = await this.fetch(`${this.path}/rpc`, {
        method: "POST",
        body: `${body}\n`,
      });
      if (!response.ok) {
        throw new ConnectionError("the session with the daemon has ended");
      }
    } catch (error) {
      this.replies.delete(id);
      throw error;
    }
    return (await reply) as Result;
  }

  /** Requests a path of the session, such as a voice or a recording. */
  get(path: string): Promise<Response> {
    return this.fetch(this.path + path, {});
  }

  /** Sends a piece of the microphone. */
  async microphoneSend(path: string, piece: ArrayBuffer): Promise<void> {
    await this.fetch(this.path + path, { method: "POST", body: piece });
  }

  private async fetch(path: string, options: RequestInit): Promise<Response> {
    let response: Response;
    try {
      response = await fetch(path, {
        ...options,
        headers: { authorization: `Bearer ${this.token}` },
        signal: this.abort.signal,
        cache: "no-store",
      });
    } catch {
      throw new ConnectionError("the daemon does not answer");
    }
    if (response.status === 401) {
      throw new TokenError("the daemon refuses the token of this page");
    }
    return response;
  }

  private async read(body: ReadableStream<Uint8Array>): Promise<void> {
    try {
      for await (const line of linesRead(body)) {
        // The daemon starts the response with an empty line, because Safari
        // reports a response only once the first byte arrives.
        if (line) this.take(JSON.parse(line) as Message);
      }
    } catch {
      // A network that goes away ends the session, as the daemon does.
    } finally {
      for (const { reject } of this.replies.values()) {
        reject(new ConnectionError("the connection to the daemon has ended"));
      }
      this.replies.clear();
    }
  }

  private take(message: Message): void {
    if (message.id !== undefined) {
      const waiting = this.replies.get(message.id);
      this.replies.delete(message.id);
      if (message.error) {
        waiting?.reject(
          new DaemonError(message.error.message, message.error.code),
        );
      } else {
        waiting?.resolve(message.result);
      }
      return;
    }
    if (!message.method || !message.params) return;
    const { call_id: callId, ...fields } = message.params;
    switch (message.method) {
      case "call.deleted":
        this.onDeleted(callId);
        break;
      case "subscription.ended":
        this.onEvent(callId, null);
        break;
      default:
        this.onEvent(callId, {
          type: message.method,
          ...fields,
        } as unknown as CallEvent);
    }
  }
}
