// The state of the page: the connection to the daemon, the list of calls, and
// what the user looks at.
import { createContext, createSignal, createStore } from "solid-js";
import { audioUnlock } from "./audio";
import {
  type Brief,
  type Call,
  type CallEvent,
  type EventOf,
  PROTOCOL_VERSION,
} from "./protocol";
import { ConnectionError, Session, TokenError } from "./session";
import { createUserAudio } from "./useraudio";
import {
  callCreate,
  callsSort,
  callUpdate,
  listenInIsAsked,
  takeOverIsAsked,
} from "./words";

const TOKEN_KEY = "voice-agent.token";
const PAGE_SIZE = 30;
// The wait before the page connects again, after the first failure and after
// many.
const RETRY_MIN_S = 0.5;
const RETRY_MAX_S = 10;
const LIST_EVENTS = [
  "call.started",
  "call.state",
  "line.said",
  "audio.modify",
  "assist.request",
  "assist.action",
  "assist.timeout",
];

export type View =
  | { name: "list" }
  | { name: "call"; callId: string; seq?: number }
  | { name: "new"; from?: EventOf<"call.started"> }
  | { name: "search" };

export type Connection =
  | { state: "connecting" }
  | { state: "ready" }
  | { state: "lost"; reason: string }
  | { state: "token" };

export interface Toast {
  id: number;
  text: string;
  tone: "info" | "error" | "ask";
  callId?: string;
}

export interface StartRequest {
  to: string;
  brief: Omit<Brief, "private_fact"> & {
    private_fact: Record<
      string,
      { source: "text"; value: string } | { source: "keychain" }
    >;
  };
  audio: { save: boolean };
  debug: boolean;
}

function viewRead(): View {
  const [path, query] = location.hash.slice(1).split("?");
  const callId = /^\/call\/([0-9TZ-]+)$/.exec(path)?.[1];
  if (callId) {
    const seq = Number(new URLSearchParams(query).get("seq"));
    return { name: "call", callId, seq: seq || undefined };
  }
  if (path === "/new") return { name: "new" };
  return path === "/search" ? { name: "search" } : { name: "list" };
}

function viewPath(view: View): string {
  if (view.name === "list") return "#/";
  if (view.name !== "call") return `#/${view.name}`;
  return `#/call/${view.callId}${view.seq ? `?seq=${view.seq}` : ""}`;
}

/** Takes the token out of the address, so that the address in the history of
 * the browser does not hold the token. */
function tokenTake(): string {
  const hash = location.hash.slice(1);
  if (hash && !hash.startsWith("/")) {
    localStorage.setItem(TOKEN_KEY, hash);
    history.replaceState(null, "", "#/");
  }
  return localStorage.getItem(TOKEN_KEY) ?? "";
}

export function createApp() {
  let token = tokenTake();
  const [connection, setConnection] = createSignal<Connection>({
    state: "connecting",
  });
  const [view, setView] = createSignal<View>(viewRead());
  const [list, setList] = createStore<{ calls: Call[] }>({ calls: [] });
  // Whether the daemon runs with `--debug`.
  const [isDebug, setIsDebug] = createSignal(false);
  const [total, setTotal] = createSignal(0);
  const [isMore, setIsMore] = createSignal(false);
  const [isStarting, setIsStarting] = createSignal(false);
  const [toasts, setToasts] = createSignal<Toast[]>([]);

  let session: Session | null = null;
  let current = viewRead();
  let toastId = 0;
  // Wakes the page when the page waits to connect again.
  let connectAgain: () => void = () => undefined;
  let hasOlder = false;
  let isPaging = false;
  let failures = 0;
  let startsNow = false;

  function notify(text: string, tone: Toast["tone"] = "info", callId?: string) {
    const id = ++toastId;
    setToasts((all) => [...all.slice(-3), { id, text, tone, callId }]);
    setTimeout(() => toastClose(id), tone === "ask" ? 30_000 : 7_000);
  }
  const toastClose = (id: number) =>
    setToasts((all) => all.filter((toast) => toast.id !== id));
  function fail(error: unknown): void {
    if (error instanceof ConnectionError) return;
    notify(error instanceof Error ? error.message : String(error), "error");
  }

  const audio = createUserAudio(fail);

  function go(next: View, isReplaced = false): void {
    current = next;
    setView(next);
    const path = viewPath(next);
    if (isReplaced) history.replaceState(null, "", path);
    else if (location.hash !== path) history.pushState(null, "", path);
  }
  addEventListener("popstate", () => {
    current = viewRead();
    setView(current);
  });

  async function request<Result = Record<string, unknown>>(
    method: string,
    params: object = {},
  ): Promise<Result> {
    if (session === null) throw new Error("not connected to the daemon");
    return session.request<Result>(method, params);
  }

  /** Sends a request, and shows a failure. */
  async function tell(method: string, params: object): Promise<boolean> {
    try {
      await request(method, params);
      return true;
    } catch (error) {
      fail(error);
      return false;
    }
  }

  function eventTake(callId: string, event: CallEvent | null): void {
    if (event === null) return;
    setList((draft) => {
      let call = draft.calls.find((item) => item.call_id === callId);
      if (!call) {
        draft.calls.unshift(callCreate(callId));
        call = draft.calls[0];
      }
      callUpdate(call, event);
      if (["call.started", "call.state"].includes(event.type)) {
        draft.calls = callsSort(draft.calls);
      }
    });
    if (event.type === "call.started") setTotal((count) => count + 1);
    audio.eventTake(callId, event);
    const isShown = current.name === "call" && current.callId === callId;
    if (listenInIsAsked(event)) {
      if (isShown && audio.callId() !== callId) {
        void audio.modeSet(callId, "listen_in");
      } else if (!isShown) {
        notify("A call asks you to listen in", "ask", callId);
      }
    }
    if (takeOverIsAsked(event) && !isShown) {
      const reason = "reason" in event ? event.reason : "";
      notify(`A call asks you to take over. ${reason}`.trim(), "ask", callId);
    }
  }

  function callRemove(callId: string): void {
    setList((draft) => {
      draft.calls = draft.calls.filter((call) => call.call_id !== callId);
    });
    setTotal((count) => Math.max(0, count - 1));
    if (current.name === "call" && current.callId === callId) {
      go({ name: "list" }, true);
    }
  }

  async function pageLoad(before?: string): Promise<void> {
    const reply = await request<{ call: Call[]; more: boolean; total: number }>(
      "call.list",
      {
        limit: PAGE_SIZE,
        ...(before ? { before } : {}),
      },
    );
    setList((draft) => {
      const known = new Set(reply.call.map((call) => call.call_id));
      const kept = before
        ? draft.calls.filter((call) => !known.has(call.call_id))
        : [];
      draft.calls = callsSort([...kept, ...reply.call]);
    });
    hasOlder = reply.more;
    setIsMore(reply.more);
    setTotal(reply.total);
  }

  /** Runs one connection, and returns why the connection ended. */
  async function connect(): Promise<Connection> {
    const opened = new Session(token, eventTake, callRemove);
    try {
      const { closed, protocol, debug } = await opened.open();
      if (protocol > PROTOCOL_VERSION) {
        // The daemon serves the newer page too.
        location.reload();
      }
      setIsDebug(debug);
      session = opened;
      audio.sessionSet(opened);
      // The page follows the calls before the page reads the list, so the
      // page misses no call that starts in between.
      await opened.request("call.subscribe", {
        event: Object.fromEntries(LIST_EVENTS.map((name) => [name, {}])),
      });
      await pageLoad();
      failures = 0;
      setConnection({ state: "ready" });
      await closed;
      return { state: "lost", reason: "The connection to the daemon ended." };
    } catch (error) {
      if (error instanceof TokenError) return { state: "token" };
      return {
        state: "lost",
        reason: error instanceof Error ? error.message : String(error),
      };
    } finally {
      opened.close();
      session = null;
      audio.sessionSet(null);
    }
  }

  /** Waits before the next try: longer after each failure, and not at all
   * once the network or the user is back. Nothing tells a page that a daemon
   * has started, so the page has to ask. A hidden page does not ask. */
  function retryWait(): Promise<void> {
    const seconds = Math.min(RETRY_MAX_S, RETRY_MIN_S * 2 ** failures++);
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        if (document.visibilityState === "visible") resolve();
      }, seconds * 1000);
      connectAgain = () => {
        clearTimeout(timer);
        resolve();
      };
    });
  }

  async function run(): Promise<void> {
    while (true) {
      const ended = token ? await connect() : { state: "token" as const };
      setConnection(ended);
      // Only the user can bring another token.
      if (ended.state === "lost") await retryWait();
      else {
        await new Promise<void>((resolve) => {
          connectAgain = resolve;
        });
      }
    }
  }
  addEventListener("online", () => connectAgain());
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") connectAgain();
  });
  void run();

  async function startedEvent(
    callId: string,
  ): Promise<EventOf<"call.started"> | null> {
    try {
      const reply = await request<{ event: EventOf<"call.started">[] }>(
        "call.get",
        {
          call_id: callId,
          event: { "call.started": {} },
        },
      );
      if (reply.event.length > 0) return reply.event[0];
      notify("The call has no details to start again from");
    } catch (error) {
      fail(error);
    }
    return null;
  }

  /** Runs one start of a call at a time, so that a second tap does not place a
   * second call. */
  async function once(step: () => Promise<void>): Promise<void> {
    if (startsNow) return;
    startsNow = true;
    setIsStarting(true);
    try {
      await step();
    } finally {
      startsNow = false;
      setIsStarting(false);
    }
  }

  async function callStart(
    fields: StartRequest,
    wantsListen = false,
  ): Promise<void> {
    try {
      const reply = await request<{ call_id: string }>("call.start", fields);
      go({ name: "call", callId: reply.call_id }, current.name === "new");
      if (wantsListen) void audio.modeSet(reply.call_id, "listen_in");
    } catch (error) {
      fail(error);
    }
  }

  async function redial(callId: string): Promise<void> {
    audioUnlock();
    const from = await startedEvent(callId);
    if (!from) return;
    const facts = from.brief.private_fact ?? {};
    if (Object.values(facts).some((fact) => fact.source === "text")) {
      notify(
        "Type the private facts again, no call log holds the values",
        "info",
      );
      go({ name: "new", from });
      return;
    }
    await callStart(
      {
        to: from.to,
        brief: {
          goal: from.brief.goal,
          may_give_out: from.brief.may_give_out,
          principal_name: from.brief.principal_name,
          assist_request_allowed: from.brief.assist_request_allowed,
          private_fact: Object.fromEntries(
            Object.keys(facts).map((name) => [
              name,
              { source: "keychain" as const },
            ]),
          ),
        },
        audio: { save: from.audio.save ?? false },
        debug: from.debug,
      },
      audio.wantsListen(),
    );
  }

  return {
    connection,
    view,
    list,
    isDebug,
    total,
    isMore,
    toasts,
    audio,
    token: () => token,
    go,
    notify,
    fail,
    toastClose,
    request,
    tell,
    connectAgain: () => connectAgain(),

    tokenSet(text: string): void {
      // The user can paste the whole address.
      token = text.trim().split("#").pop() ?? "";
      localStorage.setItem(TOKEN_KEY, token);
      connectAgain();
    },

    async olderLoad(): Promise<void> {
      if (!hasOlder || isPaging) return;
      isPaging = true;
      try {
        const ids = list.calls.map((call) => call.call_id).toSorted();
        await pageLoad(ids[0]);
      } catch (error) {
        fail(error);
      } finally {
        isPaging = false;
      }
    },

    isStarting,
    callStart: (fields: StartRequest) => once(() => callStart(fields)),

    async retry(callId: string): Promise<void> {
      const from = await startedEvent(callId);
      if (from) go({ name: "new", from });
    },

    redial: (callId: string) => once(() => redial(callId)),

    /** Returns the ID of every ended call, page by page. */
    async endedIds(): Promise<string[]> {
      const ids: string[] = [];
      let before: string | undefined;
      while (true) {
        const reply = await request<{ call: Call[]; more: boolean }>(
          "call.list",
          {
            limit: 100,
            ...(before ? { before } : {}),
          },
        );
        ids.push(
          ...reply.call
            .filter((call) => call.state === "ended")
            .map((call) => call.call_id),
        );
        if (!reply.more) return ids;
        before = reply.call.at(-1)?.call_id;
      }
    },

    async callsDelete(ids: string[]): Promise<void> {
      // Each row goes when the daemon reports the deletion.
      for (const callId of ids) {
        if (!(await tell("call.delete", { call_id: callId }))) return;
      }
    },
  };
}

export type App = ReturnType<typeof createApp>;
export const AppContext = createContext<App>();
