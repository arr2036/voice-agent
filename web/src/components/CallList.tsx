import { Headphones, Phone, Plus, Search, Trash2 } from "@lucide/solid";
import { createSignal, For, onSettled, Show, useContext } from "solid-js";
import { AppContext } from "../lib/app";
import { audioUnlock } from "../lib/audio";
import type { Call } from "../lib/protocol";
import { addressText, stateText } from "../lib/words";
import { Devices } from "./Devices";
import { Confirm } from "./Dialog";

export function CallList() {
  const app = useContext(AppContext);
  const [isChoosing, setIsChoosing] = createSignal(false);
  const [deleting, setDeleting] = createSignal<string[] | null>(null);

  async function allDeleteAsk() {
    try {
      const ids = await app.endedIds();
      if (ids.length === 0) app.notify("No ended call to delete");
      else setDeleting(ids);
    } catch (error) {
      app.fail(error);
    }
  }

  return (
    <>
      <header class="flex items-center gap-1 border-b border-line bg-card px-4 pt-[max(0.5rem,env(safe-area-inset-top))] pb-2">
        <h1 class="mr-auto text-lg font-semibold">Calls</h1>
        <button
          type="button"
          class="button button-quiet"
          aria-label="Search every call"
          onClick={() => app.go({ name: "search" })}
        >
          <Search size={20} />
        </button>
        <button
          type="button"
          class="button button-quiet"
          aria-label="Microphone and speaker"
          onClick={() => setIsChoosing(true)}
        >
          <Headphones size={20} />
        </button>
        <button
          type="button"
          class="button button-quiet"
          aria-label="Delete every ended call"
          onClick={allDeleteAsk}
        >
          <Trash2 size={20} />
        </button>
        <button
          type="button"
          class="button button-primary"
          onClick={() => app.go({ name: "new" })}
        >
          <Plus size={18} /> New
        </button>
      </header>
      <ul class="min-h-0 flex-1 overflow-y-auto pb-[env(safe-area-inset-bottom)]">
        <For
          each={app.list.calls}
          fallback={<li class="p-6 text-center text-dim">No calls yet</li>}
        >
          {(call) => <CallRow call={call} />}
        </For>
        <Show when={app.isMore()}>
          <li class="p-4 text-center">
            <OlderButton />
          </li>
        </Show>
        <li class="p-3 text-center text-xs text-dim">
          Showing {app.list.calls.length} of {app.total()} calls
        </li>
      </ul>
      <Show when={isChoosing()}>
        <Devices onClose={() => setIsChoosing(false)} />
      </Show>
      <Show when={deleting()}>
        {(ids) => (
          <Confirm
            title={`Delete all ${ids().length} ended calls?`}
            text="This erases every transcript and every recording. Running calls stay. You cannot undo this."
            action="Delete all"
            onAnswer={(isYes) => {
              if (isYes) void app.callsDelete(ids());
              setDeleting(null);
            }}
          />
        )}
      </Show>
    </>
  );
}

/** Loads older calls when the button scrolls into sight. */
function OlderButton() {
  const app = useContext(AppContext);
  let button: HTMLButtonElement | undefined;
  onSettled(() => {
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) void app.olderLoad();
    });
    if (button) observer.observe(button);
    return () => observer.disconnect();
  });
  return (
    <button
      ref={(element) => {
        button = element;
      }}
      type="button"
      class="button"
      onClick={() => app.olderLoad()}
    >
      Load older calls
    </button>
  );
}

function startText(time: string | null): string {
  if (!time) return "";
  const date = new Date(time);
  const isToday = date.toDateString() === new Date().toDateString();
  return date.toLocaleString(undefined, {
    ...(isToday ? {} : { month: "short", day: "numeric" }),
    hour: "numeric",
    minute: "2-digit",
  });
}

function CallRow(props: { call: Call }) {
  const app = useContext(AppContext);
  const isRunning = () => props.call.state !== "ended";
  const isOpen = () => {
    const view = app.view();
    return view.name === "call" && view.callId === props.call.call_id;
  };
  const speakers = { other: "Them", agent: "Agent", user: "You" };
  const lastSaid = () => {
    const said = props.call.last_said;
    return said
      ? `${speakers[said.by as keyof typeof speakers] ?? said.by}: ${said.text}`
      : "";
  };
  return (
    <li
      class={[
        "flex items-center border-b border-line",
        isOpen() && "bg-raised",
      ]}
    >
      <button
        type="button"
        class="min-w-0 flex-1 p-4 pr-1 text-left"
        aria-current={isOpen() ? "page" : undefined}
        onClick={() => {
          audioUnlock();
          app.go({ name: "call", callId: props.call.call_id });
        }}
      >
        <span class="flex items-baseline gap-2">
          <span class="truncate font-medium">
            {addressText(props.call.to) || "Unknown"}
          </span>
          <Show when={isRunning()}>
            <span class="shrink-0 rounded-full bg-good px-2 py-0.5 text-xs font-medium text-card">
              {stateText(props.call.state)}
            </span>
          </Show>
          <Show when={props.call.assist_open.length > 0}>
            <span class="shrink-0 rounded-full bg-ask px-2 py-0.5 text-xs font-medium text-card">
              Asks for help
            </span>
          </Show>
          <time class="ml-auto shrink-0 text-xs text-dim">
            {startText(props.call.start_time)}
          </time>
        </span>
        <span class="mt-1 line-clamp-2 text-sm">{props.call.goal ?? ""}</span>
        <span class="mt-1 line-clamp-1 text-sm text-dim">{lastSaid()}</span>
      </button>
      <Show when={!isRunning()}>
        <button
          type="button"
          class="button button-quiet mr-2 text-primary"
          aria-label={`Call ${addressText(props.call.to)} again`}
          disabled={app.isStarting()}
          onClick={() => app.redial(props.call.call_id)}
        >
          <Phone size={20} />
        </button>
      </Show>
    </li>
  );
}
