import { ArrowLeft } from "@lucide/solid";
import { createSignal, For, onSettled, Show, useContext } from "solid-js";
import { AppContext } from "../lib/app";

interface Match {
  call_id: string;
  seq: number;
  type: string;
  by?: string;
  text: string;
  highlight: [number, number][];
}

const LABELS: Record<string, string> = {
  "call.started": "Goal",
  "assist.request": "Request",
  "assist.action": "Guidance",
  "call.stopped": "End",
  "call.verdict": "Verdict",
};
const SPEAKERS: Record<string, string> = {
  other: "Them",
  agent: "Agent",
  user: "You",
};
const LIMIT = 100;

/** The text in parts, each marked or not. The daemon counts characters as
 * Python does, which differs from JavaScript for an emoji. */
function partsOf(match: Match): { text: string; isMarked: boolean }[] {
  const characters = Array.from(match.text);
  const parts: { text: string; isMarked: boolean }[] = [];
  let at = 0;
  for (const [start, end] of match.highlight) {
    parts.push({ text: characters.slice(at, start).join(""), isMarked: false });
    parts.push({ text: characters.slice(start, end).join(""), isMarked: true });
    at = end;
  }
  parts.push({ text: characters.slice(at).join(""), isMarked: false });
  return parts.filter((part) => part.text);
}

export function Search() {
  const app = useContext(AppContext);
  const [text, setText] = createSignal("");
  const [found, setFound] = createSignal<{ match: Match[]; more: boolean }>({
    match: [],
    more: false,
  });
  let latest = 0;
  let box: HTMLInputElement | undefined;
  onSettled(() => box?.focus());

  async function find(value: string) {
    setText(value);
    const mine = ++latest;
    const query = value.trim();
    if (!query) {
      setFound({ match: [], more: false });
      return;
    }
    try {
      const reply = await app.request<{ match: Match[]; more: boolean }>(
        "call.search",
        {
          text: query,
          limit: LIMIT,
        },
      );
      // A newer text has its own search.
      if (mine === latest) setFound(reply);
    } catch (error) {
      if (mine === latest) app.fail(error);
    }
  }

  const count = () => {
    const { match, more } = found();
    const calls = new Set(match.map((item) => item.call_id)).size;
    const plural = (value: number, one: string, many: string) =>
      `${value} ${value === 1 ? one : many}`;
    return `${more ? "The first " : ""}${plural(match.length, "match", "matches")} in ${plural(calls, "call", "calls")}`;
  };

  return (
    <>
      <header class="flex items-center gap-2 border-b border-line bg-card p-2 pt-[max(0.5rem,env(safe-area-inset-top))]">
        <button
          type="button"
          class="button button-quiet"
          aria-label="Back to the calls"
          onClick={() => app.go({ name: "list" })}
        >
          <ArrowLeft size={20} />
        </button>
        <input
          ref={(element) => {
            box = element;
          }}
          class="field"
          type="search"
          maxlength={200}
          aria-label="Search every call"
          placeholder="Search every call"
          value={text()}
          onInput={(event) => find(event.currentTarget.value)}
        />
      </header>
      <Show when={text().trim()}>
        <output class="block px-4 py-2 text-xs text-dim">{count()}</output>
      </Show>
      <ul class="min-h-0 flex-1 overflow-y-auto">
        <For each={found().match}>
          {(match) => (
            <li class="border-b border-line">
              <button
                type="button"
                class="w-full p-4 text-left text-sm"
                onClick={() =>
                  app.go({
                    name: "call",
                    callId: match.call_id,
                    seq: match.seq,
                  })
                }
              >
                <span class="block text-xs text-dim">
                  {match.type === "line.said"
                    ? SPEAKERS[match.by ?? ""]
                    : LABELS[match.type]}
                  , call {match.call_id}
                </span>
                <For each={partsOf(match)}>
                  {(part) => (
                    <Show when={part.isMarked} fallback={part.text}>
                      <mark class="rounded bg-ask-soft px-0.5 font-medium text-ask">
                        {part.text}
                      </mark>
                    </Show>
                  )}
                </For>
              </button>
            </li>
          )}
        </For>
      </ul>
    </>
  );
}
