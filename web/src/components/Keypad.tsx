import { createSignal, For, onSettled } from "solid-js";

const KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "*", "0", "#"];
// The daemon presses at most this many keys at a time.
const KEYS_MAX = 32;
// The pause after the last key that ends the keys for the agent.
const PAUSE_MS = 2000;

/** A phone keypad. While the user has the call, each key goes out at once.
 * While the agent has the call, the keypad collects the keys, and passes the
 * keys on after a pause. */
export function Keypad(props: {
  isCollecting: boolean;
  onKeys: (keys: string, isForAgent: boolean) => void;
}) {
  const [shown, setShown] = createSignal("");
  let keys = "";
  let timer: ReturnType<typeof setTimeout> | undefined;

  function end() {
    clearTimeout(timer);
    const collected = keys;
    keys = "";
    setShown("");
    if (collected) props.onKeys(collected, true);
  }

  function press(key: string) {
    if (!props.isCollecting) {
      props.onKeys(key, false);
      return;
    }
    keys += key;
    setShown(keys);
    clearTimeout(timer);
    if (keys.length >= KEYS_MAX) end();
    else timer = setTimeout(end, PAUSE_MS);
  }

  onSettled(() => {
    const typed = (event: KeyboardEvent) => {
      const isInBox =
        event.target instanceof HTMLElement &&
        event.target.closest("input, textarea, select, dialog");
      if (isInBox || event.metaKey || event.ctrlKey || event.altKey) return;
      if (KEYS.includes(event.key)) press(event.key);
    };
    addEventListener("keydown", typed);
    return () => {
      removeEventListener("keydown", typed);
      clearTimeout(timer);
    };
  });

  return (
    <div class="mx-auto w-full max-w-72 pt-2">
      <output class="h-5 truncate block text-center text-sm text-dim">
        {shown() && `The agent presses ${shown()}`}
      </output>
      <div class="grid grid-cols-3 gap-2">
        <For each={KEYS}>
          {(key) => (
            <button
              type="button"
              class="h-12 rounded-lg bg-raised text-xl font-medium active:bg-primary active:text-on-primary"
              onClick={() => press(key)}
            >
              {key}
            </button>
          )}
        </For>
      </div>
    </div>
  );
}
