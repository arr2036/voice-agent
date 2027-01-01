import { ArrowLeft, Plus, X } from "@lucide/solid";
import { createSignal, createStore, For, Show, useContext } from "solid-js";
import { AppContext, type StartRequest } from "../lib/app";
import { audioUnlock } from "../lib/audio";
import type { EventOf } from "../lib/protocol";
import {
  addressText,
  type CalleeKind,
  calleeKind,
  toAddress,
} from "../lib/words";

interface Fact {
  name: string;
  value: string;
  source: "public" | "text" | "keychain";
}

const SOURCES = [
  { value: "public", label: "The agent knows it" },
  { value: "text", label: "Private" },
  { value: "keychain", label: "Private, from the keychain" },
] as const;

function factsOf(from: EventOf<"call.started"> | undefined): Fact[] {
  const facts: Fact[] = [
    ...Object.entries(from?.brief.may_give_out ?? {}).map(([name, value]) => ({
      name,
      value: String(value),
      source: "public" as const,
    })),
    ...Object.entries(from?.brief.private_fact ?? {}).map(
      ([name, { source }]) => ({
        name,
        value: "",
        source,
      }),
    ),
  ];
  return facts.length > 0 ? facts : [{ name: "", value: "", source: "public" }];
}

const CALLEES: { kind: CalleeKind; label: string }[] = [
  { kind: "phone", label: "A phone number" },
  { kind: "simulated", label: "Practice, with a simulated person" },
  { kind: "local", label: "Practice, I play the other person" },
  { kind: "address", label: "A SIP address" },
];

/** The form for a new call, filled from an earlier call if any. */
export function NewCall(props: { from?: EventOf<"call.started"> }) {
  const app = useContext(AppContext);
  const [to, setTo] = createSignal(() => addressText(props.from?.to));
  const [kind, setKind] = createSignal<CalleeKind>(() =>
    calleeKind(props.from?.to),
  );
  const [goal, setGoal] = createSignal(() => props.from?.brief.goal ?? "");
  const [principal, setPrincipal] = createSignal(
    () => props.from?.brief.principal_name ?? "",
  );
  const [mayAsk, setMayAsk] = createSignal(
    () => props.from?.brief.assist_request_allowed ?? true,
  );
  const [isSaved, setIsSaved] = createSignal(
    () => props.from?.audio.save ?? true,
  );
  const [isDebug, setIsDebug] = createSignal(() => props.from?.debug ?? false);
  const [isStarting, setIsStarting] = createSignal(false);
  const [facts, setFacts] = createStore<Fact[]>((draft) => {
    draft.push(...factsOf(props.from));
  }, []);

  // A form filled from a call of another kind shows the kind, so that the user
  // sees whom the call reaches.
  const isKindShown = () => app.isDebug() || kind() !== "phone";
  // A practice call needs no number.
  const isTyped = () => kind() === "phone" || kind() === "address";

  function request(): StartRequest {
    const named = facts
      .map((fact) => ({ ...fact, name: fact.name.trim() }))
      .filter((fact) => fact.name);
    return {
      to: isTyped() ? toAddress(to()) : `${kind()}:`,
      brief: {
        goal: goal().trim(),
        principal_name: principal().trim() || null,
        assist_request_allowed: mayAsk(),
        may_give_out: Object.fromEntries(
          named
            .filter((fact) => fact.source === "public")
            .map((fact) => [fact.name, fact.value.trim()]),
        ),
        private_fact: Object.fromEntries(
          named
            .filter((fact) => fact.source !== "public")
            .map((fact) => [
              fact.name,
              fact.source === "text"
                ? { source: "text" as const, value: fact.value.trim() }
                : { source: "keychain" as const },
            ]),
        ),
      },
      audio: { save: isSaved() },
      debug: app.isDebug() && isDebug(),
    };
  }

  async function start() {
    // The tap on the button lets the page play the audio of the call.
    audioUnlock();
    setIsStarting(true);
    await app.callStart(request());
    setIsStarting(false);
  }

  return (
    <form
      class="flex min-h-0 flex-1 flex-col"
      onSubmit={(event) => {
        event.preventDefault();
        void start();
      }}
    >
      <header class="flex items-center gap-2 border-b border-line bg-card p-2 pt-[max(0.5rem,env(safe-area-inset-top))]">
        <button
          type="button"
          class="button button-quiet"
          aria-label="Back to the calls"
          onClick={() => app.go({ name: "list" })}
        >
          <ArrowLeft size={20} />
        </button>
        <h1 class="mr-auto text-lg font-semibold">New call</h1>
        <button
          type="submit"
          class="button button-primary"
          disabled={
            isStarting() || (isTyped() && !to().trim()) || !goal().trim()
          }
        >
          {isStarting() ? "Starting" : "Call"}
        </button>
      </header>
      <div class="min-h-0 flex-1 overflow-y-auto">
        <div class="mx-auto flex max-w-2xl flex-col gap-5 p-4 pb-10">
          <Show when={isKindShown()}>
            <label class="flex flex-col gap-1 text-sm font-medium">
              Call
              <select
                class="field"
                onChange={(event) => {
                  setKind(event.currentTarget.value as CalleeKind);
                  setTo("");
                }}
              >
                <For each={CALLEES}>
                  {(callee) => (
                    <option
                      value={callee.kind}
                      selected={kind() === callee.kind}
                    >
                      {callee.label}
                    </option>
                  )}
                </For>
              </select>
            </label>
          </Show>
          <Show when={isTyped()}>
            <label class="flex flex-col gap-1 text-sm font-medium">
              {kind() === "phone" ? "Number" : "SIP address"}
              <input
                class="field"
                type="text"
                // A phone shows only digits for a number, and letters for an
                // address.
                inputmode={kind() === "phone" ? "tel" : "email"}
                autocomplete="off"
                autocapitalize="off"
                placeholder={
                  kind() === "phone"
                    ? "+1 613 555 0123"
                    : "sip:alice@example.com"
                }
                value={to()}
                onInput={(event) => setTo(event.currentTarget.value)}
              />
            </label>
          </Show>
          <label class="flex flex-col gap-1 text-sm font-medium">
            Goal
            <textarea
              class="field min-h-28"
              placeholder="What should the agent get done?"
              value={goal()}
              onInput={(event) => setGoal(event.currentTarget.value)}
            />
          </label>
          <fieldset class="flex flex-col gap-3">
            <legend class="mb-1 text-sm font-medium">
              Facts the agent may give out
            </legend>
            <For each={facts} keyed={false}>
              {(fact, index) => (
                <div class="flex flex-col gap-2 rounded-lg border border-line p-3">
                  <div class="flex gap-2">
                    <input
                      class="field"
                      aria-label="What the fact is"
                      placeholder="What it is, such as account number"
                      value={fact().name}
                      onInput={(event) => {
                        const name = event.currentTarget.value;
                        setFacts((draft) => {
                          draft[index].name = name;
                        });
                      }}
                    />
                    <button
                      type="button"
                      class="button button-quiet"
                      aria-label="Remove the fact"
                      onClick={() =>
                        setFacts((draft) => {
                          draft.splice(index, 1);
                        })
                      }
                    >
                      <X size={18} />
                    </button>
                  </div>
                  <div class="flex flex-wrap gap-2">
                    <select
                      class="field sm:w-64"
                      aria-label="Who sees the value"
                      onChange={(event) => {
                        const source = event.currentTarget
                          .value as Fact["source"];
                        setFacts((draft) => {
                          draft[index].source = source;
                        });
                      }}
                    >
                      <For each={SOURCES}>
                        {(source) => (
                          <option
                            value={source.value}
                            selected={fact().source === source.value}
                          >
                            {source.label}
                          </option>
                        )}
                      </For>
                    </select>
                    <Show when={fact().source !== "keychain"}>
                      <input
                        class="field min-w-40 flex-1 sm:w-auto"
                        aria-label="Value"
                        placeholder="Value"
                        autocomplete="off"
                        type={fact().source === "text" ? "password" : "text"}
                        value={fact().value}
                        onInput={(event) => {
                          const value = event.currentTarget.value;
                          setFacts((draft) => {
                            draft[index].value = value;
                          });
                        }}
                      />
                    </Show>
                  </div>
                </div>
              )}
            </For>
            <button
              type="button"
              class="button self-start"
              onClick={() =>
                setFacts((draft) => {
                  draft.push({ name: "", value: "", source: "public" });
                })
              }
            >
              <Plus size={18} /> Add a fact
            </button>
            <p class="text-xs text-dim">
              The voice says a private fact, and the model never sees the value.
            </p>
          </fieldset>
          <label class="flex flex-col gap-1 text-sm font-medium">
            Calling for
            <input
              class="field"
              placeholder="Leave empty to keep your name private"
              autocomplete="off"
              value={principal()}
              onInput={(event) => setPrincipal(event.currentTarget.value)}
            />
          </label>
          <div class="flex flex-col gap-3">
            <Choice
              label="The agent may ask for help"
              value={mayAsk()}
              onChange={setMayAsk}
            />
            <Choice
              label="Save the recordings"
              value={isSaved()}
              onChange={setIsSaved}
            />
            <Show when={app.isDebug()}>
              <Choice
                label="Show debug events"
                value={isDebug()}
                onChange={setIsDebug}
              />
            </Show>
          </div>
        </div>
      </div>
    </form>
  );
}

function Choice(props: {
  label: string;
  value: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label class="flex items-center gap-3 text-sm">
      <input
        type="checkbox"
        class="size-5"
        checked={props.value}
        onChange={(event) => props.onChange(event.currentTarget.checked)}
      />
      {props.label}
    </label>
  );
}
