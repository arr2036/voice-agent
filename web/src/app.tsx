import { createSignal, For, Match, Show, Switch, useContext } from "solid-js";
import { CallList } from "./components/CallList";
import { CallView } from "./components/CallView";
import { NewCall } from "./components/NewCall";
import { Search } from "./components/Search";
import { AppContext, createApp } from "./lib/app";

export function Root() {
  return (
    <AppContext value={createApp()}>
      <Page />
    </AppContext>
  );
}

/** On a wide window the list of calls stays beside what the user opened. */
function Page() {
  const app = useContext(AppContext);
  const isListShown = () => app.view().name === "list";
  const callShown = () => {
    const view = app.view();
    return view.name === "call" ? view : null;
  };
  const newShown = () => {
    const view = app.view();
    return view.name === "new" ? view : null;
  };
  const isReady = () => app.connection().state === "ready";
  return (
    <div class="flex h-full flex-col">
      <Show when={!isReady()}>
        <ConnectionNotice />
      </Show>
      <div class="flex min-h-0 flex-1" inert={!isReady()}>
        <div
          class={[
            "min-h-0 w-full flex-col border-line lg:flex lg:w-96 lg:shrink-0 lg:border-r",
            isListShown() ? "flex" : "hidden",
          ]}
        >
          <CallList />
        </div>
        <main
          class={[
            "min-h-0 min-w-0 flex-1 flex-col lg:flex",
            isListShown() ? "hidden" : "flex",
          ]}
        >
          <Switch
            fallback={
              <p class="m-auto p-6 text-dim">
                Choose a call, or start a new one.
              </p>
            }
          >
            <Match when={callShown()} keyed>
              {(view) => (
                // A new connection to the daemon follows the call again.
                <Show when={isReady()}>
                  <CallView callId={view.callId} seq={view.seq} />
                </Show>
              )}
            </Match>
            <Match when={newShown()} keyed>
              {(view) => <NewCall from={view.from} />}
            </Match>
            <Match when={app.view().name === "search"}>
              <Search />
            </Match>
          </Switch>
        </main>
      </div>
      <Toasts />
    </div>
  );
}

function ConnectionNotice() {
  const app = useContext(AppContext);
  const [text, setText] = createSignal("");
  const reason = () => {
    const connection = app.connection();
    return connection.state === "lost" ? connection.reason : null;
  };
  return (
    <output class="block border-b border-line bg-ask-soft p-4 pt-[max(1rem,env(safe-area-inset-top))] text-sm">
      <Switch>
        <Match when={app.connection().state === "connecting"}>
          Connecting to the daemon
        </Match>
        <Match when={reason()}>
          {(why) => (
            <div class="flex flex-wrap items-center gap-3">
              <span>Not connected: {why()}. Trying again.</span>
              <button type="button" class="button" onClick={app.connectAgain}>
                Try now
              </button>
            </div>
          )}
        </Match>
        <Match when={app.connection().state === "token"}>
          <form
            class="mx-auto flex max-w-xl flex-col gap-3"
            onSubmit={(event) => {
              event.preventDefault();
              app.tokenSet(text());
            }}
          >
            <label for="token">
              This page needs the address that <code>voice-agent web</code>{" "}
              prints on the computer of the daemon. Open that address, or paste
              it here.
            </label>
            <div class="flex gap-2">
              <input
                id="token"
                class="field"
                type="password"
                autocomplete="off"
                value={text()}
                onInput={(event) => setText(event.currentTarget.value)}
              />
              <button type="submit" class="button button-primary">
                Connect
              </button>
            </div>
          </form>
        </Match>
      </Switch>
    </output>
  );
}

function Toasts() {
  const app = useContext(AppContext);
  return (
    <div
      class="pointer-events-none fixed inset-x-0 top-0 z-20 flex flex-col items-center gap-2 p-3 pt-[max(0.75rem,env(safe-area-inset-top))]"
      aria-live="polite"
    >
      <For each={app.toasts()}>
        {(toast) => (
          <button
            type="button"
            class={[
              "pointer-events-auto w-full max-w-md rounded-lg border bg-card p-3 text-left text-sm shadow-lg",
              toast.tone === "error" && "border-danger text-danger",
              toast.tone === "ask" && "border-ask text-ask",
              toast.tone === "info" && "border-line",
            ]}
            onClick={() => {
              app.toastClose(toast.id);
              if (toast.callId) app.go({ name: "call", callId: toast.callId });
            }}
          >
            {toast.text}
            <Show when={toast.callId}>
              <span class="block font-medium">Tap to open the call</span>
            </Show>
          </button>
        )}
      </For>
    </div>
  );
}
