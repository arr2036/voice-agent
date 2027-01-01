import {
  ArrowLeft,
  Ear,
  EarOff,
  Grid3x3,
  Mic,
  MicOff,
  Minus,
  Pause,
  Phone,
  PhoneOff,
  Play,
  Plus,
  Send,
  Square,
  Trash2,
  Undo2,
  Volume2,
} from "@lucide/solid";
import {
  createEffect,
  createSignal,
  For,
  onSettled,
  Show,
  useContext,
} from "solid-js";
import { AppContext } from "../lib/app";
import { audioUnlock } from "../lib/audio";
import { createFeed, type Feed, type FeedLine } from "../lib/feed";
import {
  GAIN_MAX_DB,
  GAIN_MIN_DB,
  GAIN_STEP_DB,
  type UserMode,
} from "../lib/useraudio";
import { addressText, statusText, type Tone } from "../lib/words";
import { Confirm } from "./Dialog";
import { Keypad } from "./Keypad";

const TONES: Record<Tone, string> = {
  other: "text-other",
  agent: "text-agent",
  user: "text-you",
  assist: "text-ask",
  hold: "text-hold",
  quiet: "text-dim",
  bad: "text-danger",
  good: "text-good",
  strong: "font-medium",
};

export function CallView(props: { callId: string; seq?: number }) {
  const app = useContext(AppContext);
  // The page creates the view again for another call.
  // oxlint-disable-next-line solid/reactivity
  const feed = createFeed(app, props.callId);
  const [isDeleting, setIsDeleting] = createSignal(false);
  const [isEnding, setIsEnding] = createSignal(false);
  onSettled(() => {
    void feed.open();
    return feed.close;
  });
  const isEnded = () => feed.state() === "ended";

  /** Ends the call, and says so before the daemon answers. */
  async function end() {
    setIsEnding(true);
    const isTaken = await app.tell("call.stop", {
      call_id: props.callId,
      reason: "stopped from the web page",
    });
    if (!isTaken) setIsEnding(false);
  }
  const mode = () => app.audio.mode(props.callId);

  return (
    <>
      <header class="border-b border-line bg-card pt-[env(safe-area-inset-top)]">
        <div class="flex items-center gap-1 p-2">
          <button
            type="button"
            class="button button-quiet lg:hidden"
            aria-label="Back to the calls"
            onClick={() => app.go({ name: "list" })}
          >
            <ArrowLeft size={20} />
          </button>
          <div class="mr-auto min-w-0 px-1">
            <h1 class="truncate font-semibold">
              {addressText(feed.started()?.to) || props.callId}
            </h1>
            <output class="block truncate text-xs text-dim">
              {statusText(feed.state(), feed.audio())}
            </output>
          </div>
          <Show when={feed.lines().some((line) => line.recorded)}>
            <button
              type="button"
              class="button button-quiet"
              aria-label={
                feed.isReplaying() ? "Stop the replay" : "Replay the call"
              }
              onClick={() => {
                audioUnlock();
                feed.replayToggle();
              }}
            >
              <Show when={feed.isReplaying()} fallback={<Play size={20} />}>
                <Square size={20} />
              </Show>
            </button>
          </Show>
          <Show when={isEnded()}>
            <button
              type="button"
              class="button button-quiet"
              aria-label="Delete the call"
              onClick={() => setIsDeleting(true)}
            >
              <Trash2 size={20} />
            </button>
          </Show>
          <Show when={feed.state() && !isEnded()}>
            <button
              type="button"
              class="button button-danger"
              disabled={isEnding()}
              onClick={end}
            >
              <PhoneOff size={18} /> {isEnding() ? "Ending" : "End"}
            </button>
          </Show>
        </div>
        {/* The box ends half way down a line, which shows that the goal scrolls.
            The tabindex lets a keyboard scroll the goal. */}
        <section
          class="mx-4 mb-2 max-h-17.5 overflow-y-auto overscroll-contain text-sm whitespace-pre-line text-dim"
          aria-label="Goal"
          tabindex="0"
        >
          {feed.started()?.brief.goal}
        </section>
      </header>
      <Transcript feed={feed} seq={props.seq} />
      <footer class="border-t border-line bg-card p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
        <div class="mx-auto flex max-w-3xl flex-col gap-3">
          <Meters feed={feed} mode={mode()} />
          <Show when={isEnded()}>
            <div class="flex gap-2">
              <button
                type="button"
                class="button button-primary flex-1"
                disabled={app.isStarting()}
                onClick={() => app.redial(props.callId)}
              >
                <Phone size={18} /> Redial
              </button>
              <button
                type="button"
                class="button flex-1"
                onClick={() => app.retry(props.callId)}
              >
                Edit and call
              </button>
            </div>
          </Show>
          <Show when={feed.state() && !isEnded()}>
            <Controls feed={feed} mode={mode()} />
          </Show>
        </div>
      </footer>
      <Show when={isDeleting()}>
        <Confirm
          title="Delete this call?"
          text="This erases the transcript and every recording of the call. You cannot undo this."
          action="Delete"
          onAnswer={(isYes) => {
            setIsDeleting(false);
            if (isYes) void app.callsDelete([props.callId]);
          }}
        />
      </Show>
    </>
  );
}

function Transcript(props: { feed: Feed; seq?: number }) {
  let box: HTMLDivElement | undefined;
  // A reader who has scrolled up keeps the place.
  let isAtEnd = true;
  let isFound = false;
  createEffect(
    () => ({
      count: props.feed.lines().length,
      asked: props.feed.asked(),
      isLoaded: props.feed.isLoaded(),
      seq: props.seq,
    }),
    ({ isLoaded, seq }) => {
      if (!box || !isLoaded) return;
      const found =
        seq && !isFound ? box.querySelector(`[data-seq="${seq}"]`) : null;
      if (found) {
        isFound = true;
        isAtEnd = false;
        found.scrollIntoView({ block: "center" });
      } else if (isAtEnd) {
        box.scrollTop = box.scrollHeight;
      }
    },
  );
  return (
    <div
      ref={(element) => {
        box = element;
      }}
      class="min-h-0 flex-1 overflow-y-auto"
      onScroll={(event) => {
        const { scrollTop, scrollHeight, clientHeight } = event.currentTarget;
        isAtEnd = scrollHeight - scrollTop - clientHeight < 40;
      }}
    >
      <ol class="mx-auto flex max-w-3xl flex-col gap-1 p-3">
        <For each={props.feed.lines()}>
          {(line) => (
            <li data-seq={line.seq}>
              <TranscriptLine
                line={line}
                feed={props.feed}
                isFound={props.seq === line.seq}
              />
              <Show when={props.feed.asked()?.seq === line.seq}>
                <TakeOverAnswer feed={props.feed} />
              </Show>
            </li>
          )}
        </For>
      </ol>
    </div>
  );
}

function TranscriptLine(props: {
  line: FeedLine;
  feed: Feed;
  isFound: boolean;
}) {
  const isPlaying = () => props.feed.playingSeq() === props.line.seq;
  const body = () => (
    <>
      <time class="w-10 shrink-0 pt-0.5 text-xs text-dim tabular-nums">
        {props.line.time}
      </time>
      <span
        class={[
          "min-w-0 flex-1 break-words",
          props.line.speaker ? "" : `text-sm ${TONES[props.line.tone]}`,
        ]}
      >
        <Show when={props.line.speaker}>
          <span class={["font-semibold", TONES[props.line.tone]]}>
            {props.line.speaker}:{" "}
          </span>
        </Show>
        <Show when={props.line.label}>
          <span class="font-semibold">{props.line.label}. </span>
        </Show>
        {props.line.text}
        <For each={props.line.more ?? []}>
          {(more) => (
            <span class="mt-1 block text-ink">
              <span class="font-semibold">{more.label}: </span>
              {more.text}
            </span>
          )}
        </For>
      </span>
      <Show when={isPlaying()}>
        <Square size={16} class="mt-1 shrink-0 text-danger" />
      </Show>
    </>
  );
  const look = () => [
    "flex w-full items-start gap-2 rounded-md px-2 py-1 text-left",
    { "bg-ask-soft": props.isFound, "bg-raised": isPlaying() },
  ];
  return (
    <Show
      when={props.line.recorded}
      fallback={<div class={look()}>{body()}</div>}
    >
      <button
        type="button"
        class={look()}
        title="Play the recording"
        onClick={() => {
          audioUnlock();
          props.feed.lineToggle(props.line.seq);
        }}
      >
        {body()}
      </button>
    </Show>
  );
}

function TakeOverAnswer(props: { feed: Feed }) {
  const app = useContext(AppContext);
  const assistId = () => props.feed.asked()?.assistId ?? undefined;
  return (
    <div class="flex gap-2 py-2 pl-14">
      <button
        type="button"
        class="button button-primary"
        onClick={() => {
          audioUnlock();
          void app.audio.modeSet(props.feed.callId, "take_over", assistId());
        }}
      >
        Take over
      </button>
      <button
        type="button"
        class="button"
        onClick={() => {
          // A request from Claude takes no answer.
          if (assistId() === undefined) props.feed.askedClose();
          else {
            void app.tell("call.assist", {
              call_id: props.feed.callId,
              assist_id: assistId(),
              text: "The user cannot take over the call. Carry on with the call yourself.",
            });
          }
        }}
      >
        Decline
      </button>
    </div>
  );
}

function Meters(props: { feed: Feed; mode: UserMode }) {
  const app = useContext(AppContext);
  const isLocalAudio = () => app.audio.callId() === props.feed.callId;
  const from = () =>
    isLocalAudio() ? app.audio.levels()[0] : props.feed.levels().from;
  const to = () =>
    isLocalAudio() ? app.audio.levels()[1] : props.feed.levels().to;
  return (
    <div class="flex flex-col gap-1">
      <Meter
        label="Them"
        level={from()}
        isSpeech={props.feed.levels().isSpeech}
      />
      <Meter
        label={props.feed.audio().output_mode === "user" ? "You" : "Agent"}
        level={to()}
        isSpeech={false}
      />
    </div>
  );
}

const FLOOR_DB = -60;

function Meter(props: { label: string; level: number; isSpeech: boolean }) {
  const db = () =>
    props.level > 0
      ? Math.max(FLOOR_DB, 20 * Math.log10(props.level))
      : FLOOR_DB;
  return (
    <div class="flex items-center gap-2 text-xs text-dim">
      <span class="w-10">{props.label}</span>
      <meter
        class="sr-only"
        min={FLOOR_DB}
        max={0}
        value={db()}
        aria-label={`Level of ${props.label}`}
      />
      <span class="h-1.5 flex-1 overflow-hidden rounded-full bg-raised">
        <span
          class={[
            "block h-full origin-left rounded-full transition-transform duration-75",
            db() > -1 ? "bg-danger" : db() > -6 ? "bg-ask" : "bg-good",
          ]}
          style={{ transform: `scaleX(${1 - db() / FLOOR_DB})` }}
        />
      </span>
      <span
        class={[
          "size-2 rounded-full",
          props.isSpeech ? "bg-good" : "bg-raised",
        ]}
      />
    </div>
  );
}

function Controls(props: { feed: Feed; mode: UserMode }) {
  const app = useContext(AppContext);
  const [guidance, setGuidance] = createSignal("");
  const [isKeypadOpen, setIsKeypadOpen] = createSignal(false);
  const callId = () => props.feed.callId;
  const isLocal = () => props.feed.started()?.to.startsWith("local:") ?? false;
  const isPaused = () => props.feed.audio().output_mode === "none";
  // The keypad would cover the transcript on a phone.
  const roomForKeypad = () => (isKeypadOpen() ? "max-lg:hidden" : "");

  const modeSet = (mode: UserMode) => {
    audioUnlock();
    void app.audio.modeSet(
      callId(),
      mode,
      props.feed.asked()?.assistId ?? undefined,
    );
  };

  async function guide() {
    const text = guidance().trim();
    if (!text) return;
    if (await app.tell("call.assist", { call_id: callId(), text })) {
      setGuidance("");
    }
  }

  return (
    <>
      <Show when={!isLocal()}>
        <div class="grid grid-cols-2 gap-2">
          <Show
            when={props.mode === "agent"}
            fallback={
              <button
                type="button"
                class="button"
                disabled={app.audio.isChanging()}
                onClick={() => modeSet("agent")}
              >
                <EarOff size={18} />{" "}
                {props.mode === "take_over" ? "Leave" : "Stop listening"}
              </button>
            }
          >
            <button
              type="button"
              class="button"
              disabled={app.audio.isChanging()}
              onClick={() => modeSet("listen_in")}
            >
              <Ear size={18} /> Listen in
            </button>
          </Show>
          <Show
            when={props.mode === "take_over"}
            fallback={
              <button
                type="button"
                class="button button-primary"
                disabled={app.audio.isChanging()}
                onClick={() => modeSet("take_over")}
              >
                <Mic size={18} /> Take over
              </button>
            }
          >
            <button
              type="button"
              class="button button-primary"
              disabled={app.audio.isChanging()}
              onClick={() => modeSet("listen_in")}
            >
              <Undo2 size={18} /> Hand back
            </button>
          </Show>
        </div>
      </Show>
      <div class="grid auto-cols-fr grid-flow-col gap-2">
        <Show when={app.audio.callId() === callId() && app.audio.isTalking()}>
          <button
            type="button"
            class={["button tile", { "button-danger": app.audio.isMuted() }]}
            aria-pressed={app.audio.isMuted() ? "true" : "false"}
            onClick={() => app.audio.muteToggle()}
          >
            <Show when={app.audio.isMuted()} fallback={<Mic size={18} />}>
              <MicOff size={18} />
            </Show>
            {app.audio.isMuted() ? "Muted" : "Mute"}
          </button>
        </Show>
        <Show when={props.mode !== "take_over"}>
          <button
            type="button"
            class="button tile"
            onClick={() =>
              app.tell("call.assist", {
                call_id: callId(),
                audio: { output_mode: isPaused() ? "agent" : "none" },
              })
            }
          >
            <Show when={isPaused()} fallback={<Pause size={18} />}>
              <Play size={18} />
            </Show>
            {isPaused() ? "Resume agent" : "Pause agent"}
          </button>
        </Show>
        <Show when={app.audio.callId() === callId()}>
          <OutputButton />
        </Show>
        <button
          type="button"
          class={["button tile", { "bg-raised": isKeypadOpen() }]}
          aria-expanded={isKeypadOpen() ? "true" : "false"}
          onClick={() => setIsKeypadOpen((isOpen) => !isOpen)}
        >
          <Grid3x3 size={18} /> Keypad
        </button>
      </div>
      <Show when={app.audio.callId() === callId()}>
        <fieldset
          class={[
            "flex items-stretch overflow-hidden rounded-lg border border-line",
            roomForKeypad(),
          ]}
          aria-label="Volume"
        >
          <button
            type="button"
            class="button button-quiet w-16 rounded-none"
            aria-label="Quieter"
            disabled={app.audio.gainDb() <= GAIN_MIN_DB}
            onClick={() => app.audio.gainStep(-GAIN_STEP_DB)}
          >
            <Minus size={18} />
          </button>
          <output class="flex flex-1 items-center justify-center border-x border-line text-sm tabular-nums">
            Volume {app.audio.gainDb() > 0 ? "+" : ""}
            {app.audio.gainDb()} dB
          </output>
          <button
            type="button"
            class="button button-quiet w-16 rounded-none"
            aria-label="Louder"
            disabled={app.audio.gainDb() >= GAIN_MAX_DB}
            onClick={() => app.audio.gainStep(GAIN_STEP_DB)}
          >
            <Plus size={18} />
          </button>
        </fieldset>
      </Show>
      <Show when={isKeypadOpen()}>
        <Keypad
          isCollecting={props.feed.audio().output_mode === "agent"}
          onKeys={(keys, isForAgent) =>
            app.tell("call.assist", {
              call_id: callId(),
              ...(isForAgent
                ? {
                    text: `The user typed ${keys} on the keypad. Press the keys ${keys} now.`,
                  }
                : { keys }),
            })
          }
        />
      </Show>
      <form
        class={["flex gap-2", roomForKeypad()]}
        onSubmit={(event) => {
          event.preventDefault();
          void guide();
        }}
      >
        <input
          class="field"
          aria-label="Guidance for the agent"
          placeholder="Guidance for the agent"
          autocomplete="off"
          enterkeyhint="send"
          value={guidance()}
          onInput={(event) => setGuidance(event.currentTarget.value)}
        />
        <button
          type="submit"
          class="button button-primary"
          aria-label="Send the guidance"
          disabled={!guidance().trim()}
        >
          <Send size={18} />
        </button>
      </form>
    </>
  );
}

/** Moves the sound of a phone between the speaker, the earpiece, and a
 * headset. A computer chooses the speaker with the headphones button. */
function OutputButton() {
  const app = useContext(AppContext);
  const isPhone = matchMedia("(pointer: coarse)").matches;
  const label = () => app.audio.output()?.label ?? "Sound";
  return (
    <Show when={isPhone && app.audio.outputs().length > 1}>
      <button
        type="button"
        class="button tile"
        aria-label={`Sound plays on ${label()}, change`}
        onClick={() => app.audio.outputNext()}
      >
        <Volume2 size={18} />
        <span class="max-w-full truncate">{label()}</span>
      </button>
    </Show>
  );
}
