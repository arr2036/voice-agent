import { Volume2 } from "@lucide/solid";
import { Show, useContext } from "solid-js";
import { AppContext } from "../lib/app";
import { audioUnlock } from "../lib/audio";
import { canMoveSound } from "../lib/output";

/** Moves the sound of a phone between the speaker, the earpiece, and a
 * headset, during a call or before the call. A computer chooses the speaker
 * with the headphones button. */
export function OutputButton(props: { class?: string }) {
  const app = useContext(AppContext);
  return (
    <Show when={canMoveSound()}>
      <button
        type="button"
        class={["button min-w-0", props.class]}
        aria-label={`Sound plays on ${app.audio.outputName()}, change`}
        disabled={app.audio.isChanging()}
        onClick={() => {
          audioUnlock();
          void app.audio.outputNext();
        }}
      >
        <Volume2 size={18} class="shrink-0" />
        <span class="max-w-24 truncate">{app.audio.outputName()}</span>
      </button>
    </Show>
  );
}
