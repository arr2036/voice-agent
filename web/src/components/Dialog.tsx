import type { JSX } from "@solidjs/web";
import { createUniqueId, onSettled } from "solid-js";

/** A dialog over the page. Escape closes the dialog. */
export function Dialog(props: {
  title: string;
  onClose: () => void;
  children: JSX.Element;
}) {
  const titleId = createUniqueId();
  let dialog: HTMLDialogElement | undefined;
  onSettled(() => {
    dialog?.showModal();
    return () => dialog?.close();
  });
  return (
    <dialog
      ref={(element) => {
        dialog = element;
      }}
      class="m-auto w-[calc(100%-2rem)] max-w-md rounded-xl border border-line bg-card p-5 text-ink"
      aria-labelledby={titleId}
      onCancel={(event) => {
        event.preventDefault();
        props.onClose();
      }}
    >
      <h2 id={titleId} class="mb-3 text-lg font-semibold">
        {props.title}
      </h2>
      {props.children}
    </dialog>
  );
}

/** Asks before something that the user cannot undo. */
export function Confirm(props: {
  title: string;
  text: string;
  action: string;
  onAnswer: (isYes: boolean) => void;
}) {
  return (
    <Dialog title={props.title} onClose={() => props.onAnswer(false)}>
      <p class="text-sm text-dim">{props.text}</p>
      <div class="mt-5 flex justify-end gap-2">
        <button
          type="button"
          class="button"
          onClick={() => props.onAnswer(false)}
        >
          Cancel
        </button>
        <button
          type="button"
          class="button button-danger"
          onClick={() => props.onAnswer(true)}
        >
          {props.action}
        </button>
      </div>
    </Dialog>
  );
}
