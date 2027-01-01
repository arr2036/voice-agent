import { createSignal, For, onSettled, Show, useContext } from "solid-js";
import { AppContext } from "../lib/app";
import { canChooseSpeaker } from "../lib/audio";
import { Dialog } from "./Dialog";

/** Chooses the microphone and the speaker. */
export function Devices(props: { onClose: () => void }) {
  const app = useContext(AppContext);
  const [found, setFound] = createSignal<MediaDeviceInfo[]>([]);
  const [input, setInput] = createSignal(() => app.audio.devices().input);
  const [output, setOutput] = createSignal(() => app.audio.devices().output);
  const [isMuteOn, setIsMuteOn] = createSignal(
    () => app.audio.devices().isMuteOn,
  );

  const read = async () =>
    setFound((await navigator.mediaDevices?.enumerateDevices()) ?? []);
  onSettled(() => {
    void read();
    const changed = () => void read();
    navigator.mediaDevices?.addEventListener("devicechange", changed);
    return () =>
      navigator.mediaDevices?.removeEventListener("devicechange", changed);
  });
  const named = (kind: MediaDeviceKind) =>
    found().filter(
      (device) =>
        device.kind === kind && device.label && device.deviceId !== "default",
    );
  // A browser names the devices only after the user allows the microphone.
  const isHidden = () =>
    found().length > 0 && found().every((device) => !device.label);

  async function allow() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      for (const track of stream.getTracks()) track.stop();
      await read();
    } catch {
      app.notify("The browser may not use the microphone", "error");
    }
  }

  return (
    <Dialog title="Microphone and speaker" onClose={props.onClose}>
      <form
        class="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault();
          void app.audio.devicesSet({
            input: input(),
            output: output(),
            isMuteOn: isMuteOn(),
          });
          props.onClose();
        }}
      >
        <Show when={isHidden()}>
          <button type="button" class="button" onClick={allow}>
            Show the names of the devices
          </button>
        </Show>
        <label class="flex flex-col gap-1 text-sm font-medium">
          Microphone
          <select
            class="field"
            onChange={(event) => setInput(event.currentTarget.value)}
          >
            <option value="" selected={input() === ""}>
              Default
            </option>
            <For each={named("audioinput")}>
              {(device) => (
                <option
                  value={device.deviceId}
                  selected={input() === device.deviceId}
                >
                  {device.label}
                </option>
              )}
            </For>
          </select>
        </label>
        <Show when={canChooseSpeaker}>
          <label class="flex flex-col gap-1 text-sm font-medium">
            Speaker
            <select
              class="field"
              onChange={(event) => setOutput(event.currentTarget.value)}
            >
              <option value="" selected={output() === ""}>
                Default
              </option>
              <For each={named("audiooutput")}>
                {(device) => (
                  <option
                    value={device.deviceId}
                    selected={output() === device.deviceId}
                  >
                    {device.label}
                  </option>
                )}
              </For>
            </select>
          </label>
        </Show>
        <label class="flex items-start gap-3 text-sm">
          <input
            type="checkbox"
            class="mt-0.5 size-5"
            checked={isMuteOn()}
            onChange={(event) => setIsMuteOn(event.currentTarget.checked)}
          />
          Mute my microphone while the speaker plays a voice. Use this if the
          other person hears an echo.
        </label>
        <div class="flex justify-end gap-2">
          <button type="button" class="button" onClick={() => props.onClose()}>
            Cancel
          </button>
          <button type="submit" class="button button-primary">
            Save
          </button>
        </div>
      </form>
    </Dialog>
  );
}
