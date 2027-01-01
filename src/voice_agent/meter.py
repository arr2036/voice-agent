"""The level meter of a call in the daemon."""

from collections.abc import Callable


class LevelMeter:
    """Loudest sample from the line and to the line since the last read.

    The line reports each block of audio to `update()` on the event loop, as
    the input for the audio from the line and the output for the audio to
    the line. `on_change`, when set, runs after each report.
    """

    def __init__(self) -> None:
        self.on_change: Callable[[], None] | None = None
        self._input = 0.0
        self._output = 0.0

    def update(self, input_peak: float | None,
               output_peak: float | None) -> None:
        """Record the peaks of one block. `None` marks a side not in it."""
        if input_peak is not None:
            self._input = max(self._input, input_peak)
        if output_peak is not None:
            self._output = max(self._output, output_peak)
        if self.on_change:
            self.on_change()

    def read(self) -> tuple[float, float]:
        """Return the input and output peaks, and start new ones."""
        peaks = (self._input, self._output)
        self._input = 0.0
        self._output = 0.0
        return peaks
