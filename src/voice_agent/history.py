"""The messages of a call that Claude reads."""


class History:
    """The messages of the call that Claude reads, oldest first.

    The API needs the results of the tool calls of one assistant turn at
    the start of the next user turn, so the history keeps the results of
    the last assistant turn until the next user turn.
    """

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self._tool_results: list[dict] = []

    def user_message(self, heard: str) -> dict:
        """Return the user turn for `heard`, after the results of the tool
        calls of the last assistant turn."""
        if not self._tool_results:
            return {"role": "user", "content": heard}
        return {"role": "user",
                "content": self._tool_results + [{"type": "text",
                                                  "text": heard}]}

    def user_add(self, heard: str) -> None:
        """Add the user turn for `heard`."""
        self.messages.append(self.user_message(heard))
        self._tool_results = []

    def system_add(self, text: str) -> None:
        """Add a system message, such as guidance for the next reply."""
        self.messages.append({"role": "system", "content": text})

    def assistant_add(self, content: list[dict],
                      tool_results: list[dict]) -> None:
        """Add an assistant turn, and the results of the tool calls of the
        turn for the next user turn."""
        self.messages.append({"role": "assistant", "content": content})
        self._tool_results = tool_results

    @property
    def last_tool_names(self) -> set[str]:
        """The names of the tools that the last assistant turn called."""
        if not self.messages or self.messages[-1]["role"] != "assistant":
            return set()
        return {block["name"] for block in self.messages[-1]["content"]
                if block["type"] == "tool_use"}

    @property
    def last_text(self) -> str | None:
        """The text of the last assistant turn, when the last message is an
        assistant turn with text."""
        if not self.messages or self.messages[-1]["role"] != "assistant":
            return None
        texts = [block["text"] for block in self.messages[-1]["content"]
                 if block["type"] == "text"]
        return texts[-1] if texts else None
