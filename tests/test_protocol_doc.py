"""Checks every JSON example in docs/protocol.md against the OpenRPC
documents, so that the narrative cannot drift from the schemas."""

import json
import re
import unittest
from pathlib import Path

from voice_agent.protocol_reference import render
from voice_agent.settings import ErrorCode
from voice_agent.validation import params_check, result_check

_DOCS = Path(__file__).parent.parent / "docs"
_DOC = _DOCS / "protocol.md"


def _examples() -> list[dict]:
    return [json.loads(block) for block in
            re.findall(r"```json\n(.*?)\n```", _DOC.read_text(), re.DOTALL)]


class ProtocolDocTest(unittest.TestCase):
    """Each request, reply, and notification of the examples."""

    def test_every_example_matches_the_documents(self) -> None:
        examples = _examples()
        self.assertGreater(len(examples), 5)
        # A reply names its request only by `id`, so the method of each
        # request is kept for the reply that follows.
        methods: dict[int, str] = {}
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(example["jsonrpc"], "2.0")
                if "method" in example and "id" in example:
                    methods[example["id"]] = example["method"]
                    params_check("requests.json", example["method"],
                                 example["params"])
                elif "method" in example:
                    params_check("events.json", example["method"],
                                 example["params"])
                elif "result" in example:
                    result_check(methods[example["id"]], example["result"])
                else:
                    self.assertIn(example["error"]["code"],
                                  [int(code) for code in ErrorCode])

    def test_the_reference_is_generated_from_the_documents(self) -> None:
        self.assertEqual(
            (_DOCS / "protocol-reference.md").read_text(), render(),
            "docs/protocol-reference.md is out of date: run uv run python -m "
            "voice_agent.protocol_reference > docs/protocol-reference.md")


if __name__ == "__main__":
    unittest.main()
