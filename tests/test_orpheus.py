"""Tests for the chunks of Orpheus speech."""

import unittest

from voice_agent.orpheus import (CODE_OFFSET, CODES_PER_FRAME, CONTEXT_FRAMES,
                                 START_OF_SPEECH, FrameChunker)

START_OF_AI = 128261


def frames_push(chunker: FrameChunker, count: int) -> list[tuple[int, int]]:
    """Push the code tokens of `count` frames, and return the ready chunks"""
    ready = []
    for index in range(count * CODES_PER_FRAME):
        if (chunk := chunker.push(CODE_OFFSET + index % 4096)) is not None:
            ready.append(chunk)
    return ready


class FrameChunkerTest(unittest.TestCase):
    """The chunks that the chunker marks ready."""

    def test_the_chunks_grow_to_the_last_size(self) -> None:
        chunker = FrameChunker((3, 5, 9))
        chunker.push(START_OF_SPEECH)
        ready = frames_push(chunker, 3 + 5 + 9 + 9 + CONTEXT_FRAMES)
        self.assertEqual(ready, [(0, 3), (3, 8), (8, 17), (17, 26)])

    def test_a_chunk_waits_for_the_context_frames_after_the_chunk(self) -> None:
        chunker = FrameChunker((3,))
        chunker.push(START_OF_SPEECH)
        self.assertEqual(frames_push(chunker, 3 + CONTEXT_FRAMES - 1), [])
        self.assertEqual(frames_push(chunker, 1), [(0, 3)])

    def test_the_rest_holds_the_frames_not_yet_in_a_chunk(self) -> None:
        chunker = FrameChunker((3,))
        chunker.push(START_OF_SPEECH)
        frames_push(chunker, 3 + CONTEXT_FRAMES + 1)
        self.assertEqual(chunker.rest(), (3, 6))
        self.assertIsNone(chunker.rest())

    def test_the_rest_drops_a_frame_with_missing_codes(self) -> None:
        chunker = FrameChunker((9,))
        chunker.push(START_OF_SPEECH)
        frames_push(chunker, 2)
        chunker.push(CODE_OFFSET)
        self.assertEqual(chunker.rest(), (0, 2))

    def test_tokens_before_the_start_of_speech_are_not_codes(self) -> None:
        chunker = FrameChunker((3,))
        self.assertIsNone(chunker.push(START_OF_AI))
        self.assertIsNone(chunker.rest())
        chunker.push(START_OF_SPEECH)
        frames_push(chunker, 1)
        self.assertEqual(chunker.codes[:2], [0, 1])
        self.assertEqual(len(chunker.codes), CODES_PER_FRAME)


if __name__ == "__main__":
    unittest.main()
