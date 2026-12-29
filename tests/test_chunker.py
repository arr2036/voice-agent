"""Tests for splitting streamed text into pieces to speak."""

import unittest

from voice_agent.chunker import SpeechChunker, pause_after


def pieces_get(text: str, step: int = 3, **kwargs) -> list[str]:
    """Stream the text in small steps, as Claude does."""
    chunker = SpeechChunker(**kwargs)
    pieces = []
    for start in range(0, len(text), step):
        pieces += chunker.push(text[start:start + step])
    return pieces + chunker.flush()


class ChunkerTest(unittest.TestCase):
    """Where the chunker cuts, and where the chunker does not cut."""

    def test_cuts_the_first_piece_at_a_comma(self) -> None:
        self.assertEqual(
            pieces_get("Hi Denise, thanks for that. Could you remove it?"),
            ["Hi Denise,", "thanks for that.", "Could you remove it?"])

    def test_cuts_later_pieces_only_at_sentence_ends(self) -> None:
        self.assertEqual(
            pieces_get("Hi Denise, thanks. The number, 555 0134, is wrong, "
                       "so please remove it. Bye."),
            ["Hi Denise,", "thanks.",
             "The number, 555 0134, is wrong, so please remove it.", "Bye."])

    def test_waits_for_a_whole_word_after_punctuation(self) -> None:
        chunker = SpeechChunker()
        self.assertEqual(chunker.push("Hello there."), [])
        self.assertEqual(chunker.push(" Bye"), ["Hello there."])

    def test_keeps_numbers_whole(self) -> None:
        self.assertEqual(pieces_get("It costs 1,000 dollars or 3.5 points."),
                         ["It costs 1,000 dollars or 3.5 points."])

    def test_does_not_cut_a_single_word_at_a_comma(self) -> None:
        self.assertEqual(pieces_get("Okay, the number is gone."),
                         ["Okay, the number is gone."])

    def test_cuts_a_single_word_sentence(self) -> None:
        self.assertEqual(pieces_get("Yes. That is right."),
                         ["Yes.", "That is right."])

    def test_keeps_abbreviations(self) -> None:
        self.assertEqual(pieces_get("Ask Dr. Smith, please."),
                         ["Ask Dr. Smith,", "please."])
        self.assertEqual(pieces_get("Hi. Ask Dr. Smith, please."),
                         ["Hi.", "Ask Dr. Smith, please."])

    def test_cuts_after_a_closing_quote(self) -> None:
        self.assertEqual(pieces_get('She said "fine." Then left.'),
                         ['She said "fine."', "Then left."])

    def test_cuts_long_text_without_punctuation(self) -> None:
        text = " ".join(["word"] * 20)
        self.assertEqual([len(p.split()) for p in pieces_get(text,
                                                             max_words=8)],
                         [8, 8, 4])

    def test_cuts_an_opener_as_its_own_piece(self) -> None:
        openers = frozenset({"sure", "thank you"})
        self.assertEqual(pieces_get("Sure, I can do that.", openers=openers),
                         ["Sure,", "I can do that."])
        self.assertEqual(pieces_get("Thank you, that helps. Bye.",
                                    openers=openers),
                         ["Thank you,", "that helps.", "Bye."])

    def test_the_piece_after_an_opener_can_end_at_a_comma(self) -> None:
        self.assertEqual(pieces_get("Sure, the number is gone, so we're done.",
                                    openers=frozenset({"sure"})),
                         ["Sure,", "the number is gone,", "so we're done."])

    def test_an_opener_later_in_the_reply_is_not_cut(self) -> None:
        openers = frozenset({"sure"})
        self.assertEqual(pieces_get("Hi Denise, sure, I can do that.",
                                    openers=openers),
                         ["Hi Denise,", "sure, I can do that."])

    def test_more_clause_pieces_when_asked(self) -> None:
        self.assertEqual(pieces_get("One two, three four, five six.",
                                    clause_pieces=2),
                         ["One two,", "three four,", "five six."])

    def test_returns_nothing_for_empty_text(self) -> None:
        self.assertEqual(pieces_get(""), [])
        self.assertEqual(pieces_get("   "), [])


class PauseAfterTest(unittest.TestCase):
    """The pause between two pieces."""

    def test_sentence_ends_pause_longest(self) -> None:
        self.assertEqual(pause_after("That's everything."), 260)
        self.assertEqual(pause_after("Is that right?"), 260)
        self.assertEqual(pause_after('She said "fine."'), 260)

    def test_commas_pause_briefly(self) -> None:
        self.assertEqual(pause_after("Hi Denise,"), 110)
        self.assertGreater(pause_after("Note this:"), pause_after("Hi,"))

    def test_a_piece_cut_for_length_gets_a_breath(self) -> None:
        self.assertEqual(pause_after("and then the number that"), 50)


if __name__ == "__main__":
    unittest.main()
