"""Split reply text, as Claude streams the text, into pieces to speak.

The speech model returns no audio until the model has rendered the whole of
the text that it was given. Short pieces let the first audio play sooner, and
the speech model renders each later piece while the piece before plays.
"""

import re

_SENTENCE_END = ".?!"
_CLAUSE_END = ",;:"
_CLOSING = "\"')]}"
_ABBREVIATIONS = frozenset(("mr.", "mrs.", "ms.", "dr.", "st.", "no.", "vs.",
                            "e.g.", "i.e.", "etc.", "approx.", "jr.", "sr."))
# A word is complete once whitespace follows the word.
_WORD = re.compile(r"\S+\s+")
# The speech model trims the silence from both ends of each piece, so the
# pause between two pieces comes from the punctuation that ends the first.
_PAUSE_MS = {",": 110, ";": 150, ":": 150, ".": 260, "?": 260, "!": 260}
# A piece cut for length ends mid-phrase, and gets only a breath.
_PAUSE_MS_UNPUNCTUATED = 50


def pause_after(piece: str) -> int:
    """Return the pause in milliseconds that belongs after a piece."""
    return _PAUSE_MS.get(piece.rstrip(_CLOSING)[-1:], _PAUSE_MS_UNPUNCTUATED)


class SpeechChunker:
    """Collects streamed text, and returns pieces that end at punctuation.

    The speech model gives each piece the intonation of a whole sentence, so a
    piece that ends at a comma sounds as if the sentence ended there. Only the
    first `clause_pieces` pieces end at clause punctuation, so that the first
    audio starts early. Each later piece renders while the pieces before it
    play, so a later piece ends only at sentence punctuation.

    A piece ends at sentence punctuation, or, while clause pieces remain, at
    clause punctuation once the piece holds `min_words` words. Punctuation
    counts only when whitespace follows, so "1,000" and "3.5" stay whole.
    Text without punctuation is cut after `max_words` words.
    """

    def __init__(self, min_words: int = 2, max_words: int = 40,
                 clause_pieces: int = 1,
                 openers: frozenset[str] = frozenset()) -> None:
        self._min_words = min_words
        self._max_words = max_words
        self._clause_pieces = clause_pieces
        # An opener such as "Sure," is a whole piece even as a single word,
        # because the speech engine has the audio for an opener ready.
        self._openers = openers
        self._has_piece = False
        self._buffer = ""

    def push(self, text: str) -> list[str]:
        """Add streamed text, and return every piece that is complete."""
        pieces = []
        self._buffer += text
        while (piece := self._piece_take()) is not None:
            pieces.append(piece)
            self._has_piece = True
        return pieces

    def flush(self) -> list[str]:
        """Return the text that remains at the end of the reply."""
        piece = self._buffer.strip()
        self._buffer = ""
        return [piece] if piece else []

    def _piece_take(self) -> str | None:
        for words, match in enumerate(_WORD.finditer(self._buffer), start=1):
            text = self._buffer[:match.end()].strip()
            # An opener does not use up a clause piece, so that the piece after
            # an opener can end at a comma too, and renders sooner.
            if self._is_opener(text):
                self._buffer = self._buffer[match.end():]
                return text
            if self._is_end(match.group().rstrip(), words):
                piece = self._buffer[:match.end()].strip()
                self._buffer = self._buffer[match.end():]
                self._clause_pieces = max(0, self._clause_pieces - 1)
                return piece
        return None

    def _is_opener(self, text: str) -> bool:
        # Only the first piece of a reply can be an opener.
        return not self._has_piece and text[-1:] == "," \
            and text[:-1].lower() in self._openers

    def _is_end(self, word: str, words: int) -> bool:
        mark = word.rstrip(_CLOSING)[-1:]
        if mark in _SENTENCE_END:
            return word.lower() not in _ABBREVIATIONS
        if mark and mark in _CLAUSE_END:
            return self._clause_pieces > 0 and words >= self._min_words
        return words >= self._max_words
