"""The private facts of a call, whose values the agent gives out but never sees

Claude gets the name of a private fact, never the value. The agent sends a
private fact with the `fact_send` tool, and the daemon says the value or
presses the value on the keypad. `brief_split()` takes the values out of a
request before the daemon logs the request. `PrivateFacts` then holds the
values in memory only.

When the other person or the user says a value, `PrivateFacts.mask()` replaces
the value with a label before the words reach Claude or the call log. Because
Claude cannot compare a value that Claude does not see, the label says whether
the speaker said the value correctly. `mask()` checks each turn alone, and
leaves a part shorter than `_MIN_CHARACTERS` or `_MIN_LETTERS` in the text.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from num2words import num2words

from .keychain import password_read
from .keypad import KEYS
from .pronunciation import DIGIT_WORDS, is_date, pronunciation_fix
from .settings import ErrorCode, RequestError

# The keychain service of the private facts. The account of an item is the name
# of the fact. A request names a fact, never a service, so a request cannot
# reach any other password in the keychain.
KEYCHAIN_SERVICE = "voice_agent_fact"

# The shortest part of a value that `mask()` hides. Shorter parts, such as two
# digits, occur in ordinary sentences.
_MIN_CHARACTERS = 3
# In a turn of nothing but digits, somebody reads a number out in parts, so two
# digits are enough.
_MIN_DIGITS_ALONE = 2
# A part of letters alone needs one more, because short words such as "the"
# occur inside longer values.
_MIN_LETTERS = 4
# How much of a whole number must agree with a value for the number to count
# as the value with a mistake in it, from 0 to 1. One wrong digit in four
# gives 0.75.
_MISTAKE_RATIO = 0.75

# The separators between the parts of a number. Nobody presses or says a
# separator.
_SEPARATORS = re.compile(r"[\s().-]")
_KEYS_MAX = 32

# How the voice says the signs inside an address, such as an e-mail address.
_SIGN_WORDS = {"@": "at", ".": "dot", "_": "underscore", "/": "slash",
               "#": "hash", "*": "star", "+": "plus"}

# Words that join or interrupt the parts of a number that somebody reads out.
_FILLERS = {"and", "then", "of", "dash", "hyphen", "space", "uh", "um", "er", "erm"}
_REPEATS = {"double": 2, "triple": 3}
_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december")
# A group of digits as people read a number out. The voice misreads a number
# more often when each digit is a sentence of its own.
_GROUP_DIGITS = 4
# "oh" and the letter O both stand for zero, in a value and in speech.
_NUMBERS = {"oh": "0", "o": "0", "hundred": "00"} \
    | {word: str(digit) for digit, word in enumerate(DIGIT_WORDS)} \
    | {num2words(number): str(number) for number in range(10, 20)} \
    | {num2words(number, to="ordinal"): str(number)
       for number in range(1, 20)}
_TENS = {num2words(number): str(number) for number in range(20, 100, 10)} \
    | {num2words(number, to="ordinal"): str(number) for number in (20, 30)}
# One digit, the end of an ordinal such as "3rd", or a word.
_TOKEN = re.compile(r"\d|(?<=\d)(?:st|nd|rd|th)\b|[^\W\d_]+")


class PrivatePiece(str):
    """The label that stands for a private fact in the transcript, such as
    "[account PIN]", while the voice says the value.

    A piece of this type tells the playback to keep the audio out of the
    recordings.
    """


@dataclass
class _Token:
    """A word or a digit, and the characters that the word stands for.

    Worked example: "double four" -> characters "44"
    """

    characters: str
    start: int
    end: int
    is_word: bool


def _tokens(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    repeat = 1
    # Whether the last token is a word such as "thirty", whose zero gives way
    # to the digit that follows.
    is_after_tens = False
    for match in _TOKEN.finditer(text):
        word = match.group().lower()
        if word in ("st", "nd", "rd", "th"):
            continue
        if word in _REPEATS:
            repeat = _REPEATS[word]
            characters = ""
        elif word in _FILLERS:
            characters = ""
        elif word in _TENS:
            characters = _TENS[word]
        else:
            characters = _NUMBERS.get(word, word) * repeat
            repeat = 1
        if is_after_tens and word in _NUMBERS and len(characters) == 1 \
                and characters != "0":
            tokens[-1].characters = tokens[-1].characters[0]
        is_after_tens = word in _TENS
        tokens.append(_Token(characters, match.start(), match.end(),
                             characters.isalpha() and len(word) > 1))
    return tokens


def _characters(tokens: list[_Token]) -> str:
    return "".join(token.characters for token in tokens)


class PrivateFacts:
    """The values of the private facts of one call."""

    def __init__(self, values: dict[str, str] | None = None) -> None:
        self._values: dict[str, str] = {}
        # Every value that the call has had, in each form that a person can
        # say, because the other person can still read out a value that the
        # user has replaced or withdrawn.
        self._known: list[tuple[str, list[str]]] = []
        self.update(values or {})

    def update(self, values: dict[str, str]) -> None:
        """Add facts, and replace the value of a fact with the same name."""
        self._values |= values
        self._known += [(name, _forms(value))
                        for name, value in values.items()]

    def spoken(self, name: str) -> str | None:
        """Return the words that `fact_say()` makes from the value of a fact,
        or None for an unknown fact."""
        value = self._values.get(name)
        return None if value is None else fact_say(value)

    def is_said(self, name: str, heard: str) -> bool:
        """Whether `heard`, the words that speech recognition hears in the
        voice, holds exactly the digits of a fact.

        The voice sometimes adds or swaps a digit. A value without digits
        passes, because speech recognition spells many names in its own way.
        """
        said = _digits(_characters(_tokens(heard)))
        forms = [_digits(form) for form in _forms(self._values[name])]
        return not forms[0] or said in forms

    def keys(self, name: str) -> str | None:
        """Return the keys that enter the value of a fact, or None when the
        fact is unknown, or the keypad cannot enter the value."""
        keys = _SEPARATORS.sub("", self._values.get(name, ""))
        # The keys A to D are tones of their own, not the letters A to D of a
        # value.
        is_valid = 0 < len(keys) <= _KEYS_MAX \
            and all(key in KEYS and not key.isalpha() for key in keys)
        return keys if is_valid else None

    def mask(self, text: str) -> str:
        """Return `text` with a label in place of every private fact."""
        tokens = _tokens(text)
        is_number = all(not token.characters or token.characters.isdigit()
                        for token in tokens)
        shortest = _MIN_DIGITS_ALONE if is_number else _MIN_CHARACTERS
        matches = [match for name, forms in self._known
                   for match in _matches(tokens, name, forms, shortest)]
        # Two facts can share digits, so the longest match takes the place.
        matches.sort(key=lambda match: match.length, reverse=True)
        taken: list[_Match] = []
        for match in matches:
            if all(match.last <= other.first or other.last <= match.first
                   for other in taken):
                taken.append(match)
        # From the end of the text, so that the positions of the earlier
        # matches stay valid.
        for match in sorted(taken, key=lambda match: match.first,
                            reverse=True):
            text = text[:tokens[match.first].start] + match.label \
                + text[tokens[match.last - 1].end:]
        return text


@dataclass(frozen=True)
class _Match:
    """The tokens from `first` up to `last` say a fact, or a part of a fact."""

    first: int
    last: int
    length: int
    label: str


def _forms(value: str) -> list[str]:
    """Return the characters of a value, in each order that a person can say.

    Worked example: "1980-02-03" -> "19800203", "february31980",
    "3february1980", and the numbers "02031980", "231980", "020380", and the
    same numbers with the day first
    """
    forms = [_characters(_tokens(value))]
    if is_date(value):
        month, day, *year = [token.characters for token
                             in _tokens(fact_say(value)) if token.characters]
        forms += ["".join([month, day, *year]), "".join([day, month, *year])]
        number = str(_MONTHS.index(month) + 1)
        end = "".join(year)
        for first, second in ((number, day), (day, number)):
            padded = first.zfill(2) + second.zfill(2)
            forms += [padded + end, padded + end[-2:], first + second + end]
    return forms


def _digits(characters: str) -> str:
    return "".join(char for char in characters if char.isdigit())


def _matches(tokens: list[_Token], name: str, forms: list[str],
             shortest: int) -> list[_Match]:
    """Return each part of a text that says a fact, in `shortest` characters or
    more.

    Worked example: the forms ["4821"], and the text "So 4 8 2 1, right?"
    """
    matches = []
    first = 0
    while first < len(tokens):
        # 1. Find the longest run of tokens whose characters occur in the
        # value: "4", "8", "2", "1" -> "4821"
        last = max(_run_end(tokens, first, form, shortest)
                   for form in forms)
        length = len(_characters(tokens[first:last]))
        # 2. A whole number that is almost the value is the value with a
        # mistake, by the other person or by the speech recognition.
        number_last = _number_end(tokens, first)
        said = _characters(tokens[first:number_last])
        if number_last > last and any(_is_almost(said, form)
                                      for form in forms):
            last, length = number_last, len(said)
        if last == first:
            first += 1
            continue
        # 3. Take in the digits on both sides of the run, which are part of
        # the same number.
        start = first
        while start > 0 and tokens[start - 1].characters.isdigit():
            start -= 1
        last = max(last, _number_end(tokens, last))
        matches.append(_Match(start, last, length,
                              _label(name, _characters(tokens[start:last]),
                                     forms)))
        first = last
    return matches


def _label(name: str, said: str, forms: list[str]) -> str:
    if said in forms:
        return f"[{name}]"
    if any(said in form for form in forms):
        return f"[part of {name}]"
    return f"[{name}, wrong]"


def _is_almost(said: str, form: str) -> bool:
    return len(said) > _MIN_CHARACTERS and abs(len(said) - len(form)) < 2 \
        and SequenceMatcher(None, said, form).ratio() >= _MISTAKE_RATIO


def _number_end(tokens: list[_Token], first: int) -> int:
    """Return the index after the last digit of the number at `first`, or
    `first` when no number starts there."""
    last = first
    while last < len(tokens) and tokens[last].characters.isdigit():
        last += 1
    return last


def _run_end(tokens: list[_Token], first: int, form: str,
             shortest: int) -> int:
    """Return the index after the longest run from `first` that occurs in
    `form`, or `first` when no run has `shortest` characters, or
    `_MIN_LETTERS` for a run of words."""
    said = ""
    last = first
    for index in range(first, len(tokens)):
        said += tokens[index].characters
        if said not in form:
            break
        # A word such as "and" belongs to a run only between two parts.
        if tokens[index].characters and said:
            last = index + 1
    is_words = all(token.is_word for token in tokens[first:last]
                   if token.characters)
    shortest = min(_MIN_LETTERS if is_words else shortest, len(form))
    return last if tokens[first].characters \
        and len(_characters(tokens[first:last])) >= shortest else first


def fact_say(value: str) -> str:
    """Return the words that the voice says for a value.

    Worked example: "AB 48213975" -> "A. B. Four eight two one, three nine
    seven five."
    A date, such as "1980-02-03", becomes the words of the date. A word, such
    as the name of a pet, stays as it is.
    """
    if is_date(value):
        return pronunciation_fix(value)
    return " ".join(_part_say(part) for part in value.split())


def _part_say(part: str) -> str:
    letters = [char for char in part if char.isalpha()]
    if not any(char.isdigit() for char in part) \
            and not (letters and all(char.isupper() for char in letters)):
        return part
    sentences = []
    for run in re.findall(r"\d+|\D", part):
        if run.isdigit():
            groups = [run[start:start + _GROUP_DIGITS]
                      for start in range(0, len(run), _GROUP_DIGITS)]
            sentences.append(", ".join(
                " ".join(DIGIT_WORDS[int(digit)] for digit in group)
                for group in groups).capitalize())
        elif run.isalpha():
            sentences.append(run.upper())
        elif run in _SIGN_WORDS and (letters or run != "."):
            sentences.append(_SIGN_WORDS[run].capitalize())
    return " ".join(f"{sentence}." for sentence in sentences)


async def brief_split(brief: dict, party: str) -> tuple[dict, dict[str, str]]:
    """Return the `brief` of a request without the values of the private
    facts, and the values by the name of the fact.

    `brief_split()` reads the values from the keychain, so that the daemon
    refuses a request with a missing value before the call starts or changes.
    """
    facts = {}
    values = {}
    for name, fact in brief.get("private_fact", {}).items():
        facts[name] = None if fact is None else {"source": fact["source"]}
        if fact is None:
            continue
        if fact["source"] == "keychain":
            if "value" in fact:
                raise RequestError(f"brief.private_fact.{name} takes no "
                                   "value, the value is in the keychain")
            value = await password_read(KEYCHAIN_SERVICE, name)
            if value is None:
                raise RequestError(
                    f'cannot read the private fact "{name}" from the '
                    "keychain. Allow the access, or add the item with: "
                    "security add-generic-password -s "
                    f'{KEYCHAIN_SERVICE} -a "{name}" -w')
        elif party != "user":
            # Claude would have to read the value to send the value.
            raise RequestError("only the user can type the value of a private "
                               "fact, use source keychain",
                               ErrorCode.NOT_PERMITTED)
        else:
            value = fact.get("value", "")
        value = value.strip()
        if not any(char.isalnum() for char in value):
            raise RequestError(f'the private fact "{name}" needs a value')
        values[name] = value
    if "private_fact" in brief:
        brief = {**brief, "private_fact": facts}
    return brief, values
