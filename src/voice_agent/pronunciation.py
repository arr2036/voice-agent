"""Rewrites applied to text just before the speech model speaks the text.

The transcript keeps the original text. Only the audio changes.
"""

import re

from num2words import num2words

# Chatterbox puts an "h" sound between "of" and "Sam", so that the name
# sounds like "A-hran". After "for", or at the start of a sentence, Chatterbox
# says the name correctly. Only "on behalf of" has a replacement with the same
# meaning. The brief keeps the agent away from "of Sam" in other phrases.
_REWRITES = (
    (re.compile(r"\bon behalf of\s+Sam\b"), "for Sam"),
)

_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven",
                "eight", "nine")

# Worked example: "$1,250.50" -> dollars "1,250", cents "50"
_MONEY = re.compile(r"\$(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?\b")

# A phone, reference, or account number: at least three digits, with spaces,
# dashes, or brackets between groups of digits.
# Worked example: "(555) 012-3456" -> groups "555", "012", "3456"
# A comma after the run is punctuation, unless three digits follow, which
# makes the run part of a number such as "1,000".
_DIGIT_RUN = re.compile(r"(?<![\d,.])\(?\d[\d\s()-]*\d\)?(?!\d|,\d{3}|\.\d)")
_MIN_DIGITS = 3

# Any other number: "30", "1,000", or "3.5".
_NUMBER = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d+\b|\b\d+\b")


def _money_say(match: re.Match) -> str:
    dollars = int(match.group(1).replace(",", ""))
    words = f"{num2words(dollars)} dollar{'s' if dollars != 1 else ''}"
    if match.group(2) and (cents := int(match.group(2))):
        words += f" and {num2words(cents)} cent{'s' if cents != 1 else ''}"
    return words


def _digits_say(match: re.Match) -> str:
    # Chatterbox slurs a run of digits together, so a number read as digits
    # becomes words, one digit at a time, with a pause between groups.
    groups = re.findall(r"\d+", match.group())
    if sum(len(group) for group in groups) < _MIN_DIGITS:
        return match.group()
    spoken = ", ".join(" ".join(_DIGIT_WORDS[int(digit)] for digit in group)
                       for group in groups)
    # Keep the whitespace around the run, which the pattern can include.
    lead = match.group()[:len(match.group()) - len(match.group().lstrip())]
    trail = match.group()[len(match.group().rstrip()):]
    return f"{lead}{spoken}{trail}"


def _number_say(match: re.Match) -> str:
    text = match.group().replace(",", "")
    return num2words(float(text) if "." in text else int(text))


def pronunciation_fix(text: str) -> str:
    """Return the text that the speech model should speak."""
    for pattern, replacement in _REWRITES:
        text = pattern.sub(replacement, text)
    text = _MONEY.sub(_money_say, text)
    text = _DIGIT_RUN.sub(_digits_say, text)
    return _NUMBER.sub(_number_say, text)
