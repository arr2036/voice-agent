"""Rewrites applied to text just before the speech model speaks the text.

The transcript keeps the original text. Only the audio changes.
"""

import re

from num2words import num2words

# Chatterbox can put an "h" sound between "of" and a name that starts with a
# vowel, so that "of Ann" sounds like "of Hann". After "for", or at the start
# of a sentence, Chatterbox says the name correctly. Only "on behalf of" has a
# replacement with the same meaning, so "on behalf of" before a name, a word
# with a capital letter, becomes "for".
_REWRITES = (
    (re.compile(r"\bon behalf of\s+(?=[A-Z])"), "for "),
)

DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven",
                "eight", "nine")

# Because `_DIGIT_RUN` reads a year such as "2027" as "two zero two seven",
# `pronunciation_fix()` turns every date into words before `_DIGIT_RUN` runs.
_MONTHS = ("January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December")
# A month, written as the full name or as the first three letters, followed
# by a day, a year, or both.
# Worked example: "Jan 5th, 2027" -> month "Jan", day "5", year "2027"
_MONTH_DATE = re.compile(
    r"\b(?P<month>" + "|".join(f"{name[:3]}(?:{name[3:]}|\\.)?"
                                for name in _MONTHS)
    + r")(?=[\s,])(?:\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?\b)?"
    r"(?:,?\s+(?P<year>(?:19|20)\d{2})\b)?")
# A date written as year, month, and day.
# Worked example: "2026-12-28" -> year "2026", month "12", day "28"
_NUMERIC_DATE = re.compile(
    r"\b(?P<year>(?:19|20)\d{2})-(?P<month>0[1-9]|1[0-2])"
    r"-(?P<day>0[1-9]|[12]\d|3[01])\b")

# A year after "in", "since", "until", or "year". `_DIGIT_RUN` reads any
# other four-digit number one digit at a time, because the number can be a
# personal identification number (PIN) or a reference.
# Worked example: "placed in 2026" -> word "in", year "2026"
_YEAR = re.compile(r"\b(?P<word>[Ii]n|[Ss]ince|[Uu]ntil|[Yy]ear)\s+"
                   r"(?P<year>(?:19|20)\d{2})\b")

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


def _date_words(month: int, day: str | None, year: str | None) -> str:
    words = _MONTHS[month - 1]
    if day is not None:
        words += f" {num2words(int(day), to='ordinal')}"
    if year is not None:
        words += f"{',' if day is not None else ''} {_year_words(year)}"
    return words


def _year_words(year: str) -> str:
    return num2words(int(year), to="year")


def _year_say(match: re.Match) -> str:
    return f"{match.group('word')} {_year_words(match.group('year'))}"


def _month_date_say(match: re.Match) -> str:
    # A month name with neither a day nor a year, such as "May I", is not a
    # date.
    if match.group("day") is None and match.group("year") is None:
        return match.group()
    month = 1 + [name[:3] for name in _MONTHS].index(
        match.group("month")[:3])
    return _date_words(month, match.group("day"), match.group("year"))


def _numeric_date_say(match: re.Match) -> str:
    return _date_words(int(match.group("month")), match.group("day"),
                       match.group("year"))


def _digits_say(match: re.Match) -> str:
    # Chatterbox slurs a run of digits together, so a number read as digits
    # becomes words, one digit at a time, with a pause between groups.
    groups = re.findall(r"\d+", match.group())
    if sum(len(group) for group in groups) < _MIN_DIGITS:
        return match.group()
    spoken = ", ".join(" ".join(DIGIT_WORDS[int(digit)] for digit in group)
                       for group in groups)
    # Keep the whitespace around the run, which the pattern can include.
    lead = match.group()[:len(match.group()) - len(match.group().lstrip())]
    trail = match.group()[len(match.group().rstrip()):]
    return f"{lead}{spoken}{trail}"


def _number_say(match: re.Match) -> str:
    text = match.group().replace(",", "")
    return num2words(float(text) if "." in text else int(text))


def is_date(text: str) -> bool:
    """Whether the whole of `text` is a date that `pronunciation_fix()` turns
    into words."""
    match = _MONTH_DATE.fullmatch(text)
    return _NUMERIC_DATE.fullmatch(text) is not None \
        or (match is not None and match.group("day") is not None)


def pronunciation_fix(text: str) -> str:
    """Return the text that the speech model should speak."""
    for pattern, replacement in _REWRITES:
        text = pattern.sub(replacement, text)
    text = _MONEY.sub(_money_say, text)
    text = _NUMERIC_DATE.sub(_numeric_date_say, text)
    text = _MONTH_DATE.sub(_month_date_say, text)
    text = _YEAR.sub(_year_say, text)
    text = _DIGIT_RUN.sub(_digits_say, text)
    return _NUMBER.sub(_number_say, text)
