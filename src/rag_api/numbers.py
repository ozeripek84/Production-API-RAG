"""Compare numbers across notations: `€5.942,00` (Dutch), `€5,942` (UK) and `5 942` (EU) are one amount."""

import re

NUMBER = re.compile(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+(?:[.,]\d+)*")
WORDS = {
    w: str(i)
    for i, w in enumerate(
        ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"], start=2
    )
}
WORD = re.compile(r"\b(" + "|".join(WORDS) + r")\b", re.I)


def canonical(token: str) -> str:
    """Thousands separators removed, `.` as the decimal mark, trailing zero decimals dropped.

    A garbled amount such as `5.080,000` stays as it is, so it matches nothing.
    """
    token = re.sub(r"\s", "", token)
    parts = re.split(r"[.,]", token)
    seps = re.findall(r"[.,]", token)
    if not seps:
        return token
    last_is_decimal = len(set(seps)) == 2 or (len(seps) == 1 and len(parts[-1]) != 3)
    if not last_is_decimal:
        return "".join(parts)
    if len(set(seps)) == 2 and len(parts[-1]) > 2:
        return token
    decimals = parts[-1].rstrip("0")
    whole = "".join(parts[:-1])
    return f"{whole}.{decimals}" if decimals else whole


def tokens(text: str) -> list[str]:
    """Numbers exactly as written."""
    return NUMBER.findall(text)


def values(text: str) -> set[str]:
    """Numbers as comparable values; small number words count too ("three months" = "3 months")."""
    return {canonical(t) for t in tokens(text)} | {WORDS[w.lower()] for w in WORD.findall(text)}
