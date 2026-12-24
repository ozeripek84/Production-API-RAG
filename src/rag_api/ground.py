"""Keep only what a source supports. The model never writes a quotation: the code cuts it from the document.

Taken from Visa-Rules-Citation-RAG, where the thresholds were chosen and the rules measured.
"""

import re

from . import numbers
from .corpus import Chunk
from .search import tokenize

STOPWORDS = set(
    tokenize(
        "a an the of to in on at for from by with and or if is are be was were been has have had do does did "
        "can could may might must will would shall should not no yes it its this that these those you your "
        "they their them he she his her we our i my me as than then so any all also only within up out into "
        "there here which who whom what when where how per each other another such"
    )
)


def content(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and not t.isdigit()}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z‘“(])|\n+", text) if s.strip()]


def pick_quotes(claim: set[str], question: set[str], amounts: set[str], chunk: Chunk) -> list[str]:
    """Up to three verbatim lines of the piece that cover the claim, in document order.

    The question only helps to find the first line; a further line must add something the claim says. On a tie
    the line that states fewer other amounts wins, so a table row about another case is not quoted.
    """
    lines = sentences(chunk.text)
    picked: list[int] = []
    words_left, amounts_left = claim | question, set(amounts)
    while len(picked) < 3:
        gains = [
            (
                3 * len(numbers.values(line) & amounts_left) + len(content(line) & words_left),
                -len(numbers.values(line) - amounts),
                -i,
            )
            for i, line in enumerate(lines)
        ]
        gain, _, position = max(gains)
        if gain < (2 if picked else 1):
            break
        picked.append(-position)
        words_left = (words_left & claim) - content(lines[-position])
        amounts_left -= numbers.values(lines[-position])
    return [lines[i] for i in sorted(picked)]


def source_of(chunk: Chunk) -> dict:
    return {
        "title": chunk.title,
        "heading": chunk.heading,
        "url": chunk.url,
        "licence": chunk.licence,
        "retrieved": chunk.retrieved,
    }


def claim(text: str, quotes: list[str], chunk: Chunk) -> dict:
    return {"text": text, "quotes": quotes, "source": source_of(chunk), "piece": chunk.id}


def ground(text: str, question: str, chunks: list[Chunk], cited: list[int], min_support: float) -> dict | None:
    """Attach a sentence to the one piece that supports it best, or return None."""
    given = content(question)
    wanted, amounts = content(text) - given, numbers.values(text) - numbers.values(question)
    best, best_rank = None, 0.0
    for i, chunk in enumerate(chunks, 1):
        if amounts - numbers.values(chunk.indexed):
            continue  # a number the piece does not contain
        support = len(wanted & content(chunk.indexed)) / len(wanted) if wanted else 1.0
        # A bare "Yes" gives nothing to match, so fall back on the question to locate the passage.
        overlap = len((wanted | given) & content(chunk.indexed)) / max(1, len(wanted | given))
        rank = support + 0.5 * overlap + (0.25 if i in cited else 0) - 0.01 * i
        if support >= min_support and rank > best_rank:
            quotes = pick_quotes(wanted, given, numbers.values(text), chunk)
            if quotes:
                best, best_rank = claim(text, quotes, chunk), rank
    return best
