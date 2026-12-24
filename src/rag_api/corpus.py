"""Load the dated Markdown corpus and cut it into heading-aware chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

PIECE_WORDS = 220

# A paragraph that opens like this qualifies the one before it, so the two are never separated.
EXCEPTION = re.compile(
    r"^(unless|except|however|but |this (rule )?does not apply|this is not necessary|you do not need|"
    r"an exception|exceptions?\b|only if|in that case|example\b)",
    re.I,
)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    heading: str
    text: str
    url: str
    licence: str
    retrieved: str
    source_updated: str

    @property
    def indexed(self) -> str:
        """What the retrievers see: the heading trail carries context that the paragraph omits."""
        return f"{self.title} > {self.heading}\n{self.text}" if self.heading else f"{self.title}\n{self.text}"


@dataclass
class Section:
    level: int
    heading: str
    blocks: list[str]
    children: list["Section"]


def words(text: str) -> int:
    return len(text.split())


def parse(path: Path) -> tuple[dict[str, str], Section]:
    _, head, body = path.read_text(encoding="utf-8").split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in head.strip().splitlines())
    root = Section(1, "", [], [])
    stack = [root]
    for block in body.strip().split("\n\n"):
        if match := re.match(r"(#{1,6}) (.+)", block):
            level = len(match[1])
            if level == 1:
                continue  # repeats the document title
            while stack[-1].level >= level:
                stack.pop()
            section = Section(level, match[2], [], [])
            stack[-1].children.append(section)
            stack.append(section)
        elif block.strip():
            stack[-1].blocks.append(block.strip())
    return meta, root


def render(section: Section) -> str:
    """A section with its subsections inline, headings kept as plain lines."""
    parts = list(section.blocks)
    for child in section.children:
        parts += [f"{child.heading}:", render(child)]
    return "\n".join(p for p in parts if p)


def pack(blocks: list[str], limit: int = PIECE_WORDS) -> list[str]:
    """Join blocks up to `limit` words, keeping lists with their lead-in and exceptions with their rule."""
    units: list[str] = []
    for block in blocks:
        if units and (block.startswith("- ") or EXCEPTION.match(block)):
            units[-1] += "\n" + block
        else:
            units.append(block)

    pieces: list[str] = []
    for unit in units:
        if words(unit) <= limit:
            pieces.append(unit)
            continue
        lines = [
            part
            for line in unit.split("\n")
            for part in ([line] if words(line) <= limit else re.split(r"(?<=[.?!]) ", line))
        ]
        lead = lines[0] if not lines[0].startswith("- ") and words(lines[0]) < 60 else ""
        current = ""
        for line in lines:
            if current and words(current) + words(line) > limit:
                pieces.append(current)
                current = lead  # every slice of a long list repeats what the list is about
            current = f"{current}\n{line}".strip()
        pieces.append(current)

    packed: list[str] = []
    for piece in pieces:
        if packed and words(packed[-1]) + words(piece) <= limit:
            packed[-1] += "\n" + piece
        else:
            packed.append(piece)
    return packed


def split(section: Section, limit: int = PIECE_WORDS, trail: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """(heading trail, text) pairs: the largest subtree that fits becomes one chunk."""
    heading = " > ".join(trail)
    whole = render(section)
    if section.level > 1 and words(whole) <= limit:
        return [(heading, whole)] if whole else []
    out = [(heading, text) for text in pack(section.blocks, limit)]
    for child in section.children:
        out += split(child, limit, (*trail, child.heading))
    return out


def load(folder: Path, limit: int = PIECE_WORDS) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        meta, root = parse(path)
        for n, (heading, text) in enumerate(split(root, limit)):
            chunks.append(
                Chunk(
                    id=f"{meta['id']}#{n}",
                    doc_id=meta["id"],
                    title=meta["title"],
                    heading=heading,
                    text=text,
                    url=meta["url"],
                    licence=meta["licence"],
                    retrieved=meta["retrieved"],
                    source_updated=meta["source_updated"],
                )
            )
    return chunks
