"""The private search index of the book.

The index is a JSON file of short passages, built by scripts/build_book_index.py.
It is never part of the repository. When it is missing the guide still works, and
explains from what is on the page alone.

Search is plain BM25 over the passages of one part of the book. It needs no
network and no extra package.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent.parent

# Each model of the app, with where its passages sit in the book and its label.
MODULES: dict[str, dict] = {
    "six-days": {"chapter": 1, "title": "Six Days and Thirteen Billion Years", "label": "Model"},
    "thousand-years": {"chapter": 2, "title": "A Thousand Years as One Day", "label": "Structure"},
    "lifespans": {"chapter": 5, "title": "The Lifespans of the Patriarchs", "label": "Model"},
    "ark": {"chapter": 13, "title": "The Ark", "label": "Model",
            "note": "Model for stability. The flood itself is not modelled."},
    "fine-tuning": {"chapter": 14, "title": "Fine-Tuning and Bayes", "label": "Model"},
    "numbers": {"chapter": 16, "title": "The Numbers of Scripture", "label": "Structure",
                "note": "With a numerology warning."},
    "prophecy": {"chapter": 17, "title": "Prophecy and Probability", "label": "Model"},
    "bible-code": {"chapter": 18, "title": "The Bible Code Test", "label": "Model",
                   "note": "A testable claim that failed testing."},
    "forgiveness": {"chapter": 22, "title": "Forgiveness Wins", "label": "Model"},
    "parables": {"chapter": 23, "title": "The Parables, Counted", "label": "Model",
                 "note": "Model for the talents and the Matthew effect. Structure for the rest."},
    "mustard-seed": {"chapter": 25, "title": "The Mustard Seed", "label": "Model"},
    "doomsday": {"chapter": 26, "title": "The Doomsday Argument", "label": "Structure"},
}

SLUG_BY_CHAPTER = {info["chapter"]: slug for slug, info in MODULES.items()}

DEFAULT_PATHS = (
    ROOT / "private" / "book_index.json",
    ROOT / "private" / "book_index.json.gz",
    Path("/etc/secrets/book_index.json"),
    Path("/etc/secrets/book_index.json.gz"),
)

WORD = re.compile(r"[a-z0-9]+")
STOP = frozenset("""a an and are as at be but by for from had has have he her his i if in into is it
its not of on or our she so than that the their them then there these they this to was we were
what when which who will with you your does do did can could would should about how why""".split())

K1 = 1.4
B = 0.75


def tokens(text: str) -> list[str]:
    """Lower-case words of a text, without the most common ones."""
    return [word for word in WORD.findall(text.lower()) if word not in STOP and len(word) > 1]


@dataclass(frozen=True)
class Passage:
    """One short passage of the book."""

    module: str
    section: str
    heading: str
    page: int
    text: str

    def source(self) -> dict:
        """What the reader is told about where a passage comes from."""
        return {"section": self.section, "heading": self.heading, "page": self.page}


class BookIndex:
    """Passages of the book, grouped by model, with BM25 search."""

    def __init__(self, passages: Iterable[Passage] = ()) -> None:
        self._by_module: dict[str, list[Passage]] = {}
        self._stats: dict[str, tuple[list[Counter], dict[str, float], float]] = {}
        for passage in passages:
            self._by_module.setdefault(passage.module, []).append(passage)
        for module, items in self._by_module.items():
            counts = [Counter(tokens(f"{p.heading} {p.heading} {p.text}")) for p in items]
            frequency: Counter = Counter()
            for count in counts:
                frequency.update(count.keys())
            total = len(items)
            idf = {term: math.log(1 + (total - n + 0.5) / (n + 0.5)) for term, n in frequency.items()}
            mean = sum(sum(count.values()) for count in counts) / max(total, 1)
            self._stats[module] = (counts, idf, mean or 1.0)

    def __len__(self) -> int:
        return sum(len(items) for items in self._by_module.values())

    def has(self, module: str) -> bool:
        return bool(self._by_module.get(module))

    def search(self, module: str, query: str, limit: int = 3,
               boost: dict[str, float] | None = None) -> list[Passage]:
        """Return the passages of one model that best match the query."""
        items = self._by_module.get(module)
        if not items:
            return []
        counts, idf, mean = self._stats[module]
        terms = Counter(tokens(query))
        scored: list[tuple[float, int]] = []
        for position, count in enumerate(counts):
            length = sum(count.values())
            score = 0.0
            for term in terms:
                tf = count.get(term, 0)
                if tf:
                    score += idf[term] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / mean))
            if score > 0:
                score *= (boost or {}).get(items[position].section, 1.0)
                scored.append((score, position))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [items[position] for _, position in scored[:limit]]


def load_index(path: str | os.PathLike | None = None) -> BookIndex:
    """Load the index from a path, from GUIDE_BOOK_INDEX, or from the usual places.

    A missing or unreadable file gives an empty index. It never raises.
    """
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    elif os.environ.get("GUIDE_BOOK_INDEX"):
        candidates.append(Path(os.environ["GUIDE_BOOK_INDEX"]))
    candidates.extend(DEFAULT_PATHS)
    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            raw = candidate.read_bytes()
            if candidate.suffix == ".gz":
                raw = gzip.decompress(raw)
            data = json.loads(raw.decode("utf-8"))
            passages = []
            for chunk in data.get("chunks", []):
                module = chunk.get("module") or SLUG_BY_CHAPTER.get(chunk.get("chapter"))
                if module in MODULES and chunk.get("text"):
                    passages.append(Passage(module, str(chunk.get("section", "")),
                                            str(chunk.get("heading", "")),
                                            int(chunk.get("page", 0)), str(chunk["text"])))
            return BookIndex(passages)
        except (OSError, ValueError, TypeError):
            continue
    return BookIndex()
