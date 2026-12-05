"""Module 8. The Bible Code Test.

An equidistant letter sequence (ELS) is a word spelled by taking every d-th
letter of a text, forwards or backwards. This module counts them in three
texts of the same length: Genesis (King James Version), the opening of
Moby-Dick, and a shuffled copy of Genesis with the same letter frequencies.

It also computes how many hits chance alone predicts, from letter frequencies:

    expected = sum over skips of (start positions) x product of p(letter)

counted once for each reading direction.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

TEXT_DIR = Path(__file__).resolve().parent.parent / "data" / "texts"
TEXT_IDS = ("genesis", "moby_dick", "shuffled")
TEXT_NAMES = {
    "genesis": "Genesis (King James Version)",
    "moby_dick": "Moby-Dick (same number of letters)",
    "shuffled": "Genesis, letters shuffled",
}

MIN_WORD, MAX_WORD = 3, 12
MAX_WORDS = 10
MAX_SKIP = 3000
MAX_WORK = 20_000          # words x skips, per text
MAX_HITS_KEPT = 60         # per word and text, for the letter grid
A = ord("A")


def _read(name: str) -> np.ndarray:
    raw = (TEXT_DIR / f"{name}.txt").read_text(encoding="ascii")
    letters = "".join(raw.split())
    return np.frombuffer(letters.encode("ascii"), dtype=np.uint8) - A


@lru_cache(maxsize=1)
def _base_texts() -> dict[str, np.ndarray]:
    """Genesis, and the opening of Moby-Dick cut to the same number of letters."""
    genesis = _read("genesis")
    moby = _read("moby_dick")[: genesis.size]
    return {"genesis": genesis, "moby_dick": moby}


@lru_cache(maxsize=8)
def text(text_id: str, seed: int = 1) -> np.ndarray:
    """A text as an array of letter codes, 0 for A to 25 for Z."""
    base = _base_texts()
    if text_id == "shuffled":
        rng = np.random.default_rng(seed)
        return rng.permutation(base["genesis"])
    if text_id not in base:
        raise ValueError(f"unknown text '{text_id}'")
    return base[text_id]


def encode(word: str) -> np.ndarray:
    """Turn an upper-case word into letter codes."""
    return np.frombuffer(word.encode("ascii"), dtype=np.uint8) - A


def clean_word(word: str) -> str:
    """Upper-case a word and check that it is made of the letters A to Z."""
    cleaned = word.strip().upper()
    if not cleaned.isascii() or not cleaned.isalpha():
        raise ValueError(f"'{word}' must contain only the letters A to Z")
    if not MIN_WORD <= len(cleaned) <= MAX_WORD:
        raise ValueError(f"'{word}' must have {MIN_WORD} to {MAX_WORD} letters")
    return cleaned


def frequencies(codes: np.ndarray) -> np.ndarray:
    """Relative frequency of each of the 26 letters."""
    return np.bincount(codes, minlength=26) / codes.size


def directions(word: str) -> int:
    """A word that reads the same both ways is counted in one direction only."""
    return 1 if word == word[::-1] else 2


def expected_hits(word: str, freq: np.ndarray, n: int, skip_min: int, skip_max: int) -> float:
    """Hits predicted by chance, if letters fell independently with these frequencies."""
    span = len(word) - 1
    skips = np.arange(skip_min, skip_max + 1, dtype=np.int64)
    starts = np.clip(n - span * skips, 0, None).sum()
    p_word = float(np.prod(freq[encode(word)]))
    return float(starts) * p_word * directions(word)


def _forward_hits(codes: np.ndarray, positions: list[np.ndarray], word: np.ndarray,
                  freq: np.ndarray, skip: int) -> np.ndarray:
    """Start positions where `word` is spelled forwards with this skip."""
    n, span = codes.size, word.size - 1
    if n - span * skip <= 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(freq[word], kind="stable")   # rarest letter first
    anchor = int(order[0])
    starts = positions[int(word[anchor])] - anchor * skip
    starts = starts[(starts >= 0) & (starts + span * skip < n)]
    for j in order[1:]:
        if starts.size == 0:
            break
        starts = starts[codes[starts + int(j) * skip] == word[j]]
    return starts


def search_text(codes: np.ndarray, words: list[str], skip_min: int, skip_max: int,
                progress: Callable[[float], None] | None = None,
                keep: int = MAX_HITS_KEPT) -> list[dict[str, Any]]:
    """Count the ELS hits of each word in one text, in both directions.

    A hit is reported as the position of the first letter of the word and a
    signed skip: positive when the word reads forwards, negative when backwards.
    """
    freq = frequencies(codes)
    positions = [np.flatnonzero(codes == letter) for letter in range(26)]
    n = codes.size
    out = []
    for w, word in enumerate(words):
        forward = encode(word)
        variants = [(forward, 1)]
        if directions(word) == 2:
            variants.append((forward[::-1].copy(), -1))
        count, count_forward, kept = 0, 0, []
        span = len(word) - 1
        for skip in range(skip_min, skip_max + 1):
            for letters, sign in variants:
                starts = _forward_hits(codes, positions, letters, freq, skip)
                if starts.size == 0:
                    continue
                count += int(starts.size)
                if sign == 1:
                    count_forward += int(starts.size)
                # Remember one example for each skip and direction.
                start = int(starts[0])
                first = start if sign == 1 else start + span * skip
                kept.append({"start": first, "skip": sign * skip})
            if progress is not None and skip % 64 == 0:
                done = (skip - skip_min + 1) / (skip_max - skip_min + 1)
                progress((w + done) / len(words))
        if len(kept) > keep:
            # Thin the examples evenly, so that small and large skips both appear.
            picks = np.linspace(0, len(kept) - 1, keep).round().astype(int)
            kept = [kept[i] for i in picks]
        skips = np.arange(skip_min, skip_max + 1, dtype=np.int64)
        tries = int(np.clip(n - span * skips, 0, None).sum()) * len(variants)
        expected = expected_hits(word, freq, n, skip_min, skip_max)
        out.append({
            "word": word,
            "observed": count,
            "forward": count_forward,
            "backward": count - count_forward,
            "expected": expected,
            "sd": float(np.sqrt(expected)),
            "tries": tries,
            "hits": kept,
        })
        if progress is not None:
            progress((w + 1) / len(words))
    return out


def run(words: list[str], skip_min: int = 2, skip_max: int = 500, seed: int = 1,
        progress: Callable[[float], None] | None = None) -> dict[str, Any]:
    """Search the same words in all three texts and compare with chance."""
    texts = []
    for t, text_id in enumerate(TEXT_IDS):
        codes = text(text_id, seed)

        def step(fraction: float, offset: int = t) -> None:
            if progress is not None:
                progress((offset + fraction) / len(TEXT_IDS))

        rows = search_text(codes, words, skip_min, skip_max, step)
        texts.append({
            "id": text_id,
            "name": TEXT_NAMES[text_id],
            "letters": int(codes.size),
            "words": rows,
            "total_observed": sum(row["observed"] for row in rows),
            "total_expected": sum(row["expected"] for row in rows),
        })
    return {"words": words, "skip_min": skip_min, "skip_max": skip_max, "seed": seed,
            "texts": texts}


def grid(text_id: str, start: int, skip: int, length: int, seed: int = 1,
         columns: int = 21, margin: int = 2) -> dict[str, Any]:
    """A window of the text laid out in rows, so that one hit reads down a column.

    Each row of the full grid is |skip| letters long. When that is wider than
    `columns`, only the letters around the word are returned.
    """
    codes = text(text_id, seed)
    n = codes.size
    step = abs(skip)
    last = start + (length - 1) * skip
    if step < 1 or not (0 <= start < n and 0 <= last < n):
        raise ValueError("that hit does not lie inside the text")
    top = min(start, last)
    width = min(columns, step)
    left = width // 2
    rows = []
    for r in range(-margin, length + margin):
        centre = top + r * step
        cells = []
        for c in range(width):
            index = centre - left + c
            inside = 0 <= index < n
            cells.append({
                "letter": chr(int(codes[index]) + A) if inside else "",
                "hit": inside and 0 <= r < length and c == left,
            })
        rows.append(cells)
    word = "".join(chr(int(codes[start + i * skip]) + A) for i in range(length))
    return {"text": text_id, "start": start, "skip": skip, "length": length, "word": word,
            "row_length": step, "columns": width, "complete_rows": width == step,
            "rows": rows}


def info() -> dict[str, Any]:
    """Sizes and letter frequencies of the texts."""
    base = _base_texts()
    return {
        "letters": int(base["genesis"].size),
        "texts": [{"id": text_id, "name": TEXT_NAMES[text_id]} for text_id in TEXT_IDS],
        "frequencies": [
            {"letter": chr(A + i),
             "genesis": float(frequencies(base["genesis"])[i]),
             "moby_dick": float(frequencies(base["moby_dick"])[i])}
            for i in range(26)
        ],
        "limits": {"min_word": MIN_WORD, "max_word": MAX_WORD, "max_words": MAX_WORDS,
                   "max_skip": MAX_SKIP, "max_work": MAX_WORK},
    }
