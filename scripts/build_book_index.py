"""Build a private search index of the book for the guide.

The guide (the "Explain this" button) can ground its answers in the book. This
script reads the book PDF once and writes a JSON file of short passages, each
tagged with its chapter, its section and its page.

The index holds the text of the book, so it is private. It is written to
private/book_index.json, which git ignores. The app works without it: the guide
then explains from what is on the page alone.

Run it from the repository root:

    pip install pypdf
    python scripts/build_book_index.py path/to/book.pdf

With no path, it looks for the first PDF in the repository root whose name
starts with "The_Mathematics_of_God".

Only the parts of the book that have a model in the app are kept. Add --gzip to
write private/book_index.json.gz instead, which is about a third of the size.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.guide.book import SLUG_BY_CHAPTER  # noqa: E402

OUT = ROOT / "private" / "book_index.json"
CHUNK_CHARS = 1100

# Every chapter of the book has the same six sections, in this order.
SECTIONS = ("Scripture", "The question", "The idea in plain words", "The formal box",
            "Connecting the dots", "Honest limits")

CHAPTER_MARK = re.compile(r"^C\s*H\s*A\s*P\s*T\s*E\s*R\s+(\d(?: ?\d)?)$")
FOOTNOTE_START = re.compile(r"^(\d{1,3})[A-Z\"]")
FOOTNOTE_MARK = re.compile(r"(?<=[a-z][.,;:!?\")])\d{1,3}(?=\s|$)")
RUNNING_HEAD = re.compile(r"^The Mathematics of God\s*\|.*$")
PAGE_NUMBER = re.compile(r"^\d{1,3}$")


def find_pdf() -> Path:
    """Return the PDF named on the command line, or the book in the repository root."""
    named = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if named:
        return Path(named[0]).expanduser()
    matches = sorted(ROOT.glob("The_Mathematics_of_God*.pdf"))
    if not matches:
        sys.exit("No book PDF found. Pass its path: python scripts/build_book_index.py book.pdf")
    return matches[0]


def tidy(text: str) -> str:
    """Join the lines of a passage, mend words split at a line end, and use plain dashes."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = FOOTNOTE_MARK.sub("", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = text.replace("\u2014", ", ").replace("\u2013", "-")
    return re.sub(r"\s{2,}", " ", text).strip()


def split_passage(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Cut a passage into pieces of about `limit` characters, at sentence ends."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def headings_by_page(reader) -> dict[int, list[tuple[str, int]]]:
    """Map each page index to the headings that start on it, as (title, depth)."""
    found: dict[int, list[tuple[str, int]]] = {}

    def walk(items, depth: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
                continue
            try:
                page = reader.get_destination_page_number(item)
            except Exception:  # a bookmark without a page is of no use here
                continue
            found.setdefault(page, []).append((str(item.title).strip(), depth))

    walk(reader.outline, 0)
    return found


def build(pdf: Path) -> dict:
    """Read the book and return the index as a dictionary."""
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit("This script needs pypdf. Run: pip install pypdf")

    reader = PdfReader(str(pdf))
    headings = headings_by_page(reader)
    chunks: list[dict] = []
    chapter = 0
    chapter_title = ""
    section = ""
    heading = ""
    buffer: list[str] = []
    buffer_page = 0
    last_note = 0

    def flush() -> None:
        nonlocal buffer
        text = tidy("\n".join(buffer))
        buffer = []
        if chapter == 0 or len(text) < 80:
            return
        for piece in split_passage(text):
            chunks.append({"chapter": chapter, "title": chapter_title, "section": section,
                           "heading": heading, "page": buffer_page, "text": piece})

    for index, page in enumerate(reader.pages):
        lines = [line.strip() for line in (page.extract_text() or "").splitlines()]
        lines = [line for line in lines
                 if line and not RUNNING_HEAD.match(line) and not PAGE_NUMBER.match(line)]
        # Footnotes sit at the foot of the page and are numbered through the book.
        # They are left out, so that a passage reads as the author wrote it.
        for at, line in enumerate(lines):
            note = FOOTNOTE_START.match(line)
            if note and last_note < int(note.group(1)) <= last_note + 12:
                numbers = [int(m.group(1)) for m in map(FOOTNOTE_START.match, lines[at:]) if m]
                last_note = max(n for n in numbers if n <= last_note + 12)
                lines = lines[:at]
                break
        expected = {title: depth for title, depth in headings.get(index, [])}
        position = 0
        while position < len(lines):
            line = lines[position]
            mark = CHAPTER_MARK.search(line)
            if mark:
                flush()
                chapter = int(mark.group(1).replace(" ", ""))
                chapter_title = lines[position + 1] if position + 1 < len(lines) else ""
                position += 2
                if chapter_title.endswith("-") and position < len(lines):
                    chapter_title = chapter_title[:-1] + lines[position]
                    position += 1
                section, heading, buffer_page = "Opening", "", index + 1
                continue
            if line in expected:
                flush()
                if expected[line] == 0:
                    section, heading = line, ""
                else:
                    heading = line
                buffer_page = index + 1
                position += 1
                continue
            if not buffer:
                buffer_page = index + 1
            buffer.append(line)
            position += 1
    flush()

    # The introductions to the six parts sit before a chapter mark. They are skipped,
    # and so is anything that is not inside one of the six standard sections.
    chunks = [chunk for chunk in chunks if chunk["section"] in SECTIONS]
    # Keep the parts that have a model, and name the model instead of the place in the book.
    kept = []
    for chunk in chunks:
        module = SLUG_BY_CHAPTER.get(chunk.pop("chapter"))
        chunk.pop("title")
        if module:
            kept.append({"module": module, **chunk})
    chunks = kept
    return {"source": pdf.name, "pages": len(reader.pages), "chunks": chunks}


def main() -> None:
    pdf = find_pdf()
    if not pdf.is_file():
        sys.exit(f"Not found: {pdf}")
    index = build(pdf)
    OUT.parent.mkdir(exist_ok=True)
    data = json.dumps(index, ensure_ascii=False).encode("utf-8")
    out = OUT
    if "--gzip" in sys.argv:
        out = OUT.with_name(OUT.name + ".gz")
        data = gzip.compress(data)
    out.write_bytes(data)
    models = sorted({chunk["module"] for chunk in index["chunks"]})
    print(f"Wrote {out.relative_to(ROOT)}: {len(index['chunks'])} passages for "
          f"{len(models)} models, {len(data) / 1e6:.2f} MB.")
    print("This file holds the text of the book. Keep it private.")


if __name__ == "__main__":
    main()
