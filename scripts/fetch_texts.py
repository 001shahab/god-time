"""Download and clean the two public-domain texts used by the Bible Code Test.

Run once from the repository root:

    python scripts/fetch_texts.py

It fetches the King James Version of Genesis and Moby-Dick from Project
Gutenberg, removes the Project Gutenberg header and licence, keeps the letters
A to Z only, turns them to upper case and saves the result in
backend/data/texts/. The cleaned files are committed, so the app never needs
the network.
"""

from __future__ import annotations

import sys
import textwrap
import unicodedata
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "backend" / "data" / "texts"
START_MARK = "*** START OF THE PROJECT GUTENBERG EBOOK"
END_MARK = "*** END OF THE PROJECT GUTENBERG EBOOK"

TEXTS = {
    "genesis": {
        "url": "https://www.gutenberg.org/cache/epub/8001/pg8001.txt",
        # The book starts at its first verse. This drops the transcriber's credit.
        "begin": "01:001:001",
        "which": "first",
    },
    "moby_dick": {
        "url": "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
        # The novel starts at Chapter 1. This drops the contents list, the
        # etymology and the extracts. The heading appears first in the contents
        # list, so the last occurrence is the chapter itself.
        "begin": "CHAPTER 1. Loomings.",
        "which": "last",
    },
}


def download(url: str) -> str:
    """Fetch a URL and decode it as UTF-8."""
    request = urllib.request.Request(url, headers={"User-Agent": "god-time fetch_texts.py"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8-sig")


def body(raw: str, begin: str, which: str) -> str:
    """Cut away the Project Gutenberg header and licence, and any front matter."""
    start = raw.index(START_MARK)
    start = raw.index("\n", start) + 1
    end = raw.index(END_MARK)
    text = raw[start:end]
    cut = text.index(begin) if which == "first" else text.rindex(begin)
    return text[cut:]


def letters_only(text: str) -> str:
    """Keep the letters A to Z, upper case. Accented letters lose their accents."""
    plain = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in plain.upper() if "A" <= ch <= "Z")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, spec in TEXTS.items():
        print(f"Fetching {spec['url']}")
        cleaned = letters_only(body(download(spec["url"]), spec["begin"], spec["which"]))
        path = OUT_DIR / f"{name}.txt"
        path.write_text("\n".join(textwrap.wrap(cleaned, 80)) + "\n", encoding="ascii")
        print(f"  saved {len(cleaned):,} letters to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
