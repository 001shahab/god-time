# Sources of the texts

Both texts are in the public domain. They were downloaded from Project
Gutenberg by `scripts/fetch_texts.py` and cleaned: the Project Gutenberg header
and licence were removed, only the letters A to Z were kept, and all letters
were turned to upper case. Line breaks every 80 letters are for convenience
only and are ignored by the app.

| File | Work | Source | Letters |
| --- | --- | --- | --- |
| `genesis.txt` | The Bible, King James Version, Book 1: Genesis (Project Gutenberg eBook 8001) | https://www.gutenberg.org/cache/epub/8001/pg8001.txt | 151,837 |
| `moby_dick.txt` | Herman Melville, Moby-Dick; or, The Whale (Project Gutenberg eBook 2701) | https://www.gutenberg.org/cache/epub/2701/pg2701.txt | 935,615 |

Notes on the cut points:

- Genesis starts at verse 1:1 and ends at verse 50:26. The transcriber's credit
  and the book heading are not included. Verse numbers are not letters, so they
  drop out.
- Moby-Dick starts at "CHAPTER 1. Loomings." and runs to the end of the
  Epilogue. The contents list, the etymology and the extracts are not included.
  Chapter headings inside the novel are kept.

To rebuild the files, run `python scripts/fetch_texts.py` from the repository
root.
