# The Mathematics of God: Interactive Models

The companion simulator for the book *The Mathematics of God* by
Prof. Gholamreza (Shahab) Anbarjafari, 3S Holding OÜ.

![3S Holding OÜ](static/img/logo.png)

## What this is

Six parts. Twelve interactive experiences. Move a slider, watch a chart change,
and read in plain words what the result means and what it does not mean.

The app is written for everyone: readers of the book, students, clergy, sceptics
and mathematicians. It does not try to prove God, the Bible or atheism. It shows
what each piece of mathematics says, under which assumptions, and where it stops.

Results depend on stated assumptions. Every page lists them. Change the
assumptions and the results change.

## The six parts

| Part | Title | What you can explore |
| --- | --- | --- |
| I | Time and Creation | Six days and cosmic time, moving clocks, the ages in Genesis |
| II | Infinity, Unity and the Nature of God | Ideas best met in the book (no interactive page) |
| III | Light, Order and the Structure of the World | The Ark's stability, fine-tuning and Bayes |
| IV | Numbers, Prophecy and the Limits of Knowing | Special numbers, prophecy as evidence, the Bible code test |
| V | Human Choice, Ethics and the Parables | Forgiveness in games, the talents and the widow's mite |
| VI | Growth, Life and the End of All Things | Doubling, common ancestors, how long things last |

## The label system

Every experience carries a label that says how strong a claim it makes.

| Label | Meaning |
| --- | --- |
| **Model** | Makes quantitative claims that can be checked against data. |
| **Structure** | A precise mathematical structure that matches the shape of a passage or doctrine. It proves nothing about it. |
| **Analogy** | An illuminating picture only. |

Every page also has three panels you can open:

- **Assumptions**: what the model takes for granted.
- **What this does not show**: the limits of the model.
- **Sources**: where the data and the methods come from.

Numbers chosen only to show how a calculation works are marked "illustrative"
next to the number.

## How to run

You need Python 3.10 or newer. Node.js is optional.

```bash
pip install -r requirements.txt
python app.py
```

That one command does everything:

1. It builds the frontend if the build is missing or older than the source.
   This step needs Node.js 18 or newer. Without Node.js, the build that is
   committed in `frontend/dist` is served as it is.
2. It starts the server on http://127.0.0.1:5002.
3. It opens your browser.

Options:

| Flag | Effect |
| --- | --- |
| `--port N` | Use another port (default 5002). |
| `--host H` | Bind to another host (default 127.0.0.1). |
| `--no-browser` | Do not open the browser. |
| `--no-build` | Never build the frontend. Serve what is there. |
| `--dev` | Development mode, described below. |

### Development mode

```bash
python app.py --dev
```

This starts the Flask API on port 5002 and the Vite dev server on port 5173,
with live reload and a proxy for `/api`. Open the Vite address that is printed.
Ctrl+C stops both.

### Deploy on Render

`requirements.txt` is the only Python dependency file. Use the `Procfile` as the
start command (`gunicorn` with one worker and many threads). Bind to the host
and port Render provides, for example:

```bash
gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 16 --timeout 120 app:app
```

## The living layer

Every model page has the same helpers, so a reader with no mathematics can start
at once:

- **Play the idea.** A short tour of three steps. It moves the controls for you
  and says in one sentence what you are seeing. You can pause it, skip it or
  take over at any time.
- **In one sentence, in a minute, for mathematicians.** The same idea at three
  depths, with a picture from the book and the words of the page explained in
  place.
- **What just changed.** After you move a control, one line says what you set
  and which results moved, from what to what.
- **Pin results.** Keeps the current results beside the new ones, so you can
  compare two settings.
- **Things to touch.** Drag the Ark to heel it and let go. Play the week on the
  two clocks. Watch belief flow from prior to posterior. See a hit light up on
  the letter grid. Watch a village of strategies over the generations. Fold
  paper up to the Moon. Drag yourself along a lifetime.

Motion is switched off for readers who ask their system for reduced motion.

## The guide

The guide is optional. With it, every section, chart and big number has an
"Explain" button, and the reader can ask a question about the page. Without it,
the app works in full and the buttons are not shown.

What it does:

- It answers only about the page in front of the reader. It is given the
  numbers and settings that are on screen, the page's own "Assumptions" and
  "What this does not show", and, if an index is present, a few short passages
  of the book for that model.
- It is told never to say that the mathematics proves God, the Bible or atheism,
  never to invent a number, to say so when it is unsure, and to quote Scripture
  only from the King James text it was given.
- Every answer is marked "AI explanation. Numbers come from the model above."
- If the service is down, the reader sees the hand-written explanation instead.

What leaves your server: the question, the text and numbers of the page, and up
to three short passages of the book go to the OpenAI API. Nothing is stored by
the app beyond a small cache in memory. The key never reaches the browser.

Settings, all read from the environment (or from a `.env` file in this folder,
which is not committed):

| Variable | Meaning |
| --- | --- |
| `OPENAI_API_KEY` | Turns the guide on. Without it the guide is off. |
| `GUIDE_MODEL` | The model to use. Default `gpt-5.6-luna`. |
| `GUIDE_PER_MINUTE` | Questions allowed per visitor per minute. Default 12. |
| `GUIDE_PER_DAY` | Questions allowed per visitor per day. Default 150. |
| `GUIDE_DAILY_CAP` | Questions allowed in total per day. Default 4000. |
| `GUIDE_DISABLED` | Set to `1` to switch the guide off. |
| `GUIDE_BOOK_INDEX` | Path of the book index, if it is not in a default place. |

### The book index

The guide can point to the right page of the book. For that it needs a search
index made from the PDF of the book. The PDF and the index are private. Both are
kept out of this repository (`*.pdf` and `private/` are ignored by git).

```bash
pip install pypdf
python scripts/build_book_index.py path/to/the-book.pdf
```

This writes `private/book_index.json`. Add `--gzip` for a smaller file. `pypdf`
is needed only for this script, so it is not in `requirements.txt`. The search
itself is plain Python and needs no network.

On Render, set `OPENAI_API_KEY` as an environment variable and upload the index
as a secret file named `book_index.json` or `book_index.json.gz`. Render places
secret files in `/etc/secrets`, where the app looks for it. Without the index
the guide still works, from the page alone.

## How to run the tests

```bash
pip install -r requirements.txt
pytest
```

The tests check every expected value given in the book, the input checks of
every API route, the rules and limits of the guide (without any network call),
and the house style (no em dashes or en dashes in the app, the
backend or this file).

For the frontend:

```bash
cd frontend
npm ci
npm run build
npm run lint
```

## Reproducibility

- Every simulation that uses random numbers takes a seed. The default is shown
  on the page. The same parameters and the same seed give the same result.
- Every result has a "Copy link" button. The link holds every parameter.
- Every result has a "Download CSV" button.
- Every number on screen is computed by the code. The only exceptions are values
  taken from cited sources. Those live in JSON files under `backend/data`, next
  to their citation.

## Project structure

```
god-time/
  app.py                 single entry point
  requirements.txt       flask, numpy, scipy, gunicorn, pytest
  PLAN.md                the build plan and the list of open questions
  Procfile               start command for hosted deploy
  backend/
    __init__.py          create_app() factory
    api.py               all routes, under /api
    jobs.py              small in-process runner for long simulations
    guide/               the guide: rules, limits, cache, book search
    validation.py        input checks shared by the routes
    models/              one file of pure functions per model
    data/                cited source values, with citations
    data/texts/          public-domain texts for the Bible Code Test
  scripts/
    fetch_texts.py       downloads and cleans those texts
    build_book_index.py  builds the private search index of the book
  frontend/              Vite, React 18, TypeScript, Recharts
    src/
      components/        shared parts: label badge, panels, sliders, chart card
      experience/        the living layer: tour, change line, pins, guide panel
      hooks/             URL state, API calls, jobs
      modules/           one folder per model
      pages/             home and about
      styles/            tokens, global styles, shell and vignettes
      utils/             number formatting and CSV
    dist/                the built app, committed so that Node.js is optional
  tests/                 pytest suites, one per model
  legacy/                the earlier single-page app, kept unchanged
  static/img/logo.png    the 3S Holding logo
```

## How it is built

- **Backend.** Flask. The model code in `backend/models` is plain Python with
  NumPy and SciPy and has no Flask imports. Every route checks its inputs and
  answers bad input with HTTP 400 and a clear message. Simulations that may take
  more than a moment run as jobs: `POST /api/jobs/<module>` returns a job id,
  and `GET /api/jobs/<job_id>` returns the status, the progress and the result.
- **Frontend.** React with hand-written CSS. No UI framework. Each model is
  loaded on first visit. Formulas under "For mathematicians" are typeset with
  KaTeX, which is fetched only when a reader opens that tab. The layout works from 360 px wide.

## Sources

Each model lists its own sources on its page. Scripture is quoted from the King
James Version. The texts of Genesis and Moby-Dick come from Project Gutenberg
and are in the public domain. See `backend/data/texts/SOURCES.md`.

## How to cite

Anbarjafari, G. (S.). The Mathematics of God: Interactive Models [software].
3S Holding OÜ. https://github.com/001shahab/god-time

When you cite a result, include the link from "Copy link" so that others can
reproduce it.

## Licence

© 3S Holding OÜ.

The texts in `backend/data/texts` are in the public domain.

## Author

Designed and developed by Prof. Shahab Anbarjafari.
