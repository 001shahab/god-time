# The Mathematics of God: Interactive Models

The companion simulator for the book *The Mathematics of God* by
Prof. Gholamreza (Shahab) Anbarjafari, 3S Holding OÜ.

![3S Holding OÜ](static/img/logo.png)

## What this is

Twelve interactive models, one for each chapter of the book that has mathematics
you can try for yourself. Move a slider, watch a chart change, read in plain words
what the result means and what it does not mean.

The app is written for everyone: readers of the book, students, clergy, sceptics
and mathematicians. It does not try to prove God, the Bible or atheism. It shows
what each piece of mathematics says, under which assumptions, and where it stops.

Results depend on stated assumptions. Every page lists them. Change the
assumptions and the results change.

## The label system

Every model carries a label that says how strong a claim it makes.

| Label | Meaning |
| --- | --- |
| **Model** | Makes quantitative claims that can be checked against data. |
| **Structure** | A precise mathematical structure that matches the shape of a passage or doctrine. It proves nothing about it. |
| **Analogy** | An illuminating picture only. |

Every model also has three panels that you can open:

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

## How to run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests check every expected value given in the book, the input checks of
every API route, and the house style (no em dashes or en dashes in the app, the
backend or this file).

For the frontend:

```bash
cd frontend
npm ci
npm run build    # type check and production build
npm run lint     # ESLint
```

## The models

| Chapter | Model | Label | What you can do |
| --- | --- | --- | --- |
| 1 | Six Days and Thirteen Billion Years | Model | Map six creation days onto 13.8 billion years, and see where dated events land. |
| 2 | A Thousand Years as One Day | Structure | Twin paradox calculator, spacetime diagram, GPS clock offsets. |
| 5 | The Lifespans of the Patriarchs | Model | Fit decay curves to the ages in Genesis, with honest limits. |
| 13 | The Ark | Model | Hull stability from exact cross-section geometry. The flood itself is not modelled. |
| 14 | Fine-Tuning and Bayes | Model | Three hypotheses, your priors, and how the wording of the evidence decides the result. |
| 16 | The Numbers of Scripture | Structure | What is special about 153 and 666, and how many numbers are special. |
| 17 | Prophecy and Probability | Model | Bayes in odds form, weight of evidence, independence, many passages. |
| 18 | The Bible Code Test | Model | Search for hidden words in Genesis, in Moby-Dick and in shuffled Genesis. |
| 22 | Forgiveness Wins | Model | A tournament of strategies in the repeated prisoner's dilemma, with mistakes. |
| 23 | The Parables, Counted | Model and Structure | The talents, the Matthew effect, the lost sheep, the widow's mite. |
| 25 | The Mustard Seed | Model | Exponential and logistic growth, paper folding, common ancestors. |
| 26 | The Doomsday Argument | Structure | Gott's delta-t argument, a check by simulation, and the main criticisms. |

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
  requirements.txt       flask, numpy, scipy
  requirements-dev.txt   pytest
  PLAN.md                the build plan and the list of open questions
  backend/
    __init__.py          create_app() factory
    api.py               all routes, under /api
    jobs.py              small in-process runner for long simulations
    validation.py        input checks shared by the routes
    models/              one file of pure functions per model
    data/                cited source values, with citations
    data/texts/          public-domain texts for the Bible Code Test
  scripts/
    fetch_texts.py       downloads and cleans those texts
  frontend/              Vite, React 18, TypeScript, Recharts
    src/
      components/        shared parts: label badge, panels, sliders, chart card
      hooks/             URL state, API calls, jobs
      modules/           one folder per model
      pages/             home and about
      styles/            tokens.css and global.css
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
  loaded on first visit. The layout works from 360 px wide.

## Sources

Each model lists its own sources on its page. The main ones:

- Ashby, N. (2003). Relativity in the Global Positioning System. Living Reviews in Relativity 6, 1.
- Axelrod, R. and Hamilton, W. D. (1981). The evolution of cooperation. Science 211, 1390-1396.
- Axelrod, R. (1984). The Evolution of Cooperation. Basic Books.
- Barabási, A.-L. and Albert, R. (1999). Emergence of scaling in random networks. Science 286, 509-512.
- Chang, J. T. (1999). Recent common ancestors of all present-day individuals. Advances in Applied Probability 31, 1002-1026.
- Clauset, A., Shalizi, C. R. and Newman, M. E. J. (2009). Power-law distributions in empirical data. SIAM Review 51, 661-703.
- Dalrymple, G. B. (2001). The age of the Earth in the twentieth century: a problem (mostly) solved. Geological Society of London Special Publications 190, 205-221.
- Diaconis, P. and Mosteller, F. (1989). Methods for studying coincidences. Journal of the American Statistical Association 84, 853-861.
- Gott, J. R. (1993). Implications of the Copernican principle for our future prospects. Nature 363, 315-319.
- Hong, S. W. and others (1994). Safety investigation of Noah's Ark in a seaway. CEN Technical Journal 8(1), 26-36.
- Hublin, J.-J. and others (2017). New fossils from Jebel Irhoud, Morocco and the pan-African origin of Homo sapiens. Nature 546, 289-292.
- McKay, B., Bar-Natan, D., Bar-Hillel, M. and Kalai, G. (1999). Solving the Bible Code puzzle. Statistical Science 14(2), 150-173.
- Merton, R. K. (1968). The Matthew effect in science. Science 159, 56-63.
- Nowak, M. A. and Sigmund, K. (1992). Tit for tat in heterogeneous populations. Nature 355, 250-253.
- Planck Collaboration (2020). Planck 2018 results. VI. Cosmological parameters. Astronomy and Astrophysics 641, A6.
- Rohde, D. L. T., Olson, S. and Chang, J. T. (2004). Modelling the recent common ancestry of all living humans. Nature 431, 562-566.
- Schroeder, G. L. (1997). The Science of God: The Convergence of Scientific and Biblical Wisdom. New York: Free Press.
- Witztum, D., Rips, E. and Rosenberg, Y. (1994). Equidistant letter sequences in the Book of Genesis. Statistical Science 9(3), 429-438.

Scripture is quoted from the King James Version. The texts of Genesis and
Moby-Dick come from Project Gutenberg and are in the public domain. See
`backend/data/texts/SOURCES.md`.

The paper behind Chapter 1: Anbarjafari, G. (S.). Six Days and Thirteen Billion
Years: A Lorentz-Invariant Reconciliation of Biblical and Cosmological Time.
https://philarchive.org/rec/ANBSDA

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
