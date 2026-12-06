# Plan

Rebuild of the god-time repository into "The Mathematics of God: Interactive Models".

## Steps

1. Housekeeping. Move the old single-page app to `legacy/`. Update `.gitignore`.
2. Skeleton. `app.py` one-command flow (build check, Flask, browser, `--dev`), the
   Flask factory, the job runner, the Vite + React + TypeScript app, routing, shared
   components, the label badge and the three information panels.
3. Module 1 completely (backend, tests, UI). It is the flagship.
4. Modules 2 to 12 in order. Each one gets its model code, its API routes, its tests
   and its page before the next one starts.
5. Home page, About page, README, the no-dash test, lint, build, and a check of every
   page at 360 px and 1,440 px.
6. Commit the built `frontend/dist` so the app runs without Node.

## Conventions

- Model code lives in `backend/models` as pure functions. No Flask imports there.
- All numbers shown in the UI come from the API. Cited source values live in JSON
  files under `backend/data` with their citation.
- Every stochastic simulation takes a seed. Same parameters and seed, same result.
- Long simulations run through `/api/jobs`.
- Text style: plain English, short sentences, no em dashes and no en dashes.

## Open questions

These are points where the specification is ambiguous, where a stated value does not
follow exactly from the stated inputs, or where a choice had to be made. Nothing here
was changed silently.

1. Module 1, Genesis counterparts. The specification gives the events and their dates.
   The pairing of each event with a Genesis day is a reading of the text, not a
   measurement. The app uses: light (day 1) for the cosmic microwave background, the
   lights in the firmament (day 4) for the first stars and for the Sun, dry land
   (day 3) for the Earth, plants (day 3) for the earliest life, sea creatures (day 5)
   for the Cambrian, humankind (day 6) for Homo sapiens. The end-Cretaceous extinction
   has no counterpart in Genesis 1 and is shown as "no counterpart". The pairings live
   in `backend/data/events.json` so the author can change them. With r = 2 only the
   cosmic microwave background and Homo sapiens align.
2. Module 1, Schroeder. His six durations (8, 4, 2, 1, 0.5, 0.25 billion years) add
   up to 15.75 billion years, not 13.8. The app shows his figures as published and
   states the total.
3. Module 2, GPS figures. The specification quotes 45.9 and 7.2 microseconds per day
   with a net of 38.6. But 45.9 minus 7.2 is 38.7. The difference is rounding. The app
   computes the three figures from the formula in Ashby (2003) with his constants and
   gets 45.8, 7.2 and 38.6 (the well known net fractional offset 4.4647 × 10⁻¹⁰).
   The app shows the computed values.
4. Module 3, Fit A. The stated results (floor near −1,700 years, R² near 0.875, straight
   line near 0.870) are reproduced only if Enoch's place in the sequence is kept as a
   gap (Adam is generation 0, Methuselah 7, Noah 9, Shem 10). The app does this. If the
   gap is closed the floor is about −1,000 years and R² is about 0.880.
5. Module 3, Fit C. The AIC of 110.1 counts four parameters (the four levels) and does
   not count the three step positions. Counting them gives 116.1, still better than
   Fit B. The app reports 110.1 and says the positions are not counted.
6. Module 4. At the default inputs the centre of gravity sits at the exact centre of the
   section and the draft is half the depth, so the righting arm is exactly zero at 90
   degrees. The angle of vanishing stability is therefore exactly 90 degrees. Also, in a
   two-dimensional section the stability does not depend on length, so the angle of
   vanishing stability does not change with the L:B ratio. The heat map shows this as
   it is.
7. Module 6. The specification gives the expected weights of evidence (19.5, 22.6, 16.5
   and 4.8, 6.5, 5.6 decibans) but not the passages or the probabilities behind them.
   The config file `backend/data/prophecy_presets.json` uses inputs that reproduce the
   weights: P(E | H) = 0.9 for all, and P(E | not H) = 0.01, 0.005, 0.02 for the
   believer and 0.3, 0.2, 0.25 for the sceptic. The passages are named "Passage 1" to
   "Passage 3". The prior probabilities in the presets are also placeholders. All are
   labelled illustrative. The author should replace them with the book's own.
8. Module 6, priors. The specification does not give a prior for either preset. The
   presets start from even odds (a prior of 0.5), stored as `default_prior` in the
   config file. It is labelled illustrative.
9. Module 4, heat map. The ratio explorer uses an 8 by 8 grid of L:B and B:D values
   with the length held fixed, so that each cell is one hull.
10. Module 8, comparing texts. Moby-Dick is about six times longer than Genesis. Raw
    hit counts grow with length, so the comparison uses the first 151,837 letters of
    Moby-Dick, the length of Genesis. One search always covers all three texts, so the
    reader sees them side by side. A word that reads the same in both directions is
    counted once. The estimate from letter frequencies treats letters as independent.
    Real English is not, so a common word can sit a few standard deviations away from
    the estimate in a natural text (GOD in Genesis with skips up to 3,000 is one
    example). The page says so.
11. Module 9. GRIM here defects for ever after the other player's first defection. Its
    own accidental defections do not trigger it. This variant reproduces the expected
    league tables. With no noise ALLD scores 1.347 (the specification says 1.346, inside
    the tolerance). With no noise there is no single winner of the replicator dynamics:
    ALLD dies out and the other three stay in fixed shares. The 0.99 share for GTFT
    holds for noise above zero, after about 500 generations at 5 per cent noise and
    about 2,000 generations at 10 per cent.
12. Module 10, the test. For 100,000 nodes the share of degree 1 nodes has a standard
    deviation of about 0.001, so the required range 0.665 to 0.668 is about 1.4
    standard deviations wide on each side. Most seeds pass, not all. The test uses the
    documented default seed.
13. Module 10, the network. When a newcomer brings more than one link, two of its
    links may go to the same node. This keeps the generator simple and fast and does
    not change the shape of the distribution. The power law is fitted to the tail only
    (degree at least 10 m, by maximum likelihood, Clauset et al. 2009). The fitted
    exponent comes out near 2.8 to 3.0. The theoretical value for large networks is 3.
14. Module 11, Chang's limits. At the sizes the app allows (up to 20,000) the simulated
    U_n / log2 n is about 2.0 to 2.1, not 1.77. The limit is reached slowly: U_n is close
    to 1.77 log2 n plus a constant of about 3 to 4 generations, and the constant fades
    only for very large n. In the same way T_n is close to log2 n plus about 0.5 to 1.
    The app shows the simulated values next to the limits and explains the gap. The
    constant 1.77 is computed in code as 1 - 1 / log2(2 rho), where rho = 0.2032 solves
    rho = exp(2 (rho - 1)).
15. Module 11, wording. The specification says mitochondrial Eve and Y-chromosomal Adam
    "did not live at the same time". Published date estimates differ, and some of them
    overlap. The page says: "Nothing requires them to have lived at the same time."
16. Module 11, distances. The distance to the Sun is the astronomical unit as fixed by
    IAU 2012 Resolution B2. The public link to the resolution leads to a login page, so
    the citation is given without a link.
17. Module 12, the human example. Gott (1993) used about 200,000 years for the age of
    our species. Module 1 uses about 300,000 years (Hublin et al. 2017). Each module
    keeps the figure of its own source, and the Module 12 page names it as Gott's.
18. Module 12, the extra sources. The card on the criticisms cites Bostrom (2002) and
    Leslie (1996) as books, without links. The specification asks only for Gott (1993).
19. Home page. The book's part for each chapter is inferred from the chapter numbers
    and themes: Part I has chapters 1, 2 and 5; Part III has 13 and 14; Part IV has 16,
    17 and 18; Part V has 22 and 23; Part VI has 25 and 26. Part II has no interactive
    model. The mapping lives in `frontend/src/modules/registry.ts`.
20. Old uncommitted work. The working tree held uncommitted changes to the old app
    (an end-times section). The specification describes the committed version, so those
    changes were not carried over. They were saved with `git stash` and not deleted.
21. The guide. Answers are written by a language model (`gpt-5.6-luna` by default) from
    the numbers on the page, the page's own assumptions and limits, and short passages
    of the book. The guide is told to paraphrase the book and never to quote more than
    one sentence of it. Every answer carries the line "AI explanation. Numbers come
    from the model above." The book and its index are not in the repository.
22. The living layer, hand-written text. The "in one sentence", "in a minute" and "for
    mathematicians" texts, the "picture from the book" cards, the word lists and the
    tour sentences in `frontend/src/experience/story.ts` are paraphrases written for
    the app. They are not quotations from the book and await the author's review.
23. Compare mode. It is built as "Pin results": the pinned value is shown beside the
    new one. It is not a split screen with two sets of controls.
24. Motion that is a sketch. When the Ark is let go, the speed at which it returns is
    drawn in proportion to the righting arm. It is not a simulation of roll in waves,
    and the page says so. Numbers that run to a new value pass through values in
    between for under half a second. Those in-between values are not model results.
25. The village in the forgiveness model. Each of 200 dots stands for an equal share of
    the population in the replicator model. Shares are rounded to whole dots by the
    largest remainder method, so a strategy with a small share can still show one dot.
    The dots are not simulated agents.
