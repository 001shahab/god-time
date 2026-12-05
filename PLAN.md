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
8. Module 8. Moby-Dick is about six times longer than Genesis. Raw hit counts grow with
   length, so the comparison uses the first part of Moby-Dick cut to the length of
   Genesis.
9. Module 9. GRIM here defects for ever after the other player's first defection. Its
   own accidental defections do not trigger it. This variant reproduces the expected
   league tables. With no noise ALLD scores 1.347 (the specification says 1.346, inside
   the tolerance). With no noise there is no single winner of the replicator dynamics:
   ALLD dies out and the other three stay in fixed shares. The 0.99 share for GTFT
   holds for noise above zero, after about 500 generations at 5 per cent noise and
   about 2,000 generations at 10 per cent.
10. Module 10. For 100,000 nodes the share of degree 1 nodes has a standard deviation of
    about 0.001, so the required range 0.665 to 0.668 is about 1.4 standard deviations
    wide on each side. Most seeds pass, not all. The test uses the documented default
    seed.
11. Home page. The book's part for each chapter is inferred from the chapter numbers
    and themes: Part I has chapters 1, 2 and 5; Part III has 13 and 14; Part IV has 16,
    17 and 18; Part V has 22 and 23; Part VI has 25 and 26. Part II has no interactive
    model. The mapping lives in `frontend/src/modules/registry.ts`.
12. Old uncommitted work. The working tree held uncommitted changes to the old app
    (an end-times section). The specification describes the committed version, so those
    changes were not carried over. They were saved with `git stash` and not deleted.
