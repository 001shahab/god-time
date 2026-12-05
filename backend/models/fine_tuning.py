"""Module 5. Fine-Tuning and Bayes.

Three hypotheses about why the universe permits life:

    C  one universe, by chance
    D  design
    M  a multiverse of N universes

The evidence E can be worded in two ways, and the wording changes the answer:

    "some universe has life"   P(E | M) = 1 - (1 - f)^N
    "this universe has life"   P(E | M) = f

with f the life-permitting fraction. P(E | C) = f and P(E | D) is an input.
Everything is done with logarithms, so that numbers such as 10^-300 and
N = 10^500 cause no underflow or overflow.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LN10 = math.log(10.0)
NEG_INF = float("-inf")
HYPOTHESES = ("C", "D", "M")
WORDINGS = ("some", "this")


def log_p_some_universe(log10_f: float, log10_n: float) -> float:
    """Natural log of 1 - (1 - f)^N, stable for tiny f and huge N.

    With x = -N log(1 - f), the probability is -expm1(-x). The logarithm of x
    is formed first, so that N = 10^500 never has to be stored as a number.
    """
    if log10_f >= 0.0:
        return 0.0  # f = 1: every universe permits life
    f = 10.0 ** log10_f
    log_x = log10_n * LN10 + math.log(-math.log1p(-f))
    if log_x > 40.0:
        return 0.0            # x is huge, the probability is 1 to machine precision
    if log_x < -40.0:
        return log_x          # x is tiny, -expm1(-x) = x to machine precision
    return math.log(-math.expm1(-math.exp(log_x)))


def _logsumexp(values: list[float]) -> float:
    top = max(values)
    if top == NEG_INF:
        return NEG_INF
    return top + math.log(sum(math.exp(v - top) for v in values))


def _safe_log(p: float) -> float:
    return math.log(p) if p > 0.0 else NEG_INF


def _log10(value: float) -> float | None:
    """Convert a natural log to log base 10. None stands for log of zero."""
    return None if value == NEG_INF else value / LN10


def posterior(prior_c: float, prior_d: float, prior_m: float, log10_f: float,
              log10_n: float, log10_p_e_d: float, wording: str = "some") -> dict[str, Any]:
    """Posterior probabilities of C, D and M given the evidence.

    Priors are rescaled to sum to 1. Each posterior comes with its complement
    (1 minus the value), computed as the sum of the other two so that values
    such as 0.99998 keep their digits.
    """
    if wording not in WORDINGS:
        raise ValueError("wording must be 'some' or 'this'")
    total = prior_c + prior_d + prior_m
    if total <= 0.0:
        raise ValueError("At least one prior must be greater than zero.")
    priors = {"C": prior_c / total, "D": prior_d / total, "M": prior_m / total}
    log_f = log10_f * LN10
    log_like = {
        "C": log_f,
        "D": log10_p_e_d * LN10,
        "M": log_p_some_universe(log10_f, log10_n) if wording == "some" else log_f,
    }
    weights = {h: _safe_log(priors[h]) + log_like[h] for h in HYPOTHESES}
    norm = _logsumexp(list(weights.values()))
    result: dict[str, Any] = {}
    for h in HYPOTHESES:
        others = _logsumexp([weights[o] for o in HYPOTHESES if o != h])
        log_post = weights[h] - norm
        result[h] = {
            "prior": priors[h],
            "log10_likelihood": _log10(log_like[h]),
            "posterior": math.exp(log_post),
            "log10_posterior": _log10(log_post),
            "complement": math.exp(others - norm),
            "log10_complement": _log10(others - norm),
        }

    def log10_odds(a: str, b: str) -> float | None:
        if weights[a] == NEG_INF or weights[b] == NEG_INF:
            return None
        return (weights[a] - weights[b]) / LN10

    return {
        "wording": wording,
        "log10_f": log10_f,
        "log10_n": log10_n,
        "log10_p_e_d": log10_p_e_d,
        "log10_expected_life_universes": log10_f + log10_n,
        "hypotheses": result,
        "log10_odds": {"D_to_C": log10_odds("D", "C"), "D_to_M": log10_odds("D", "M"),
                       "M_to_C": log10_odds("M", "C")},
        "leader": max(HYPOTHESES, key=lambda h: weights[h]),
    }


@lru_cache(maxsize=1)
def load_presets() -> dict[str, Any]:
    """Read the three readers of Chapter 14."""
    with open(DATA_DIR / "fine_tuning_presets.json", encoding="utf-8") as handle:
        return json.load(handle)


def presets(log10_f: float | None = None, log10_n: float | None = None) -> dict[str, Any]:
    """The presets, each with its posterior under both wordings of the evidence."""
    data = load_presets()
    lf = data["defaults"]["log10_f"] if log10_f is None else log10_f
    ln = data["defaults"]["log10_n"] if log10_n is None else log10_n
    rows = []
    for preset in data["presets"]:
        pri = preset["priors"]
        lped = math.log10(preset["p_e_given_d"])
        rows.append({
            **preset,
            "log10_p_e_given_d": lped,
            "results": {w: posterior(pri["C"], pri["D"], pri["M"], lf, ln, lped, w)
                        for w in WORDINGS},
        })
    return {"note": data["note"], "defaults": data["defaults"], "log10_f": lf,
            "log10_n": ln, "presets": rows, "sources": data["sources"]}
