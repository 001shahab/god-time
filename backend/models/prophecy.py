"""Module 6. Prophecy and Probability.

Bayes' rule in odds form:

    posterior odds = prior odds x likelihood ratio

The weight of evidence is the likelihood ratio in decibans, 10 log10(LR).
Weights from independent pieces of evidence add.

Also here: what happens to a product of probabilities when the events are not
independent, how often chance alone gives a match among many passages, and
Cromwell's rule (a prior of exactly 0 or 1 cannot move).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from scipy import stats

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRIOR_MIN = 1e-12
PRIOR_MAX = 1.0 - 1e-12
MAX_PASSAGES = 10


def decibans(likelihood_ratio: float) -> float:
    """Weight of evidence: ten times the base-10 logarithm of the likelihood ratio."""
    return 10.0 * math.log10(likelihood_ratio)


def _from_log10_odds(log10_odds: float) -> tuple[float, float]:
    """Return (probability, 1 - probability) from log10 odds, without losing digits."""
    if log10_odds == math.inf:
        return 1.0, 0.0
    if log10_odds == -math.inf:
        return 0.0, 1.0
    if log10_odds >= 0:
        small = 1.0 / (1.0 + 10.0 ** log10_odds)
        return 1.0 - small, small
    p = 1.0 / (1.0 + 10.0 ** (-log10_odds))
    return p, 1.0 - p


def _log10_odds(p: float) -> float:
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    return math.log10(p) - math.log10(1.0 - p)


def bayes(prior: float, passages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Update a prior with one likelihood ratio per passage.

    prior: probability of the hypothesis before the evidence (0 to 1).
    passages: each has p_e_given_h and p_e_given_not_h, both in (0, 1].
    """
    log_odds = _log10_odds(prior)
    start = log_odds
    steps = []
    total = 0.0
    for index, passage in enumerate(passages):
        ratio = passage["p_e_given_h"] / passage["p_e_given_not_h"]
        weight = decibans(ratio)
        total += weight
        log_odds = start + total / 10.0
        p, q = _from_log10_odds(log_odds)
        steps.append({
            "name": passage.get("name") or f"Passage {index + 1}",
            "p_e_given_h": passage["p_e_given_h"],
            "p_e_given_not_h": passage["p_e_given_not_h"],
            "likelihood_ratio": ratio,
            "decibans": weight,
            "cumulative_decibans": total,
            "posterior": p,
            "posterior_complement": q,
        })
    p, q = _from_log10_odds(log_odds)
    return {
        "prior": prior,
        "prior_log10_odds": None if math.isinf(start) else start,
        "steps": steps,
        "total_decibans": total,
        "total_likelihood_ratio_log10": total / 10.0,
        "posterior": p,
        "posterior_complement": q,
        "posterior_log10_odds": None if math.isinf(log_odds) else log_odds,
    }


@lru_cache(maxsize=1)
def load_presets() -> dict[str, Any]:
    """Read the editable presets."""
    with open(DATA_DIR / "prophecy_presets.json", encoding="utf-8") as handle:
        return json.load(handle)


def presets() -> dict[str, Any]:
    """The presets, each with its weights of evidence worked out."""
    data = load_presets()
    rows = []
    for preset in data["presets"]:
        result = bayes(data["default_prior"], preset["passages"])
        rows.append({**preset, "weights": [step["decibans"] for step in result["steps"]],
                     "total_decibans": result["total_decibans"]})
    return {"note": data["note"], "default_prior": data["default_prior"], "presets": rows}


def cromwell(total_decibans: float) -> list[dict[str, Any]]:
    """The same evidence applied to five priors, including exactly 0 and exactly 1."""
    rows = []
    for label, prior in (("Exactly 0", 0.0), ("One in a trillion", PRIOR_MIN), ("Even", 0.5),
                         ("All but one in a trillion", PRIOR_MAX), ("Exactly 1", 1.0)):
        log_odds = _log10_odds(prior) + total_decibans / 10.0
        p, q = _from_log10_odds(log_odds)
        rows.append({"label": label, "prior": prior, "posterior": p, "posterior_complement": q,
                     "moved": prior not in (0.0, 1.0)})
    return rows


def effective_count(k: float, rho: float) -> float:
    """Effective number of independent events: k / (1 + (k - 1) rho)."""
    return k / (1.0 + (k - 1.0) * rho)


def independence(k: int, p: float, rho: float, points: int = 51) -> dict[str, Any]:
    """Chance that k predictions all come true, naive and with correlation.

    The correlated figure is p ^ k_eff. It is a simple illustration of the
    direction and rough size of the effect, not an exact result.
    """
    log_p = math.log10(p)
    k_eff = effective_count(k, rho)
    curve = []
    for i in range(points):
        r = i / (points - 1)
        curve.append({"rho": r, "k_eff": effective_count(k, r),
                      "log10_probability": effective_count(k, r) * log_p})
    return {
        "k": k, "p": p, "rho": rho,
        "k_eff": k_eff,
        "naive_log10": k * log_p,
        "correlated_log10": k_eff * log_p,
        "ratio_log10": (k_eff - k) * log_p,
        "curve": curve,
    }


def many_passages(m: int, p: float) -> dict[str, Any]:
    """Number of chance matches K among m passages, each matching with probability p."""
    dist = stats.binom(m, p)
    mean = m * p
    sd = math.sqrt(m * p * (1.0 - p))
    top = int(min(m, max(6, math.ceil(mean + 4.0 * sd) + 1), 80))
    return {
        "m": m, "p": p,
        "expected": mean,
        "at_least_one": float(-math.expm1(m * math.log1p(-p))) if p < 1.0 else 1.0,
        "at_least_three": float(dist.sf(2)),
        "pmf": [{"k": k, "probability": float(dist.pmf(k))} for k in range(top + 1)],
    }
