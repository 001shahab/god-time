"""Module 12. The Doomsday Argument.

Gott's delta-t argument. Suppose you observe something at a moment that is in
no way special within its lifetime. Then the fraction r of its life that has
already passed is uniform between 0 and 1. With confidence c, r lies between
(1 - c) / 2 and (1 + c) / 2, which gives

    t_past (1 - c) / (1 + c)  <  t_future  <  t_past (1 + c) / (1 - c).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LEVELS = (0.5, 0.9, 0.95, 0.99)
DEFAULT_SEED = 1


def factors(confidence: float) -> tuple[float, float]:
    """The two multiples of t_past: (1 - c) / (1 + c) and (1 + c) / (1 - c)."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return (1.0 - confidence) / (1.0 + confidence), (1.0 + confidence) / (1.0 - confidence)


def gott(t_past: float, confidence: float = 0.95) -> dict[str, Any]:
    """Bounds on the future duration, given the past duration and a confidence level."""
    if t_past <= 0:
        raise ValueError("the past duration must be positive")
    low, high = factors(confidence)
    table = []
    for level in LEVELS:
        a, b = factors(level)
        table.append({"confidence": level, "low_factor": a, "high_factor": b,
                      "low": t_past * a, "high": t_past * b})
    return {
        "t_past": t_past, "confidence": confidence,
        "low_factor": low, "high_factor": high,
        "low": t_past * low, "high": t_past * high,
        "total_low": t_past * (1.0 + low), "total_high": t_past * (1.0 + high),
        "position_low": (1.0 - confidence) / 2.0,
        "position_high": (1.0 + confidence) / 2.0,
        "median_future": t_past,
        "table": table,
    }


def coverage_exact(confidence: float, window: float = 1.0) -> float:
    """How often the bounds hold when the observer arrives in the first `window` of the lifetime.

    With window = 1 the observer arrives at a random moment, which is Gott's
    assumption, and the answer is the confidence level itself.
    """
    a, b = (1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0
    return (min(b, window) - min(a, window)) / window


def coverage(confidence: float = 0.95, window: float = 1.0, trials: int = 100_000,
             seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Check the argument by simulation.

    Many things are given random lifetimes. Each is observed once, at a moment
    drawn uniformly from the first `window` of its life. The check counts how
    often the true future duration falls inside Gott's bounds.
    """
    rng = np.random.default_rng(seed)
    lifetimes = 10.0 ** rng.uniform(0.0, 6.0, trials)       # from 1 to a million, any units
    position = rng.uniform(0.0, window, trials)
    past = position * lifetimes
    future = lifetimes - past
    low, high = factors(confidence)
    inside = (future > past * low) & (future < past * high)
    too_short = future <= past * low
    exact = coverage_exact(confidence, window)
    bins = np.linspace(0.0, 1.0, 21)
    counts, _ = np.histogram(position, bins=bins)
    hits, _ = np.histogram(position[inside], bins=bins)
    return {
        "confidence": confidence, "window": window, "trials": trials, "seed": seed,
        "simulated": float(inside.mean()),
        "exact": exact,
        "ended_sooner": float(too_short.mean()),
        "lasted_longer": float((~inside & ~too_short).mean()),
        "standard_error": float(np.sqrt(max(exact * (1.0 - exact), 0.0) / trials)),
        "histogram": [{"position": float((bins[i] + bins[i + 1]) / 2.0),
                       "observed": int(counts[i]), "correct": int(hits[i]),
                       "wrong": int(counts[i] - hits[i])} for i in range(20)],
    }


@lru_cache(maxsize=1)
def examples() -> dict[str, Any]:
    """Gott's own worked examples, with the bounds computed here."""
    data = json.loads((DATA_DIR / "doomsday_examples.json").read_text(encoding="utf-8"))
    out = []
    for item in data["examples"]:
        bounds = gott(item["t_past"], item["confidence"])
        actual = item["actual_future"]
        out.append({**item, "low": bounds["low"], "high": bounds["high"],
                    "held": None if actual is None else bounds["low"] < actual < bounds["high"]})
    return {"examples": out, "source": data["source"]}
