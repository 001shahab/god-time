"""Module 11. The Mustard Seed.

Three pieces about growth:

- exponential growth beside logistic growth (Verhulst), which levels off at a
  carrying capacity,
- paper folding: a sheet that doubles in thickness with every fold,
- common ancestors (Chang 1999): in a population where everyone has two
  parents, how many generations back does the first ancestor of everyone
  live, and when do all people share exactly the same ancestors?
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_ANCESTOR_SEED = 1
MAX_GENERATIONS = 400
LADDER = (100, 200, 500, 1000, 2000, 5000, 10_000, 20_000)


# ---------------------------------------------------------------------------
# Exponential and logistic growth
# ---------------------------------------------------------------------------

def growth_curves(doubling_time: float, capacity: float, start: float = 1.0,
                  points: int = 121) -> dict[str, Any]:
    """Exponential growth N0 * 2^(t / Td) beside the logistic curve of Verhulst.

    Both start at N0 with the same growth rate r = ln 2 / Td. The logistic
    curve is K / (1 + ((K - N0) / N0) * exp(-r t)), where K is the carrying
    capacity.
    """
    if capacity <= start:
        raise ValueError("the carrying capacity must be larger than the starting size")
    rate = math.log(2.0) / doubling_time
    ratio = (capacity - start) / start
    midpoint = math.log(ratio) / rate                    # logistic reaches K / 2
    near_capacity = (math.log(ratio) + math.log(99.0)) / rate   # logistic reaches 99% of K
    crossing = doubling_time * math.log2(capacity / start)      # exponential reaches K
    horizon = 1.15 * near_capacity
    times = np.linspace(0.0, horizon, points)
    exponential = start * np.exp2(times / doubling_time)
    logistic = capacity / (1.0 + ratio * np.exp(-rate * times))
    return {
        "doubling_time": doubling_time, "capacity": capacity, "start": start,
        "rate": rate,
        "midpoint_time": midpoint,
        "near_capacity_time": near_capacity,
        "exponential_reaches_capacity": crossing,
        "doublings_to_capacity": math.log2(capacity / start),
        "exponential_at_end": float(exponential[-1]),
        "rows": [{"time": float(t), "exponential": float(e), "logistic": float(g)}
                 for t, e, g in zip(times, exponential, logistic)],
    }


# ---------------------------------------------------------------------------
# Paper folding
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def distances() -> dict[str, Any]:
    """Paper thickness and cited distances."""
    return json.loads((DATA_DIR / "distances.json").read_text(encoding="utf-8"))


def folded_thickness_km(folds: int, thickness_mm: float) -> float:
    """Thickness of a sheet after `folds` folds, in kilometres."""
    return thickness_mm * 2.0 ** folds / 1e6


def folding(folds: int = 42, max_folds: int = 60) -> dict[str, Any]:
    """A sheet 0.1 mm thick doubles with every fold: 0.1 mm * 2^k."""
    data = distances()
    thickness = data["paper_thickness_mm"]
    landmarks = []
    for mark in data["landmarks"]:
        need = math.ceil(math.log2(mark["distance_km"] * 1e6 / thickness))
        landmarks.append({**mark, "folds_needed": need,
                          "thickness_at_folds_km": folded_thickness_km(need, thickness)})
    now = folded_thickness_km(folds, thickness)
    return {
        "folds": folds,
        "paper_thickness_mm": thickness,
        "layers": 2.0 ** folds,
        "thickness_mm": thickness * 2.0 ** folds,
        "thickness_km": now,
        "landmarks": [{**mark, "reached": now >= mark["distance_km"],
                       "ratio": now / mark["distance_km"]} for mark in landmarks],
        "rows": [{"folds": k, "thickness_km": folded_thickness_km(k, thickness)}
                 for k in range(max_folds + 1)],
    }


# ---------------------------------------------------------------------------
# Common ancestors
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def chang_constants() -> dict[str, float]:
    """Constants of Chang's theorems.

    rho is the chance that a person leaves no descendants in the long run: the
    root of rho = exp(-2 (1 - rho)) below 1. T_n / log2(n) tends to 1 and
    U_n / log2(n) tends to 1 - 1 / log2(2 rho), which is about 1.77.
    """
    rho = 0.2
    for _ in range(200):
        rho = math.exp(-2.0 * (1.0 - rho))
    return {"rho": rho, "t_limit": 1.0, "u_limit": 1.0 - 1.0 / math.log2(2.0 * rho)}


def common_ancestors(n: int, rng: np.random.Generator,
                     progress: Callable[[float], None] | None = None) -> dict[str, Any]:
    """Trace one population of constant size n back in time.

    Each person has two parents, drawn uniformly at random from the generation
    before. For every person in an earlier generation we keep the set of
    present-day people who descend from them, as a row of bits.

    T is the first generation back that holds a common ancestor of everyone
    alive today. U is the first generation back in which every person is an
    ancestor either of everyone alive today or of no one.
    """
    words = (n + 63) // 64
    full_row = np.full(words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    spare = words * 64 - n
    if spare:
        full_row[-1] = np.uint64((1 << (64 - spare)) - 1)

    people = np.arange(n)
    sets = np.zeros((n, words), dtype=np.uint64)
    sets[people, people // 64] = np.uint64(1) << (people % 64).astype(np.uint64)

    children = np.repeat(people, 2)
    history = [{"generation": 0, "all": 1.0 if n == 1 else 0.0, "none": 0.0,
                "some": 0.0 if n == 1 else 1.0}]
    t_n: int | None = None
    u_n: int | None = None
    expected = chang_constants()["u_limit"] * math.log2(n) + 4.0
    for generation in range(1, MAX_GENERATIONS + 1):
        parents = rng.integers(0, n, size=2 * n)
        order = np.argsort(parents, kind="stable")
        sorted_parents = parents[order]
        starts = np.flatnonzero(np.diff(sorted_parents, prepend=-1))
        merged = np.bitwise_or.reduceat(sets[children[order]], starts, axis=0)
        sets = np.zeros((n, words), dtype=np.uint64)
        sets[sorted_parents[starts]] = merged

        is_all = (sets == full_row).all(axis=1)
        is_none = ~sets.any(axis=1)
        share_all = float(is_all.mean())
        share_none = float(is_none.mean())
        history.append({"generation": generation, "all": share_all, "none": share_none,
                        "some": max(0.0, 1.0 - share_all - share_none)})
        if t_n is None and is_all.any():
            t_n = generation
        if bool((is_all | is_none).all()):
            u_n = generation
            break
        if progress is not None:
            progress(min(0.98, generation / expected))
    if t_n is None or u_n is None:
        raise RuntimeError("the population did not reach a common ancestor in time")
    log_n = math.log2(n)
    return {"n": n, "T": t_n, "U": u_n, "log2_n": log_n,
            "T_ratio": t_n / log_n, "U_ratio": u_n / log_n, "history": history}


def ancestors(n: int = 2000, seed: int = DEFAULT_ANCESTOR_SEED,
              progress: Callable[[float], None] | None = None) -> dict[str, Any]:
    """Simulate a ladder of population sizes up to n and compare with Chang's limits."""
    constants = chang_constants()
    sizes = sorted({size for size in LADDER if size < n} | {n})
    rng = np.random.default_rng(seed)
    weights = np.array([float(size) ** 2 * math.log2(size) for size in sizes])
    done = np.concatenate(([0.0], np.cumsum(weights))) / weights.sum()
    sweep = []
    main: dict[str, Any] = {}
    for i, size in enumerate(sizes):
        def step(fraction: float, index: int = i) -> None:
            if progress is not None:
                progress(done[index] + fraction * (done[index + 1] - done[index]))

        run = common_ancestors(size, rng, step)
        sweep.append({"n": size, "log2_n": run["log2_n"], "T": run["T"], "U": run["U"],
                      "chang_T": constants["t_limit"] * run["log2_n"],
                      "chang_U": constants["u_limit"] * run["log2_n"]})
        if size == n:
            main = run
    return {**main, "seed": seed, "chang": constants,
            "chang_T": constants["t_limit"] * main["log2_n"],
            "chang_U": constants["u_limit"] * main["log2_n"],
            "final_none": main["history"][-1]["none"],
            "sweep": sweep}
