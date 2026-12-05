"""Module 3. The Lifespans of the Patriarchs.

Ages at death from the King James Version, and three ways to describe them.

Fit A  one exponential decay over all 25 men (Enoch excluded). It fails.
Fit B  a plateau before the flood, then L(g) = L_inf + A exp(-k g) from Shem
       (g = 0) to Moses (g = 15). This is the main result.
Fit C  a step function with four levels.

All fits use SciPy curve_fit with the Levenberg-Marquardt method.
AIC is n ln(RSS / n) + 2k, with k the number of fitted parameters.
RMSE is sqrt(RSS / n).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIXED_FLOORS = (120.0, 70.0)


def decay(g: np.ndarray, l_inf: float, amplitude: float, rate: float) -> np.ndarray:
    """L(g) = L_inf + A exp(-k g)."""
    return l_inf + amplitude * np.exp(-rate * g)


@lru_cache(maxsize=1)
def load_data() -> dict[str, Any]:
    """Read the ages and verse references."""
    with open(DATA_DIR / "lifespans_kjv.json", encoding="utf-8") as handle:
        return json.load(handle)


def r_squared(y: np.ndarray, predicted: np.ndarray) -> float:
    """Share of the variance explained."""
    rss = float(np.sum((y - predicted) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - rss / tss


def aic(y: np.ndarray, predicted: np.ndarray, k: int) -> float:
    """Akaike information criterion for least squares: n ln(RSS / n) + 2k."""
    n = len(y)
    rss = float(np.sum((y - predicted) ** 2))
    return n * math.log(rss / n) + 2 * k


def _post_flood() -> tuple[np.ndarray, np.ndarray, list[str]]:
    people = [p for p in load_data()["people"] if p["era"] == "after the flood"]
    g = np.array([p["generation"] for p in people], dtype=float)
    y = np.array([p["age"] for p in people], dtype=float)
    return g, y, [p["name"] for p in people]


def fit_a() -> dict[str, Any]:
    """One exponential decay over all 25 men. Enoch's place in the line is kept empty."""
    people = [p for p in load_data()["people"] if not p.get("excluded")]
    x = np.array([p["position"] for p in people], dtype=float)
    y = np.array([p["age"] for p in people], dtype=float)
    params, _ = curve_fit(decay, x, y, p0=[-1000.0, 2500.0, 0.02], method="lm", maxfev=200_000)
    slope, intercept = np.polyfit(x, y, 1)
    grid = np.linspace(0.0, 25.0, 101)
    return {
        "n": len(y),
        "l_inf": float(params[0]),
        "amplitude": float(params[1]),
        "rate": float(params[2]),
        "r2": r_squared(y, decay(x, *params)),
        "linear": {"slope": float(slope), "intercept": float(intercept),
                   "r2": r_squared(y, slope * x + intercept)},
        "curve": [{"generation": float(v - 10.0), "value": float(decay(v, *params)),
                   "line": float(slope * v + intercept)} for v in grid],
    }


def fit_b() -> dict[str, Any]:
    """Plateau before the flood, then exponential decay from Shem to Moses."""
    g, y, _ = _post_flood()
    n = len(y)
    params, cov = curve_fit(decay, g, y, p0=[100.0, 500.0, 0.2], method="lm")
    predicted = decay(g, *params)
    rss = float(np.sum((y - predicted) ** 2))
    errors = np.sqrt(np.diag(cov))
    t_value = float(stats.t.ppf(0.975, n - 3))
    grid = np.linspace(0.0, 15.0, 91)
    # Delta method: the variance of the curve at g is J C J^T, with J the gradient
    # of L(g) with respect to the three parameters.
    exp_term = np.exp(-params[2] * grid)
    jac = np.stack([np.ones_like(grid), exp_term, -params[1] * grid * exp_term], axis=1)
    half_width = t_value * np.sqrt(np.einsum("ij,jk,ik->i", jac, cov, jac))
    centre = decay(grid, *params)
    pre = [p["age"] for p in load_data()["people"]
           if p["era"] == "before the flood" and not p.get("excluded")]
    return {
        "n": n,
        "k": 3,
        "l_inf": float(params[0]),
        "amplitude": float(params[1]),
        "rate": float(params[2]),
        "standard_errors": [float(e) for e in errors],
        "r2": 1.0 - rss / float(np.sum((y - y.mean()) ** 2)),
        "rmse": math.sqrt(rss / n),
        "l_inf_low": float(params[0] - t_value * errors[0]),
        "l_inf_high": float(params[0] + t_value * errors[0]),
        "half_life": math.log(2.0) / float(params[2]),
        "aic": aic(y, predicted, 3),
        "plateau": {"mean": float(np.mean(pre)), "n": len(pre)},
        "curve": [{"generation": float(a), "value": float(b), "low": float(b - h),
                   "high": float(b + h)} for a, b, h in zip(grid, centre, half_width)],
    }


def fit_c() -> dict[str, Any]:
    """A step function with four levels. The step positions were chosen by eye."""
    g, y, _ = _post_flood()
    predicted = np.zeros_like(y)
    levels = []
    for group in load_data()["step_groups"]:
        mask = (g >= group["from"]) & (g <= group["to"])
        level = float(y[mask].mean())
        predicted[mask] = level
        levels.append({"label": group["label"], "from": group["from"], "to": group["to"],
                       "level": level, "n": int(mask.sum())})
    k = len(levels)
    return {
        "n": len(y),
        "k": k,
        "levels": levels,
        "r2": r_squared(y, predicted),
        "aic": aic(y, predicted, k),
        # Counting the three step positions as parameters too.
        "aic_with_positions": aic(y, predicted, k + (k - 1)),
        "curve": [{"generation": float(a), "value": float(b)} for a, b in zip(g, predicted)],
    }


def fit_fixed(l_inf: float) -> dict[str, Any]:
    """Fit B with the floor L_inf held at a chosen value."""
    g, y, _ = _post_flood()

    def model(x: np.ndarray, amplitude: float, rate: float) -> np.ndarray:
        return l_inf + amplitude * np.exp(-rate * x)

    params, _ = curve_fit(model, g, y, p0=[500.0, 0.2], method="lm")
    predicted = model(g, *params)
    grid = np.linspace(0.0, 15.0, 91)
    return {
        "l_inf": l_inf,
        "amplitude": float(params[0]),
        "rate": float(params[1]),
        "r2": r_squared(y, predicted),
        "rmse": math.sqrt(float(np.mean((y - predicted) ** 2))),
        "aic": aic(y, predicted, 2),
        "half_life": math.log(2.0) / float(params[1]),
        "curve": [{"generation": float(a), "value": float(b)}
                  for a, b in zip(grid, model(grid, *params))],
    }


def leave_one_out() -> dict[str, Any]:
    """Refit B sixteen times, each time without one man, and collect L_inf."""
    g, y, names = _post_flood()
    rows = []
    for i, name in enumerate(names):
        keep = np.arange(len(y)) != i
        params, _ = curve_fit(decay, g[keep], y[keep], p0=[100.0, 500.0, 0.2],
                              method="lm", maxfev=20_000)
        rows.append({"omitted": name, "l_inf": float(params[0])})
    values = [row["l_inf"] for row in rows]
    return {"rows": rows, "min": min(values), "max": max(values)}


@lru_cache(maxsize=1)
def analysis() -> dict[str, Any]:
    """Everything the page needs, computed once."""
    data = load_data()
    fixed = []
    for line in data["reference_lines"]:
        fit = fit_fixed(float(line["years"]))
        fit["reference"] = line["reference"]
        fixed.append(fit)
    return {
        "people": data["people"],
        "translation": data["translation"],
        "source": data["source"],
        "reference_lines": data["reference_lines"],
        "fit_a": fit_a(),
        "fit_b": fit_b(),
        "fit_c": fit_c(),
        "fixed": fixed,
        "leave_one_out": leave_one_out(),
    }
