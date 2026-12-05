"""Module 1. Six Days and Thirteen Billion Years.

The author's mapping between six creation days and cosmic time.

With cosmic age A, n = 6 days and a ratio r between one day and the next:

    T0          = A (r - 1) / (r^n - 1)
    t_S(t_G)    = T0 (r^t_G - 1) / (r - 1)          divine days to cosmic time
    t_G(t_S)    = log(t_S (r - 1) / T0 + 1) / log r  the inverse
    day k lasts   T0 r^(k - 1)

With r = 2 this is the published model: T0 = A / 63 and t_S = T0 (2^t_G - 1).

Time units: cosmic time in billions of years (Gyr). One year is 365.25 days.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

N_DAYS = 6
SECONDS_PER_DAY = 86_400
DAYS_PER_YEAR = 365.25
SECONDS_PER_YEAR = SECONDS_PER_DAY * DAYS_PER_YEAR
DEFAULT_AGE_GYR = 13.8
DEFAULT_RATIO = 2.0
AGE_RANGE = (13.0, 14.5)
RATIO_RANGE = (1.1, 4.0)


def base_constant(age_gyr: float = DEFAULT_AGE_GYR, ratio: float = DEFAULT_RATIO) -> float:
    """Return T0 in Gyr, the cosmic length of day 1."""
    return age_gyr * (ratio - 1.0) / (ratio ** N_DAYS - 1.0)


def divine_to_cosmic(t_days: float, age_gyr: float = DEFAULT_AGE_GYR,
                     ratio: float = DEFAULT_RATIO) -> float:
    """Convert divine time in days (0 to 6) to cosmic time in Gyr."""
    t0 = base_constant(age_gyr, ratio)
    # expm1 keeps full precision for very small times.
    return t0 * math.expm1(t_days * math.log(ratio)) / (ratio - 1.0)


def cosmic_to_divine(t_gyr: float, age_gyr: float = DEFAULT_AGE_GYR,
                     ratio: float = DEFAULT_RATIO) -> float:
    """Convert cosmic time in Gyr to divine time in days. Inverse of divine_to_cosmic."""
    t0 = base_constant(age_gyr, ratio)
    return math.log1p(t_gyr * (ratio - 1.0) / t0) / math.log(ratio)


def day_duration(day: int, age_gyr: float = DEFAULT_AGE_GYR,
                 ratio: float = DEFAULT_RATIO) -> float:
    """Cosmic length of creation day `day` (1 to 6) in Gyr."""
    return base_constant(age_gyr, ratio) * ratio ** (day - 1)


def lorentz_gamma(age_gyr: float = DEFAULT_AGE_GYR) -> float:
    """Ratio of the cosmic age to six days, both in seconds."""
    cosmic_seconds = age_gyr * 1e9 * SECONDS_PER_YEAR
    return cosmic_seconds / (N_DAYS * SECONDS_PER_DAY)


def one_minus_beta(gamma: float) -> float:
    """Return 1 - v/c for a given Lorentz factor.

    The direct form 1 - sqrt(1 - 1/gamma^2) loses all digits in floating point
    when gamma is large, so the series 1/(2 gamma^2) + 1/(8 gamma^4) is used.
    For small gamma (below 1,000) the direct form is accurate and is used instead.
    """
    if gamma < 1e3:
        return 1.0 - math.sqrt(1.0 - 1.0 / gamma ** 2)
    return 1.0 / (2.0 * gamma ** 2) + 1.0 / (8.0 * gamma ** 4)


def split_divine_time(t_days: float) -> dict[str, Any]:
    """Express divine time as a day number plus hours and minutes into that day."""
    t = min(max(t_days, 0.0), float(N_DAYS))
    day = min(int(math.floor(t)) + 1, N_DAYS)
    into_day = t - (day - 1)
    total_minutes = into_day * 24.0 * 60.0
    hours = int(total_minutes // 60)
    minutes = total_minutes - hours * 60
    return {"day": day, "hours": hours, "minutes": round(minutes, 2),
            "fraction_of_day": into_day}


@lru_cache(maxsize=1)
def load_events() -> tuple[dict[str, Any], ...]:
    """Load the dated events from data/events.json."""
    with open(DATA_DIR / "events.json", encoding="utf-8") as handle:
        return tuple(json.load(handle)["events"])


@lru_cache(maxsize=1)
def load_genesis_days() -> tuple[dict[str, Any], ...]:
    """Load the six Genesis days with their KJV references."""
    with open(DATA_DIR / "genesis_days.json", encoding="utf-8") as handle:
        return tuple(json.load(handle)["days"])


@lru_cache(maxsize=1)
def load_schroeder() -> dict[str, Any]:
    """Load Gerald Schroeder's published day lengths."""
    with open(DATA_DIR / "schroeder.json", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=256)
def constants(age_gyr: float = DEFAULT_AGE_GYR, ratio: float = DEFAULT_RATIO) -> dict[str, Any]:
    """Headline constants of the model for the given cosmic age and ratio."""
    gamma = lorentz_gamma(age_gyr)
    gap = one_minus_beta(gamma)
    return {
        "age_gyr": age_gyr,
        "ratio": ratio,
        "n_days": N_DAYS,
        "is_published_model": ratio == DEFAULT_RATIO,
        "days_per_year": DAYS_PER_YEAR,
        "seconds_per_year": SECONDS_PER_YEAR,
        "t0_gyr": base_constant(age_gyr, ratio),
        "gamma": gamma,
        "one_minus_beta": gap,
        # v/c differs from 1 by less than a double can hold, so send the digits as text.
        "beta_nines": int(math.floor(-math.log10(gap))),
        "years_per_moving_second": gamma / SECONDS_PER_YEAR,
    }


@lru_cache(maxsize=256)
def mapping(age_gyr: float = DEFAULT_AGE_GYR, ratio: float = DEFAULT_RATIO) -> dict[str, Any]:
    """The six days with their cosmic start, end and length."""
    genesis = load_genesis_days()
    days = []
    for k in range(1, N_DAYS + 1):
        start = divine_to_cosmic(k - 1, age_gyr, ratio)
        end = divine_to_cosmic(k, age_gyr, ratio)
        duration = day_duration(k, age_gyr, ratio)
        days.append({
            "day": k,
            "start_gyr": start,
            "end_gyr": end,
            "duration_gyr": duration,
            "share_of_total": duration / age_gyr,
            "ratio_to_previous": ratio if k > 1 else None,
            "genesis": genesis[k - 1],
        })
    schroeder = load_schroeder()
    s_durations = schroeder["durations_gyr"]
    s_days = []
    elapsed = 0.0
    for k, duration in enumerate(s_durations, start=1):
        s_days.append({"day": k, "start_gyr": elapsed, "end_gyr": elapsed + duration,
                       "duration_gyr": duration})
        elapsed += duration
    return {
        "age_gyr": age_gyr,
        "ratio": ratio,
        "t0_gyr": base_constant(age_gyr, ratio),
        "days": days,
        "total_gyr": sum(d["duration_gyr"] for d in days),
        "schroeder": {"author": schroeder["author"], "days": s_days,
                      "total_gyr": elapsed, "source": schroeder["source"]},
    }


def event_cosmic_time(event: dict[str, Any], age_gyr: float) -> float:
    """Cosmic time of an event in Gyr after the Big Bang."""
    if "years_after_big_bang" in event:
        return event["years_after_big_bang"] / 1e9
    return age_gyr - event["years_ago"] / 1e9


@lru_cache(maxsize=256)
def events(age_gyr: float = DEFAULT_AGE_GYR, ratio: float = DEFAULT_RATIO) -> dict[str, Any]:
    """Place every dated event on the timeline by computation.

    Each event gets its cosmic time, the creation day it falls in, how far into
    that day it falls, and a plain status against the Genesis day that mentions
    the same kind of thing.
    """
    placed = []
    for event in load_events():
        t_gyr = event_cosmic_time(event, age_gyr)
        t_divine = cosmic_to_divine(t_gyr, age_gyr, ratio)
        parts = split_divine_time(t_divine)
        genesis_day = event.get("genesis_day")
        if genesis_day is None:
            status = "no counterpart"
        elif genesis_day == parts["day"]:
            status = "aligns"
        else:
            status = "does not align"
        item = {
            "id": event["id"],
            "name": event["name"],
            "short_name": event["short_name"],
            "category": event["category"],
            "uncertain": event.get("uncertain", False),
            "uncertainty": event["uncertainty"],
            "cosmic_gyr": t_gyr,
            "years_after_big_bang": t_gyr * 1e9,
            "years_ago": (age_gyr - t_gyr) * 1e9,
            "divine_days": t_divine,
            "model_day": parts["day"],
            "fraction_within_day": parts["fraction_of_day"],
            "hours": parts["hours"],
            "minutes": parts["minutes"],
            "genesis_day": genesis_day,
            "genesis_theme": event["genesis_theme"],
            "status": status,
            "source": event["source"],
        }
        if "range_years_after_big_bang" in event:
            lo, hi = event["range_years_after_big_bang"]
            item["range_gyr"] = [lo / 1e9, hi / 1e9]
            item["range_model_days"] = [
                split_divine_time(cosmic_to_divine(lo / 1e9, age_gyr, ratio))["day"],
                split_divine_time(cosmic_to_divine(hi / 1e9, age_gyr, ratio))["day"],
            ]
        placed.append(item)
    placed.sort(key=lambda e: e["cosmic_gyr"])
    counts = {"aligns": 0, "does not align": 0, "no counterpart": 0}
    for item in placed:
        counts[item["status"]] += 1
    return {"age_gyr": age_gyr, "ratio": ratio, "events": placed, "summary": counts}


def nearest_event(t_gyr: float, age_gyr: float, ratio: float) -> dict[str, Any]:
    """Return the dated event closest in cosmic time to t_gyr."""
    placed = events(age_gyr, ratio)["events"]
    best = min(placed, key=lambda e: abs(e["cosmic_gyr"] - t_gyr))
    return {"id": best["id"], "name": best["name"], "short_name": best["short_name"],
            "cosmic_gyr": best["cosmic_gyr"],
            "offset_years": (best["cosmic_gyr"] - t_gyr) * 1e9}


def convert(direction: str, value: float, age_gyr: float = DEFAULT_AGE_GYR,
            ratio: float = DEFAULT_RATIO) -> dict[str, Any]:
    """Convert in either direction.

    direction "divine_to_cosmic": value is divine time in days (0 to 6).
    direction "cosmic_to_divine": value is cosmic time in Gyr (0 to A).
    """
    if direction == "divine_to_cosmic":
        t_divine = value
        t_gyr = divine_to_cosmic(value, age_gyr, ratio)
    elif direction == "cosmic_to_divine":
        t_gyr = value
        t_divine = cosmic_to_divine(value, age_gyr, ratio)
    else:
        raise ValueError("direction must be divine_to_cosmic or cosmic_to_divine")
    return {
        "direction": direction,
        "age_gyr": age_gyr,
        "ratio": ratio,
        "divine_days": t_divine,
        "divine": split_divine_time(t_divine),
        "cosmic_gyr": t_gyr,
        "cosmic_years": t_gyr * 1e9,
        "years_ago": (age_gyr - t_gyr) * 1e9,
        "nearest_event": nearest_event(t_gyr, age_gyr, ratio),
    }


@lru_cache(maxsize=256)
def curve(age_gyr: float = DEFAULT_AGE_GYR, ratio: float = DEFAULT_RATIO,
          points: int = 121) -> dict[str, Any]:
    """Sample the mapping curve and list the day boundaries."""
    samples = []
    for i in range(points):
        t = N_DAYS * i / (points - 1)
        samples.append({"divine_days": round(t, 6),
                        "cosmic_gyr": divine_to_cosmic(t, age_gyr, ratio)})
    boundaries = [{"day": k, "cosmic_gyr": divine_to_cosmic(k, age_gyr, ratio)}
                  for k in range(N_DAYS + 1)]
    return {"age_gyr": age_gyr, "ratio": ratio, "points": samples,
            "boundaries": boundaries}
