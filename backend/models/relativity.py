"""Module 2. A Thousand Years as One Day.

Special relativity: a moving clock runs slow by the Lorentz factor

    gamma = 1 / sqrt(1 - beta^2),   beta = v / c.

The twin paradox: one twin stays at home for a time T. The other travels out
and back at speed beta and ages only T / gamma.

The GPS card follows Ashby (2003). A satellite clock runs fast because gravity
is weaker in orbit, and slow because the satellite moves. Both effects are
computed from the constants in data/gps.json.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MAX_BETA = 0.999999
MAX_YEARS = 1.0e6
N_TICKS = 10


def gamma(beta: float) -> float:
    """Lorentz factor for a speed given as a fraction of the speed of light."""
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be at least 0 and below 1")
    # (1 - beta)(1 + beta) keeps more digits than 1 - beta^2 when beta is near 1.
    return 1.0 / math.sqrt((1.0 - beta) * (1.0 + beta))


def twin(beta: float, home_years: float) -> dict[str, Any]:
    """The twin paradox for a round trip at constant speed.

    beta: speed as a fraction of c. home_years: length of the trip on the clock
    of the twin who stays at home. Turn-round is taken as instant.
    """
    g = gamma(beta)
    traveller_years = home_years / g
    half = home_years / 2.0
    turn_distance = beta * half  # light years, since time is in years
    # Clock ticks for the spacetime diagram. Both twins tick at the same rate on
    # their own clocks, so the traveller's ticks are spread out by gamma.
    tick = home_years / N_TICKS
    home_ticks = [{"x": 0.0, "t": tick * i} for i in range(1, N_TICKS + 1)]
    traveller_ticks = []
    count = int(math.floor(N_TICKS / g + 1e-9))
    for i in range(1, count + 1):
        t = tick * i * g
        x = beta * t if t <= half else beta * (home_years - t)
        traveller_ticks.append({"x": x, "t": t})
    return {
        "beta": beta,
        "home_years": home_years,
        "gamma": g,
        "traveller_years": traveller_years,
        "difference_years": home_years - traveller_years,
        "one_minus_beta": 1.0 - beta,
        "turn_distance_light_years": turn_distance,
        "tick_years": tick,
        "diagram": {
            "home": [{"x": 0.0, "t": 0.0}, {"x": 0.0, "t": home_years}],
            "traveller": [{"x": 0.0, "t": 0.0}, {"x": turn_distance, "t": half},
                          {"x": 0.0, "t": home_years}],
            "light": [{"x": 0.0, "t": 0.0}, {"x": half, "t": half}],
            "home_ticks": home_ticks,
            "traveller_ticks": traveller_ticks,
        },
    }


def gamma_curve(points: int = 200) -> list[dict[str, float]]:
    """Gamma against speed, evenly spaced in the number of nines of beta."""
    rows = []
    for i in range(points + 1):
        nines = 6.0 * i / points
        beta = 1.0 - 10.0 ** (-nines)
        rows.append({"nines": nines, "beta": beta, "gamma": gamma(beta)})
    return rows


def thousand_years_as_one_day(days_per_year: float = 365.25) -> dict[str, float]:
    """The speed at which a clock ticks one day while a thousand years pass at rest.

    Uses the series for 1 - beta, because the direct form loses digits in
    floating point when gamma is large.
    """
    g = 1000.0 * days_per_year
    gap = 1.0 / (2.0 * g ** 2) + 1.0 / (8.0 * g ** 4)
    return {
        "gamma": g,
        "one_minus_beta": gap,
        "beta_nines": int(math.floor(-math.log10(gap))),
        "days_per_year": days_per_year,
    }


@lru_cache(maxsize=1)
def _gps_constants() -> dict[str, Any]:
    with open(DATA_DIR / "gps.json", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def gps() -> dict[str, Any]:
    """Relativistic rate offsets of a GPS satellite clock, in microseconds per day.

    gravity: the clock runs fast because the gravitational potential in orbit
    is higher than on the geoid. speed: the clock runs slow because of orbital
    speed, v^2 / (2 c^2) with v^2 = GM / a for a circular orbit.
    """
    k = _gps_constants()
    c = k["speed_of_light_m_s"]
    gm = k["earth_gm_m3_s2"]
    a = k["semi_major_axis_m"]
    day = k["seconds_per_day"]
    potential_orbit = -gm / (a * c * c)
    gravity = potential_orbit - k["geoid_potential_over_c2"]
    speed = gm / (2.0 * a * c * c)
    net = gravity - speed
    net_us = net * day * 1e6
    return {
        "gravity_fraction": gravity,
        "speed_fraction": speed,
        "net_fraction": net,
        "gravity_us_per_day": gravity * day * 1e6,
        "speed_us_per_day": speed * day * 1e6,
        "net_us_per_day": net_us,
        "position_error_km_per_day": c * net_us * 1e-6 / 1000.0,
        "orbit_speed_km_s": math.sqrt(gm / a) / 1000.0,
        "orbit_radius_km": a / 1000.0,
        "quoted": k["quoted_microseconds_per_day"],
        "source": k["source"],
    }
