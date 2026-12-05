"""Module 7. The Numbers of Scripture.

A fixed list of number properties, tested for any whole number up to one
million. The honest step is the census: counting how many numbers in a range
have at least one property, to show how common "special" numbers are.

Also here: the birthday problem (exact and by simulation), Littlewood's law
and the law of truly large numbers.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Callable

import numpy as np

MAX_N = 1_000_000
SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def ordinal(k: int) -> str:
    """1st, 2nd, 3rd, 4th, 11th, 17th, 36th."""
    if 10 <= k % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suffix}"


def _series(first: int, last: int) -> str:
    """Write 1 + 2 + ... + 17, in full when short."""
    if last - first < 5:
        return " + ".join(str(i) for i in range(first, last + 1))
    return f"{first} + {first + 1} + ... + {last}"


def _mask_from_values(values: list[int]) -> np.ndarray:
    mask = np.zeros(MAX_N + 1, dtype=bool)
    mask[[v for v in values if 1 <= v <= MAX_N]] = True
    return mask


def _sequence(term: Callable[[int], int], start: int = 1) -> dict[int, int]:
    """Map value to index for an increasing sequence, up to MAX_N."""
    out: dict[int, int] = {}
    k = start
    while True:
        value = term(k)
        if value > MAX_N:
            return out
        out[value] = k
        k += 1


@lru_cache(maxsize=1)
def _primes() -> np.ndarray:
    """Sieve of Eratosthenes up to MAX_N."""
    sieve = np.ones(MAX_N + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(MAX_N ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    return sieve


@lru_cache(maxsize=1)
def _perfect() -> np.ndarray:
    """Numbers equal to the sum of their proper divisors, by a divisor-sum sieve."""
    total = np.zeros(MAX_N + 1, dtype=np.int64)
    for d in range(1, MAX_N // 2 + 1):
        total[2 * d::d] += d
    mask = total == np.arange(MAX_N + 1)
    mask[0] = False
    return mask


@lru_cache(maxsize=1)
def _tables() -> dict[str, Any]:
    """Index tables and membership masks for every property."""
    prime_list = np.flatnonzero(_primes()).tolist()
    fib = {}
    a, b, k = 1, 2, 2   # F2 = 1, F3 = 2
    fib[1] = 2
    while b <= MAX_N:
        k += 1
        fib[b] = k
        a, b = b, a + b
    fact_sums: dict[int, int] = {}
    running, k = 0, 0
    while True:
        k += 1
        running += math.factorial(k)
        if running > MAX_N:
            break
        if k >= 2:
            fact_sums[running] = k
    prime_squares: dict[int, int] = {}
    running = 0
    for k, prime in enumerate(prime_list, start=1):
        running += prime * prime
        if running > MAX_N:
            break
        if k >= 2:
            prime_squares[running] = k
    numbers = np.arange(MAX_N + 1)
    digits = numbers.copy()
    cube_sum = np.zeros(MAX_N + 1, dtype=np.int64)
    reverse = np.zeros(MAX_N + 1, dtype=np.int64)
    first_digit_same = np.ones(MAX_N + 1, dtype=bool)
    last = numbers % 10
    while digits.any():
        d = digits % 10
        active = digits > 0
        cube_sum += d ** 3
        reverse = np.where(active, reverse * 10 + d, reverse)
        first_digit_same &= ~active | (d == last)
        digits //= 10
    tables = {
        "square": _sequence(lambda k: k * k),
        "cube": _sequence(lambda k: k ** 3),
        "triangular": _sequence(lambda k: k * (k + 1) // 2),
        "fibonacci": fib,
        "factorial": _sequence(math.factorial),
        "power_of_two": _sequence(lambda k: 2 ** k),
        "pyramidal": _sequence(lambda k: k * (k + 1) * (2 * k + 1) // 6, start=2),
        "factorial_sum": fact_sums,
        "prime_squares": prime_squares,
    }
    masks = {name: _mask_from_values(list(table)) for name, table in tables.items()}
    masks["prime"] = _primes()
    masks["perfect"] = _perfect()
    masks["palindrome"] = (reverse == numbers) & (numbers >= 11)
    masks["repdigit"] = first_digit_same & (numbers >= 11)
    masks["digit_cubes"] = (cube_sum == numbers) & (numbers >= 1)
    return {"tables": tables, "masks": masks, "primes": prime_list}


def _detail(prop: str, n: int) -> str:
    """One line that shows why the property holds for n."""
    t = _tables()
    tables = t["tables"]
    if prop == "prime":
        return "Divisible only by 1 and itself."
    if prop == "square":
        k = tables["square"][n]
        return f"{k} × {k} = {n:,}"
    if prop == "cube":
        k = tables["cube"][n]
        return f"{k} × {k} × {k} = {n:,}"
    if prop == "triangular":
        k = tables["triangular"][n]
        return f"The {ordinal(k)} triangular number: {_series(1, k)} = {n:,}"
    if prop == "perfect":
        divisors = [d for d in range(1, n) if n % d == 0]
        shown = " + ".join(str(d) for d in divisors) if len(divisors) <= 12 else "its proper divisors"
        return f"Equal to the sum of its proper divisors: {shown} = {n:,}"
    if prop == "palindrome":
        return "Reads the same forwards and backwards."
    if prop == "repdigit":
        return "Every digit is the same."
    if prop == "fibonacci":
        return f"The {ordinal(tables['fibonacci'][n])} Fibonacci number (1, 1, 2, 3, 5, 8, ...)."
    if prop == "factorial":
        k = tables["factorial"][n]
        return f"{k}! = {' × '.join(str(i) for i in range(1, k + 1))} = {n:,}"
    if prop == "power_of_two":
        k = tables["power_of_two"][n]
        return f"2{str(k).translate(SUPERSCRIPT)} = {n:,}"
    if prop == "digit_cubes":
        return " + ".join(f"{d}³" for d in str(n)) + f" = {n:,}"
    if prop == "pyramidal":
        k = tables["pyramidal"][n]
        terms = " + ".join(f"{i}²" for i in range(1, k + 1)) if k <= 6 else f"1² + 2² + ... + {k}²"
        return f"The sum of the first {k} squares: {terms} = {n:,}"
    if prop == "factorial_sum":
        k = tables["factorial_sum"][n]
        return f"{' + '.join(f'{i}!' for i in range(1, k + 1))} = {n:,}"
    if prop == "prime_squares":
        k = tables["prime_squares"][n]
        primes = t["primes"][:k]
        terms = " + ".join(f"{q}²" for q in primes) if k <= 8 else f"2² + 3² + ... + {primes[-1]}²"
        return f"The sum of the squares of the first {k} primes: {terms} = {n:,}"
    raise KeyError(prop)


# The fixed list. It was written down before any number was tested.
PROPERTIES: tuple[tuple[str, str], ...] = (
    ("prime", "Prime"),
    ("square", "Perfect square"),
    ("cube", "Perfect cube"),
    ("triangular", "Triangular"),
    ("perfect", "Perfect number"),
    ("palindrome", "Palindrome"),
    ("repdigit", "Repeated digit"),
    ("fibonacci", "Fibonacci number"),
    ("factorial", "Factorial"),
    ("power_of_two", "Power of two"),
    ("digit_cubes", "Sum of the cubes of its digits"),
    ("pyramidal", "Sum of consecutive squares from 1"),
    ("factorial_sum", "Sum of consecutive factorials from 1"),
    ("prime_squares", "Sum of squares of the first primes"),
)


def properties(n: int) -> dict[str, Any]:
    """Test n (1 to one million) against every property in the fixed list."""
    if not 1 <= n <= MAX_N:
        raise ValueError(f"n must be between 1 and {MAX_N}")
    masks = _tables()["masks"]
    rows = []
    for prop, name in PROPERTIES:
        holds = bool(masks[prop][n])
        rows.append({"id": prop, "name": name, "holds": holds,
                     "detail": _detail(prop, n) if holds else None})
    return {"n": n, "count": sum(row["holds"] for row in rows), "total": len(rows),
            "properties": rows}


@lru_cache(maxsize=64)
def census(limit: int = 1000) -> dict[str, Any]:
    """Count the numbers from 1 to limit that have at least one property."""
    if not 1 <= limit <= MAX_N:
        raise ValueError(f"limit must be between 1 and {MAX_N}")
    masks = _tables()["masks"]
    window = slice(1, limit + 1)
    stacked = np.stack([masks[prop][window] for prop, _ in PROPERTIES])
    per_number = stacked.sum(axis=0)
    not_prime = np.stack([masks[prop][window] for prop, _ in PROPERTIES if prop != "prime"])
    richest = np.argsort(-per_number, kind="stable")[:5]
    return {
        "limit": limit,
        "properties_tested": len(PROPERTIES),
        "with_any": int((per_number > 0).sum()),
        "share": float((per_number > 0).mean()),
        "with_any_besides_prime": int(not_prime.any(axis=0).sum()),
        "with_two_or_more": int((per_number >= 2).sum()),
        "per_property": [{"id": prop, "name": name, "count": int(stacked[i].sum())}
                         for i, (prop, name) in enumerate(PROPERTIES)],
        "by_count": [{"properties": k, "numbers": int((per_number == k).sum())}
                     for k in range(int(per_number.max()) + 1)],
        "richest": [{"n": int(i) + 1, "count": int(per_number[i])} for i in richest],
    }


def birthday_exact(group: int, days: int = 365) -> float:
    """Probability that at least two of `group` people share a birthday."""
    if group > days:
        return 1.0
    log_all_different = sum(math.log1p(-i / days) for i in range(group))
    return -math.expm1(log_all_different)


def birthday(group: int, trials: int = 20_000, seed: int = 1, days: int = 365
             ) -> dict[str, Any]:
    """Exact answer, a Monte Carlo check with a seed, and the curve for 1 to 100 people."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, days, size=(trials, group), dtype=np.int16)
    draws.sort(axis=1)
    shared = (np.diff(draws, axis=1) == 0).any(axis=1) if group > 1 else np.zeros(trials, bool)
    simulated = float(shared.mean())
    exact = birthday_exact(group, days)
    return {
        "group": group, "days": days, "trials": trials, "seed": seed,
        "exact": exact,
        "simulated": simulated,
        "standard_error": math.sqrt(max(exact * (1.0 - exact), 0.0) / trials),
        "pairs": group * (group - 1) // 2,
        "curve": [{"group": g, "probability": birthday_exact(g, days)} for g in range(1, 101)],
    }


def littlewood(events_per_second: float = 1.0, hours_per_day: float = 8.0,
               one_in: float = 1e6) -> dict[str, Any]:
    """Littlewood's law: how often a one-in-a-million event should happen to one person."""
    per_day = events_per_second * 3600.0 * hours_per_day
    days = one_in / per_day
    return {
        "events_per_second": events_per_second, "hours_per_day": hours_per_day, "one_in": one_in,
        "events_per_day": per_day,
        "days_per_miracle": days,
        "miracles_per_year": 365.25 / days,
        "chance_within_days": -math.expm1(-1.0),  # after the expected waiting time
    }


def large_numbers(log10_p: float, log10_population: float) -> dict[str, Any]:
    """The law of truly large numbers: a rare event among very many chances."""
    log10_expected = log10_p + log10_population
    expected = 10.0 ** log10_expected if log10_expected < 300 else math.inf
    p = 10.0 ** log10_p
    log_none = (10.0 ** log10_population) * math.log1p(-p) if p < 1.0 else -math.inf
    return {
        "log10_p": log10_p, "log10_population": log10_population,
        "log10_expected": log10_expected,
        "expected": expected,
        "at_least_one": -math.expm1(log_none),
    }
