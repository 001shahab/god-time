"""Module 10. The Parables, Counted.

Four small pieces of arithmetic:

- the talents (Matthew 25:14-30): compound growth,
- the Matthew effect: a network that grows by preferential attachment,
  where newcomers link to nodes in proportion to the links they already have
  (Barabasi and Albert 1999),
- the lost sheep (Luke 15:4): one in a hundred,
- the widow's mite (Mark 12:41-44): absolute and relative giving.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SERVANTS = (5.0, 2.0, 1.0)
DEFAULT_NETWORK_SEED = 1


# ---------------------------------------------------------------------------
# The talents
# ---------------------------------------------------------------------------

def talents(rate: float, periods: int) -> dict[str, Any]:
    """Compound growth of 5, 2 and 1 talents.

    The first two servants trade at `rate` per period. The third buries his
    talent, so it does not grow. In the parable both traders double their money,
    and the buried talent is then given to the servant who has ten.
    """
    factor = (1.0 + rate) ** periods
    rows = []
    for t in range(periods + 1):
        growth = (1.0 + rate) ** t
        rows.append({"period": t, "five": SERVANTS[0] * growth, "two": SERVANTS[1] * growth,
                     "one_buried": SERVANTS[2], "one_if_traded": SERVANTS[2] * growth})
    five, two, one = SERVANTS[0] * factor, SERVANTS[1] * factor, SERVANTS[2]
    return {
        "rate": rate, "periods": periods,
        "factor": factor,
        "doubling_periods": math.log(2.0) / math.log1p(rate) if rate > 0 else None,
        "rate_to_double": 2.0 ** (1.0 / periods) - 1.0,
        "rows": rows,
        "stages": [
            {"stage": "At the start", "five": SERVANTS[0], "two": SERVANTS[1], "one": SERVANTS[2]},
            {"stage": "After trading", "five": five, "two": two, "one": one},
            {"stage": "After the reckoning", "five": five + one, "two": two, "one": 0.0},
        ],
        "gap_start": SERVANTS[0] - SERVANTS[2],
        "gap_end": five + one,
        "parable": {"factor": 2.0, "five": 10.0, "two": 4.0, "one": 1.0},
    }


# ---------------------------------------------------------------------------
# The Matthew effect
# ---------------------------------------------------------------------------

def preferential_attachment(n: int, m: int, seed: int) -> np.ndarray:
    """Grow a network by preferential attachment and return each node's degree.

    The network starts as a small star: node m is linked to nodes 0 to m - 1.
    Every later node arrives with m links. Each link picks its target by
    drawing a random entry from the list of all link ends so far (the
    repeated-nodes list), so a node with k links is k times as likely to be
    chosen as a node with one. A newcomer can by chance pick the same node
    twice, which is rare in a large network.

    The whole network is built with array operations. A link that points at
    "the far end of an earlier link" is resolved by pointer jumping.
    """
    if not 1 <= m < n:
        raise ValueError("need 1 <= m < n")
    rng = np.random.default_rng(seed)
    n_edges = m * (n - m)
    source = m + np.arange(n_edges, dtype=np.int64) // m
    target = np.empty(n_edges, dtype=np.int64)
    target[:m] = np.arange(m)
    resolved = np.zeros(n_edges, dtype=bool)
    resolved[:m] = True

    edges = np.arange(m, n_edges, dtype=np.int64)
    ends_before = 2 * m * (source[edges] - m)          # length of the list so far
    pick = np.floor(rng.random(edges.size) * ends_before).astype(np.int64)
    earlier = pick // 2                                 # the earlier link that was drawn
    near_end = pick % 2 == 0                            # its near end is that link's source

    direct = edges[near_end]
    target[direct] = source[earlier[near_end]]
    resolved[direct] = True

    pending = edges[~near_end]                          # these copy an earlier target
    pointer = np.full(n_edges, -1, dtype=np.int64)
    pointer[pending] = earlier[~near_end]
    while pending.size:
        ahead = pointer[pending]
        ready = resolved[ahead]
        done = pending[ready]
        target[done] = target[ahead[ready]]
        resolved[done] = True
        pending = pending[~ready]
        pointer[pending] = pointer[pointer[pending]]    # jump two steps at a time
    return np.bincount(np.concatenate((source, target)), minlength=n)


def gini(values: np.ndarray) -> float:
    """Gini coefficient: 0 when all are equal, near 1 when one holds everything."""
    x = np.sort(np.asarray(values, dtype=float))
    n = x.size
    total = x.sum()
    if n == 0 or total == 0:
        return 0.0
    ranks = np.arange(1, n + 1)
    return float(2.0 * (ranks * x).sum() / (n * total) - (n + 1) / n)


def theory_share(k: np.ndarray | int, m: int) -> np.ndarray | float:
    """Limiting share of nodes with degree k: 2m(m + 1) / (k(k + 1)(k + 2))."""
    return 2.0 * m * (m + 1) / (k * (k + 1.0) * (k + 2.0))


def power_law_fit(degrees: np.ndarray, m: int) -> dict[str, Any]:
    """Estimate the power-law exponent of the tail by maximum likelihood.

    Uses the discrete approximation of Clauset, Shalizi and Newman (2009):
    alpha = 1 + n / sum(ln(k / (k_min - 1/2))), over nodes with k >= k_min.
    The tail starts at k_min = 10m, lowered if too few nodes lie beyond it.
    """
    k_min = 10 * m
    while k_min > 2 * m and int((degrees >= k_min).sum()) < 50:
        k_min = max(2 * m, k_min // 2)
    tail = degrees[degrees >= k_min].astype(float)
    if tail.size < 2:
        return {"alpha": None, "standard_error": None, "k_min": int(k_min),
                "tail_nodes": int(tail.size), "scale": None}
    alpha = 1.0 + tail.size / np.log(tail / (k_min - 0.5)).sum()
    share = tail.size / degrees.size
    scale = share * (alpha - 1.0) / (k_min - 0.5)
    return {
        "alpha": float(alpha),
        "standard_error": float((alpha - 1.0) / math.sqrt(tail.size)),
        "k_min": int(k_min),
        "tail_nodes": int(tail.size),
        # The fitted share of nodes with degree k is scale * (k / (k_min - 1/2)) ** -alpha.
        "scale": float(scale),
    }


def network(n: int = 100_000, m: int = 1, seed: int = DEFAULT_NETWORK_SEED) -> dict[str, Any]:
    """Grow the network and summarise how unequal it is."""
    degrees = preferential_attachment(n, m, seed)
    total = int(degrees.sum())
    counts = np.bincount(degrees)
    ks = np.flatnonzero(counts)
    ordered = np.sort(degrees)[::-1]
    top = max(1, n // 100)
    early = max(1, n // 100)
    fit = power_law_fit(degrees, m)

    def fitted(k: int) -> float | None:
        if fit["alpha"] is None or k < fit["k_min"]:
            return None
        return float(fit["scale"] * (k / (fit["k_min"] - 0.5)) ** (-fit["alpha"]))

    return {
        "nodes": n, "m": m, "seed": seed,
        "links": total // 2,
        "mean_degree": total / n,
        "max_degree": int(ordered[0]),
        "max_share": float(ordered[0] / total),
        "min_degree_share": float(counts[m] / n) if m < counts.size else 0.0,
        "min_degree_theory": 2.0 / (m + 2.0),
        "top_percent_nodes": int(top),
        "top_percent_share": float(ordered[:top].sum() / total),
        "earliest_percent_share": float(degrees[:early].sum() / total),
        "gini": gini(degrees),
        "fit": fit,
        "theory_exponent": 3.0,
        "distribution": [{"k": int(k), "nodes": int(counts[k]), "share": float(counts[k] / n),
                          "theory": float(theory_share(int(k), m)), "fit": fitted(int(k))}
                         for k in ks],
    }


# ---------------------------------------------------------------------------
# The lost sheep and the widow's mite
# ---------------------------------------------------------------------------

def sheep(flock: int = 100, lost: int = 1) -> dict[str, Any]:
    """One in a hundred: the share that is lost and the share that is safe."""
    return {"flock": flock, "lost": lost, "safe": flock - lost,
            "lost_share": lost / flock, "safe_share": (flock - lost) / flock}


def mite(widow_gift: float = 2.0, widow_wealth: float = 2.0, rich_gift: float = 1000.0,
         rich_wealth: float = 100_000.0) -> dict[str, Any]:
    """Absolute and relative giving. Amounts are in mites."""
    widow_share = widow_gift / widow_wealth
    rich_share = rich_gift / rich_wealth
    return {
        "widow": {"gift": widow_gift, "wealth": widow_wealth, "share": widow_share,
                  "left": widow_wealth - widow_gift},
        "rich": {"gift": rich_gift, "wealth": rich_wealth, "share": rich_share,
                 "left": rich_wealth - rich_gift},
        "absolute_ratio": rich_gift / widow_gift,
        "relative_ratio": widow_share / rich_share if rich_share > 0 else None,
        "rich_gift_to_match": widow_share * rich_wealth,
    }
