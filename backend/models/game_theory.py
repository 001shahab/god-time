"""Module 9. Forgiveness Wins.

The repeated prisoner's dilemma with mistakes. Two players choose again and
again to cooperate (C) or defect (D). Payoffs per round: T for defecting on a
cooperator, R each for mutual cooperation, P each for mutual defection, S for
cooperating with a defector.

Each strategy sees the moves that were actually played, mistakes included.
All repetitions of a pairing are simulated at once as NumPy arrays.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

STRATEGIES: dict[str, dict[str, str]] = {
    "ALLD": {"name": "Always defect",
             "rule": "Never cooperates."},
    "ALLC": {"name": "Always cooperate",
             "rule": "Cooperates whatever the other player does."},
    "GRIM": {"name": "Grim trigger",
             "rule": "Cooperates until the other player defects once, then never again."},
    "TFT": {"name": "Tit for tat",
            "rule": "Starts by cooperating, then copies the other player's last move."},
    "GTFT": {"name": "Generous tit for tat",
             "rule": "Like tit for tat, but forgives a defection with probability q."},
    "WSLS": {"name": "Win stay, lose shift",
             "rule": "Repeats its last move after a good result and switches after a bad one "
                     "(also called Pavlov)."},
}
DEFAULT_STRATEGIES = ("ALLD", "GRIM", "TFT", "GTFT")
DEFAULT_SEED = 1


def valid_payoffs(t: float, r: float, p: float, s: float) -> bool:
    """A prisoner's dilemma needs T > R > P > S, and 2R > T + S for repeated play."""
    return t > r > p > s and 2 * r > t + s


def default_forgiveness(t: float, r: float, p: float, s: float) -> float:
    """The generosity of generous tit for tat: min(1 - (T - R)/(R - S), (R - P)/(T - P))."""
    return min(1.0 - (t - r) / (r - s), (r - p) / (t - p))


def _move(name: str, state: dict[str, np.ndarray], mine: np.ndarray | None,
          theirs: np.ndarray | None, reps: int, rng: np.random.Generator, q: float
          ) -> np.ndarray:
    """Intended move of one strategy in every repetition. True means cooperate."""
    if name == "ALLD":
        return np.zeros(reps, dtype=bool)
    if name == "ALLC" or mine is None or theirs is None:
        return np.ones(reps, dtype=bool)        # every other strategy opens with C
    if name == "TFT":
        return theirs.copy()
    if name == "GTFT":
        return theirs | (rng.random(reps) < q)
    if name == "GRIM":
        state["triggered"] |= ~theirs
        return ~state["triggered"]
    if name == "WSLS":
        return mine == theirs
    raise ValueError(f"unknown strategy '{name}'")


def play(a: str, b: str, payoffs: tuple[float, float, float, float], eps: float,
         rounds: int, reps: int, rng: np.random.Generator, q: float,
         progress: Callable[[float], None] | None = None) -> tuple[float, float]:
    """Average payoff per round to a and to b, over all repetitions.

    Each intended move flips with probability eps.
    """
    t, r, p, s = payoffs
    state_a = {"triggered": np.zeros(reps, dtype=bool)}
    state_b = {"triggered": np.zeros(reps, dtype=bool)}
    last_a: np.ndarray | None = None
    last_b: np.ndarray | None = None
    total_a = np.zeros(reps)
    total_b = np.zeros(reps)
    for step in range(rounds):
        move_a = _move(a, state_a, last_a, last_b, reps, rng, q)
        move_b = _move(b, state_b, last_b, last_a, reps, rng, q)
        if eps > 0:
            move_a = move_a ^ (rng.random(reps) < eps)
            move_b = move_b ^ (rng.random(reps) < eps)
        total_a += np.where(move_a, np.where(move_b, r, s), np.where(move_b, t, p))
        total_b += np.where(move_b, np.where(move_a, r, s), np.where(move_a, t, p))
        last_a, last_b = move_a, move_b
        if progress is not None and step % 50 == 49:
            progress((step + 1) / rounds)
    return float(total_a.mean() / rounds), float(total_b.mean() / rounds)


def payoff_matrix(strategies: list[str], payoffs: tuple[float, float, float, float],
                  eps: float, rounds: int, reps: int, seed: int, q: float,
                  progress: Callable[[float], None] | None = None) -> np.ndarray:
    """M[i, j] is the average payoff per round to strategy i when it meets j.

    Self-play is included. One random generator, seeded once, runs through the
    pairings in order, so the same inputs always give the same matrix.
    """
    rng = np.random.default_rng(seed)
    k = len(strategies)
    matrix = np.zeros((k, k))
    pairs = [(i, j) for i in range(k) for j in range(i, k)]
    for n, (i, j) in enumerate(pairs):
        def step(fraction: float, done: int = n) -> None:
            if progress is not None:
                progress((done + fraction) / len(pairs))

        x, y = play(strategies[i], strategies[j], payoffs, eps, rounds, reps, rng, q, step)
        if i == j:
            matrix[i, i] = (x + y) / 2.0
        else:
            matrix[i, j], matrix[j, i] = x, y
        step(1.0)
    return matrix


def replicator(matrix: np.ndarray, start: np.ndarray, generations: int) -> np.ndarray:
    """Discrete replicator dynamics: x_i(t+1) = x_i(t) (M x)_i / (x' M x).

    `start` may be one mix (a vector) or many (one per row). Returns the whole
    path with shape (generations + 1, ...).
    """
    x = np.array(start, dtype=float)
    path = np.empty((generations + 1,) + x.shape)
    path[0] = x
    for g in range(generations):
        fitness = x @ matrix.T
        x = x * fitness
        x = x / x.sum(axis=-1, keepdims=True)
        path[g + 1] = x
    return path


def random_starts(matrix: np.ndarray, count: int, generations: int, seed: int) -> np.ndarray:
    """How often each strategy ends as the largest, from mixes uniform on the simplex."""
    rng = np.random.default_rng(seed)
    k = matrix.shape[0]
    x = rng.dirichlet(np.ones(k), size=count)
    for _ in range(generations):
        fitness = x @ matrix.T
        x = x * fitness
        x = x / x.sum(axis=1, keepdims=True)
    return np.bincount(x.argmax(axis=1), minlength=k)


def tournament(strategies: list[str], payoffs: tuple[float, float, float, float] = (5, 3, 1, 0),
               eps: float = 0.05, rounds: int = 200, reps: int = 5000,
               seed: int = DEFAULT_SEED, q: float | None = None, generations: int = 1000,
               mixes: int = 1000, progress: Callable[[float], None] | None = None
               ) -> dict[str, Any]:
    """Round-robin league, pairwise payoffs and the evolution of the population."""
    if not valid_payoffs(*payoffs):
        raise ValueError("payoffs must satisfy T > R > P > S and 2R > T + S")
    forgiveness = default_forgiveness(*payoffs) if q is None else q
    matrix = payoff_matrix(strategies, payoffs, eps, rounds, reps, seed, forgiveness, progress)
    k = len(strategies)
    scores = matrix.mean(axis=1)
    order = np.argsort(-scores, kind="stable")
    path = replicator(matrix, np.full(k, 1.0 / k), generations)
    # Sample the path evenly on a log scale: the early generations change fastest.
    keep = np.unique(np.concatenate((
        [0, generations],
        np.geomspace(1, generations + 1, 160).round().astype(int) - 1)))
    wins = random_starts(matrix, mixes, generations, seed)
    final = path[-1]
    return {
        "strategies": [{"id": name, **STRATEGIES[name]} for name in strategies],
        "payoffs": {"T": payoffs[0], "R": payoffs[1], "P": payoffs[2], "S": payoffs[3]},
        "eps": eps, "rounds": rounds, "reps": reps, "seed": seed,
        "q": forgiveness, "q_default": default_forgiveness(*payoffs),
        "matrix": matrix.tolist(),
        "league": [{"rank": rank + 1, "id": strategies[i], "name": STRATEGIES[strategies[i]]["name"],
                    "score": float(scores[i])} for rank, i in enumerate(order)],
        "replicator": {
            "generations": generations,
            "path": [{"generation": int(g), **{strategies[i]: float(path[g, i]) for i in range(k)}}
                     for g in keep],
            "final": [{"id": strategies[i], "name": STRATEGIES[strategies[i]]["name"],
                       "share": float(final[i])} for i in range(k)],
        },
        "random_starts": {
            "count": mixes,
            "wins": [{"id": strategies[i], "name": STRATEGIES[strategies[i]]["name"],
                      "count": int(wins[i]), "share": float(wins[i] / mixes)} for i in range(k)],
        },
    }
