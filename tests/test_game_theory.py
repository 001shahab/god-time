"""Module 9: the repeated prisoner's dilemma with mistakes.

All expected values use seed 1, which is the default seed shown in the app.
"""

import numpy as np
import pytest

from backend.models import game_theory as gt

FOUR = ["ALLD", "GRIM", "TFT", "GTFT"]
PAYOFFS = (5, 3, 1, 0)
SEED = 1


@pytest.fixture(scope="module")
def results():
    return {eps: gt.tournament(FOUR, PAYOFFS, eps=eps, rounds=200, reps=5000, seed=SEED,
                               generations=2000)
            for eps in (0.0, 0.05, 0.10)}


def scores(result):
    return {row["id"]: row["score"] for row in result["league"]}


def test_default_forgiveness():
    assert gt.default_forgiveness(5, 3, 1, 0) == pytest.approx(1 / 3)
    assert gt.valid_payoffs(5, 3, 1, 0)
    assert not gt.valid_payoffs(5, 3, 1, 2)      # needs P > S
    assert not gt.valid_payoffs(7, 3, 1, 0)      # needs 2R > T + S


@pytest.mark.parametrize("eps, expected", [
    (0.0, {"TFT": 2.499, "GRIM": 2.499, "GTFT": 2.416, "ALLD": 1.346}),
    (0.05, {"TFT": 1.861, "GTFT": 1.823, "GRIM": 1.575, "ALLD": 1.529}),
    (0.10, {"TFT": 1.865, "GTFT": 1.800, "GRIM": 1.705, "ALLD": 1.691}),
])
def test_league_scores(results, eps, expected):
    got = scores(results[eps])
    for name, value in expected.items():
        assert got[name] == pytest.approx(value, abs=0.02), name


def test_no_noise_values_are_exact(results):
    matrix = np.array(results[0.0]["matrix"])
    # ALLD against TFT: T once, then P for 199 rounds.
    assert matrix[0, 2] == pytest.approx((5 + 199 * 1) / 200)
    assert matrix[2, 0] == pytest.approx((0 + 199 * 1) / 200)
    # Nice strategies cooperate with each other throughout.
    assert matrix[1:, 1:] == pytest.approx(3.0)
    assert matrix[0, 0] == pytest.approx(1.0)


def test_league_order_with_noise(results):
    assert [row["id"] for row in results[0.05]["league"]] == ["TFT", "GTFT", "GRIM", "ALLD"]


def test_replicator_dynamics(results):
    for eps in (0.0, 0.05, 0.10):
        final = {row["id"]: row["share"] for row in results[eps]["replicator"]["final"]}
        assert final["ALLD"] < 1e-6
        assert sum(final.values()) == pytest.approx(1.0)
    for eps in (0.05, 0.10):
        final = {row["id"]: row["share"] for row in results[eps]["replicator"]["final"]}
        assert final["GTFT"] == pytest.approx(0.99, abs=0.01)
    path = results[0.05]["replicator"]["path"]
    assert path[0]["generation"] == 0 and path[-1]["generation"] == 2000
    assert path[0]["GTFT"] == pytest.approx(0.25)


def test_random_starts(results):
    wins = results[0.05]["random_starts"]
    assert wins["count"] == 1000
    assert sum(row["count"] for row in wins["wins"]) == 1000
    by_id = {row["id"]: row["count"] for row in wins["wins"]}
    assert by_id["GTFT"] > 900
    assert by_id["ALLD"] < 50


def test_two_tit_for_tat_players_tend_to_the_average_payoff():
    rng = np.random.default_rng(SEED)
    for eps in (0.02, 0.1):
        a, b = gt.play("TFT", "TFT", PAYOFFS, eps, rounds=20_000, reps=400, rng=rng, q=1 / 3)
        assert a == pytest.approx(2.25, abs=0.02)
        assert b == pytest.approx(2.25, abs=0.02)


def test_always_cooperate_is_exploited():
    rng = np.random.default_rng(SEED)
    sucker, defector = gt.play("ALLC", "ALLD", PAYOFFS, 0.0, 200, 10, rng, 1 / 3)
    assert sucker == 0.0 and defector == 5.0


def test_win_stay_lose_shift_recovers_from_a_mistake():
    rng = np.random.default_rng(SEED)
    a, _ = gt.play("WSLS", "WSLS", PAYOFFS, 0.01, 2000, 500, rng, 1 / 3)
    assert a > 2.85                              # near R = 3, unlike tit for tat


def test_same_seed_same_result():
    a = gt.tournament(FOUR, PAYOFFS, 0.05, 50, 300, seed=7, generations=50)
    b = gt.tournament(FOUR, PAYOFFS, 0.05, 50, 300, seed=7, generations=50)
    c = gt.tournament(FOUR, PAYOFFS, 0.05, 50, 300, seed=8, generations=50)
    assert a == b
    assert a["matrix"] != c["matrix"]


def test_replicator_keeps_shares_on_the_simplex():
    matrix = np.array([[1.0, 5.0], [0.0, 3.0]])
    path = gt.replicator(matrix, np.array([0.5, 0.5]), 20)
    assert path.sum(axis=1) == pytest.approx(1.0)
    assert path[-1, 0] > 0.99                    # defection takes over a one-shot game


def test_job(run_job, client):
    result = run_job("forgiveness", {"eps": 0.05, "rounds": 100, "reps": 500, "seed": 1})
    assert [s["id"] for s in result["strategies"]] == FOUR
    assert result["q"] == pytest.approx(1 / 3)
    assert len(result["matrix"]) == 4
    six = run_job("forgiveness", {"strategies": ["ALLD", "ALLC", "GRIM", "TFT", "GTFT", "WSLS"],
                                  "rounds": 50, "reps": 200, "q": 0.5})
    assert len(six["league"]) == 6 and six["q"] == 0.5


@pytest.mark.parametrize("body", [
    {"T": 3, "R": 5},
    {"T": 7, "R": 3, "P": 1, "S": 0},
    {"strategies": ["TFT"]},
    {"strategies": ["TFT", "NICE"]},
    {"strategies": ["TFT", "TFT"]},
    {"eps": 0.9},
    {"rounds": 100000},
    {"reps": 10**7},
    {"q": 2},
])
def test_bad_job_input(client, body):
    assert client.post("/api/jobs/forgiveness", json=body).status_code == 400
