"""Module 11: growth curves, paper folding and common ancestors."""

import math

import numpy as np
import pytest

from backend.models import growth


def test_paper_folded_42_times_passes_the_moon():
    result = growth.folding(42)
    assert result["thickness_km"] == pytest.approx(4.4e5, rel=0.01)
    assert result["thickness_km"] == pytest.approx(0.1 * 2**42 / 1e6)
    moon = result["landmarks"][0]
    assert moon["id"] == "moon" and moon["distance_km"] == 384_400
    assert moon["folds_needed"] == 42 and moon["reached"]
    assert not growth.folding(41)["landmarks"][0]["reached"]


def test_folding_rows_double():
    rows = growth.folding(10)["rows"]
    assert rows[0]["thickness_km"] == pytest.approx(1e-7)      # 0.1 mm
    assert all(b["thickness_km"] == pytest.approx(2 * a["thickness_km"])
               for a, b in zip(rows, rows[1:]))
    sun = growth.folding(10)["landmarks"][1]
    assert sun["folds_needed"] == 51


def test_growth_curves():
    result = growth.growth_curves(doubling_time=2.0, capacity=1000.0)
    rows = result["rows"]
    assert rows[0]["exponential"] == rows[0]["logistic"] == pytest.approx(1.0)
    # Exponential doubles every doubling time.
    assert result["exponential_reaches_capacity"] == pytest.approx(2.0 * math.log2(1000.0))
    # Logistic passes half of the capacity at its midpoint and never passes the capacity.
    rate = math.log(2) / 2.0
    half = 1000.0 / (1.0 + 999.0 * math.exp(-rate * result["midpoint_time"]))
    assert half == pytest.approx(500.0)
    assert max(row["logistic"] for row in rows) < 1000.0
    assert rows[-1]["logistic"] > 990.0
    # Early on the two curves agree closely.
    assert rows[5]["logistic"] == pytest.approx(rows[5]["exponential"], rel=0.02)
    with pytest.raises(ValueError):
        growth.growth_curves(1.0, 0.5)


def test_chang_constants():
    c = growth.chang_constants()
    assert c["rho"] == pytest.approx(math.exp(-2 * (1 - c["rho"])))
    assert c["rho"] == pytest.approx(0.2032, abs=1e-4)
    assert c["u_limit"] == pytest.approx(1.77, abs=0.005)
    assert c["t_limit"] == 1.0


def slow_common_ancestors(n, rng):
    """The same model with Python sets, for checking the bit arithmetic."""
    sets = [{i} for i in range(n)]
    everyone = set(range(n))
    t_n = None
    for generation in range(1, 400):
        parents = rng.integers(0, n, size=2 * n)
        new = [set() for _ in range(n)]
        for child in range(n):
            new[parents[2 * child]] |= sets[child]
            new[parents[2 * child + 1]] |= sets[child]
        sets = new
        if t_n is None and any(s == everyone for s in sets):
            t_n = generation
        if all(s == everyone or not s for s in sets):
            return t_n, generation
    raise AssertionError("no common ancestor")


@pytest.mark.parametrize("n", [5, 64, 65, 130])
def test_bitsets_match_plain_sets(n):
    for seed in range(4):
        fast = growth.common_ancestors(n, np.random.default_rng(seed))
        slow = slow_common_ancestors(n, np.random.default_rng(seed))
        assert (fast["T"], fast["U"]) == slow


def test_common_ancestors_against_chang():
    result = growth.ancestors(2000, seed=growth.DEFAULT_ANCESTOR_SEED)
    log_n = math.log2(2000)
    assert result["T"] <= result["U"]
    # T_n is close to log2(n). U_n is a few generations above 1.77 log2(n) at this size.
    assert 0 <= result["T"] - log_n <= 3
    assert 0 <= result["U"] - result["chang_U"] <= 8
    assert result["chang_T"] == pytest.approx(log_n)
    assert result["chang_U"] == pytest.approx(1.77 * log_n, rel=0.005)
    # In the end about 80 per cent are ancestors of everyone and 20 per cent of no one.
    last = result["history"][-1]
    assert last["some"] == 0.0
    assert last["none"] == pytest.approx(0.203, abs=0.03)
    assert last["all"] + last["none"] == pytest.approx(1.0)
    assert [row["n"] for row in result["sweep"]] == [100, 200, 500, 1000, 2000]


def test_ancestors_are_reproducible():
    a = growth.ancestors(300, seed=4)
    assert a == growth.ancestors(300, seed=4)
    assert a["history"] != growth.ancestors(300, seed=5)["history"]


def test_routes(client, run_job):
    assert client.get("/api/growth/folding?k=42").get_json()["landmarks"][0]["reached"] is True
    assert client.get("/api/growth/folding?k=99").status_code == 400
    assert client.get("/api/growth/curves?td=2&K=1000").get_json()["capacity"] == 1000
    assert client.get("/api/growth/curves?td=0").status_code == 400
    result = run_job("ancestors", {"n": 200, "seed": 2})
    assert result["n"] == 200 and result["T"] >= 6
    assert client.post("/api/jobs/ancestors", json={"n": 10**6}).status_code == 400
