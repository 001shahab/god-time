"""Module 12: Gott's delta-t argument."""

import pytest

from backend.models import doomsday


def test_bounds_at_95_per_cent():
    result = doomsday.gott(1.0, 0.95)
    assert result["low"] == pytest.approx(1 / 39)
    assert result["high"] == pytest.approx(39)
    assert result["low_factor"] * result["high_factor"] == pytest.approx(1.0)


def test_bounds_at_other_levels():
    assert doomsday.factors(0.5) == pytest.approx((1 / 3, 3))
    assert doomsday.factors(0.9) == pytest.approx((1 / 19, 19))
    assert doomsday.factors(0.99) == pytest.approx((1 / 199, 199))
    table = doomsday.gott(8.0, 0.5)["table"]
    assert [row["confidence"] for row in table] == [0.5, 0.9, 0.95, 0.99]
    with pytest.raises(ValueError):
        doomsday.factors(1.0)
    with pytest.raises(ValueError):
        doomsday.gott(0.0)


def test_gott_examples():
    wall, humans = doomsday.examples()["examples"]
    # The Berlin Wall at 8 years old, 50 per cent: between 2 2/3 and 24 more years.
    assert wall["low"] == pytest.approx(8 / 3)
    assert wall["high"] == pytest.approx(24)
    assert wall["held"] is True
    # The human species at 200,000 years, 95 per cent: about 5,100 to 7.8 million years.
    assert humans["low"] == pytest.approx(5128, abs=1)
    assert humans["high"] == pytest.approx(7.8e6)
    assert humans["held"] is None


def test_coverage_holds_for_a_random_observer():
    for c in (0.5, 0.95):
        result = doomsday.coverage(c, window=1.0, trials=200_000, seed=1)
        assert result["exact"] == pytest.approx(c)
        assert result["simulated"] == pytest.approx(c, abs=0.005)
        # The misses split evenly between "ended sooner" and "lasted longer".
        assert result["ended_sooner"] == pytest.approx((1 - c) / 2, abs=0.005)
        assert result["lasted_longer"] == pytest.approx((1 - c) / 2, abs=0.005)


def test_coverage_fails_for_an_early_observer():
    result = doomsday.coverage(0.5, window=0.2, trials=100_000, seed=1)
    assert result["exact"] == 0.0                      # always in the first quarter of the life
    assert result["simulated"] == 0.0
    assert result["lasted_longer"] == 1.0
    half = doomsday.coverage(0.95, window=0.5, trials=100_000, seed=1)
    assert half["exact"] == pytest.approx(0.95)        # (0.5 - 0.025) / 0.5
    assert half["ended_sooner"] == 0.0


def test_coverage_is_reproducible():
    a = doomsday.coverage(0.9, 1.0, 5000, seed=3)
    assert a == doomsday.coverage(0.9, 1.0, 5000, seed=3)
    assert a["simulated"] != doomsday.coverage(0.9, 1.0, 5000, seed=4)["simulated"]
    assert sum(row["observed"] for row in a["histogram"]) == 5000


def test_routes(client):
    body = client.get("/api/doomsday/gott?t_past=200000&c=0.95").get_json()
    assert body["high"] == pytest.approx(7.8e6)
    assert client.get("/api/doomsday/gott?t_past=0").status_code == 400
    assert client.get("/api/doomsday/gott?c=1").status_code == 400
    assert client.get("/api/doomsday/coverage?c=0.95").get_json()["exact"] == pytest.approx(0.95)
    assert client.get("/api/doomsday/coverage?trials=100000000").status_code == 400
    assert len(client.get("/api/doomsday/examples").get_json()["examples"]) == 2
