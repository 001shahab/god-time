"""Module 3: the fits to the patriarchs' ages."""

import pytest

from backend.models import lifespans


@pytest.fixture(scope="module")
def result():
    return lifespans.analysis()


def test_data_is_complete(result):
    people = result["people"]
    assert len(people) == 26
    ages = {p["name"]: p["age"] for p in people}
    assert ages["Adam"] == 930 and ages["Methuselah"] == 969 and ages["Moses"] == 120
    assert [p["name"] for p in people if p.get("excluded")] == ["Enoch"]
    assert all(p["reference"] for p in people)
    # Where the text gives two figures, the age must be their sum.
    for p in people:
        if "sum_of" in p:
            assert sum(p["sum_of"]) == p["age"]
    shem = next(p for p in people if p["name"] == "Shem")
    assert shem["generation"] == 0


def test_fit_a_fails(result):
    a = result["fit_a"]
    assert a["n"] == 25
    assert a["l_inf"] == pytest.approx(-1700, rel=0.03)
    assert a["l_inf"] < -1000
    assert a["r2"] == pytest.approx(0.875, abs=0.002)
    assert a["linear"]["r2"] == pytest.approx(0.870, abs=0.002)


def test_fit_b_main_result(result):
    b = result["fit_b"]
    assert b["n"] == 16
    assert b["plateau"]["mean"] == pytest.approx(912.2, abs=0.05)
    assert b["plateau"]["n"] == 9
    assert b["l_inf"] == pytest.approx(109.8, rel=0.01)
    assert b["amplitude"] == pytest.approx(481.6, rel=0.01)
    assert b["rate"] == pytest.approx(0.232, rel=0.01)
    assert b["r2"] == pytest.approx(0.924, abs=0.002)
    assert b["rmse"] == pytest.approx(39.4, rel=0.01)
    assert b["l_inf_low"] == pytest.approx(44, abs=1.0)
    assert b["l_inf_high"] == pytest.approx(176, abs=1.0)
    assert b["half_life"] == pytest.approx(3.0, abs=0.05)
    assert b["aic"] == pytest.approx(123.6, abs=0.1)


def test_fit_c_steps(result):
    c = result["fit_c"]
    assert [level["n"] for level in c["levels"]] == [1, 3, 5, 7]
    assert c["aic"] == pytest.approx(110.1, abs=0.1)
    assert c["aic"] < result["fit_b"]["aic"]
    assert c["aic_with_positions"] > c["aic"]


def test_fixed_floors(result):
    by_floor = {fit["l_inf"]: fit for fit in result["fixed"]}
    assert by_floor[120.0]["r2"] == pytest.approx(0.923, abs=0.002)
    assert by_floor[70.0]["r2"] == pytest.approx(0.917, abs=0.002)
    assert by_floor[120.0]["reference"] == "Genesis 6:3"
    assert by_floor[70.0]["reference"] == "Psalm 90:10"


def test_leave_one_out_range(result):
    loo = result["leave_one_out"]
    assert len(loo["rows"]) == 16
    assert loo["min"] == pytest.approx(98, abs=1.0)
    assert loo["max"] == pytest.approx(129, abs=1.0)


def test_band_contains_curve(result):
    for point in result["fit_b"]["curve"]:
        assert point["low"] < point["value"] < point["high"]


def test_route(client):
    body = client.get("/api/lifespans").get_json()
    assert body["fit_b"]["l_inf"] == pytest.approx(109.8, rel=0.01)
