"""Module 2: twin paradox and GPS clock offsets."""

import math

import pytest

from backend.models import relativity


def test_gamma_values():
    assert relativity.gamma(0.6) == pytest.approx(1.25)
    assert relativity.gamma(0.8) == pytest.approx(5.0 / 3.0)
    assert relativity.gamma(0.0) == 1.0


def test_gamma_rejects_light_speed():
    with pytest.raises(ValueError):
        relativity.gamma(1.0)


def test_twin_ages():
    result = relativity.twin(0.8, 10.0)
    assert result["traveller_years"] == pytest.approx(6.0)
    assert result["difference_years"] == pytest.approx(4.0)
    assert result["turn_distance_light_years"] == pytest.approx(4.0)
    assert len(result["diagram"]["home_ticks"]) == 10
    assert len(result["diagram"]["traveller_ticks"]) == 6


def test_twin_near_light_speed():
    result = relativity.twin(0.999999, 1000.0)
    assert result["gamma"] == pytest.approx(707.107, rel=1e-4)
    assert math.isfinite(result["traveller_years"])


def test_gps_matches_ashby():
    gps = relativity.gps()
    assert gps["net_fraction"] == pytest.approx(4.4647e-10, rel=1e-3)
    assert gps["net_us_per_day"] == pytest.approx(38.6, abs=0.1)
    assert gps["gravity_us_per_day"] == pytest.approx(45.9, abs=0.2)
    assert gps["speed_us_per_day"] == pytest.approx(7.2, abs=0.1)
    assert 10.0 < gps["position_error_km_per_day"] < 13.0


def test_thousand_years_as_one_day():
    verse = relativity.thousand_years_as_one_day()
    assert verse["gamma"] == pytest.approx(365_250.0)
    assert verse["one_minus_beta"] == pytest.approx(3.748e-12, rel=1e-3)
    assert verse["beta_nines"] == 11


def test_routes(client):
    twin = client.get("/api/relativity/twin?v=0.6&T=10").get_json()
    assert twin["gamma"] == pytest.approx(1.25)
    assert client.get("/api/relativity/twin?v=1").status_code == 400
    assert client.get("/api/relativity/twin?T=-1").status_code == 400
    assert client.get("/api/relativity/gps").status_code == 200
    assert client.get("/api/relativity/verse").get_json()["gamma"] == pytest.approx(365_250.0)
    assert len(client.get("/api/relativity/gamma-curve").get_json()["points"]) == 201
