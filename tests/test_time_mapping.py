"""Module 1. Six Days and Thirteen Billion Years."""

import math

import pytest

from backend.models import time_mapping as tm


def test_gamma():
    assert tm.lorentz_gamma(13.8) == pytest.approx(8.40e11, rel=0.005)


def test_t0():
    assert tm.base_constant(13.8, 2.0) == pytest.approx(0.2190, abs=5e-5)
    assert tm.base_constant(13.8, 2.0) == pytest.approx(13.8 / 63)


def test_day_durations_and_sum():
    expected = [0.219, 0.438, 0.876, 1.752, 3.505, 7.010]
    durations = [tm.day_duration(k) for k in range(1, 7)]
    for got, want in zip(durations, expected):
        assert got == pytest.approx(want, abs=5e-4)
    assert sum(durations) == pytest.approx(13.8)
    days = tm.mapping(13.8, 2.0)["days"]
    assert days[-1]["end_gyr"] == pytest.approx(13.8)
    assert days[5]["share_of_total"] > 0.5


def test_reduces_to_published_formula_when_r_is_two():
    t0 = 13.8 / 63
    for t in (0.0, 0.5, 1.0, 2.75, 6.0):
        assert tm.divine_to_cosmic(t, 13.8, 2.0) == pytest.approx(t0 * (2 ** t - 1), rel=1e-12)
    for s in (0.001, 1.0, 9.26, 13.8):
        assert tm.cosmic_to_divine(s, 13.8, 2.0) == pytest.approx(math.log2(s / t0 + 1), rel=1e-12)


@pytest.mark.parametrize("ratio", [1.1, 1.5, 2.0, 3.3, 4.0])
@pytest.mark.parametrize("age", [13.0, 13.8, 14.5])
def test_general_ratio_sums_to_age_and_round_trips(age, ratio):
    assert sum(tm.day_duration(k, age, ratio) for k in range(1, 7)) == pytest.approx(age)
    assert tm.divine_to_cosmic(6, age, ratio) == pytest.approx(age)
    for x in (0.0, 1e-6, 0.3, 1.0, 2.5, 5.999, 6.0):
        back = tm.cosmic_to_divine(tm.divine_to_cosmic(x, age, ratio), age, ratio)
        assert back == pytest.approx(x, abs=1e-9)
    for s in (0.00038, 1.0, age - 0.0003, age):
        back = tm.divine_to_cosmic(tm.cosmic_to_divine(s, age, ratio), age, ratio)
        assert back == pytest.approx(s, rel=1e-9)


def test_one_minus_beta_uses_the_series():
    gamma = tm.lorentz_gamma(13.8)
    # The naive floating point form collapses to zero.
    assert 1 - math.sqrt(1 - 1 / gamma ** 2) == 0.0
    assert tm.one_minus_beta(gamma) == pytest.approx(7.1e-25, rel=0.01)
    # For modest speeds the two forms agree.
    assert tm.one_minus_beta(1.25) == pytest.approx(1 - 0.6)


def test_years_per_moving_second():
    c = tm.constants(13.8, 2.0)
    assert c["years_per_moving_second"] == pytest.approx(26_600, rel=0.002)
    assert c["days_per_year"] == 365.25


def test_events_are_placed_by_computation():
    placed = {e["id"]: e for e in tm.events(13.8, 2.0)["events"]}
    assert placed["earth"]["model_day"] == 6
    assert placed["earth"]["cosmic_gyr"] == pytest.approx(9.26)
    assert placed["sun"]["model_day"] == 6
    assert placed["cambrian"]["model_day"] == 6
    assert placed["homo_sapiens"]["model_day"] == 6
    assert placed["cmb"]["model_day"] == 1
    assert placed["first_stars"]["model_day"] == 1
    # Honest statuses: the Sun and the Earth do not align with their Genesis days.
    assert placed["sun"]["status"] == "does not align"
    assert placed["earth"]["status"] == "does not align"
    assert placed["cambrian"]["status"] == "does not align"
    assert placed["cmb"]["status"] == "aligns"
    assert placed["homo_sapiens"]["status"] == "aligns"
    assert placed["kpg"]["status"] == "no counterpart"


def test_every_event_has_a_source():
    for event in tm.load_events():
        assert ("years_ago" in event) != ("years_after_big_bang" in event)
        assert event["source"]["citation"]
        assert event["category"] in {"cosmic", "stellar", "planetary", "life", "human"}


def test_convert_reports_day_hours_minutes():
    result = tm.convert("divine_to_cosmic", 3.5, 13.8, 2.0)
    assert result["divine"] == {"day": 4, "hours": 12, "minutes": 0.0, "fraction_of_day": 0.5}
    back = tm.convert("cosmic_to_divine", result["cosmic_gyr"], 13.8, 2.0)
    assert back["divine_days"] == pytest.approx(3.5)
    assert tm.convert("divine_to_cosmic", 6.0)["divine"]["day"] == 6


def test_schroeder_runs_the_other_way():
    s = tm.mapping(13.8, 2.0)["schroeder"]
    assert [d["duration_gyr"] for d in s["days"]] == [8, 4, 2, 1, 0.5, 0.25]
    assert s["total_gyr"] == pytest.approx(15.75)
