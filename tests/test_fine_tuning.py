"""Module 5: Bayes with three hypotheses, in log space."""

import math

import pytest

from backend.models import fine_tuning as ft


def run(preset_id, wording):
    data = ft.presets()
    preset = next(p for p in data["presets"] if p["id"] == preset_id)
    return preset["results"][wording]["hypotheses"]


def test_believer():
    some = run("believer", "some")
    assert some["D"]["posterior"] == pytest.approx(0.96, abs=0.005)
    assert some["M"]["posterior"] == pytest.approx(0.04, abs=0.005)
    this = run("believer", "this")
    assert this["D"]["posterior"] > 0.99999
    assert this["D"]["complement"] == pytest.approx(2e-10, rel=0.01)


def test_sceptic_a():
    some = run("sceptic_a", "some")
    assert some["M"]["posterior"] == pytest.approx(0.99998, abs=5e-6)
    assert some["M"]["complement"] == pytest.approx(2e-5, rel=0.01)
    this = run("sceptic_a", "this")
    assert this["D"]["posterior"] == pytest.approx(0.99999, abs=5e-6)


def test_sceptic_b():
    this = run("sceptic_b", "this")
    assert this["C"]["posterior"] == pytest.approx(0.499, abs=0.001)
    assert this["M"]["posterior"] == pytest.approx(0.5, abs=0.001)
    assert this["D"]["posterior"] == pytest.approx(1e-5, rel=0.01)


def test_posteriors_sum_to_one():
    for preset in ft.presets()["presets"]:
        for wording in ft.WORDINGS:
            hyp = preset["results"][wording]["hypotheses"]
            assert sum(h["posterior"] for h in hyp.values()) == pytest.approx(1.0)
            for h in hyp.values():
                assert h["posterior"] + h["complement"] == pytest.approx(1.0)


def test_some_universe_probability_is_stable():
    # Huge N: certain. Tiny N f: equals N f. Middle: the exact formula.
    assert ft.log_p_some_universe(-10, 100) == 0.0
    assert ft.log_p_some_universe(-10, 500) == 0.0
    assert math.exp(ft.log_p_some_universe(-300, 10)) == pytest.approx(1e-290, rel=1e-9)
    assert math.exp(ft.log_p_some_universe(-10, 10)) == pytest.approx(1 - math.exp(-1), rel=1e-9)
    assert math.exp(ft.log_p_some_universe(-1, 0)) == pytest.approx(0.1)
    assert ft.log_p_some_universe(0, 0) == 0.0


def test_no_underflow_with_extreme_inputs():
    result = ft.posterior(0.5, 0.25, 0.25, -300, 0, -300, "this")
    hyp = result["hypotheses"]
    assert hyp["C"]["posterior"] == pytest.approx(0.5)
    assert hyp["D"]["posterior"] == pytest.approx(0.25)
    result = ft.posterior(0.5, 0.5, 0.0, -200, 300, -250, "some")
    assert result["hypotheses"]["M"]["posterior"] == 0.0
    assert result["hypotheses"]["C"]["log10_complement"] == pytest.approx(-50, abs=1e-6)


def test_zero_prior_stays_zero():
    result = ft.posterior(0.0, 0.5, 0.5, -10, 100, -1, "some")
    assert result["hypotheses"]["C"]["posterior"] == 0.0
    assert result["hypotheses"]["C"]["log10_posterior"] is None


def test_routes(client):
    body = client.get("/api/fine-tuning/posterior?pc=0.49&pd=0.5&pm=0.01&lf=-10&lN=100&lped=-0.30103&w=some").get_json()
    assert body["hypotheses"]["D"]["posterior"] == pytest.approx(0.96, abs=0.005)
    assert client.get("/api/fine-tuning/posterior?pc=0&pd=0&pm=0").status_code == 400
    assert client.get("/api/fine-tuning/posterior?w=other").status_code == 400
    assert client.get("/api/fine-tuning/posterior?lf=5").status_code == 400
    assert len(client.get("/api/fine-tuning/presets").get_json()["presets"]) == 3
