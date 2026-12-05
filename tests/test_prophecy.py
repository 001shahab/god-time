"""Module 6: Bayes in odds form, decibans, independence, many passages."""

import pytest

from backend.models import prophecy


def preset(name):
    return next(p for p in prophecy.presets()["presets"] if p["id"] == name)


def test_believer_weights():
    b = preset("believer")
    assert [round(w, 1) for w in b["weights"]] == [19.5, 22.6, 16.5]
    assert b["total_decibans"] == pytest.approx(58.6, abs=0.05)


def test_sceptic_weights():
    s = preset("sceptic")
    assert [round(w, 1) for w in s["weights"]] == [4.8, 6.5, 5.6]
    assert s["total_decibans"] == pytest.approx(16.9, abs=0.05)


def test_odds_form():
    result = prophecy.bayes(0.2, [{"p_e_given_h": 0.8, "p_e_given_not_h": 0.2}])
    # prior odds 1:4, likelihood ratio 4, posterior odds 1:1
    assert result["posterior"] == pytest.approx(0.5)
    assert result["total_decibans"] == pytest.approx(6.0206, abs=1e-4)


def test_posterior_keeps_digits_near_one():
    result = prophecy.bayes(0.5, preset("believer")["passages"])
    assert result["posterior_complement"] == pytest.approx(1 / (1 + 729000), rel=1e-9)


def test_cromwell_rule():
    rows = {row["label"]: row for row in prophecy.cromwell(58.6)}
    assert rows["Exactly 0"]["posterior"] == 0.0
    assert rows["Exactly 1"]["posterior"] == 1.0
    assert 0.0 < rows["One in a trillion"]["posterior"] < 1e-5
    assert rows["Even"]["posterior"] > 0.99999
    rows = {row["label"]: row for row in prophecy.cromwell(-200.0)}
    assert rows["Exactly 1"]["posterior"] == 1.0
    assert rows["All but one in a trillion"]["posterior"] < 1e-7


def test_independence():
    result = prophecy.independence(10, 0.1, 0.0)
    assert result["k_eff"] == pytest.approx(10.0)
    assert result["naive_log10"] == pytest.approx(-10.0)
    assert result["correlated_log10"] == pytest.approx(-10.0)
    full = prophecy.independence(10, 0.1, 1.0)
    assert full["k_eff"] == pytest.approx(1.0)
    assert full["correlated_log10"] == pytest.approx(-1.0)
    half = prophecy.independence(10, 0.1, 0.5)
    assert half["k_eff"] == pytest.approx(10 / 5.5)


def test_many_passages():
    result = prophecy.many_passages(300, 0.01)
    assert result["at_least_one"] == pytest.approx(0.951, abs=0.0005)
    assert result["at_least_three"] == pytest.approx(0.578, abs=0.0005)
    assert result["expected"] == pytest.approx(3.0)
    assert sum(row["probability"] for row in result["pmf"]) == pytest.approx(1.0, abs=1e-3)


def test_routes(client):
    body = client.post("/api/prophecy/bayes", json={
        "prior": 0.5,
        "passages": [{"p_e_given_h": 0.9, "p_e_given_not_h": 0.01}],
    }).get_json()
    assert body["total_decibans"] == pytest.approx(19.54, abs=0.01)
    assert client.post("/api/prophecy/bayes", json={"prior": 0, "passages": []}).status_code == 400
    assert client.post("/api/prophecy/bayes", json={"prior": 0.5, "passages": [{}]}).status_code == 400
    assert client.post("/api/prophecy/bayes", json={"prior": 0.5, "passages": "x"}).status_code == 400
    too_many = [{"p_e_given_h": 0.9, "p_e_given_not_h": 0.1}] * 11
    assert client.post("/api/prophecy/bayes", json={"prior": 0.5, "passages": too_many}).status_code == 400
    assert client.get("/api/prophecy/passages?M=300&p=0.01").get_json()["at_least_one"] == pytest.approx(0.951, abs=0.0005)
    assert client.get("/api/prophecy/independence?k=5&p=0.1&rho=2").status_code == 400
    assert len(client.get("/api/prophecy/presets").get_json()["presets"]) == 2
    assert len(client.get("/api/prophecy/cromwell?db=20").get_json()["rows"]) == 5
