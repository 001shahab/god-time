"""API level checks: routing, validation, jobs and the SPA fallback."""

import pytest


def test_health(client):
    assert client.get("/api/health").get_json() == {"status": "ok"}


def test_spa_fallback_serves_index_for_deep_links(client):
    for path in ("/", "/models/forgiveness", "/about"):
        response = client.get(path)
        assert response.status_code == 200
        assert b"<title>test</title>" in response.data
    asset = client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "immutable" in asset.headers["Cache-Control"]


def test_unknown_api_route_is_json_404(client):
    response = client.get("/api/nope")
    assert response.status_code == 404
    assert "error" in response.get_json()


def test_time_routes(client):
    constants = client.get("/api/time/constants").get_json()
    assert constants["gamma"] == pytest.approx(8.40e11, rel=0.005)
    mapping = client.get("/api/time/mapping?A=13.8&r=2").get_json()
    assert len(mapping["days"]) == 6
    assert len(client.get("/api/time/curve").get_json()["boundaries"]) == 7
    assert len(client.get("/api/time/events").get_json()["events"]) >= 8
    converted = client.post("/api/time/convert", json={"divine_days": 6}).get_json()
    assert converted["cosmic_gyr"] == pytest.approx(13.8)
    back = client.post("/api/time/convert", json={"cosmic_gyr": 13.8}).get_json()
    assert back["divine_days"] == pytest.approx(6.0)


@pytest.mark.parametrize("url", [
    "/api/time/mapping?A=99",
    "/api/time/mapping?r=1",
    "/api/time/mapping?r=abc",
    "/api/time/curve?A=nan",
])
def test_time_routes_reject_bad_input(client, url):
    response = client.get(url)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_convert_rejects_bad_bodies(client):
    assert client.post("/api/time/convert", json={}).status_code == 400
    assert client.post("/api/time/convert", json={"divine_days": 7}).status_code == 400
    assert client.post("/api/time/convert",
                       json={"divine_days": 1, "cosmic_gyr": 1}).status_code == 400
    assert client.post("/api/time/convert", data="x").status_code == 400


def test_unknown_job(client):
    assert client.post("/api/jobs/nope", json={}).status_code == 404
    assert client.get("/api/jobs/doesnotexist").status_code == 404
