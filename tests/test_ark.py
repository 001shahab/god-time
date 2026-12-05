"""Module 4: hydrostatics of the ark."""

import math

import numpy as np
import pytest

from backend.models import ark

CUBIT = 0.4445


@pytest.fixture(scope="module")
def report():
    return ark.stability()


def test_upright_values(report):
    assert report["kb"] == pytest.approx(7.5)
    assert report["bm"] == pytest.approx(13.9, abs=0.05)
    assert report["km"] == pytest.approx(21.4, abs=0.05)
    assert report["kg"] == pytest.approx(15.0)
    assert report["gm"] == pytest.approx(6.4, abs=0.05)
    assert report["gm_m"] == pytest.approx(2.8, abs=0.05)
    assert report["deck_edge_angle"] == pytest.approx(31.0, abs=0.05)
    assert report["stable_upright"] is True


def test_wall_sided_gz(report):
    by_angle = {row["angle"]: row for row in report["curve"]}
    assert by_angle[20.0]["wall_sided_m"] == pytest.approx(1.1, abs=0.05)
    assert by_angle[30.0]["wall_sided_m"] == pytest.approx(1.9, abs=0.05)
    assert by_angle[40.0]["wall_sided_m"] is None


def test_exact_geometry_agrees_with_wall_sided_below_deck_edge(report):
    for row in report["curve"]:
        if row["wall_sided_m"] is not None:
            assert row["gz_m"] == pytest.approx(row["wall_sided_m"], abs=1e-6)


def test_exact_geometry_departs_after_deck_edge(report):
    gm, bm = report["gm"], report["bm"]
    row = next(r for r in report["curve"] if r["angle"] == 50.0)
    assert row["gz_m"] < ark.wall_sided_gz(gm, bm, 50.0) * CUBIT - 0.1


def test_displaced_area_is_constant():
    angles = np.arange(0.0, 91.0, 5.0)
    section = ark.heeled_section(50.0, 30.0, 15.0, 15.0, angles)
    theta = np.radians(angles)
    area, _, _ = ark._clip_moments(np.full_like(angles, 50.0), np.full_like(angles, 30.0),
                                   np.sin(theta), np.cos(theta), section["level"])
    assert np.allclose(area, 750.0, rtol=1e-9)


def test_loss_of_stability_at_km(report):
    assert report["kg_limit_fraction"] == pytest.approx(0.71, abs=0.005)
    assert ark.stability(kg_fraction=0.70)["stable_upright"] is True
    assert ark.stability(kg_fraction=0.72)["stable_upright"] is False
    assert ark.stability(kg_fraction=0.72)["vanishing_angle"] is None


def test_displacement(report):
    volume = 300 * 50 * 15 * CUBIT ** 3
    assert report["displaced_volume_m3"] == pytest.approx(volume)
    assert report["displacement_tonnes"] == pytest.approx(volume * 1.025)


def test_cube_is_unstable(report):
    cube = report["cube"]
    assert cube["side"] == pytest.approx((300 * 50 * 30) ** (1 / 3))
    assert cube["gm"] == pytest.approx(-6.4, abs=0.05)
    assert cube["gm"] == pytest.approx(-cube["side"] / 12)
    assert cube["stable_upright"] is False
    # The cube turns away from upright and comes to rest on its corner, at 45 degrees.
    curve = {row["angle"]: row["cube_gz_m"] for row in report["curve"]}
    assert curve[10.0] < 0
    assert curve[45.0] == pytest.approx(0.0, abs=1e-6)


def test_symmetric_box_returns_to_zero_at_ninety(report):
    assert report["curve"][-1]["gz_m"] == pytest.approx(0.0, abs=1e-6)
    assert report["vanishing_angle"] == pytest.approx(90.0, abs=0.01)


def test_heatmap_matches_single_calculation():
    grid = ark.heatmap()
    j = grid["lb"].index(6.0)
    i = grid["bd"].index(2.0)
    breadth, depth = 300 / 6.0, (300 / 6.0) / 2.0
    single = ark.stability(300.0, breadth, depth, depth / 2, CUBIT, 0.5, 1025.0)
    assert grid["gm_m"][i][j] == pytest.approx(single["gm_m"])
    narrow = grid["gm_m"][0][0]
    assert narrow < 0 and grid["vanishing_angle"][0][0] is None
    assert len(grid["gm_m"]) == len(grid["bd"]) and len(grid["gm_m"][0]) == len(grid["lb"])


def test_routes(client):
    body = client.get("/api/ark/stability").get_json()
    assert body["gm"] == pytest.approx(6.389, abs=0.001)
    assert len(body["curve"]) == 91
    assert client.get("/api/ark/stability?T=40").status_code == 400
    assert client.get("/api/ark/stability?B=-3").status_code == 400
    assert client.get("/api/ark/heatmap").status_code == 200
    assert math.isfinite(client.get("/api/ark/stability?kg=1.2").get_json()["gm"])
