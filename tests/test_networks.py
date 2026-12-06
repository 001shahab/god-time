"""Module 10: the talents, the Matthew effect, the lost sheep and the widow's mite."""

import numpy as np
import pytest

from backend.models import networks as nw


@pytest.fixture(scope="module")
def big():
    return nw.network(100_000, 1, seed=nw.DEFAULT_NETWORK_SEED)


def test_talents_double_as_in_the_parable():
    # A rate of 100 per cent for one period doubles the money, as in Matthew 25:16-17.
    result = nw.talents(1.0, 1)
    after = result["stages"][1]
    assert (after["five"], after["two"], after["one"]) == (10.0, 4.0, 1.0)
    reckoning = result["stages"][2]
    assert (reckoning["five"], reckoning["two"], reckoning["one"]) == (11.0, 4.0, 0.0)
    assert result["parable"] == {"factor": 2.0, "five": 10.0, "two": 4.0, "one": 1.0}


def test_talents_compound_growth():
    result = nw.talents(0.1, 8)
    assert result["factor"] == pytest.approx(1.1 ** 8)
    assert result["doubling_periods"] == pytest.approx(7.2725, abs=1e-3)
    assert (1 + result["rate_to_double"]) ** 8 == pytest.approx(2.0)
    assert len(result["rows"]) == 9
    assert result["rows"][-1]["five"] == pytest.approx(5 * 1.1 ** 8)
    assert result["rows"][-1]["one_buried"] == 1.0
    assert nw.talents(0.0, 5)["doubling_periods"] is None


def test_share_of_nodes_with_one_link(big):
    # Theory: 2/3. The default seed is 1.
    assert 0.665 <= big["min_degree_share"] <= 0.668
    assert big["min_degree_theory"] == pytest.approx(2 / 3)


def test_network_counts(big):
    assert big["links"] == 99_999
    assert big["mean_degree"] == pytest.approx(2.0, abs=1e-3)
    assert sum(row["nodes"] for row in big["distribution"]) == 100_000
    assert sum(row["k"] * row["nodes"] for row in big["distribution"]) == 2 * big["links"]


def test_degree_distribution_follows_theory(big):
    by_k = {row["k"]: row for row in big["distribution"]}
    for k in (1, 2, 3, 4, 5):
        assert by_k[k]["theory"] == pytest.approx(4 / (k * (k + 1) * (k + 2)))
        assert by_k[k]["share"] == pytest.approx(by_k[k]["theory"], rel=0.05)


def test_power_law_and_inequality(big):
    fit = big["fit"]
    assert fit["k_min"] == 10
    assert 2.6 < fit["alpha"] < 3.2                 # theory: 3 for large degrees
    assert fit["standard_error"] < 0.1
    assert 0.40 < big["gini"] < 0.44
    assert big["top_percent_share"] > 0.10          # 1 per cent of nodes, over 10 per cent of link ends
    assert big["earliest_percent_share"] > 0.08     # the first to arrive do best
    assert big["max_degree"] > 200


@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_every_newcomer_brings_m_links(m):
    degrees = nw.preferential_attachment(5000, m, seed=3)
    assert degrees.size == 5000
    assert degrees.sum() == 2 * m * (5000 - m)
    assert degrees[m + 1:].min() >= m
    assert (degrees == m).mean() == pytest.approx(2 / (m + 2), abs=0.03)


def test_network_is_reproducible():
    a = nw.preferential_attachment(3000, 2, seed=11)
    assert np.array_equal(a, nw.preferential_attachment(3000, 2, seed=11))
    assert not np.array_equal(a, nw.preferential_attachment(3000, 2, seed=12))


def test_gini():
    assert nw.gini(np.array([3, 3, 3, 3])) == pytest.approx(0.0)
    assert nw.gini(np.array([0, 0, 0, 10])) == pytest.approx(0.75)


def test_sheep_and_mite():
    flock = nw.sheep()
    assert flock["lost_share"] == 0.01 and flock["safe"] == 99
    gift = nw.mite()
    assert gift["widow"]["share"] == 1.0            # all that she had
    assert gift["widow"]["left"] == 0.0
    assert gift["rich"]["share"] == pytest.approx(0.01)
    assert gift["absolute_ratio"] == 500.0
    assert gift["relative_ratio"] == pytest.approx(100.0)
    assert gift["rich_gift_to_match"] == 100_000.0


def test_routes(client, run_job):
    assert client.get("/api/parables/talents?rate=1&periods=1").get_json()["factor"] == 2.0
    assert client.get("/api/parables/talents?rate=3").status_code == 400
    assert client.get("/api/parables/sheep").get_json()["lost_share"] == 0.01
    assert client.get("/api/parables/sheep?flock=10&lost=11").status_code == 400
    assert client.get("/api/parables/mite?gift=10&wealth=5").status_code == 400
    assert client.get("/api/parables/mite").get_json()["widow"]["share"] == 1.0
    result = run_job("network", {"nodes": 2000, "m": 2, "seed": 5})
    assert result["nodes"] == 2000 and result["links"] == 2 * (2000 - 2)
    assert client.post("/api/jobs/network", json={"nodes": 10**7}).status_code == 400
    assert client.post("/api/jobs/network", json={"m": 9}).status_code == 400
