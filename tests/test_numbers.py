"""Module 7: number properties, the census, birthdays and Littlewood's law."""

import pytest

from backend.models import numbers


def held(n):
    return {row["id"]: row["detail"] for row in numbers.properties(n)["properties"] if row["holds"]}


def test_153():
    props = held(153)
    assert set(props) == {"triangular", "digit_cubes", "factorial_sum"}
    assert "17th triangular" in props["triangular"]
    assert props["digit_cubes"] == "1³ + 5³ + 3³ = 153"
    assert props["factorial_sum"] == "1! + 2! + 3! + 4! + 5! = 153"


def test_666():
    props = held(666)
    assert "36th triangular" in props["triangular"]
    assert {"palindrome", "repdigit", "prime_squares"} <= set(props)
    assert "first 7 primes" in props["prime_squares"]
    assert 2**2 + 3**2 + 5**2 + 7**2 + 11**2 + 13**2 + 17**2 == 666


@pytest.mark.parametrize("n, prop", [
    (7, "prime"), (144, "square"), (27, "cube"), (28, "perfect"), (8128, "perfect"),
    (121, "palindrome"), (144, "fibonacci"), (720, "factorial"), (1024, "power_of_two"),
    (370, "digit_cubes"), (407, "digit_cubes"), (55, "pyramidal"), (33, "factorial_sum"),
    (1, "square"), (1, "triangular"), (999983, "prime"), (1_000_000, "square"),
])
def test_known_members(n, prop):
    assert prop in held(n)


@pytest.mark.parametrize("n, prop", [
    (1, "prime"), (9, "prime"), (7, "palindrome"), (12, "perfect"), (4, "fibonacci"),
    (154, "digit_cubes"), (10, "repdigit"),
])
def test_known_non_members(n, prop):
    assert prop not in held(n)


def test_counts_of_classic_sets():
    by_id = {row["id"]: row["count"] for row in numbers.census(1000)["per_property"]}
    assert by_id["prime"] == 168
    assert by_id["square"] == 31
    assert by_id["cube"] == 10
    assert by_id["triangular"] == 44
    assert by_id["perfect"] == 3
    assert by_id["palindrome"] == 99          # 9 with two digits, 90 with three
    assert by_id["digit_cubes"] == 5          # 1, 153, 370, 371, 407


def test_census_is_consistent():
    c = numbers.census(1000)
    brute = sum(1 for n in range(1, 1001) if numbers.properties(n)["count"] > 0)
    assert c["with_any"] == brute
    assert sum(row["numbers"] for row in c["by_count"]) == 1000
    assert 0.25 < c["share"] < 0.45
    assert c["with_any_besides_prime"] < c["with_any"]


def test_birthday_23():
    result = numbers.birthday(23, trials=50_000, seed=1)
    assert result["exact"] == pytest.approx(0.507, abs=0.0005)
    assert result["simulated"] == pytest.approx(result["exact"], abs=0.01)
    assert result["pairs"] == 253
    assert numbers.birthday_exact(366) == 1.0
    assert numbers.birthday_exact(1) == 0.0


def test_birthday_is_reproducible():
    a = numbers.birthday(30, trials=5_000, seed=7)["simulated"]
    b = numbers.birthday(30, trials=5_000, seed=7)["simulated"]
    c = numbers.birthday(30, trials=5_000, seed=8)["simulated"]
    assert a == b
    assert a != c


def test_littlewood():
    law = numbers.littlewood()
    assert law["events_per_day"] == 28_800
    assert law["days_per_miracle"] == pytest.approx(34.7, abs=0.05)


def test_large_numbers():
    result = numbers.large_numbers(-6, 9)
    assert result["expected"] == pytest.approx(1000.0)
    assert result["at_least_one"] == pytest.approx(1.0)
    assert numbers.large_numbers(-6, 6)["at_least_one"] == pytest.approx(0.632, abs=0.001)


def test_routes(client):
    assert client.get("/api/numbers/properties?n=153").get_json()["count"] == 3
    assert client.get("/api/numbers/properties?n=0").status_code == 400
    assert client.get("/api/numbers/properties?n=1.5").status_code == 400
    assert client.get("/api/numbers/properties?n=2000000").status_code == 400
    assert client.get("/api/numbers/census?limit=1000").get_json()["limit"] == 1000
    body = client.get("/api/numbers/birthday?n=23&trials=2000&seed=3").get_json()
    assert body["exact"] == pytest.approx(0.507, abs=0.0005)
    assert client.get("/api/numbers/birthday?trials=99999999").status_code == 400
    assert client.get("/api/numbers/littlewood").status_code == 200
    assert client.get("/api/numbers/large-numbers").status_code == 200
