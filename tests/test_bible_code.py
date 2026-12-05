"""Module 8: equidistant letter sequences in three texts."""

import numpy as np
import pytest

from backend.models import bible_code as bc

DEFAULT_WORDS = ["TORAH", "MOSES", "JESUS", "EDEN", "WHALE", "AHAB"]


def brute_force(text: str, word: str, skip_min: int, skip_max: int) -> int:
    """Count hits the slow and obvious way."""
    targets = {word, word[::-1]}
    count = 0
    for skip in range(skip_min, skip_max + 1):
        for start in range(len(text) - (len(word) - 1) * skip):
            found = text[start:start + (len(word) - 1) * skip + 1:skip]
            if found in targets:
                count += 1 if word == word[::-1] else (found == word) + (found == word[::-1])
    return count


def as_text(codes: np.ndarray) -> str:
    return "".join(chr(int(c) + 65) for c in codes)


def test_texts_are_clean():
    genesis = bc.text("genesis")
    moby = bc.text("moby_dick")
    assert genesis.size == 151_837
    assert moby.size == genesis.size
    assert as_text(genesis[:23]) == "INTHEBEGINNINGGODCREATE"
    assert as_text(moby[:28]) == "CHAPTERLOOMINGSCALLMEISHMAEL"
    assert genesis.max() <= 25 and moby.max() <= 25
    for name in ("genesis", "moby_dick"):
        raw = (bc.TEXT_DIR / f"{name}.txt").read_text(encoding="ascii")
        assert set(raw) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ\n")


def test_shuffle_keeps_letter_frequencies_and_follows_the_seed():
    genesis = bc.text("genesis")
    shuffled = bc.text("shuffled", 1)
    assert np.array_equal(np.bincount(genesis, minlength=26), np.bincount(shuffled, minlength=26))
    assert not np.array_equal(genesis, shuffled)
    assert np.array_equal(shuffled, bc.text("shuffled", 1))
    assert not np.array_equal(shuffled, bc.text("shuffled", 2))


@pytest.mark.parametrize("word", ["GOD", "THE", "EVE", "ADAM"])
def test_search_matches_brute_force(word):
    codes = bc.text("genesis")[:3000]
    result = bc.search_text(codes, [word], 1, 40)[0]
    assert result["observed"] == brute_force(as_text(codes), word, 1, 40)
    assert result["forward"] + result["backward"] == result["observed"]


def test_planted_words_are_found_in_both_directions():
    letters = list("Q" * 200)
    for i, ch in enumerate("MOSES"):
        letters[10 + 7 * i] = ch           # forwards, skip 7
    for i, ch in enumerate("WHALE"):
        letters[150 - 9 * i] = ch          # backwards, skip 9
    codes = bc.encode("".join(letters))
    moses, whale = bc.search_text(codes, ["MOSES", "WHALE"], 2, 20)
    assert moses["observed"] == 1 and moses["hits"] == [{"start": 10, "skip": 7}]
    assert whale["observed"] == 1 and whale["hits"] == [{"start": 150, "skip": -9}]


def test_expected_hits_formula():
    freq = np.full(26, 1 / 26)
    # Two skips, 100 letters, a word of 3 letters: starts are 96 and 94.
    assert bc.expected_hits("ABC", freq, 100, 2, 3) == pytest.approx((96 + 94) * 2 / 26**3)
    # A palindrome is counted in one direction only.
    assert bc.expected_hits("ABA", freq, 100, 2, 3) == pytest.approx((96 + 94) / 26**3)
    # No start positions are left when the skip is too large.
    assert bc.expected_hits("ABC", freq, 100, 60, 70) == 0.0


def test_observed_matches_chance_in_every_text():
    result = bc.run(DEFAULT_WORDS, 2, 500, seed=1)
    assert [t["id"] for t in result["texts"]] == ["genesis", "moby_dick", "shuffled"]
    for text in result["texts"]:
        assert text["total_observed"] == pytest.approx(text["total_expected"], rel=0.05)
        for row in text["words"]:
            assert abs(row["observed"] - row["expected"]) < 4 * row["sd"] + 1
    genesis, _, shuffled = result["texts"]
    # The shuffled text has the same letter frequencies, so the same prediction.
    assert shuffled["total_expected"] == pytest.approx(genesis["total_expected"])
    # Genesis holds no more hidden words than its own shuffled letters.
    assert genesis["total_observed"] == pytest.approx(shuffled["total_observed"], rel=0.05)


def test_run_is_reproducible():
    a = bc.run(["MOSES"], 2, 100, seed=5)
    b = bc.run(["MOSES"], 2, 100, seed=5)
    assert a == b


def test_grid_reads_the_word_down_a_column():
    result = bc.search_text(bc.text("genesis"), ["TORAH", "MOSES"], 2, 200)
    for row in result:
        for hit in (row["hits"][0], row["hits"][-1]):
            grid = bc.grid("genesis", hit["start"], hit["skip"], len(row["word"]))
            assert grid["word"] == row["word"]
            column = "".join(cell["letter"] for line in grid["rows"] for cell in line if cell["hit"])
            assert column in (row["word"], row["word"][::-1])
    with pytest.raises(ValueError):
        bc.grid("genesis", 10, -500, 5)


def test_job_and_routes(client, run_job):
    result = run_job("bible-code", {"words": "torah, moses", "skip_min": 2, "skip_max": 50})
    assert result["words"] == ["TORAH", "MOSES"]
    assert len(result["texts"]) == 3
    info = client.get("/api/bible-code/texts").get_json()
    assert info["letters"] == 151_837
    assert sum(row["genesis"] for row in info["frequencies"]) == pytest.approx(1.0)
    hit = result["texts"][0]["words"][0]["hits"][0]
    grid = client.get(f"/api/bible-code/grid?text=genesis&start={hit['start']}&skip={hit['skip']}&len=5")
    assert grid.get_json()["word"] == "TORAH"
    assert client.get("/api/bible-code/grid?text=genesis&start=5&skip=-400&len=5").status_code == 400
    assert client.get("/api/bible-code/grid?text=war_and_peace").status_code == 400


@pytest.mark.parametrize("body", [
    {"words": []},
    {"words": ["AB"]},
    {"words": ["GOD1"]},
    {"words": ["ABCDEFGHIJKLM"]},
    {"words": ["W" + chr(65 + i) + "RD" for i in range(11)]},
    {"words": ["MOSES"], "skip_min": 50, "skip_max": 10},
    {"words": ["MOSES"], "skip_max": 100000},
    {"words": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"], "skip_min": 1, "skip_max": 3000},
    {"words": 12},
])
def test_bad_job_input(client, body):
    assert client.post("/api/jobs/bible-code", json=body).status_code == 400
