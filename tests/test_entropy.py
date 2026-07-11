"""Entropy math + engine consistency tests (tiny word lists, no cache)."""

import math

import numpy as np
import pytest

from src.entropy import EntropyEngine, best_guess_entropy, entropy_from_codes
from src.feedback import pattern


@pytest.mark.parametrize("k", [2, 4, 8, 16])
def test_uniform_split_gives_log2_k(k):
    # k equally likely patterns -> H = log2(k), regardless of bucket size
    codes = np.repeat(np.arange(k), 3)
    assert entropy_from_codes(codes) == pytest.approx(math.log2(k))


def test_single_bucket_gives_zero():
    assert entropy_from_codes(np.zeros(50, dtype=int)) == 0.0


def test_two_to_one_split():
    # p = (2/3, 1/3) -> H = log2(3) - 2/3
    assert entropy_from_codes(np.array([7, 7, 42])) == pytest.approx(
        math.log2(3) - 2 / 3
    )


@pytest.fixture(scope="module")
def tiny_engine():
    answers = ["batch", "catch", "hatch", "latch", "match", "patch", "watch"]
    allowed = sorted(answers + ["blimp", "chomp"])
    return EntropyEngine(allowed, answers, cache_dir=None)


def test_matrix_matches_reference_pattern(tiny_engine):
    e = tiny_engine
    for i, g in enumerate(e.allowed):
        for j, a in enumerate(e.answers):
            assert e.P[i, j] == pattern(g, a)


def test_engine_entropies_match_reference_formula(tiny_engine):
    e = tiny_engine
    cand = np.arange(len(e.answers))
    H = e.entropies(cand)
    for i in range(len(e.allowed)):
        assert H[i] == pytest.approx(entropy_from_codes(e.P[i, cand]))


def test_best_guess_separates_the_family(tiny_engine):
    # all answers end in 'atch', so the best guess has to probe first letters
    word, h = best_guess_entropy(list(tiny_engine.answers), tiny_engine)
    assert h == pytest.approx(
        max(
            entropy_from_codes(tiny_engine.P[i, np.arange(7)])
            for i in range(len(tiny_engine.allowed))
        )
    )
    assert word in tiny_engine.allowed


def test_small_candidate_set_returns_member():
    answers = ["batch", "catch", "hatch"]
    e = EntropyEngine(sorted(answers), answers, cache_dir=None)
    word, h = best_guess_entropy(["batch", "catch"], e)
    assert word in {"batch", "catch"}
    assert h == pytest.approx(1.0)  # 50/50 split = 1 bit
    word, h = best_guess_entropy(["hatch"], e)
    assert (word, h) == ("hatch", 0.0)
