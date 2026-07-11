"""End-to-end solver tests on the real word lists.

The session-scoped engine builds (or loads) the cached pattern matrix in
data/ — the first ever run pays the one-time build cost, later runs are
instant.
"""

import pytest

from src.entropy import EntropyEngine
from src.solver import solve


@pytest.fixture(scope="session")
def engine():
    return EntropyEngine.load()


@pytest.mark.parametrize("target", ["crane", "zesty", "aback", "mummy", "pixel"])
def test_entropy_solves_within_six(engine, target):
    guesses, n = solve(target, "entropy", engine)
    assert 1 <= n <= 6
    assert guesses[-1] == target
    assert len(guesses) == n


def test_guesses_are_consistent_words(engine):
    guesses, n = solve("shard", "entropy", engine)
    assert n > 0
    assert all(g in engine.allowed_index for g in guesses)


def test_frequency_strategy_solves(engine):
    guesses, n = solve("crane", "frequency", engine)
    assert 1 <= n <= 10
    assert guesses[-1] == "crane"
