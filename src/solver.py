"""Auto-solve a single Wordle target with a chosen strategy.

Each turn: pick a guess (entropy or frequency strategy), generate the true
feedback pattern automatically, filter the candidate set to the words
consistent with that feedback, repeat.  Filtering uses the precomputed
pattern matrix, so a full solve is a handful of numpy index operations.
"""

from __future__ import annotations

import sys

import numpy as np

from .entropy import EntropyEngine
from .frequency import best_guess_frequency

MAX_GUESSES = 10

STRATEGIES = ("entropy", "frequency")


def solve(
    target: str,
    strategy: str = "entropy",
    engine: EntropyEngine | None = None,
    max_guesses: int = MAX_GUESSES,
) -> tuple[list[str], int]:
    """Solve for ``target``, returning (guesses played, n).

    n is the number of guesses used when solved, or -1 if the cap of
    ``max_guesses`` was reached (never observed for either strategy in
    practice; the cap is a safety net).

    The candidate set S always starts as the full answer list; after each
    guess g with feedback f, S ← {w ∈ S : pattern(g, w) = f}.  Both
    strategies therefore only ever differ in *which* guess they pick.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if engine is None:
        engine = EntropyEngine.load()
    target = target.strip().lower()
    if target not in engine.answer_index:
        raise ValueError(f"{target!r} is not in the answer list")

    target_col = engine.answer_index[target]
    cand_idx = np.arange(len(engine.answers), dtype=np.int64)
    guesses: list[str] = []
    for _ in range(max_guesses):
        if strategy == "entropy":
            guess, _h = engine.best_guess(cand_idx)
        else:
            guess = best_guess_frequency([engine.answers[j] for j in cand_idx])
        guesses.append(guess)
        if guess == target:
            return guesses, len(guesses)
        observed = int(engine.P[engine.allowed_index[guess], target_col])
        cand_idx = engine.filter_indices(cand_idx, guess, observed)
    return guesses, -1


def main() -> None:
    """CLI: ``python -m src.solver <target> [entropy|frequency]``."""
    if len(sys.argv) < 2:
        print("usage: python -m src.solver <target> [entropy|frequency]")
        raise SystemExit(1)
    target = sys.argv[1]
    strategy = sys.argv[2] if len(sys.argv) > 2 else "entropy"
    guesses, n = solve(target, strategy)
    status = f"solved in {n}" if n > 0 else "FAILED"
    print(f"{target} [{strategy}]: {' -> '.join(guesses)}  ({status})")


if __name__ == "__main__":
    main()
