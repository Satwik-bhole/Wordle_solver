"""Interactive CLI assistant for a real Wordle game.

Each round the assistant suggests the entropy-maximizing guess.  Type the
feedback the game showed you as five characters over g/y/b:

    g = green, y = yellow, b = gray (black)

e.g. ``gybbb``.  If you played a different word than the suggestion, type
that word first; you'll then be asked for its feedback.  The candidate set
is narrowed after every guess and the remaining count (and the words
themselves, once few) is shown.
"""

from __future__ import annotations

import numpy as np

from . import feedback
from .entropy import EntropyEngine


def main() -> None:
    engine = EntropyEngine.load()
    opener, h = engine.opener()
    cand_idx = np.arange(len(engine.answers), dtype=np.int64)
    suggestion, sug_h = opener, h
    print(f"\nopening suggestion: {suggestion.upper()}  ({sug_h:.3f} bits)")

    for round_no in range(1, 11):
        guess = suggestion
        while True:
            raw = input(
                f"[{cand_idx.size} candidates] feedback for '{guess}' "
                "(g/y/b x5), a different word you played, or q: "
            ).strip().lower()
            if raw == "q":
                return
            if len(raw) == 5 and set(raw) <= {"g", "y", "b"}:
                code = feedback.from_string(raw)
                break
            if len(raw) == 5 and raw.isalpha():
                if raw in engine.allowed_index:
                    guess = raw
                else:
                    print(f"'{raw}' is not in the allowed-guess list")
                continue
            print("enter 5 chars of g/y/b, a 5-letter word, or q")

        if code == feedback.encode([feedback.GREEN] * 5):
            print(f"solved in {round_no}! answer: {guess.upper()}")
            return
        cand_idx = engine.filter_indices(cand_idx, guess, code)
        if cand_idx.size == 0:
            print("no candidates remain — some feedback was inconsistent.")
            return
        remaining = [engine.answers[j] for j in cand_idx]
        shown = ", ".join(remaining[:10]) + (" ..." if len(remaining) > 10 else "")
        print(f"{cand_idx.size} candidate(s) remain: {shown}")
        suggestion, sug_h = engine.best_guess(cand_idx)
        print(f"next suggestion: {suggestion.upper()}  ({sug_h:.3f} bits)")
    print("out of rounds (10).")


if __name__ == "__main__":
    main()
