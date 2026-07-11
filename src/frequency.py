"""Positional letter-frequency baseline (mirrors the reference approach).

Score of a word w against candidate set S:

    score(w) = Σ_{i=0..4}  freq_i[w_i]

where freq_i[c] counts how many words in S have letter c at position i.
The guess is always chosen from S itself.  This is a greedy heuristic: it
favors words made of common letters in common positions but, unlike the
entropy method, does not consider how the feedback partitions S.
"""

from __future__ import annotations

from collections import Counter


def best_guess_frequency(S: list[str]) -> str:
    """Highest positional-frequency word in S (ties → alphabetical)."""
    if not S:
        raise ValueError("candidate set is empty")
    freq: list[Counter[str]] = [Counter() for _ in range(5)]
    for w in S:
        for i, c in enumerate(w):
            freq[i][c] += 1

    def score(w: str) -> int:
        return sum(freq[i][c] for i, c in enumerate(w))

    return max(sorted(S), key=score)
