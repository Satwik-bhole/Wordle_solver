"""Wordle feedback patterns and their base-3 encoding.

A feedback pattern is a length-5 sequence over {GREEN, YELLOW, GRAY}:

    GREEN  (2) — letter is in the answer at this exact position
    YELLOW (1) — letter is in the answer, but at a different position
    GRAY   (0) — letter is not in the answer (or all its copies are used up)

Each pattern is encoded as a base-3 integer in [0, 242]:

    code = Σ_{i=0..4} tile_i · 3^i        (position 0 is the least-significant digit)

so all-gray = 0 and all-green = 2·(1+3+9+27+81) = 242.  There are 3^5 = 243
possible patterns, which is why the entropy engine can histogram them with a
single ``np.bincount(..., minlength=243)``.

Repeated letters follow the true Wordle rule: greens are awarded first and
consume a copy of the letter; the remaining copies are then handed out as
yellows left-to-right; anything beyond the answer's count of that letter is
gray.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

GRAY: int = 0
YELLOW: int = 1
GREEN: int = 2

N_PATTERNS: int = 3**5  # 243

_POW3: tuple[int, ...] = (1, 3, 9, 27, 81)


def encode(tiles: Iterable[int]) -> int:
    """Encode a length-5 tile sequence as a base-3 integer (position 0 = LSB)."""
    return sum(t * p for t, p in zip(tiles, _POW3))


def decode(code: int) -> tuple[int, ...]:
    """Inverse of :func:`encode`: base-3 integer → tuple of 5 tile values."""
    return tuple((code // p) % 3 for p in _POW3)


def pattern(guess: str, answer: str) -> int:
    """Feedback pattern for ``guess`` against ``answer``, base-3 encoded.

    Two passes implement the exact Wordle duplicate-letter rule:

    1. Mark every exact-position match GREEN.  Count the answer's letters at
       the *non-green* positions — those are the copies still available to be
       claimed as yellows (greens have already consumed theirs).
    2. Left to right over the non-green guess positions: if the guessed
       letter still has a remaining copy, mark YELLOW and consume one copy;
       otherwise GRAY.
    """
    tiles = [GRAY] * 5
    remaining: Counter[str] = Counter()
    for i, (g, a) in enumerate(zip(guess, answer)):
        if g == a:
            tiles[i] = GREEN
        else:
            remaining[a] += 1
    for i, g in enumerate(guess):
        if tiles[i] != GREEN and remaining[g] > 0:
            tiles[i] = YELLOW
            remaining[g] -= 1
    return encode(tiles)


def filter_candidates(
    candidates: Iterable[str], guess: str, observed_pattern: int
) -> list[str]:
    """Keep only the words that would have produced ``observed_pattern``.

    A word w remains possible after seeing feedback f for ``guess`` iff
    pattern(guess, w) == f — this single equality captures every green,
    yellow, gray and duplicate-letter constraint at once.
    """
    return [w for w in candidates if pattern(guess, w) == observed_pattern]


def from_string(s: str) -> int:
    """Parse feedback typed as five g/y/b characters (e.g. ``'gybbg'``)."""
    mapping = {"g": GREEN, "y": YELLOW, "b": GRAY}
    s = s.strip().lower()
    if len(s) != 5 or any(c not in mapping for c in s):
        raise ValueError(f"feedback must be 5 chars of g/y/b, got {s!r}")
    return encode(mapping[c] for c in s)


def to_string(code: int) -> str:
    """Render a pattern code as five g/y/b characters."""
    rev = {GREEN: "g", YELLOW: "y", GRAY: "b"}
    return "".join(rev[t] for t in decode(code))
