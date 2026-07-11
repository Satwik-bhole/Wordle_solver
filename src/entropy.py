"""Entropy engine: pattern matrix, per-guess entropy, best-guess selection.

The information theory
----------------------
Let S be the set of still-possible answers.  Playing a guess g partitions S
into buckets S_k, one per feedback pattern k (at most 3^5 = 243).  If the
true answer is uniformly distributed over S, pattern k occurs with
probability p_k = |S_k| / |S|, and the *expected information gained* by
playing g is the Shannon entropy of that distribution:

    H(g) = - Σ_k  p_k · log₂ p_k        [bits]

Seeing pattern k shrinks S by a factor of p_k, i.e. yields -log₂ p_k bits;
H(g) is the expectation of that over k.  Maximizing H(g) picks the guess
whose feedback distribution is as fine and as uniform as possible — the
biggest expected shrinkage of the candidate set.  Equivalently, since
H = log₂|S| - E[log₂|S_next|] here, it minimizes the expected log-size of
the surviving set.

Performance
-----------
All patterns are precomputed into a matrix P of shape
(n_allowed_guesses, n_answers), dtype uint8, with P[i, j] =
pattern(allowed[i], answers[j]).  The build is vectorized over answers
(numpy), done once, and cached to data/ keyed on a hash of the word lists.
Per-guess entropies for a candidate set are then a single fancy-index +
``np.bincount`` — no Python loop over words in the hot path.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .feedback import N_PATTERNS, pattern
from .words import DATA_DIR, load_words

_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.int64)
_CHUNK = 4096  # guess rows processed per bincount to bound memory


def _encode_letters(words: list[str]) -> np.ndarray:
    """Words → (n, 5) array of letter codes 0..25."""
    flat = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
    return (flat - ord("a")).reshape(len(words), 5).astype(np.int16)


def _wordlist_hash(allowed: list[str], answers: list[str]) -> str:
    """Short digest identifying the exact word lists (and their order)."""
    blob = "\n".join(allowed) + "|" + "\n".join(answers)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def build_pattern_matrix(guesses: list[str], answers: list[str]) -> np.ndarray:
    """Compute P[i, j] = pattern(guesses[i], answers[j]) as uint8.

    Vectorized over answers: for each guess the greens, the per-letter
    remaining counts, and the left-to-right yellow assignment are all
    numpy operations on (n_answers, ·) arrays; only the loops over the
    ~13k guesses and the 5 positions are in Python.
    """
    G = _encode_letters(guesses)
    A = _encode_letters(answers)
    n_ans = len(answers)
    # counts[j, c] = number of times letter c occurs in answers[j]
    counts = np.zeros((n_ans, 26), dtype=np.int16)
    np.add.at(counts, (np.arange(n_ans)[:, None], A), 1)

    P = np.empty((len(guesses), n_ans), dtype=np.uint8)
    try:
        from tqdm import trange
        rows = trange(len(guesses), desc="pattern matrix", unit="guess")
    except ImportError:
        rows = range(len(guesses))
    for i in rows:
        g = G[i]
        eq = A == g  # (n_ans, 5) greens
        rem = counts.copy()  # copies of each letter not yet consumed
        for k in range(5):
            rem[eq[:, k], g[k]] -= 1  # greens consume their copy first
        tiles = eq.astype(np.int64) * 2
        for k in range(5):  # yellows are assigned left to right
            yel = ~eq[:, k] & (rem[:, g[k]] > 0)
            tiles[yel, k] = 1
            rem[yel, g[k]] -= 1
        P[i] = tiles @ _POW3
    return P


def entropy_from_codes(codes: np.ndarray) -> float:
    """Shannon entropy (bits) of the empirical distribution of pattern codes.

    H = −Σ p_k log₂ p_k with p_k = count_k / n.  Reference implementation
    used by the tests; the engine computes the same quantity vectorized.
    """
    counts = np.bincount(np.asarray(codes, dtype=np.int64))
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


class EntropyEngine:
    """Precomputed pattern matrix + entropy-maximizing guess selection.

    Rows of ``P`` are indexed by the allowed-guess list, columns by the
    answer list.  Candidate sets are passed around as arrays of *answer*
    indices (columns).
    """

    def __init__(
        self,
        allowed: list[str],
        answers: list[str],
        cache_dir: Path | None = DATA_DIR,
    ) -> None:
        self.allowed = allowed
        self.answers = answers
        self.allowed_index = {w: i for i, w in enumerate(allowed)}
        self.answer_index = {w: j for j, w in enumerate(answers)}
        # column j of P corresponds to row answer_to_allowed[j]
        self.answer_to_allowed = np.array(
            [self.allowed_index[w] for w in answers], dtype=np.int64
        )
        self._hash = _wordlist_hash(allowed, answers)
        self._cache_dir = cache_dir
        self.P = self._load_or_build_matrix()
        self._best_cache: dict[bytes, tuple[str, float]] = {}

    @classmethod
    def load(cls, data_dir: Path = DATA_DIR) -> "EntropyEngine":
        """Build an engine from the word lists in ``data_dir``."""
        answers, allowed = load_words(data_dir)
        return cls(allowed, answers, cache_dir=data_dir)

    def _matrix_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"pattern_matrix_{self._hash}.npy"

    def _load_or_build_matrix(self) -> np.ndarray:
        path = self._matrix_path()
        if path is not None and path.exists():
            return np.load(path)
        P = build_pattern_matrix(self.allowed, self.answers)
        # spot-check the vectorized build against pattern()
        rng = np.random.default_rng(0)
        for i, j in zip(
            rng.integers(0, len(self.allowed), 100),
            rng.integers(0, len(self.answers), 100),
        ):
            assert P[i, j] == pattern(self.allowed[i], self.answers[j])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, P)
            print(f"pattern matrix cached to {path}")
        return P

    def entropies(
        self, cand_idx: np.ndarray, pool_idx: np.ndarray | None = None
    ) -> np.ndarray:
        """H(g) in bits for every guess in the pool against candidates S.

        For each pool row i, buckets P[i, cand_idx] are histogrammed with a
        single bincount (rows are offset by 243·i so one flat bincount
        covers a whole chunk), then

            H_i = log₂ n − (1/n) Σ_k c_ik · log₂ c_ik

        which is algebraically −Σ p log₂ p with p = c/n.
        """
        sub_all = self.P[:, cand_idx] if pool_idx is None else self.P[np.ix_(pool_idx, cand_idx)]
        n = cand_idx.size
        n_pool = sub_all.shape[0]
        H = np.empty(n_pool, dtype=np.float64)
        for start in range(0, n_pool, _CHUNK):
            sub = sub_all[start : start + _CHUNK].astype(np.int64)
            rows = sub.shape[0]
            offsets = np.arange(rows, dtype=np.int64)[:, None] * N_PATTERNS
            counts = np.bincount(
                (sub + offsets).ravel(), minlength=rows * N_PATTERNS
            ).reshape(rows, N_PATTERNS)
            plogp = counts * np.log2(np.maximum(counts, 1))
            H[start : start + rows] = np.log2(n) - plogp.sum(axis=1) / n
        return H

    def best_guess(self, cand_idx: np.ndarray) -> tuple[str, float]:
        """Entropy-maximizing guess (word, H in bits) for candidate set S.

        Uses the full allowed list as the guess pool.  When |S| ≤ 2 the
        optimal play is just a member of S (win now, or 50/50 then win).
        Ties are broken toward guesses that are themselves in S, so a tying
        guess can end the game outright; remaining ties go to the
        alphabetically first word.  Results are memoized per candidate set.
        """
        if cand_idx.size == 0:
            raise ValueError("candidate set is empty — inconsistent feedback?")
        if cand_idx.size <= 2:
            return self.answers[cand_idx[0]], math.log2(cand_idx.size)
        key = cand_idx.tobytes()
        cached = self._best_cache.get(key)
        if cached is not None:
            return cached
        if cand_idx.size == len(self.answers):
            best = self.opener()
        else:
            H = self.entropies(cand_idx)
            ties = np.flatnonzero(H >= H.max() - 1e-9)
            in_S = np.zeros(len(self.allowed), dtype=bool)
            in_S[self.answer_to_allowed[cand_idx]] = True
            s_ties = ties[in_S[ties]]
            row = int(s_ties[0]) if s_ties.size else int(ties[0])
            best = self.allowed[row], float(H[row])
        self._best_cache[key] = best
        return best

    def _opener_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"opener_{self._hash}.json"

    def opener(self) -> tuple[str, float]:
        """Best first guess over the full answer set, cached to JSON.

        The first move never depends on any feedback, so it is computed once
        (argmax of H over all ~13k allowed guesses vs all answers) and
        reused forever.
        """
        path = self._opener_path()
        if path is not None and path.exists():
            data = json.loads(path.read_text())
            return data["opener"], data["entropy_bits"]
        H = self.entropies(np.arange(len(self.answers), dtype=np.int64))
        row = int(np.argmax(H))
        best = self.allowed[row], float(H[row])
        if path is not None:
            path.write_text(
                json.dumps({"opener": best[0], "entropy_bits": best[1]}, indent=2)
            )
        return best

    def filter_indices(
        self, cand_idx: np.ndarray, guess: str, observed_pattern: int
    ) -> np.ndarray:
        """Answer indices in S consistent with the observed pattern for guess."""
        row = self.allowed_index[guess]
        return cand_idx[self.P[row, cand_idx] == observed_pattern]


def best_guess_entropy(
    S: list[str], engine: EntropyEngine, guess_pool: list[str] | None = None
) -> tuple[str, float]:
    """Entropy-maximizing guess for candidate answers S (word API).

    ``guess_pool`` defaults to the engine's full allowed list — with ~13k
    rows precomputed this costs nothing extra and can only find better
    splitters than S itself.  When |S| ≤ 2, returns a member of S.
    """
    cand_idx = np.array(sorted(engine.answer_index[w] for w in S), dtype=np.int64)
    if guess_pool is None:
        return engine.best_guess(cand_idx)
    if cand_idx.size <= 2:
        return engine.answers[cand_idx[0]], math.log2(cand_idx.size)
    pool_idx = np.array([engine.allowed_index[w] for w in guess_pool], dtype=np.int64)
    H = engine.entropies(cand_idx, pool_idx)
    ties = np.flatnonzero(H >= H.max() - 1e-9)
    S_set = set(S)
    s_ties = [t for t in ties if guess_pool[t] in S_set]
    t = int(s_ties[0]) if s_ties else int(ties[0])
    return guess_pool[t], float(H[t])
