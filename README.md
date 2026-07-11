## The idea in plain terms

- There are 2,309 possible answers. Before you guess, the answer could be
  any of them — you are missing log₂ 2309 ≈ 11.2 bits of information.
- A guess doesn't have to be *right* to be useful: its feedback pattern
  (one of 3⁵ = 243 colorings) sorts the remaining candidates into buckets.
  Whatever pattern comes back, only the words in that one bucket survive.
- If a pattern keeps a fraction *p* of the candidates, seeing it teaches
  you −log₂ *p* bits (halving the set = 1 bit, keeping 1/8 = 3 bits).
  Averaging over all patterns, weighted by how likely each is, gives the
  **expected information** of the guess:

  H(g) = −Σₖ pₖ · log₂ pₖ  bits, where pₖ = |bucket k| / |candidates|.

- The solver simply plays the guess with the largest H each turn — the one
  whose feedback distribution is as fine and as even as possible, i.e. the
  biggest expected shrinkage of the candidate set. Guesses are drawn from
  the full 12,953-word allowed list (a word that can't win this turn can
  still be the best probe), with ties broken toward words that are
  themselves possible answers so a tie can win outright.
- The frequency baseline instead scores each candidate by how common its
  letters are at each position and guesses the top scorer — a reasonable
  greedy heuristic, but it never asks *how the feedback will split the set*,
  which is exactly what entropy measures.

## How it's fast

`pattern(guess, answer)` is precomputed for every pair into a
12,953 × 2,309 `uint8` matrix (built vectorized over answers in ~3 s,
cached to `data/*.npy` keyed on a hash of the word lists). Feedback
patterns are encoded as base-3 integers 0–242, so per-guess entropies
reduce to one `np.bincount` over a matrix slice — no Python loop over
words. The best opening word is likewise computed once and cached
(`data/opener_*.json`); repeated solver states are memoized during the
benchmark.

## Results (all 2,309 answers, guess cap 10)

Opening guess: **soare** — 5.8852 bits.

| Metric | Entropy | Frequency |
|---|---:|---:|
| Average guesses | **3.4638** | 3.6405 |
| Median guesses | 3 | 4 |
| Max guesses | 6 | 8 |
| Solved within 6 | **100.00%** | 99.39% |

| Guesses | Entropy | Frequency |
|---|---:|---:|
| 1 | 0 | 1 |
| 2 | 45 | 145 |
| 3 | 1213 | 900 |
| 4 | 987 | 971 |
| 5 | 63 | 238 |
| 6 | 1 | 40 |
| failed (>6) | 0 | 14 |

Full details (worst-case words, runtimes) in [results.md](results.md).

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate

pytest                        # unit + end-to-end tests
python -m src.solver <word>    # watch it solve one word
python -m src.interactive     # assistant for a real game (feedback as g/y/b)
python -m src.benchmark       # both strategies over all answers → results.md
```

The first run builds the pattern-matrix cache (~3 s); everything after is
instant. If `data/` is missing, the standard word lists are downloaded
automatically.

## Project layout

```
src/words.py         word-list loading, validation, download fallback
src/feedback.py      Wordle feedback rule (exact duplicate handling) + base-3 codes
src/entropy.py       pattern matrix, entropy computation, best guess, opener cache
src/frequency.py     positional letter-frequency baseline
src/solver.py        auto-solve one target with either strategy
src/interactive.py   interactive CLI assistant
src/benchmark.py     full benchmark → results.md
tests/               pytest suite (duplicate-letter cases, entropy math, e2e solves)
data/                word lists + cached artifacts (.npy matrix, opener .json)
```

## Notes on correctness

The subtle part of Wordle is repeated letters: greens consume a copy of the
letter first, then yellows are handed out left-to-right while copies remain,
and any excess occurrences come back gray. `src/feedback.py` implements this
two-pass rule exactly, the vectorized matrix builder is spot-checked against
it at build time, and the tests cover a doubled guess letter against answers
containing zero, one, and two copies.
