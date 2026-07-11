"""Benchmark both strategies over every possible answer.

For each strategy (entropy, frequency) this solves all ~2,300 answers and
reports: average / median / max guesses, % solved within 6, the full
guess-count distribution, and the 10 worst-case words.  Results are printed
and written to results.md.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

from tqdm import tqdm

from .entropy import EntropyEngine
from .solver import STRATEGIES, solve

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results.md"
FAIL_N = 11  # sort key for unsolved games (cap is 10)


def run_strategy(strategy: str, engine: EntropyEngine) -> dict[str, int]:
    """Solve every answer with ``strategy`` → {target: guesses used (-1 = fail)}."""
    results: dict[str, int] = {}
    for target in tqdm(engine.answers, desc=strategy, unit="word"):
        _guesses, n = solve(target, strategy, engine)
        results[target] = n
    return results


def summarize(results: dict[str, int]) -> dict:
    """Aggregate metrics for one strategy's results."""
    ns = [n if n > 0 else FAIL_N for n in results.values()]
    solved_within_6 = sum(1 for n in ns if n <= 6)
    dist = {k: sum(1 for n in ns if n == k) for k in range(1, 7)}
    dist["failed"] = sum(1 for n in ns if n > 6)
    worst = sorted(results.items(), key=lambda kv: (-(kv[1] if kv[1] > 0 else FAIL_N), kv[0]))[:10]
    return {
        "avg": statistics.fmean(ns),
        "median": statistics.median(ns),
        "max": max(ns),
        "pct6": 100.0 * solved_within_6 / len(ns),
        "dist": dist,
        "worst": worst,
        "n_games": len(ns),
    }


def format_report(
    opener: str,
    opener_bits: float,
    stats: dict[str, dict],
    timings: dict[str, float],
) -> str:
    """Render the full benchmark report as markdown."""
    lines = [
        "# Benchmark results",
        "",
        f"Opening guess (entropy): **{opener}** — {opener_bits:.4f} bits",
        f"Games per strategy: {stats['entropy']['n_games']} (every answer word); guess cap 10.",
        "",
        "## Summary",
        "",
        "| Metric | Entropy | Frequency |",
        "|---|---:|---:|",
    ]
    rows = [
        ("Average guesses", lambda s: f"{s['avg']:.4f}"),
        ("Median guesses", lambda s: f"{s['median']:g}"),
        ("Max guesses", lambda s: str(s["max"])),
        ("Solved within 6", lambda s: f"{s['pct6']:.2f}%"),
    ]
    for name, fmt in rows:
        lines.append(f"| {name} | {fmt(stats['entropy'])} | {fmt(stats['frequency'])} |")
    lines += [
        "",
        "## Guess distribution",
        "",
        "| Guesses | Entropy | Frequency |",
        "|---|---:|---:|",
    ]
    for k in range(1, 7):
        lines.append(
            f"| {k} | {stats['entropy']['dist'][k]} | {stats['frequency']['dist'][k]} |"
        )
    lines.append(
        f"| failed (>6) | {stats['entropy']['dist']['failed']} "
        f"| {stats['frequency']['dist']['failed']} |"
    )
    lines += ["", "## 10 worst-case words", ""]
    for strategy in STRATEGIES:
        worst = ", ".join(f"{w} ({n})" for w, n in stats[strategy]["worst"])
        lines.append(f"- **{strategy}**: {worst}")
    lines += [
        "",
        f"Benchmark runtime: entropy {timings['entropy']:.1f}s, "
        f"frequency {timings['frequency']:.1f}s.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    engine = EntropyEngine.load()
    opener, opener_bits = engine.opener()
    print(f"opener: {opener} ({opener_bits:.4f} bits)")

    stats: dict[str, dict] = {}
    timings: dict[str, float] = {}
    for strategy in STRATEGIES:
        t0 = time.perf_counter()
        results = run_strategy(strategy, engine)
        timings[strategy] = time.perf_counter() - t0
        stats[strategy] = summarize(results)

    report = format_report(opener, opener_bits, stats, timings)
    print("\n" + report)
    RESULTS_PATH.write_text(report)
    print(f"written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
