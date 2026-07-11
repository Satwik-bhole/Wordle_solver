"""Word-list loading, validation, and (fallback) download.

The solver uses two lists:

    answers — the ~2,300 words that can actually be a Wordle solution
    allowed — the ~13,000 words the game accepts as guesses

Every answer must also be an allowed guess (answers ⊆ allowed).  Both lists
are normalized to lowercase length-5 alphabetic words, deduplicated, and
sorted so that word→index mappings are deterministic across runs (the
pattern-matrix cache depends on this ordering).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ANSWERS_FILE = "answers.txt"
ALLOWED_FILE = "allowed_guesses.txt"

# cfreshman's standard Wordle lists, fetched only if data/ is missing.
# The second gist holds the allowed guesses that aren't answers, so the
# full allowed list is the union of the two.
_ANSWERS_URL = (
    "https://gist.githubusercontent.com/cfreshman/"
    "a03ef2cba789d8cf00c08f767e0fad7b/raw/wordle-answers-alphabetical.txt"
)
_EXTRA_GUESSES_URL = (
    "https://gist.githubusercontent.com/cfreshman/"
    "cdcdf777450c5b5301e439061d29694c/raw/wordle-allowed-guesses.txt"
)


def _normalize(lines: list[str]) -> list[str]:
    """Lowercase, keep only 5-letter alphabetic words, dedupe, sort."""
    words = {w.strip().lower() for w in lines}
    return sorted(w for w in words if len(w) == 5 and w.isalpha())


def _fetch(url: str) -> list[str]:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read().decode("utf-8").splitlines()


def ensure_data(data_dir: Path = DATA_DIR) -> None:
    """Download the word lists into ``data_dir`` if they are not present."""
    answers_path = data_dir / ANSWERS_FILE
    allowed_path = data_dir / ALLOWED_FILE
    if answers_path.exists() and allowed_path.exists():
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    print("word lists missing — downloading standard Wordle lists ...")
    answers = _normalize(_fetch(_ANSWERS_URL))
    extra = _normalize(_fetch(_EXTRA_GUESSES_URL))
    allowed = sorted(set(answers) | set(extra))
    answers_path.write_text("\n".join(answers) + "\n")
    allowed_path.write_text("\n".join(allowed) + "\n")


def load_words(data_dir: Path = DATA_DIR) -> tuple[list[str], list[str]]:
    """Load, normalize and validate the word lists.

    Returns:
        (answers, allowed) — both sorted lists of lowercase 5-letter words.

    Raises:
        AssertionError: if a list is empty or answers ⊄ allowed.
    """
    ensure_data(data_dir)
    answers = _normalize((data_dir / ANSWERS_FILE).read_text().splitlines())
    allowed = _normalize((data_dir / ALLOWED_FILE).read_text().splitlines())
    assert answers, "answer list is empty"
    assert allowed, "allowed-guess list is empty"
    missing = set(answers) - set(allowed)
    assert not missing, f"answers not in allowed list: {sorted(missing)[:5]} ..."
    print(f"loaded {len(answers)} answers, {len(allowed)} allowed guesses")
    return answers, allowed
