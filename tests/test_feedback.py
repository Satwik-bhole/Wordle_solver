"""Feedback pattern tests — the duplicate-letter rule is the tricky part."""

from src.feedback import (
    GRAY,
    GREEN,
    YELLOW,
    decode,
    encode,
    filter_candidates,
    from_string,
    pattern,
    to_string,
)


def tiles(guess: str, answer: str) -> tuple[int, ...]:
    return decode(pattern(guess, answer))


def test_all_green():
    assert tiles("crane", "crane") == (GREEN,) * 5
    assert pattern("crane", "crane") == 242  # 2*(1+3+9+27+81)


def test_all_gray():
    assert tiles("fuzzy", "crane") == (GRAY,) * 5
    assert pattern("fuzzy", "crane") == 0


def test_encoding_is_base3_lsb_first():
    # yellow at position 0 -> 3^0; yellows at 2 and 4 -> 3^2 + 3^4
    assert encode((YELLOW, 0, 0, 0, 0)) == 1
    assert encode((0, 0, YELLOW, 0, YELLOW)) == 9 + 81
    assert decode(90) == (0, 0, YELLOW, 0, YELLOW)
    assert to_string(from_string("gybbg")) == "gybbg"


def test_doubled_guess_letter_answer_has_zero():
    # 'speed' has two e's, 'clash' has none: both gray, s yellow
    assert tiles("speed", "clash") == (YELLOW, GRAY, GRAY, GRAY, GRAY)


def test_doubled_guess_letter_answer_has_one():
    # 'abide' has one e, so only the first e of 'speed' goes yellow
    assert tiles("speed", "abide") == (GRAY, GRAY, YELLOW, GRAY, YELLOW)


def test_doubled_guess_letter_answer_has_two():
    # 'erase' has two e's, so both e's of 'speed' go yellow
    assert tiles("speed", "erase") == (YELLOW, GRAY, YELLOW, YELLOW, GRAY)


def test_green_consumes_before_yellow():
    # 'stale' has one e: the first free e goes yellow, the second gray
    assert tiles("steel", "stale") == (GREEN, GREEN, YELLOW, GRAY, YELLOW)


def test_green_has_priority_over_earlier_yellow():
    # the green s at position 3 takes a copy first, leaving one s for the
    # yellow at position 0 and none for position 2
    assert tiles("sassy", "class") == (YELLOW, YELLOW, GRAY, GREEN, GRAY)


def test_filter_candidates():
    candidates = ["crane", "crate", "trace", "brace", "stale"]
    observed = pattern("crane", "crate")
    kept = filter_candidates(candidates, "crane", observed)
    # the true answer must survive, and every survivor reproduces the pattern
    assert "crate" in kept
    assert all(pattern("crane", w) == observed for w in kept)
