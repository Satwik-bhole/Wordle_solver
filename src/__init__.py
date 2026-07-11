"""Information-theoretic Wordle solver.

Modules:
    words       — load + validate the answer / allowed-guess word lists
    feedback    — Wordle feedback patterns + base-3 encoding
    entropy     — entropy engine: pattern matrix, best-guess selection, opener
    frequency   — positional letter-frequency baseline strategy
    solver      — auto-solve a single target with a chosen strategy
    interactive — CLI assistant for playing a real game
    benchmark   — run both strategies over every answer and report metrics
"""
