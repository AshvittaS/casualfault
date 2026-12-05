"""Experimental designs over binary fault indicators.

A *cell* is a frozenset of active fault indices. All designs here return cells;
the run order is randomised separately (CONTRIBUTING: never run all (1,1) cells last).
"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np

Cell = frozenset[int]


def full_factorial(k: int) -> list[Cell]:
    return [frozenset(i for i, b in enumerate(bits) if b) for bits in product((0, 1), repeat=k)]


def pairwise_design(k: int, pairs: list[tuple[int, int]] | None = None) -> list[Cell]:
    """Every cell needed for the 2x2 contrasts of the given pairs (others held at 0)."""
    pairs = pairs if pairs is not None else list(combinations(range(k), 2))
    cells: set[Cell] = {frozenset()}
    for i, j in pairs:
        cells |= {frozenset({i}), frozenset({j}), frozenset({i, j})}
    return sorted(cells, key=lambda c: (len(c), sorted(c)))


def single_fault_design(k: int) -> list[Cell]:
    return [frozenset()] + [frozenset({i}) for i in range(k)]


def covering_array(k: int, strength: int = 2, seed: int = 0, candidates: int = 50) -> list[Cell]:
    """Greedy (AETG-style) binary covering array of the given strength.

    Every t-subset of factors sees every 0/1 combination in at least one row.
    This is the standard combinatorial-interaction-testing baseline.
    """
    rng = np.random.default_rng(seed)
    tuples = list(combinations(range(k), strength))
    uncovered = {(t, v) for t in tuples for v in product((0, 1), repeat=strength)}
    rows: list[np.ndarray] = []
    while uncovered:
        best, best_gain = None, -1
        for _ in range(candidates):
            # seed the row on one uncovered tuple so progress is guaranteed
            (t, v) = next(iter(uncovered)) if rng.random() < 0.5 else list(uncovered)[
                rng.integers(len(uncovered))]
            row = rng.integers(0, 2, k)
            for f, val in zip(t, v):
                row[f] = val
            gain = sum(1 for tt in tuples if (tt, tuple(row[list(tt)])) in uncovered)
            if gain > best_gain:
                best, best_gain = row, gain
        rows.append(best)
        uncovered -= {(tt, tuple(best[list(tt)])) for tt in tuples}
    return [frozenset(int(i) for i in np.flatnonzero(r)) for r in rows]


def randomised_order(cells: list[Cell], n_queries: int, seed: int) -> list[tuple[Cell, int]]:
    """Interleave (cell, query) executions in random order to avoid time-drift confounding."""
    rng = np.random.default_rng(seed)
    jobs = [(c, q) for c in cells for q in range(n_queries)]
    perm = rng.permutation(len(jobs))
    return [jobs[i] for i in perm]


def design_matrix(cells: list[Cell], k: int, order: int = 2) -> tuple[np.ndarray, list[tuple]]:
    """Model matrix with intercept, main effects and interactions up to `order`."""
    terms: list[tuple] = [()]
    for r in range(1, order + 1):
        terms += list(combinations(range(k), r))
    X = np.array([[1.0 if set(t) <= c else 0.0 for t in terms] for c in cells])
    return X, terms
