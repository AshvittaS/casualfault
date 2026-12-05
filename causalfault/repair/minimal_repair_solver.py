"""Layer 5 — Minimal causal repair (brute-force seed implementation).

    S* = argmin_{S subset of faulty} sum_{i in S} w_i
         s.t.  LCB_{1-alpha}( E[Y | do(R_S), c] ) >= theta

`evaluate(remaining_faults, n, rng)` must run the application in ISOLATED REPLAY
with the given faults still active and return n quality scores. Here the
synthetic SCM plays that role.

Returns ALL cost-tied minimal sets, not a single invented "root cause".
Exponential in |faulty|; replace with branch-and-bound / ILP in Phase 5.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import stats

Evaluator = Callable[[frozenset[int], int, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class RepairCandidate:
    repaired: frozenset[int]
    cost: float
    mean: float
    lcb: float
    passes: bool


@dataclass(frozen=True)
class RepairResult:
    minimal_sets: list[RepairCandidate]
    evaluated: list[RepairCandidate]
    alpha_per_test: float
    feasible: bool


def lower_confidence_bound(y: np.ndarray, alpha: float) -> float:
    y = np.asarray(y, dtype=float)
    se = y.std(ddof=1) / np.sqrt(y.size)
    return float(y.mean() - stats.t.ppf(1 - alpha, y.size - 1) * se)


def find_minimal_repair(
    faulty: Sequence[int],
    costs: dict[int, float],
    evaluate: Evaluator,
    *,
    theta: float,
    alpha: float = 0.05,
    n: int = 60,
    seed: int = 0,
) -> RepairResult:
    faulty = list(faulty)
    subsets = [frozenset(s) for r in range(len(faulty) + 1) for s in combinations(faulty, r)]
    subsets.sort(key=lambda s: (sum(costs[i] for i in s), len(s)))
    a = alpha / max(1, len(subsets))  # Bonferroni over all candidate sets
    rng = np.random.default_rng(seed)

    evaluated: list[RepairCandidate] = []
    best_cost: float | None = None
    for s in subsets:
        cost = sum(costs[i] for i in s)
        if best_cost is not None and cost > best_cost + 1e-12:
            break
        remaining = frozenset(faulty) - s
        y = evaluate(remaining, n, rng)
        lcb = lower_confidence_bound(y, a)
        cand = RepairCandidate(s, cost, float(np.mean(y)), lcb, lcb >= theta)
        evaluated.append(cand)
        if cand.passes and best_cost is None:
            best_cost = cost

    minimal = [c for c in evaluated if c.passes and best_cost is not None and abs(c.cost - best_cost) < 1e-12]
    return RepairResult(minimal, evaluated, a, bool(minimal))
