"""External-method baselines (re-implemented from their published descriptions).

These are *style* re-implementations of the closest prior work, built on the same fault
oracle so the comparison is at equal footing — not the authors' code.

* LOO responsibility  (CausalFlow / DoVer style): starting from the failing state with all
  faults F active, intervene on one component at a time and measure recovered quality
      R_i = E[Y(F \\ {i})] - E[Y(F)]
* Shapley attribution (Causal-Agent-Replay style): cooperative game over repairs,
      v(S) = E[Y(F \\ S)] - E[Y(F)]
  phi_i = Shapley value; interactions via the Shapley interaction index (Grabisch & Roubens
  1999), which averages the pair's discrete second derivative over all repair contexts.
  Exact (2^k cells) or budgeted Monte-Carlo (random permutations, cells cached).
* Locating-array screening (combinatorial interaction testing): rows of a (1,2)-locating
  array are run; rows deviating from additivity "fail"; pairs are located by covering the
  failing rows with the pairs whose (1,1) occurrences are all in failing rows.

All of them return per-pair scores and (where possible) bootstrap CIs over queries.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from math import factorial

import numpy as np
from scipy import stats

Cell = frozenset[int]
Oracle = Callable[[Cell], np.ndarray]  # active-fault cell -> per-query Y


class CachedOracle:
    def __init__(self, oracle: Oracle):
        self.oracle = oracle
        self.cache: dict[Cell, np.ndarray] = {}

    def __call__(self, cell) -> np.ndarray:
        c = frozenset(cell)
        if c not in self.cache:
            self.cache[c] = np.asarray(self.oracle(c), dtype=float)
        return self.cache[c]

    @property
    def cells(self) -> int:
        return len(self.cache)


# ---------------------------------------------------------------- LOO (CausalFlow / DoVer)
def loo_responsibility(oracle: CachedOracle, faulty: list[int]) -> dict[int, np.ndarray]:
    F = frozenset(faulty)
    yF = oracle(F)
    return {i: oracle(F - {i}) - yF for i in faulty}  # per-query responsibility


# ---------------------------------------------------------------- Shapley (CAR style)
def _v(oracle: CachedOracle, F: frozenset, S) -> np.ndarray:
    return oracle(F - frozenset(S)) - oracle(F)


def shapley_exact(oracle: CachedOracle, faulty: list[int]) -> tuple[dict, dict]:
    """Exact per-query Shapley values and Shapley interaction indices (needs 2^k cells)."""
    F = frozenset(faulty)
    n = len(faulty)
    phi = {i: 0.0 for i in faulty}
    inter = {p: 0.0 for p in combinations(sorted(faulty), 2)}
    for i in faulty:
        rest = [x for x in faulty if x != i]
        for r in range(n):
            w = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in combinations(rest, r):
                phi[i] = phi[i] + w * (_v(oracle, F, set(S) | {i}) - _v(oracle, F, S))
    for i, j in inter:
        rest = [x for x in faulty if x not in (i, j)]
        for r in range(n - 1):
            w = factorial(r) * factorial(n - r - 2) / factorial(n - 1)
            for S in combinations(rest, r):
                S = set(S)
                d2 = (_v(oracle, F, S | {i, j}) - _v(oracle, F, S | {i})
                      - _v(oracle, F, S | {j}) + _v(oracle, F, S))
                inter[(i, j)] = inter[(i, j)] + w * d2
    return phi, inter


def shapley_interaction_mc(oracle: CachedOracle, faulty: list[int], budget_cells: int,
                           seed: int = 0) -> dict:
    """Budgeted Monte-Carlo Shapley interaction index: sample contexts S (by the Shapley
    weighting: random permutation, take the prefix before the pair) until `budget_cells`
    distinct cells have been executed. Returns per-query mean d2 per pair (+ #samples)."""
    rng = np.random.default_rng(seed)
    F = frozenset(faulty)
    pairs = list(combinations(sorted(faulty), 2))
    acc = {p: [] for p in pairs}
    guard = 0
    while oracle.cells < budget_cells and guard < 100_000:
        guard += 1
        i, j = pairs[rng.integers(len(pairs))]
        rest = [x for x in faulty if x not in (i, j)]
        perm = rng.permutation(rest)
        S = set(perm[: rng.integers(0, len(rest) + 1)].tolist())
        d2 = (_v(oracle, F, S | {i, j}) - _v(oracle, F, S | {i})
              - _v(oracle, F, S | {j}) + _v(oracle, F, S))
        acc[(i, j)].append(d2)
    return {p: (np.mean(v, axis=0) if v else None) for p, v in acc.items()}


# ---------------------------------------------------------------- locating arrays (CIT)
def locating_array(k: int, seed: int = 0, max_rows: int = 200) -> list[Cell]:
    """Random (1,2)-locating array for binary factors: every pair's set of rows in which
    both faults are on is non-empty and distinct from every other pair's set, and no pair's
    set is contained in another's (so a single interacting pair is uniquely located)."""
    rng = np.random.default_rng(seed)
    pairs = list(combinations(range(k), 2))
    rows: list[np.ndarray] = []
    while len(rows) < max_rows:
        rows.append(rng.random(k) < 0.5)
        if len(rows) < 4:
            continue
        sets = {p: frozenset(r for r, row in enumerate(rows) if row[p[0]] and row[p[1]])
                for p in pairs}
        ok = all(sets[p] for p in pairs) and all(
            not (sets[a] <= sets[b]) for a in pairs for b in pairs if a != b)
        if ok:
            break
    return [frozenset(int(x) for x in np.flatnonzero(r)) for r in rows]


def locate_pairs(oracle: CachedOracle, k: int, rows: list[Cell], alpha: float = 0.05,
                 min_effect: float = 0.05) -> set:
    """Run healthy + singles + rows; a row fails if its deviation from additivity is
    significant (Holm over rows) and material. Locate pairs by greedy set cover of the
    failing rows using pairs whose both-on rows are all failing."""
    base = oracle(frozenset())
    single = {i: oracle({i}) - base for i in range(k)}
    fails, ps, devs = [], [], []
    for r in rows:
        d = oracle(r) - base - sum(single[i] for i in r)
        se = d.std(ddof=1) / np.sqrt(d.size)
        p = 2 * stats.t.sf(abs(d.mean()) / se, d.size - 1) if se > 0 else float(d.mean() != 0)
        ps.append(p)
        devs.append(d.mean())
    from causalfault.causal_engine.interaction_analyzer import holm_adjust
    adj = holm_adjust(ps)
    failing = {n for n, (pa, dv) in enumerate(zip(adj, devs)) if pa < alpha and abs(dv) >= min_effect}
    pairs = list(combinations(range(k), 2))
    both = {p: {n for n, r in enumerate(rows) if p[0] in r and p[1] in r} for p in pairs}
    cand = {p: s for p, s in both.items() if s and s <= failing}
    found, uncovered = set(), set(failing)
    while uncovered and cand:
        p = max(cand, key=lambda q: len(cand[q] & uncovered))
        if not cand[p] & uncovered:
            break
        found.add(p)
        uncovered -= cand.pop(p)
    return found


# ---------------------------------------------------------------- helpers
def bootstrap_ci(per_query: np.ndarray, alpha: float = 0.05, n_boot: int = 1000,
                 seed: int = 0) -> tuple[float, float, float]:
    """Mean, percentile-bootstrap CI and a bootstrap two-sided p for H0: mean = 0."""
    rng = np.random.default_rng(seed)
    x = np.asarray(per_query, dtype=float)
    boots = np.array([x[rng.integers(0, x.size, x.size)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(x.mean()), float(lo), float(hi), float(max(p, 1 / n_boot))


def detect_from_scores(scores: dict, alpha: float = 0.05, min_effect: float = 0.05) -> set:
    """Pairs whose per-query score has Holm-significant mean with |mean| >= min_effect."""
    from causalfault.causal_engine.interaction_analyzer import holm_adjust
    keys = [p for p, v in scores.items() if v is not None]
    if not keys:
        return set()
    stats_ = {p: bootstrap_ci(scores[p], alpha) for p in keys}
    adj = holm_adjust([stats_[p][3] for p in keys] + [1.0] * (len(scores) - len(keys)))
    return {p for p, pa in zip(keys, adj) if pa < alpha and abs(stats_[p][0]) >= min_effect}
