"""Layer 5 — repair strategies (candidate contribution C3) and RQ3 baselines.

Every strategy returns a *verified* repair (LCB_{1-a}(E[Y | do(R_S)]) >= theta in isolated
replay) or reports failure. Strategies differ in how they propose candidates and how many
replay verifications they spend.

* fix_all           — repair every faulty component.
* greedy_individual — repair in order of individual (single-fault) damage until verified.
* additive_model    — cheapest set predicted to pass by a main-effects-only model, verify,
                      fall back to the next cheapest prediction.
* interaction_aware — same, but the predictor includes estimated pairwise (and higher)
                      interactions; returns ALL cost-tied verified sets.
* exhaustive        — brute-force LCB solver (minimal_repair_solver), the optimum reference.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from causalfault.repair.minimal_repair_solver import lower_confidence_bound

Evaluate = Callable[[frozenset[int]], np.ndarray]  # remaining faults -> per-query Y (replay)


@dataclass
class EffectModel:
    """Predicted E[Y | remaining faults R] = b0 + sum_i main[i] + sum_{S ⊆ R, |S|>=2} inter[S]."""

    b0: float
    main: dict[int, float]
    inter: dict[frozenset[int], float] = field(default_factory=dict)

    def predict(self, remaining: frozenset[int], use_interactions: bool = True) -> float:
        y = self.b0 + sum(self.main.get(i, 0.0) for i in remaining)
        if use_interactions:
            y += sum(v for s, v in self.inter.items() if s <= remaining)
        return y


@dataclass
class RepairOutcome:
    strategy: str
    repaired: list[frozenset[int]]           # verified set(s); several if cost-tied
    cost: float
    verified_mean: float
    verified_lcb: float
    verifications: int
    success: bool
    trail: list[dict] = field(default_factory=list)


class _Verifier:
    def __init__(self, faulty, evaluate, theta, alpha, n_tests):
        self.faulty = frozenset(faulty)
        self.evaluate, self.theta = evaluate, theta
        self.a = alpha / max(1, n_tests)  # Bonferroni over the max number of verifications
        self.count = 0
        self.trail: list[dict] = []
        self._memo: dict[frozenset, tuple[float, float]] = {}

    def __call__(self, repair: frozenset[int]) -> tuple[bool, float, float]:
        if repair not in self._memo:
            y = self.evaluate(self.faulty - repair)
            self.count += 1
            self._memo[repair] = (float(np.mean(y)), lower_confidence_bound(y, self.a))
            self.trail.append({"repair": sorted(repair), "mean": self._memo[repair][0],
                               "lcb": self._memo[repair][1]})
        m, lcb = self._memo[repair]
        return lcb >= self.theta, m, lcb


def _cost(s, costs):
    return float(sum(costs[i] for i in s))


def _subsets(faulty):
    return [frozenset(s) for r in range(len(faulty) + 1) for s in combinations(faulty, r)]


def fix_all(faulty, costs, evaluate, *, theta, alpha=0.05) -> RepairOutcome:
    v = _Verifier(faulty, evaluate, theta, alpha, 1)
    s = frozenset(faulty)
    ok, m, lcb = v(s)
    return RepairOutcome("fix_all", [s] if ok else [], _cost(s, costs), m, lcb, v.count, ok,
                         v.trail)


def greedy_individual(faulty, costs, evaluate, main: dict[int, float], *, theta,
                      alpha=0.05) -> RepairOutcome:
    order = sorted(faulty, key=lambda i: main.get(i, 0.0))  # most damaging first
    v = _Verifier(faulty, evaluate, theta, alpha, len(order) + 1)
    s: frozenset[int] = frozenset()
    ok, m, lcb = v(s)
    for i in order:
        if ok:
            break
        s = s | {i}
        ok, m, lcb = v(s)
    return RepairOutcome("greedy_individual", [s] if ok else [], _cost(s, costs), m, lcb,
                         v.count, ok, v.trail)


def model_guided(faulty, costs, evaluate, model: EffectModel, *, theta, alpha=0.05,
                 use_interactions=True, margin: float = 0.0, max_verifications: int = 64,
                 all_ties: bool = True) -> RepairOutcome:
    """Verify candidate sets in order of (cost, -predicted quality), skipping those the model
    predicts to fall below theta - margin. Stops at the first cost level with a verified pass
    and (if all_ties) verifies every predicted-feasible set at that cost."""
    faulty = list(faulty)
    cands = _subsets(faulty)
    name = "interaction_aware" if use_interactions else "additive_model"
    pred = {s: model.predict(frozenset(faulty) - s, use_interactions) for s in cands}
    plausible = [s for s in cands if pred[s] >= theta - margin]
    plausible.sort(key=lambda s: (_cost(s, costs), -pred[s]))
    v = _Verifier(faulty, evaluate, theta, alpha, min(len(plausible), max_verifications) or 1)
    found: list[tuple] = []
    best_cost = None
    for s in plausible:
        c = _cost(s, costs)
        if best_cost is not None and (c > best_cost + 1e-12 or not all_ties):
            break
        if v.count >= max_verifications:
            break
        ok, m, lcb = v(s)
        if ok:
            best_cost = c
            found.append((s, m, lcb))
    if not found:  # model was wrong everywhere: fall back to fixing everything
        s = frozenset(faulty)
        ok, m, lcb = v(s)
        return RepairOutcome(name, [s] if ok else [], _cost(s, costs), m, lcb, v.count, ok,
                             v.trail)
    s, m, lcb = found[0]
    return RepairOutcome(name, [f[0] for f in found], best_cost, m, lcb, v.count, True, v.trail)


def exhaustive(faulty, costs, evaluate, *, theta, alpha=0.05) -> RepairOutcome:
    faulty = list(faulty)
    cands = sorted(_subsets(faulty), key=lambda s: (_cost(s, costs), len(s)))
    v = _Verifier(faulty, evaluate, theta, alpha, len(cands))
    found, best = [], None
    for s in cands:
        c = _cost(s, costs)
        if best is not None and c > best + 1e-12:
            break
        ok, m, lcb = v(s)
        if ok:
            best = c
            found.append((s, m, lcb))
    if not found:
        return RepairOutcome("exhaustive", [], float("nan"), float("nan"), float("nan"),
                             v.count, False, v.trail)
    return RepairOutcome("exhaustive", [f[0] for f in found], best, found[0][1], found[0][2],
                         v.count, True, v.trail)


def model_from_celldata(cd, faulty: Sequence[int], max_order: int = 2) -> EffectModel:
    """Build an EffectModel from executed cells (Möbius terms that are estimable)."""
    from causalfault.causal_engine.effects import mobius_effect

    b0 = cd.mean(frozenset())
    main = {i: cd.mean({i}) - b0 for i in faulty if cd.has({i})}
    inter = {}
    for r in range(2, max_order + 1):
        for t in combinations(sorted(faulty), r):
            e = mobius_effect(cd, t)
            if e is not None:
                inter[frozenset(t)] = e.estimate
    return EffectModel(b0, main, inter)
