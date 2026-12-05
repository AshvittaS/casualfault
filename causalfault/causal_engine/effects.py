"""Layers 3/4 — effect estimation over a set of executed fault cells.

CellData holds, for one configuration, per-query quality scores for every executed
cell (a frozenset of active fault indices). All cells share the same query list, so
every estimator here is *paired*.

Möbius effects
--------------
For any term S (set of faults) and query q,
    beta_S(q) = sum_{T subset of S} (-1)^{|S|-|T|} Y_q(T)
is the interaction of order |S| holding all other faults at 0. For |S| = 2 this is
exactly the four-cell contrast I_ij. Only cells T ⊆ S are required, so order-3 terms
need cells up to size 3, not the full 2^k factorial.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy import stats

from causalfault.causal_engine.interaction_analyzer import (
    FourCell,
    InteractionEstimate,
    Verdict,
    apply_multiplicity,
    configuration_shift,
    estimate_interaction,
    logit_scale_check,
)

Cell = frozenset[int]


@dataclass
class CellData:
    config: str
    k: int
    fault_names: list[str]
    query_ids: list[str]
    cells: dict[Cell, np.ndarray] = field(default_factory=dict)

    def add(self, cell: Cell, y: np.ndarray) -> None:
        y = np.asarray(y, dtype=float)
        if y.size != len(self.query_ids):
            raise ValueError("cell length must match the shared query list (paired design)")
        self.cells[frozenset(cell)] = y

    def has(self, cell: Cell) -> bool:
        return frozenset(cell) in self.cells

    def y(self, cell) -> np.ndarray:
        return self.cells[frozenset(cell)]

    def mean(self, cell) -> float:
        return float(self.y(cell).mean())

    def name(self, cell) -> str:
        return "+".join(self.fault_names[i] for i in sorted(cell)) or "healthy"

    def subset_queries(self, idx: np.ndarray) -> "CellData":
        cd = CellData(self.config, self.k, self.fault_names, [self.query_ids[i] for i in idx])
        cd.cells = {c: v[idx] for c, v in self.cells.items()}
        return cd

    def to_json(self) -> dict:
        return {"config": self.config, "k": self.k, "fault_names": self.fault_names,
                "query_ids": self.query_ids,
                "cells": {",".join(map(str, sorted(c))): v.tolist() for c, v in self.cells.items()}}

    @classmethod
    def from_json(cls, d: dict) -> "CellData":
        cd = cls(d["config"], d["k"], d["fault_names"], d["query_ids"])
        for key, v in d["cells"].items():
            cell = frozenset(int(x) for x in key.split(",")) if key else frozenset()
            cd.cells[cell] = np.asarray(v, dtype=float)
        return cd


@dataclass(frozen=True)
class EffectEstimate:
    term: tuple[int, ...]
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p: float
    n: int


def _t_summary(d: np.ndarray, term, alpha: float) -> EffectEstimate:
    n = d.size
    est = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    if se == 0:
        return EffectEstimate(term, est, 0.0, est, est, 0.0 if est else 1.0, n)
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    p = float(2 * stats.t.sf(abs(est) / se, n - 1))
    return EffectEstimate(term, est, se, est - t * se, est + t * se, p, n)


def main_effects(cd: CellData, alpha: float = 0.05) -> dict[int, EffectEstimate]:
    """Single-fault effects E[Y(i)] - E[Y(0)], paired over queries."""
    base = cd.y(frozenset())
    return {i: _t_summary(cd.y({i}) - base, (i,), alpha)
            for i in range(cd.k) if cd.has({i})}


def mobius_effect(cd: CellData, term: tuple[int, ...], alpha: float = 0.05) -> EffectEstimate | None:
    s = frozenset(term)
    d = np.zeros(len(cd.query_ids))
    for r in range(len(s) + 1):
        for t in combinations(sorted(s), r):
            if not cd.has(t):
                return None
            d += (-1) ** (len(s) - r) * cd.y(t)
    return _t_summary(d, tuple(sorted(term)), alpha)


def higher_order_effects(cd: CellData, max_order: int = 3, alpha: float = 0.05,
                         method: str = "holm") -> list[dict]:
    """All estimable Möbius terms of order 2..max_order with multiplicity-adjusted p."""
    from causalfault.causal_engine.interaction_analyzer import bh_adjust, holm_adjust

    rows = []
    for r in range(2, max_order + 1):
        for term in combinations(range(cd.k), r):
            e = mobius_effect(cd, term, alpha)
            if e is not None:
                rows.append(e)
    if not rows:
        return []
    adj = (holm_adjust if method == "holm" else bh_adjust)([e.p for e in rows])
    return [{"term": [cd.fault_names[i] for i in e.term], "order": len(e.term),
             "estimate": e.estimate, "ci": [e.ci_low, e.ci_high], "p": e.p, "p_adj": pa}
            for e, pa in zip(rows, adj)]


def pair_estimates(cd: CellData, alpha: float = 0.05, min_effect: float = 0.05,
                   equivalence: float = 0.05) -> dict[tuple[int, int], InteractionEstimate]:
    out = {}
    for i, j in combinations(range(cd.k), 2):
        need = [frozenset(), frozenset({i}), frozenset({j}), frozenset({i, j})]
        if all(cd.has(c) for c in need):
            out[(i, j)] = estimate_interaction(
                FourCell(*(cd.y(c) for c in need)), paired=True, alpha=alpha,
                min_effect=min_effect, equivalence=equivalence)
    return out


@dataclass
class PairFinding:
    config: str
    pair: tuple[int, int]
    names: tuple[str, str]
    estimate: InteractionEstimate
    verdict: Verdict
    p_adj: float
    logit_consistent: bool
    main_i: float
    main_j: float

    def as_dict(self) -> dict:
        e = self.estimate
        return {"config": self.config, "pair": list(self.names), "I": e.estimate,
                "ci": [e.ci_low, e.ci_high], "p_adj": self.p_adj, "verdict": self.verdict.value,
                "logit_consistent": self.logit_consistent, "main_i": self.main_i,
                "main_j": self.main_j, "cell_means": list(e.cell_means), "n": e.n_per_cell[0]}


def analyze_pairs(cd: CellData, *, alpha: float = 0.05, min_effect: float = 0.05,
                  equivalence: float = 0.05, method: str = "holm",
                  family_size: int | None = None) -> list[PairFinding]:
    """family_size defaults to all C(k,2) pairs, so the correction does not depend on how
    many pairs happened to be tested."""
    est = pair_estimates(cd, alpha, min_effect, equivalence)
    if not est:
        return []
    fam = family_size if family_size is not None else cd.k * (cd.k - 1) // 2
    mult = apply_multiplicity(est, method=method, alpha=alpha, min_effect=min_effect,
                              equivalence=equivalence, family_size=fam)
    out = []
    for (i, j), e in est.items():
        v, pa = mult[(i, j)]
        sc = logit_scale_check(FourCell(cd.y(frozenset()), cd.y({i}), cd.y({j}), cd.y({i, j})))
        out.append(PairFinding(cd.config, (i, j), (cd.fault_names[i], cd.fault_names[j]), e, v,
                               pa, sc.same_sign, e.main_effect_i, e.main_effect_j))
    return out


def analyze_shifts(a: CellData, b: CellData, *, alpha: float = 0.05, min_effect: float = 0.05,
                   equivalence: float = 0.05) -> list[dict]:
    """ΔI_ij = I_ij(b) - I_ij(a) for every pair estimable in both configurations.

    If both configurations used the same query list, the per-query difference of contrasts
    is used (paired across configs); otherwise the independent normal approximation.
    """
    ea, eb = pair_estimates(a, alpha), pair_estimates(b, alpha)
    rows = []
    paired = a.query_ids == b.query_ids
    for key in sorted(set(ea) & set(eb)):
        i, j = key
        if paired:
            def contrast(cd):
                return (cd.y({i, j}) - cd.y({i}) - cd.y({j}) + cd.y(frozenset()))
            d = contrast(b) - contrast(a)
            s = _t_summary(d, key, alpha)
            lo, hi, delta, se, p = s.ci_low, s.ci_high, s.estimate, s.se, s.p
        else:
            sh = configuration_shift(ea[key], eb[key], alpha=alpha)
            lo, hi, delta, se = sh.ci_low, sh.ci_high, sh.delta, sh.se
            p = float(2 * stats.norm.sf(abs(delta) / se)) if se > 0 else 0.0
        rows.append({"pair": [a.fault_names[i], a.fault_names[j]], "from": a.config,
                     "to": b.config, "I_from": ea[key].estimate, "I_to": eb[key].estimate,
                     "delta": delta, "se": se, "ci": [lo, hi], "p": p, "paired": paired})
    from causalfault.causal_engine.interaction_analyzer import holm_adjust
    adj = holm_adjust([r["p"] for r in rows]) if rows else []
    for r, pa in zip(rows, adj):
        r["p_adj"] = pa
        if pa < alpha and abs(r["delta"]) >= min_effect:
            r["verdict"] = Verdict.INTERACTION_SUPPORTED.value  # shift supported
        elif r["ci"][0] >= -equivalence and r["ci"][1] <= equivalence:
            r["verdict"] = Verdict.NO_INTERACTION.value
        else:
            r["verdict"] = Verdict.INCONCLUSIVE.value
    return rows
