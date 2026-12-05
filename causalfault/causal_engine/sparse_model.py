"""Sparse higher-order interaction model for fractional / covering-array designs.

    Y(F) = b0 + sum_i b_i F_i + sum_{i<j} b_ij F_i F_j [+ sum b_ijk F_i F_j F_k] + eps

Fitted on per-query differences from the healthy cell (removes the shared query effect).
Strong heredity is deliberately NOT enforced: the interesting interactions are
precisely those between faults whose individual effects are ~0 ("individually
tolerable"), which strong heredity would rule out a priori.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LassoCV, LinearRegression

from causalfault.causal_engine.effects import CellData
from causalfault.interventions.design import design_matrix


@dataclass
class SparseFit:
    terms: list[tuple]
    coef: np.ndarray
    selection_freq: np.ndarray | None
    method: str

    def pair_coefs(self) -> dict[tuple[int, int], float]:
        return {t: float(c) for t, c in zip(self.terms, self.coef) if len(t) == 2}


def fit_sparse(cd: CellData, order: int = 2, n_boot: int = 0, seed: int = 0,
               method: str = "lasso") -> SparseFit:
    cells = [c for c in cd.cells if len(c) > 0]
    base = cd.y(frozenset())
    X, terms = design_matrix(cells, cd.k, order)
    X, terms = X[:, 1:], terms[1:]  # drop intercept (differences from healthy)
    n_q = len(cd.query_ids)
    # one row per (cell, query): paired differences
    Xr = np.repeat(X, n_q, axis=0)
    yr = np.concatenate([cd.y(c) - base for c in cells])

    def fit(Xf, yf, rs):
        if method == "ols":
            return LinearRegression(fit_intercept=False).fit(Xf, yf).coef_
        m = LassoCV(cv=5, fit_intercept=False, random_state=rs, alphas=30, max_iter=5000)
        return m.fit(Xf, yf).coef_

    coef = fit(Xr, yr, seed)
    freq = None
    if n_boot:
        rng = np.random.default_rng(seed)
        sel = np.zeros(len(terms))
        for b in range(n_boot):
            idx = rng.integers(0, n_q, n_q)
            rows = np.concatenate([idx + c * n_q for c in range(len(cells))])
            sel += np.abs(fit(Xr[rows], yr[rows], b)) > 1e-3
        freq = sel / n_boot
    return SparseFit(terms, coef, freq, method)
