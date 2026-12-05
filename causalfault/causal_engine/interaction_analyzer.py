"""Layers 3/4 — pairwise fault interaction contrast and configuration shift.

    I_ij(c) = E[Y(1,1,c)] - E[Y(1,0,c)] - E[Y(0,1,c)] + E[Y(0,0,c)]
    dI_ij   = I_ij(C2) - I_ij(C1)

Y is a quality score (higher = better). I < 0 means the faults compound.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy import stats


class Verdict(str, Enum):
    INTERACTION_SUPPORTED = "interaction_supported"  # CI excludes 0 and |I| >= min_effect
    NO_INTERACTION = "no_interaction"                # CI entirely within +/- equivalence margin
    INCONCLUSIVE = "inconclusive"                    # abstain


@dataclass(frozen=True)
class FourCell:
    """Per-run quality scores for each cell of a 2x2 fault design."""

    y00: np.ndarray  # healthy
    y10: np.ndarray  # fault i only
    y01: np.ndarray  # fault j only
    y11: np.ndarray  # both faults

    def __post_init__(self) -> None:
        for name in ("y00", "y10", "y01", "y11"):
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.ndim != 1 or arr.size < 2:
                raise ValueError(f"{name} must be 1-D with >= 2 samples")
            object.__setattr__(self, name, arr)


@dataclass(frozen=True)
class InteractionEstimate:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    alpha: float
    n_per_cell: tuple[int, int, int, int]
    paired: bool
    verdict: Verdict
    cell_means: tuple[float, float, float, float]  # (y00, y10, y01, y11)
    df: float = float("inf")

    @property
    def main_effect_i(self) -> float:
        return self.cell_means[1] - self.cell_means[0]

    @property
    def main_effect_j(self) -> float:
        return self.cell_means[2] - self.cell_means[0]


def _verdict(lo: float, hi: float, est: float, min_effect: float, equivalence: float) -> Verdict:
    if (lo > 0 or hi < 0) and abs(est) >= min_effect:
        return Verdict.INTERACTION_SUPPORTED
    if lo >= -equivalence and hi <= equivalence:
        return Verdict.NO_INTERACTION
    return Verdict.INCONCLUSIVE


def estimate_interaction(
    cells: FourCell,
    *,
    alpha: float = 0.05,
    paired: bool = False,
    min_effect: float = 0.05,
    equivalence: float = 0.05,
) -> InteractionEstimate:
    """Difference-in-differences interaction contrast with a (1-alpha) CI.

    paired=True: all cells were run on the same query list in the same order,
    so we compute the per-query contrast d_q and a one-sample t interval.
    Otherwise cells are treated as independent (Welch-Satterthwaite df).
    """
    y00, y10, y01, y11 = cells.y00, cells.y10, cells.y01, cells.y11
    ns = (y00.size, y10.size, y01.size, y11.size)
    means = tuple(float(a.mean()) for a in (y00, y10, y01, y11))

    if paired:
        if len(set(ns)) != 1:
            raise ValueError("paired design requires equal n per cell")
        d = y11 - y10 - y01 + y00
        est = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(d.size))
        df = d.size - 1
    else:
        est = means[3] - means[1] - means[2] + means[0]
        comps = [a.var(ddof=1) / a.size for a in (y00, y10, y01, y11)]
        se = float(np.sqrt(sum(comps)))
        denom = sum(c**2 / (a.size - 1) for c, a in zip(comps, (y00, y10, y01, y11)))
        df = (sum(comps) ** 2 / denom) if denom > 0 else np.inf

    if se == 0:
        lo = hi = est
    else:
        t = stats.t.ppf(1 - alpha / 2, df)
        lo, hi = est - t * se, est + t * se

    return InteractionEstimate(
        estimate=est,
        se=se,
        ci_low=float(lo),
        ci_high=float(hi),
        alpha=alpha,
        n_per_cell=ns,
        paired=paired,
        verdict=_verdict(lo, hi, est, min_effect, equivalence),
        cell_means=means,
        df=float(df),
    )


@dataclass(frozen=True)
class ConfigShift:
    delta: float
    se: float
    ci_low: float
    ci_high: float
    verdict: Verdict


def configuration_shift(
    i_c1: InteractionEstimate,
    i_c2: InteractionEstimate,
    *,
    alpha: float = 0.05,
    min_effect: float = 0.05,
    equivalence: float = 0.05,
) -> ConfigShift:
    """dI = I(C2) - I(C1); normal approximation, configurations run independently."""
    delta = i_c2.estimate - i_c1.estimate
    se = float(np.hypot(i_c1.se, i_c2.se))
    z = stats.norm.ppf(1 - alpha / 2)
    lo, hi = delta - z * se, delta + z * se
    return ConfigShift(delta, se, lo, hi, _verdict(lo, hi, delta, min_effect, equivalence))


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (for many fault pairs)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def p_value(est: InteractionEstimate) -> float:
    """Two-sided normal-approx p-value for H0: I = 0."""
    if est.se == 0:
        return 0.0 if est.estimate != 0 else 1.0
    return float(2 * stats.norm.sf(abs(est.estimate) / est.se))


def bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted p-values (q-values)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def t_p_value(est: InteractionEstimate) -> float:
    """Two-sided t p-value for H0: I = 0 using the estimator's own df."""
    if est.se == 0:
        return 0.0 if est.estimate != 0 else 1.0
    return float(2 * stats.t.sf(abs(est.estimate) / est.se, est.df))


def apply_multiplicity(
    estimates: dict, *, method: str = "holm", alpha: float = 0.05,
    min_effect: float = 0.05, equivalence: float = 0.05, family_size: int | None = None,
) -> dict:
    """Re-label verdicts of a family of estimates under Holm (FWER) or BH (FDR).

    A pair is INTERACTION_SUPPORTED only if its adjusted p < alpha AND |I| >= min_effect.
    NO_INTERACTION is unchanged (equivalence is a per-pair TOST-style claim at the CI level).
    Returns {key: (Verdict, adjusted_p)}.
    """
    keys = list(estimates)
    ps = [t_p_value(estimates[k]) for k in keys]
    # pad untested hypotheses with p=1 so the family is fixed (e.g. all C(k,2) pairs) and
    # a strategy that tests fewer pairs does not get a laxer correction
    pad = max(0, (family_size or 0) - len(ps))
    adj = (holm_adjust if method == "holm" else bh_adjust)(ps + [1.0] * pad)[: len(ps)]
    out = {}
    for k, pa in zip(keys, adj):
        e = estimates[k]
        if pa < alpha and abs(e.estimate) >= min_effect:
            v = Verdict.INTERACTION_SUPPORTED
        elif e.ci_low >= -equivalence and e.ci_high <= equivalence:
            v = Verdict.NO_INTERACTION
        else:
            v = Verdict.INCONCLUSIVE
        out[k] = (v, float(pa))
    return out


@dataclass(frozen=True)
class ScaleCheck:
    raw: float
    logit: float
    logit_ci: tuple[float, float]
    same_sign: bool
    note: str


def logit_scale_check(cells: FourCell, *, alpha: float = 0.05, eps: float = 0.02) -> ScaleCheck:
    """Interaction contrast on the logit scale of the cell means (bounded / binary outcomes).

    Uses the delta method for the SE of logit(mean): var = var(mean) / (p(1-p))^2.
    If the raw-scale interaction is negative but the logit one is ~0 (or flips), the raw
    interaction is plausibly a ceiling/floor artefact (RESEARCH_SPEC 4.2).
    """
    arrs = (cells.y00, cells.y10, cells.y01, cells.y11)
    means = [float(np.clip(a.mean(), eps, 1 - eps)) for a in arrs]
    lg = [np.log(m / (1 - m)) for m in means]
    var = [a.var(ddof=1) / a.size / (m * (1 - m)) ** 2 for a, m in zip(arrs, means)]
    est = lg[3] - lg[1] - lg[2] + lg[0]
    se = float(np.sqrt(sum(var)))
    z = stats.norm.ppf(1 - alpha / 2)
    raw = means[3] - means[1] - means[2] + means[0]
    lo, hi = est - z * se, est + z * se
    same = (np.sign(raw) == np.sign(est)) and not (lo <= 0 <= hi and abs(raw) > 0.05)
    note = "consistent" if same else "raw-scale interaction may be a bounded-scale artefact"
    return ScaleCheck(float(raw), float(est), (float(lo), float(hi)), bool(same), note)
