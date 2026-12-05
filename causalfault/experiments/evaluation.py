"""Shared evaluation routines for synthetic benchmarks (RQ1/RQ2) against exact ground truth."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from causalfault.causal_engine.effects import CellData, analyze_pairs, analyze_shifts
from causalfault.causal_engine.interaction_analyzer import Verdict
from causalfault.experiments.synthetic_scm import SyntheticSCM
from causalfault.interventions.design import pairwise_design


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def collect(scm: SyntheticSCM, config: str, n: int, seed: int) -> CellData:
    oracle = scm.replay_oracle(config, n, seed)
    cd = CellData(config, scm.n_faults, list(scm.fault_names), [f"q{i}" for i in range(n)])
    for c in pairwise_design(scm.n_faults):
        cd.add(c, oracle(c))
    return cd


def evaluate_scm(scm: SyntheticSCM, n: int, seed: int, method: str = "holm",
                 alpha: float = 0.05, min_effect: float = 0.05, equivalence: float = 0.05,
                 truth_threshold: float = 0.0) -> dict:
    """Interaction discovery + config-shift detection vs planted ground truth.

    method: "holm" | "bh" | "none" (per-pair CI only, the seed estimator's behaviour).
    """
    configs = list(scm.configs)
    data = {c: collect(scm, c, n, seed + 17 * ci) for ci, c in enumerate(configs)}
    tp = fp = fn = covered = total = 0
    errs, flags_logit = [], 0
    otp = ofp = ofn = ocov = 0  # outcome-scale ground truth (what the estimator targets)
    oerrs = []
    for c, cd in data.items():
        if method == "none":
            from causalfault.causal_engine.effects import pair_estimates
            est = pair_estimates(cd, alpha, min_effect, equivalence)
            verdicts = {p: e.verdict for p, e in est.items()}
            logit_ok = {p: True for p in est}
        else:
            fs = analyze_pairs(cd, alpha=alpha, min_effect=min_effect,
                               equivalence=equivalence, method=method)
            est = {f.pair: f.estimate for f in fs}
            verdicts = {f.pair: f.verdict for f in fs}
            logit_ok = {f.pair: f.logit_consistent for f in fs}
        for (i, j), e in est.items():
            truth = scm.true_interaction(i, j, c)
            planted = abs(truth) > truth_threshold
            found = verdicts[(i, j)] == Verdict.INTERACTION_SUPPORTED
            tp += planted and found
            fp += (not planted) and found
            fn += planted and not found
            flags_logit += found and not logit_ok[(i, j)]
            errs.append(abs(e.estimate - truth))
            covered += e.ci_low <= truth <= e.ci_high
            total += 1
            to = scm.true_outcome_interaction(i, j, c)
            op = abs(to) >= min_effect / 2
            otp += op and found
            ofp += (not op) and found
            ofn += op and not found
            ocov += e.ci_low <= to <= e.ci_high
            oerrs.append(abs(e.estimate - to))
    p, r, f1 = prf(tp, fp, fn)
    _, _, of1 = prf(otp, ofp, ofn)
    out = {"precision": p, "recall": r, "f1": f1, "fdr": fp / (tp + fp) if tp + fp else 0.0,
           "fp": fp, "tp": tp, "fn": fn, "mean_abs_error": float(np.mean(errs)),
           "ci_coverage": covered / total, "logit_flags": flags_logit,
           "outcome_f1": of1, "outcome_ci_coverage": ocov / total,
           "outcome_abs_error": float(np.mean(oerrs)),
           "executions": sum(len(cd.cells) * n for cd in data.values())}
    if len(configs) >= 2:
        c1, c2 = configs[0], configs[1]
        stp = sfp = sfn = 0
        for s in analyze_shifts(data[c1], data[c2], alpha=alpha, min_effect=min_effect,
                                equivalence=equivalence):
            i, j = (scm.fault_names.index(x) for x in s["pair"])
            true_shift = scm.true_interaction(i, j, c2) - scm.true_interaction(i, j, c1)
            found = s["verdict"] == Verdict.INTERACTION_SUPPORTED.value
            planted = abs(true_shift) > truth_threshold
            stp += planted and found
            sfp += (not planted) and found
            sfn += planted and not found
        out.update(dict(zip(("shift_precision", "shift_recall", "shift_f1"), prf(stp, sfp, sfn))))
    # single-fault attribution baseline: share of planted joint degradation it cannot explain
    miss = []
    for c in configs:
        for (i, j), beta in scm.configs[c].pair.items():
            miss.append(abs(beta))
    out["single_fault_unexplained"] = float(np.mean(miss)) if miss else 0.0
    return out


def additive_vs_interaction_prediction(scm: SyntheticSCM, config: str, n: int, seed: int,
                                       max_faults: int = 4) -> dict:
    """Prediction error of multi-fault cell means: additive (single-fault) model vs
    pairwise interaction model, both fitted from the pairwise design."""
    from causalfault.repair.strategies import model_from_celldata

    cd = collect(scm, config, n, seed)
    model = model_from_celldata(cd, list(range(scm.n_faults)), max_order=2)
    rng = np.random.default_rng(seed)
    ea, ei = [], []
    for _ in range(40):
        size = int(rng.integers(3, max_faults + 1))
        cell = frozenset(int(x) for x in rng.choice(scm.n_faults, size, replace=False))
        vec = np.zeros(scm.n_faults)
        vec[list(cell)] = 1
        truth = float(np.clip(scm.quality_mean(vec, config), 0, 1))
        ea.append(abs(model.predict(cell, False) - truth))
        ei.append(abs(model.predict(cell, True) - truth))
    return {"additive_mae": float(np.mean(ea)), "interaction_mae": float(np.mean(ei))}


def all_pairs(k: int):
    return list(combinations(range(k), 2))
