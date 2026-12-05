"""Phase 6 — comparison with closest-prior-work-style methods at equal footing.

Methods (same oracle, same queries, Holm-controlled detections):
  ours            paired 2x2 contrasts on the pairwise design (1 + k + C(k,2) cells)
  shapley_exact   Shapley interaction index of the repair game, all 2^k cells   (CAR-style)
  shapley_mc      Monte-Carlo Shapley interaction at OUR cell budget               (CAR-style)
  locating_array  (1,2)-locating array + healthy/singles, set-cover decoding      (CIT)
  loo             leave-one-out responsibility from the failing state            (CausalFlow/DoVer)
                  -> cannot name interacting pairs; used for localisation and repair ordering

Part A: synthetic SCMs with exact truth, three regimes
  unbounded     no clipping: every method's estimand coincides with the planted beta
  pairwise      sparse pairwise interactions, outcome clipped to [0,1]
  higher_order  + planted 3-way terms (context-averaging methods get confounded)
  floor         strong main effects so the all-faults state sits at the floor (masking)
Part B: the real RAG app (recorded full factorial C1-C4; no ground truth -> agreement +
        repair outcomes).

Usage: python experiments/run_baselines.py --seeds 20
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from causalfault.baselines.attribution import (
    CachedOracle,
    detect_from_scores,
    locate_pairs,
    locating_array,
    loo_responsibility,
    shapley_exact,
    shapley_interaction_mc,
)
from causalfault.causal_engine.effects import CellData, analyze_pairs
from causalfault.causal_engine.interaction_analyzer import Verdict
from causalfault.experiments.evaluation import prf
from causalfault.experiments.synthetic_scm import make_benchmark
from causalfault.interventions.design import pairwise_design
from causalfault.repair import strategies as rs

REGIMES = {
    "unbounded": dict(outcome="unbounded"),   # no clipping: Shapley interaction == planted beta
    "pairwise": dict(),
    "higher_order": dict(n_triples=3, triple_range=(0.1, 0.25)),
    "floor": dict(b0=0.75, main_range=(0.1, 0.25)),
}


def ours(orc: CachedOracle, k, names, qids):
    cd = CellData("C", k, names, qids)
    for c in pairwise_design(k):
        cd.add(c, orc(c))
    return {f.pair for f in analyze_pairs(cd) if f.verdict == Verdict.INTERACTION_SUPPORTED}, cd


def localisation_hit(scores: dict[int, float], truth_faults: set[int]) -> float:
    """Fraction of faults involved in planted interactions that are ranked in the top-m."""
    if not truth_faults:
        return float("nan")
    m = len(truth_faults)
    top = sorted(scores, key=lambda i: -scores[i])[:m]
    return len(set(top) & truth_faults) / m


def part_a(seeds: int, k: int, n: int) -> dict:
    out = {}
    for regime, kw in REGIMES.items():
        rows = {m: [] for m in ("ours", "shapley_exact", "shapley_mc", "locating_array", "loo")}
        for s in range(seeds):
            scm = make_benchmark(n_faults=k, n_interactions=3, seed=s, noise_sd=0.08,
                                 interaction_range=(0.1, 0.3), **kw)
            truth = set(scm.configs["C1"].pair)
            tfaults = {i for p in truth for i in p}
            base = scm.replay_oracle("C1", n, seed=900 + s)
            names, qids = scm.fault_names, [f"q{i}" for i in range(n)]
            faulty = list(range(k))
            # ours
            o1 = CachedOracle(base)
            found, cd = ours(o1, k, names, qids)
            budget = o1.cells
            loc_ours = {i: float(sum(1 for p in found if i in p)) for i in faulty}
            rows["ours"].append((found, o1.cells, localisation_hit(loc_ours, tfaults)))
            # Shapley exact
            o2 = CachedOracle(base)
            phi, inter = shapley_exact(o2, faulty)
            rows["shapley_exact"].append((detect_from_scores(inter), o2.cells,
                                          localisation_hit({i: float(phi[i].mean()) for i in faulty},
                                                           tfaults)))
            # Shapley MC at equal budget
            o3 = CachedOracle(base)
            mc = shapley_interaction_mc(o3, faulty, budget, seed=s)
            rows["shapley_mc"].append((detect_from_scores(mc), o3.cells, float("nan")))
            # locating array
            o4 = CachedOracle(base)
            la = locating_array(k, seed=s)
            rows["locating_array"].append((locate_pairs(o4, k, la), o4.cells, float("nan")))
            # LOO
            o5 = CachedOracle(base)
            loo = loo_responsibility(o5, faulty)
            rows["loo"].append((set(), o5.cells,
                                localisation_hit({i: float(v.mean()) for i, v in loo.items()},
                                                 tfaults)))
            for m in rows:
                f_, c_, h_ = rows[m][-1]
                tp, fp, fn = len(f_ & truth), len(f_ - truth), len(truth - f_)
                rows[m][-1] = {"f1": prf(tp, fp, fn)[2], "precision": prf(tp, fp, fn)[0],
                               "recall": prf(tp, fp, fn)[1], "cells": c_, "loc_hit": h_}
        out[regime] = {m: {key: float(np.nanmean([r[key] for r in v]))
                           for key in v[0]} | {"f1_sd": float(np.std([r["f1"] for r in v], ddof=1))}
                       for m, v in rows.items()}
        print(f"\n== Part A regime={regime} (k={k}, n={n}, seeds={seeds})")
        for m, v in out[regime].items():
            print(f"  {m:<16} F1={v['f1']:.2f}±{v['f1_sd']:.2f} P={v['precision']:.2f} "
                  f"R={v['recall']:.2f} cells={v['cells']:.0f} localisation@m={v['loc_hit']:.2f}")
    return out


def part_a_repair(seeds: int, k: int = 6, n_verify: int = 80, theta: float = 0.6) -> dict:
    """RQ3 vs attribution-guided repair: repair in order of Shapley value / LOO
    responsibility until verified, vs our interaction-aware solver."""
    res = {m: [] for m in ("interaction_aware", "shapley_greedy", "loo_greedy", "exhaustive")}
    for s in range(seeds):
        scm = make_benchmark(n_faults=k, n_interactions=3, seed=s, noise_sd=0.08,
                             interaction_range=(0.1, 0.3), main_range=(0.03, 0.12))
        rng = np.random.default_rng(s)
        costs = {i: float(rng.choice([1, 2, 3])) for i in range(k)}
        faulty = list(range(k))
        orc = CachedOracle(scm.replay_oracle("C1", 60, seed=700 + s))
        _, cd = ours(orc, k, scm.fault_names, [f"q{i}" for i in range(60)])
        model = rs.model_from_celldata(cd, faulty)
        phi, _ = shapley_exact(CachedOracle(scm.replay_oracle("C1", 60, seed=700 + s)), faulty)
        loo = loo_responsibility(CachedOracle(scm.replay_oracle("C1", 60, seed=700 + s)), faulty)
        vr = np.random.default_rng(s + 5)

        def ev(rem):
            v = np.zeros(k, dtype=int)
            v[list(rem)] = 1
            return scm.sample(v, "C1", n_verify, vr)
        allf = frozenset(faulty)

        def true_ok(rep):
            v = np.zeros(k)
            v[list(allf - rep)] = 1
            return scm.expected_outcome(v, "C1") >= theta

        feas = [frozenset(c) for r in range(k + 1) for c in combinations(faulty, r)
                if true_ok(frozenset(c))]
        opt = min(sum(costs[i] for i in c) for c in feas)
        outs = {
            "interaction_aware": rs.model_guided(faulty, costs, ev, model, theta=theta),
            # order by value-per-cost (attribution-guided greedy)
            "shapley_greedy": rs.greedy_individual(
                faulty, costs, ev, {i: -float(phi[i].mean()) / costs[i] for i in faulty}, theta=theta),
            "loo_greedy": rs.greedy_individual(
                faulty, costs, ev, {i: -float(loo[i].mean()) / costs[i] for i in faulty}, theta=theta),
            "exhaustive": rs.exhaustive(faulty, costs, ev, theta=theta),
        }
        for m, o in outs.items():
            res[m].append({"success": o.success, "cost_ratio": o.cost / opt if o.success else np.nan,
                           "verifications": o.verifications,
                           "attribution_cells": 64 if m == "shapley_greedy" else
                           (k + 1 if m == "loo_greedy" else 1 + k + k * (k - 1) // 2)})
    out = {m: {key: float(np.nanmean([r[key] for r in v])) for key in v[0]} for m, v in res.items()}
    print(f"\n== Part A repair (k={k}, theta={theta}, seeds={seeds})")
    for m, v in out.items():
        print(f"  {m:<18} success={v['success']:.2f} cost/opt={v['cost_ratio']:.2f} "
              f"verifications={v['verifications']:.1f} model-building cells={v['attribution_cells']:.0f}")
    return out


def part_b(rag_dir: Path) -> dict:
    out = {}
    for p in sorted((rag_dir / "celldata").glob("*.json")):
        cd = CellData.from_json(json.loads(p.read_text()))
        if len(cd.cells) < 2 ** cd.k:  # exact Shapley needs the full factorial
            print(f"\n== skip {cd.config}: only {len(cd.cells)} cells (pairwise design)")
            continue
        k, faulty = cd.k, list(range(cd.k))
        orc = CachedOracle(cd.y)
        mine = {f.pair: f for f in analyze_pairs(cd)}
        sup = {q for q, f in mine.items() if f.verdict == Verdict.INTERACTION_SUPPORTED}
        phi, inter = shapley_exact(orc, faulty)
        sh_sup = detect_from_scores(inter)
        o3 = CachedOracle(cd.y)
        mc_sup = detect_from_scores(shapley_interaction_mc(o3, faulty, 1 + k + k * (k - 1) // 2))
        la_sup = locate_pairs(CachedOracle(cd.y), k, locating_array(k, seed=0))
        loo = loo_responsibility(CachedOracle(cd.y), faulty)
        n = lambda ps: sorted(" x ".join(cd.fault_names[i] for i in q) for q in ps)  # noqa: E731
        rows = []
        for q in combinations(faulty, 2):
            rows.append({"pair": [cd.fault_names[i] for i in q], "I_ours": mine[q].estimate.estimate,
                         "shapley_interaction": float(inter[q].mean())})
        out[cd.config] = {
            "ours": n(sup), "shapley_exact": n(sh_sup), "shapley_mc_equal_budget": n(mc_sup),
            "locating_array": n(la_sup),
            "phi": {cd.fault_names[i]: float(phi[i].mean()) for i in faulty},
            "loo": {cd.fault_names[i]: float(loo[i].mean()) for i in faulty},
            "pairs": rows,
        }
        print(f"\n== Part B RAG {cd.config}")
        for m in ("ours", "shapley_exact", "shapley_mc_equal_budget", "locating_array"):
            print(f"  {m:<24} {out[cd.config][m]}")
        top = sorted(rows, key=lambda r: r["I_ours"])[:2]
        for r in top:
            print(f"  {' x '.join(r['pair'])}: I(ours, others healthy)={r['I_ours']:+.3f}  "
                  f"Shapley interaction (context-averaged)={r['shapley_interaction']:+.3f}")
        print("  Shapley phi:", {a: round(b, 3) for a, b in out[cd.config]["phi"].items()})
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="results/baselines")
    ap.add_argument("--real-only", action="store_true", help="skip the synthetic parts")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prev = out / "baselines.json"
    res = json.loads(prev.read_text()) if args.real_only and prev.exists() else {}
    if not args.real_only:
        res.update({"synthetic": part_a(args.seeds, args.k, args.n),
                    "synthetic_repair": part_a_repair(args.seeds)})
    if Path("results/rag/celldata").exists():
        res["rag"] = part_b(Path("results/rag"))
    if Path("results/hotpot/celldata").exists():
        res["hotpot"] = part_b(Path("results/hotpot"))
    if Path("results/musique/celldata").exists():
        res["musique"] = part_b(Path("results/musique"))
    (out / "baselines.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
