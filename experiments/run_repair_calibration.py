"""RQ3 (minimal repair) and RQ4 (decisions under uncertainty) on synthetic SCMs.

RQ3: k faults all present; random repair costs; theta. The optimum is the cheapest repair
     whose EXACT expected outcome >= theta + margin. Strategies get the pairwise-design data
     (n per cell) to build their models, then must verify candidates in replay (LCB).
     Metrics: success, cost ratio vs optimum, verifications (replays), unnecessary repairs.

RQ4: the arbiter decides RELEASE/REJECT/ABSTAIN for random release candidates with small n.
     Truth: exact E[Y] >= theta. Compared with a point-estimate decision (no abstention).
     Also: incomplete instrumentation / unreproducible replays must force ABSTAIN.
     Metrics: selective risk (error rate on non-abstained), coverage, ECE of confidence.

Usage: python experiments/run_repair_calibration.py --seeds 50
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from causalfault.evidence.arbiter import ArbiterInput, arbitrate
from causalfault.experiments.evaluation import collect
from causalfault.experiments.synthetic_scm import make_benchmark
from causalfault.repair import strategies as rs


def rq3(seeds: int, k: int = 6, n_design: int = 40, n_verify: int = 80, theta: float = 0.6):
    rows = {s: [] for s in ("fix_all", "greedy_individual", "additive_model",
                            "interaction_aware", "exhaustive")}
    infeasible = 0
    for seed in range(seeds):
        scm = make_benchmark(n_faults=k, n_interactions=3, seed=seed,
                             interaction_range=(0.1, 0.3), main_range=(0.03, 0.12),
                             noise_sd=0.08)
        rng = np.random.default_rng(seed)
        costs = {i: float(rng.choice([1, 2, 3])) for i in range(k)}
        faulty = list(range(k))
        allf = frozenset(faulty)

        def true_q(repair):
            v = np.zeros(k)
            v[list(allf - repair)] = 1
            return scm.expected_outcome(v, "C1")

        subsets = [frozenset(c) for r in range(k + 1) for c in combinations(faulty, r)]
        feas = [s for s in subsets if true_q(s) >= theta + 0.02]
        if not feas:
            infeasible += 1
            continue
        opt_cost = min(sum(costs[i] for i in s) for s in feas)
        opt_sets = [s for s in feas if sum(costs[i] for i in s) == opt_cost]
        needed = set().union(*opt_sets)

        cd = collect(scm, "C1", n_design, seed + 77)
        model = rs.model_from_celldata(cd, faulty)
        vrng = np.random.default_rng(seed + 999)

        def evaluate(remaining):
            v = np.zeros(k, dtype=int)
            v[list(remaining)] = 1
            return scm.sample(v, "C1", n_verify, vrng)

        outs = {
            "fix_all": rs.fix_all(faulty, costs, evaluate, theta=theta),
            "greedy_individual": rs.greedy_individual(faulty, costs, evaluate, model.main,
                                                      theta=theta),
            "additive_model": rs.model_guided(faulty, costs, evaluate, model, theta=theta,
                                              use_interactions=False),
            "interaction_aware": rs.model_guided(faulty, costs, evaluate, model, theta=theta),
            "exhaustive": rs.exhaustive(faulty, costs, evaluate, theta=theta),
        }
        for name, o in outs.items():
            chosen = o.repaired[0] if o.repaired else frozenset()
            rows[name].append({
                "success": o.success,
                "truly_ok": o.success and true_q(chosen) >= theta,
                "cost_ratio": o.cost / opt_cost if o.success else np.nan,
                "verifications": o.verifications,
                "unnecessary": len(set(chosen) - needed) if o.success else np.nan,
                "n_alternatives": len(o.repaired),
            })
    summary = {}
    print(f"\n== RQ3 minimal repair (k={k}, theta={theta}, seeds={seeds}, "
          f"infeasible skipped={infeasible})")
    for name, r in rows.items():
        m = {key: float(np.nanmean([x[key] for x in r])) for key in r[0]}
        summary[name] = m
        print(f"  {name:<18} success={m['success']:.2f} truly_ok={m['truly_ok']:.2f} "
              f"cost/opt={m['cost_ratio']:.2f} verifications={m['verifications']:.1f} "
              f"unnecessary={m['unnecessary']:.2f} alternatives={m['n_alternatives']:.2f}")
    return summary


def rq4(seeds: int, n: int = 30, theta: float = 0.7):
    recs = []
    for seed in range(seeds):
        scm = make_benchmark(n_faults=6, n_interactions=3, seed=seed,
                             interaction_range=(0.1, 0.3), noise_sd=0.15)
        rng = np.random.default_rng(seed)
        for _ in range(20):
            cell = frozenset(int(x) for x in rng.choice(6, int(rng.integers(0, 4)), replace=False))
            v = np.zeros(6)
            v[list(cell)] = 1
            truth = scm.expected_outcome(v, "C1") >= theta
            y = scm.sample(v.astype(int), "C1", n, rng)
            completeness = 1.0 if rng.random() > 0.1 else float(rng.uniform(0.5, 0.9))
            repro = 1.0 if rng.random() > 0.1 else float(rng.uniform(0.3, 0.7))
            d = arbitrate(ArbiterInput(y, theta, completeness, repro))
            recs.append({"truth": truth, "decision": d.decision.value, "conf": d.confidence,
                         "point": y.mean() >= theta, "degraded": completeness < 0.95 or repro < 0.8})
    dec = [r for r in recs if r["decision"] != "ABSTAIN"]
    wrong = [r for r in dec if (r["decision"] == "RELEASE") != r["truth"]]
    point_wrong = [r for r in recs if r["point"] != r["truth"]]
    abst = [r for r in recs if r["decision"] == "ABSTAIN"]
    abst_would_err = np.mean([r["point"] != r["truth"] for r in abst]) if abst else 0.0
    degraded = [r for r in recs if r["degraded"]]
    # ECE of P(E[Y] >= theta)
    conf = np.array([r["conf"] for r in recs])
    tru = np.array([r["truth"] for r in recs], dtype=float)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - tru[m].mean())
    out = {"n_decisions": len(recs), "coverage": len(dec) / len(recs),
           "selective_risk": len(wrong) / max(1, len(dec)),
           "point_estimate_risk": len(point_wrong) / len(recs),
           "point_error_rate_on_abstained": float(abst_would_err),
           "abstain_rate_when_degraded": float(np.mean([r["decision"] == "ABSTAIN"
                                                        for r in degraded])),
           "release_rate_when_degraded": float(np.mean([r["decision"] == "RELEASE"
                                                        for r in degraded])),
           "ece": float(ece)}
    print(f"\n== RQ4 arbiter (n={n}/candidate, theta={theta}, {len(recs)} candidates)")
    for kk, vv in out.items():
        print(f"  {kk:<34} {vv:.3f}" if isinstance(vv, float) else f"  {kk:<34} {vv}")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--out", default="results/repair_calibration")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"rq3": rq3(args.seeds), "rq4": rq4(args.seeds)}
    (out / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
