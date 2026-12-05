"""Phase 0/3 — where does the interaction estimator break down? (README step 2)

Sweeps one difficulty factor at a time over many seeds and records interaction F1, FDR,
CI coverage, |error| and config-shift F1 vs exact planted ground truth.

Usage:  python experiments/run_breakdown.py --seeds 20 --out results/breakdown
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from causalfault.experiments.evaluation import additive_vs_interaction_prediction, evaluate_scm
from causalfault.experiments.synthetic_scm import make_benchmark

BASE = dict(n_faults=6, n_interactions=3, interaction_range=(0.2, 0.4), noise_sd=0.05,
            b0=0.85, outcome="continuous", judge_flip=0.0)

SWEEPS = {
    "interaction_size": [
        ({"interaction_range": r}, 40, f"|I|~U{r}") for r in
        [(0.01, 0.03), (0.03, 0.06), (0.05, 0.10), (0.10, 0.15), (0.15, 0.25), (0.2, 0.4)]],
    "noise": [({"noise_sd": s, "interaction_range": (0.05, 0.15)}, 40, f"sd={s}")
              for s in [0.05, 0.1, 0.15, 0.2, 0.3]],
    "n_per_cell": [({"noise_sd": 0.15, "interaction_range": (0.05, 0.15)}, n, f"n={n}")
                   for n in [10, 20, 40, 80, 160, 320]],
    "ceiling": [({"b0": b, "n_interactions": 3}, 40, f"b0={b}") for b in
                [0.85, 0.95, 1.0, 1.05, 1.15]],
    "binary_judge": [({"outcome": "binary", "judge_flip": r, "b0": 0.75, "noise_sd": 0.2},
                      80, f"flip={r}") for r in [0.0, 0.05, 0.1, 0.2, 0.3]],
    "n_faults": [({"n_faults": k, "n_interactions": max(3, k // 3),
                   "interaction_range": (0.05, 0.15), "noise_sd": 0.15}, 40, f"k={k}")
                 for k in [6, 10, 15]],
}


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="results/breakdown")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sweep, settings in SWEEPS.items():
        if args.only and sweep not in args.only:
            continue
        print(f"\n== sweep: {sweep}")
        for over, n, label in settings:
            params = {**BASE, **over}
            for method in (["none", "holm", "bh"] if sweep == "n_faults" else ["holm"]):
                res = []
                for s in range(args.seeds):
                    scm = make_benchmark(seed=s, **params)
                    r = evaluate_scm(scm, n, seed=1000 + s, method=method)
                    if sweep == "interaction_size":
                        r.update(additive_vs_interaction_prediction(scm, "C1", n, 2000 + s))
                    res.append(r)
                agg = {k: (float(np.mean([r[k] for r in res])),
                           float(np.std([r[k] for r in res], ddof=1)))
                       for k in res[0] if isinstance(res[0][k], (int, float))}
                row = {"sweep": sweep, "setting": label, "n": n, "method": method,
                       "seeds": args.seeds, **{k: v[0] for k, v in agg.items()},
                       **{k + "_sd": v[1] for k, v in agg.items()}}
                rows.append(row)
                extra = (f" addMAE={row['additive_mae']:.3f} intMAE={row['interaction_mae']:.3f}"
                         if "additive_mae" in row else "")
                print(f"  {label:<22} {method:<5} F1={row['f1']:.2f}±{row['f1_sd']:.2f} "
                      f"FDR={row['fdr']:.2f} cov={row['ci_coverage']:.2f} "
                      f"|err|={row['mean_abs_error']:.3f} shiftF1={row.get('shift_f1', 0):.2f} "
                      f"logitflags={row['logit_flags']:.1f} | outcome-scale: "
                      f"F1={row['outcome_f1']:.2f} cov={row['outcome_ci_coverage']:.2f}{extra}")
    (out / "breakdown.json").write_text(json.dumps(rows, indent=2))
    try:
        plot(rows, out)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


def plot(rows, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sweeps = [s for s in SWEEPS if any(r["sweep"] == s for r in rows)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, sweep in zip(axes.flat, sweeps):
        rs = [r for r in rows if r["sweep"] == sweep and r["method"] == "holm"]
        x = range(len(rs))
        for key, lab in [("f1", "interaction F1"), ("ci_coverage", "CI coverage"),
                         ("shift_f1", "ΔI F1"), ("fdr", "FDR")]:
            ax.errorbar(x, [r.get(key, np.nan) for r in rs],
                        yerr=[r.get(key + "_sd", 0) for r in rs], marker="o", capsize=3,
                        label=lab)
        ax.axhline(0.95, ls=":", c="grey", lw=0.8)
        ax.set_xticks(list(x))
        ax.set_xticklabels([r["setting"] for r in rs], rotation=30, fontsize=7)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(sweep)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "breakdown.png", dpi=130)
    print("saved", out / "breakdown.png")


if __name__ == "__main__":
    main()
