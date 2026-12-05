"""End-to-end synthetic benchmark (RQ1, RQ2, RQ3 seed).

1. Plant sparse, config-dependent pairwise interactions in a synthetic SCM.
2. For every fault pair x config, run a paired 2x2 design and estimate I_ij(c).
3. Score interaction discovery against ground truth (precision / recall / F1, |error|, CI coverage).
4. Estimate dI between configs and score shift detection.
5. Compare against the naive single-fault baseline (which by construction sees no interactions).
6. Run the minimal-repair solver on a multi-fault scenario.

Usage:  python experiments/run_synthetic_benchmark.py --seed 0 --n 40
"""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np

from causalfault.causal_engine.interaction_analyzer import (
    FourCell,
    Verdict,
    configuration_shift,
    estimate_interaction,
)
from causalfault.experiments.synthetic_scm import make_benchmark
from causalfault.repair.minimal_repair_solver import find_minimal_repair


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def run(seed: int, n: int, n_faults: int, n_interactions: int, verbose: bool = True) -> dict:
    scm = make_benchmark(n_faults=n_faults, n_interactions=n_interactions, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    configs = list(scm.configs)
    k = scm.n_faults

    est: dict[tuple[int, int, str], object] = {}
    tp = fp = fn = covered = total = 0
    abs_err = []
    executions = 0
    for c in configs:
        for i, j in combinations(range(k), 2):
            q = rng.normal(0, scm.query_sd, n)  # same queries across all 4 cells (paired)
            def cell(fi: int, fj: int) -> np.ndarray:
                f = np.zeros(k, dtype=int)
                f[i], f[j] = fi, fj
                return scm.sample(f, c, n, rng, query_effects=q)
            e = estimate_interaction(
                FourCell(cell(0, 0), cell(1, 0), cell(0, 1), cell(1, 1)), paired=True
            )
            executions += 4 * n
            est[(i, j, c)] = e
            truth = scm.true_interaction(i, j, c)
            planted = truth != 0.0
            found = e.verdict == Verdict.INTERACTION_SUPPORTED
            tp += planted and found
            fp += (not planted) and found
            fn += planted and not found
            abs_err.append(abs(e.estimate - truth))
            covered += e.ci_low <= truth <= e.ci_high
            total += 1

    p, r, f1 = prf(tp, fp, fn)

    # Configuration shift detection
    stp = sfp = sfn = 0
    c1, c2 = configs[0], configs[1]
    for i, j in combinations(range(k), 2):
        true_shift = scm.true_interaction(i, j, c2) - scm.true_interaction(i, j, c1)
        sh = configuration_shift(est[(i, j, c1)], est[(i, j, c2)])
        found = sh.verdict == Verdict.INTERACTION_SUPPORTED
        planted = abs(true_shift) > 0
        stp += planted and found
        sfp += (not planted) and found
        sfn += planted and not found
    sp, sr, sf1 = prf(stp, sfp, sfn)

    # Minimal repair on: all faults in the strongest planted pair + one extra main-effect-only fault
    pairs_c1 = scm.configs[c1].pair
    (a, b), _ = min(pairs_c1.items(), key=lambda kv: kv[1])
    extra = next(x for x in range(k) if x not in (a, b))
    faulty = [a, b, extra]
    costs = {x: 1.0 for x in faulty}

    def evaluate(remaining: frozenset[int], m: int, g: np.random.Generator) -> np.ndarray:
        f = np.zeros(k, dtype=int)
        for x in remaining:
            f[x] = 1
        return scm.sample(f, c1, m, g)

    theta = 0.65
    rep = find_minimal_repair(faulty, costs, evaluate, theta=theta, n=80, seed=seed)

    out = dict(
        seed=seed, precision=p, recall=r, f1=f1,
        mean_abs_error=float(np.mean(abs_err)), ci_coverage=covered / total,
        shift_precision=sp, shift_recall=sr, shift_f1=sf1,
        executions=executions,
        repair_faulty=[scm.fault_names[x] for x in faulty],
        repair_minimal=[[scm.fault_names[x] for x in sorted(c.repaired)] for c in rep.minimal_sets],
    )

    if verbose:
        names = scm.fault_names
        print(f"\n=== Synthetic benchmark  seed={seed}  faults={k}  n/cell={n} ===")
        print("Planted interactions (ground truth):")
        for c in configs:
            for (i, j), v in scm.configs[c].pair.items():
                print(f"  {c}: {names[i]} x {names[j]}  I = {v:+.3f}")
        print("\nDetected (INTERACTION_SUPPORTED):")
        for (i, j, c), e in est.items():
            if e.verdict == Verdict.INTERACTION_SUPPORTED:
                print(f"  {c}: {names[i]} x {names[j]}  I^ = {e.estimate:+.3f} "
                      f"[{e.ci_low:+.3f}, {e.ci_high:+.3f}]")
        print(f"\nRQ1 interaction discovery: P={p:.2f} R={r:.2f} F1={f1:.2f}  "
              f"|err|={out['mean_abs_error']:.3f}  CI coverage={out['ci_coverage']:.2f}")
        print("    single-fault baseline:  F1=0.00 (cannot represent interactions by construction)")
        print(f"RQ2 config-shift detection ({c1}->{c2}): P={sp:.2f} R={sr:.2f} F1={sf1:.2f}")
        print(f"RQ3 minimal repair (theta={theta}) for faulty={out['repair_faulty']}:")
        for cnd in rep.evaluated:
            tag = "PASS" if cnd.passes else "fail"
            print(f"    repair {[names[x] for x in sorted(cnd.repaired)]!s:<55} "
                  f"mean={cnd.mean:.3f} LCB={cnd.lcb:.3f} {tag}")
        print(f"    minimal set(s): {out['repair_minimal']}")
        print(f"Executions used: {executions}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help="run this many consecutive seeds")
    ap.add_argument("--n", type=int, default=40, help="samples (queries) per cell")
    ap.add_argument("--faults", type=int, default=6)
    ap.add_argument("--interactions", type=int, default=3)
    args = ap.parse_args()

    results = [run(args.seed + s, args.n, args.faults, args.interactions, verbose=args.seeds == 1)
               for s in range(args.seeds)]
    if args.seeds > 1:
        for key in ("f1", "mean_abs_error", "ci_coverage", "shift_f1"):
            v = np.array([r[key] for r in results])
            print(f"{key:>16}: mean={v.mean():.3f}  sd={v.std(ddof=1):.3f}  (seeds={args.seeds})")


if __name__ == "__main__":
    main()
