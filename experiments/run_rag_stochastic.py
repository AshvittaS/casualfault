"""RQ4 on the real LLM: nondeterministic (sampled) decoding.

C1 with temperature 0.7, three sampling seeds. For each seed: the 2x2 cells of the strongest
interaction (retrieval_degradation x context_truncation) and release decisions with the
replay-reproducibility check (an independent re-sample of 24 prompts).

Usage: python experiments/run_rag_stochastic.py --out results/rag_stochastic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from causalfault.core.engine import CausalFault
from causalfault.rag.pipeline import AppConfig

M05 = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rag_stochastic")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()
    cfgs = {f"S{s}": AppConfig(f"S{s}", M05, top_k=3, prompt="P1",
                               temperature=args.temperature, seed=s)
            for s in range(args.seeds)}
    eng = CausalFault(cfgs, quality_threshold=0.8, results_dir=args.out, batch_size=args.batch,
                      trace_limit=3)
    ri, ct = eng.fault_names.index("retrieval_degradation"), eng.fault_names.index("context_truncation")
    cells = [frozenset(), frozenset({ri}), frozenset({ct}), frozenset({ri, ct})]
    rows = []
    for c in cfgs:
        cd = eng.run_cells(c, cells)
        an = eng.analyze_interactions({c: cd}, n_boot=50)
        p = next(x for x in an["pairs"] if set(x["pair"]) == {"retrieval_degradation",
                                                              "context_truncation"})
        decs = {}
        for name, act in (("healthy", []), ("both_faults", ["retrieval_degradation",
                                                            "context_truncation"])):
            d = eng.arbitrate(c, act)
            decs[name] = {k: d[k] for k in ("decision", "mean", "lcb", "ucb", "reproducibility",
                                            "reasons")}
        rows.append({"seed": c, "I": p["I"], "ci": p["ci"], "verdict": p["verdict"],
                     "healthy_mean": cd.mean(frozenset()), "decisions": decs})
        print(f"{c}: I={p['I']:+.3f} {p['ci']} {p['verdict']} | healthy={cd.mean(frozenset()):.3f} "
              f"| healthy -> {decs['healthy']['decision']} (repro {decs['healthy']['reproducibility']:.2f})"
              f" | both -> {decs['both_faults']['decision']}")
    Is = np.array([r["I"] for r in rows])
    summary = {"temperature": args.temperature, "I_mean": float(Is.mean()),
               "I_sd_across_seeds": float(Is.std(ddof=1)), "rows": rows}
    print(f"I across seeds: mean={Is.mean():+.3f} sd={Is.std(ddof=1):.3f}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "stochastic.json").write_text(json.dumps(summary, indent=2))
    eng.close()


if __name__ == "__main__":
    main()
