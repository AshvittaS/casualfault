"""Phase 4 — adaptive experiment selection (candidate C2) vs baselines.

Strategies compared at equal footing (same oracle, same verdict rules):
  exhaustive  : singles + all pair cells in random order  (prefix = random baseline)
  covering    : strength-2 covering array + Lasso screen + 2x2 confirmation (CIT baseline)
  adaptive    : EIG x Risk / Cost with group probes, uniform prior
  adaptive+G  : same with the L2 dependency-graph prior
  adaptive-noG: pair cells only (no group probes)  [ablation]

Part A — synthetic SCMs with planted truth, prior validity varied via `locality`.
Part B — the real RAG app, replaying recorded full-factorial cells (results/rag/celldata),
         with the partial-replay cost model (downstream-only faults reuse LLM outputs).

Usage: python experiments/run_planner_benchmark.py --seeds 20 --rag results/rag
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import CellData, analyze_pairs
from causalfault.experiments.synthetic_scm import chain_prior, make_benchmark
from causalfault.interventions.fault_injector import RAG_FAULTS
from causalfault.planning.planner import (
    AdaptiveConfig,
    Runner,
    graph_prior,
    replay_cost_model,
    run_adaptive,
    run_covering,
    run_exhaustive,
    score_verdicts,
    unit_cost,
)


def strategies(k, prior):
    return {
        "exhaustive": lambda r, s: run_exhaustive(r, seed=s),
        "covering+confirm": lambda r, s: run_covering(r, seed=s, confirm=True),
        "adaptive": lambda r, s: run_adaptive(r, AdaptiveConfig(), seed=s),
        "adaptive+graph": lambda r, s: run_adaptive(r, AdaptiveConfig(prior_sd=prior), seed=s),
        "adaptive-noGroups": lambda r, s: run_adaptive(r, AdaptiveConfig(use_groups=False), seed=s),
        "adaptive-equivalence": lambda r, s: run_adaptive(
            r, AdaptiveConfig(clear_rule="equivalence"), seed=s),
        "adaptive-g4": lambda r, s: run_adaptive(r, AdaptiveConfig(group_size=4), seed=s),
    }


def evaluate(oracle, k, names, qids, truth, prior, cost_fn, seed):
    pairs = list(combinations(range(k), 2))
    res = {}
    exh_traj = None
    for name, fn in strategies(k, prior).items():
        r = Runner(oracle, k, names, qids, cost_fn)
        traj = fn(r, seed)
        final = traj[-1]
        sc = score_verdicts(final.verdicts, truth, pairs)
        res[name] = {"cost": final.cost, "executions": final.executions,
                     "cells": final.n_cells, **sc}
        if name == "exhaustive":
            exh_traj = traj
    # random baseline at equal budget: exhaustive prefix with cost <= adaptive's final cost
    for name in ("adaptive", "adaptive+graph"):
        b = res[name]["cost"]
        prefix = [t for t in exh_traj if t.cost <= b + 1e-9]
        v = prefix[-1].verdicts if prefix else {}
        res[f"random@{name}_budget"] = {"cost": prefix[-1].cost if prefix else 0,
                                        **score_verdicts(v, truth, pairs)}
    return res


def aggregate(all_res):
    keys = all_res[0].keys()
    out = {}
    for k in keys:
        out[k] = {m: float(np.mean([r[k][m] for r in all_res]))
                  for m in ("f1", "precision", "recall", "cost", "undecided")
                  if m in all_res[0][k]}
        out[k]["f1_sd"] = float(np.std([r[k]["f1"] for r in all_res], ddof=1)) if len(all_res) > 1 else 0.0
    return out


def part_a(seeds: int, k: int = 8, n: int = 40) -> dict:
    out = {}
    for loc_name, loc in [("prior_valid(locality=0.9)", 0.9), ("prior_wrong(locality=0.0)", 0.0),
                          ("uniform", None)]:
        rs = []
        for s in range(seeds):
            scm = make_benchmark(n_faults=k, n_interactions=3, seed=s, locality=loc,
                                 interaction_range=(0.1, 0.3), noise_sd=0.1,
                                 configs=("C1", "C2"))  # C1 keeps all planted pairs
            truth = {p for p in scm.configs["C1"].pair}
            oracle = scm.replay_oracle("C1", n, seed=500 + s)
            rs.append(evaluate(oracle, k, scm.fault_names, [f"q{i}" for i in range(n)], truth,
                               chain_prior(k), unit_cost, s))
        out[loc_name] = aggregate(rs)
        print(f"\n== Part A synthetic k={k}, {loc_name}, seeds={seeds} (cost = cell executions)")
        for name, m in out[loc_name].items():
            print(f"  {name:<28} F1={m['f1']:.2f}±{m['f1_sd']:.2f} P={m['precision']:.2f} "
                  f"R={m['recall']:.2f} cost={m['cost']:.0f} undecided={m.get('undecided', 0):.1f}")
    return out


def part_b(rag_dir: Path, seeds: int) -> dict:
    graph = json.loads((rag_dir / "graph.json").read_text())
    import networkx as nx
    cg = nx.DiGraph()
    for e in graph["component_edges"]:
        cg.add_edge(e["from"], e["to"], causal=e["causal"])
    components = [f.component for f in RAG_FAULTS]
    k = len(components)
    prior = graph_prior(k, components, cg)
    upstream = {i for i, c in enumerate(components) if c != "postprocessor" and c != "guardrail"}
    out = {}
    for p in sorted((rag_dir / "celldata").glob("*.json")):
        cd = CellData.from_json(json.loads(p.read_text()))
        truth = {f.pair for f in analyze_pairs(cd) if f.verdict.value == "interaction_supported"}

        def oracle(cell, cd=cd):
            return cd.y(cell)
        rs = [evaluate(oracle, k, cd.fault_names, cd.query_ids, truth, prior,
                       replay_cost_model(upstream), s) for s in range(seeds)]
        out[cd.config] = aggregate(rs)
        print(f"\n== Part B RAG {cd.config}: reference = {len(truth)} supported pairs from "
              f"exhaustive full-n analysis; cost = LLM-call units (partial replay)")
        for name, m in out[cd.config].items():
            print(f"  {name:<28} F1={m['f1']:.2f}±{m['f1_sd']:.2f} P={m['precision']:.2f} "
                  f"R={m['recall']:.2f} cost={m['cost']:.0f}")
    out["prior_matrix"] = prior.tolist()
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--rag", default="results/rag")
    ap.add_argument("--out", default="results/planner")
    ap.add_argument("--skip-a", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    if not args.skip_a:
        res["synthetic"] = part_a(args.seeds)
    rag = Path(args.rag)
    if (rag / "celldata").exists():
        res["rag"] = part_b(rag, min(args.seeds, 10))
    (out / "planner.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
