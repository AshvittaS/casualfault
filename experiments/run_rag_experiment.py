"""Phases 1-3, 5, 6 on the real instrumented RAG app with a local LLM (RQ1-RQ4).

Configurations vary ONE factor at a time relative to C1 (avoids confounding, spec §8.3):
    C1  Qwen2.5-0.5B  top-3  prompt P1   (reference)
    C2  Qwen2.5-0.5B  top-5  prompt P1   (retriever change)
    C3  Qwen2.5-1.5B  top-3  prompt P1   (model change)
    C4  Qwen2.5-0.5B  top-3  prompt P2   (prompt-template change)

For every configuration a full 2^6 factorial over the six injected faults is executed on
the same 240 questions (paired). The response cache + partial replay make that affordable:
cells differing only in downstream faults reuse the recorded LLM outputs.

Usage:  python experiments/run_rag_experiment.py --configs C1 C2 C4 C3 --out results/rag
        python experiments/run_rag_experiment.py --backend mock --out results/rag_mock
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import CellData
from causalfault.core.engine import CausalFault
from causalfault.quality.regression import interaction_scenarios, repair_scenario, write_scenarios
from causalfault.rag.pipeline import AppConfig

M05 = "Qwen/Qwen2.5-0.5B-Instruct"
_LOCAL15 = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-1.5B-Instruct"
_W15 = _LOCAL15 / "model.safetensors"
M15 = (str(_LOCAL15) if _W15.exists() and _W15.stat().st_size > 3_000_000_000  # complete file
       else "Qwen/Qwen2.5-1.5B-Instruct")
CONFIGS = {
    "C1": AppConfig("C1", M05, top_k=3, prompt="P1"),
    "C2": AppConfig("C2", M05, top_k=5, prompt="P1"),
    "C3": AppConfig("C3", M15, top_k=3, prompt="P1"),
    "C4": AppConfig("C4", M05, top_k=3, prompt="P2"),
}
# repair cost per component (engineering effort, arbitrary units)
COSTS = {"retrieval_degradation": 3.0, "context_truncation": 1.0, "prompt_conflict": 1.0,
         "memory_contamination": 2.0, "postprocessor_transform": 1.0,
         "guardrail_false_positive": 2.0}


def jdump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist()
                               if isinstance(o, np.ndarray) else str(o)))


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["C1", "C2", "C4", "C3"])
    ap.add_argument("--out", default="results/rag")
    ap.add_argument("--backend", default="hf", choices=["hf", "mock"])
    ap.add_argument("--n", type=int, default=None, help="limit #questions (default all 240)")
    ap.add_argument("--theta", type=float, default=0.80)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--design", default="full", choices=["full", "pairwise"])
    ap.add_argument("--skip-run", action="store_true", help="reuse saved celldata")
    args = ap.parse_args()
    out = Path(args.out)
    cfgs = {c: (CONFIGS[c] if args.backend == "hf" else
                AppConfig(c, "mock", CONFIGS[c].top_k, CONFIGS[c].prompt)) for c in args.configs}
    eng = CausalFault(cfgs, quality_threshold=args.theta, results_dir=out, backend=args.backend,
                      n_queries=args.n, batch_size=args.batch)
    t0 = time.time()

    # ---- L1/L2: one instrumented execution, dependency graph, validation
    ref = args.configs[0]
    rec = eng.execute(0, ref)
    g, val, cg = eng.reconstruct_dependencies(rec.run_id)
    print("L2 graph:", val)
    jdump({"validation": val, "component_edges": [
        {"from": u, "to": v, **d} for u, v, d in cg.edges(data=True)]}, out / "graph.json")

    # ---- L3: execute designs (models loaded one at a time; 1.5B last)
    datasets: dict[str, CellData] = {}
    for c in args.configs:
        p = out / "celldata" / f"{c}.json"
        if args.skip_run and p.exists():
            datasets[c] = CellData.from_json(json.loads(p.read_text()))
            continue
        print(f"\n== executing {args.design} design for {c} ({cfgs[c].model_id})")
        datasets.update(eng.discover_interactions(configurations=[c], design=args.design))

    # ---- L4: analysis
    an = eng.analyze_interactions(datasets, reference=ref)
    an["observational"] = []
    jdump(an, out / "analysis.json")

    print("\n== RQ1: supported interactions (Holm-adjusted, paired 2x2 contrasts)")
    for p in sorted(an["pairs"], key=lambda r: r["I"]):
        if p["verdict"] == "interaction_supported":
            print(f"  {p['config']}: {p['pair'][0]:>24} x {p['pair'][1]:<24} I={p['I']:+.3f} "
                  f"[{p['ci'][0]:+.3f},{p['ci'][1]:+.3f}] main=({p['main_i']:+.2f},"
                  f"{p['main_j']:+.2f}) logit_ok={p['logit_consistent']}")
    print("== RQ2: configuration shifts ΔI (Holm, paired across configs)")
    for s in an["shifts"]:
        if s["verdict"] == "interaction_supported":
            print(f"  {s['from']}->{s['to']}: {s['pair']} I {s['I_from']:+.3f} -> "
                  f"{s['I_to']:+.3f}  Δ={s['delta']:+.3f} [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]")
    print("== higher-order (3-way) terms with Holm p_adj < 0.05")
    for c, rows in an["higher_order"].items():
        for h in rows:
            if h["p_adj"] < 0.05 and abs(h["estimate"]) >= 0.05:
                print(f"  {c}: {h['term']} b={h['estimate']:+.3f}")

    # ---- L5: minimal repair with all six faults present
    repairs = {}
    scenarios = []
    for c in args.configs:
        r = eng.find_minimal_repair(c, eng.fault_names, COSTS, cd=datasets[c],
                                    threshold=args.theta)
        # optimum reference from full-sample point means (cheapest set with mean >= theta)
        cd = datasets[c]
        allf = frozenset(range(len(eng.fault_names)))
        best = None
        for cell, y in cd.cells.items():
            repaired = allf - cell
            cost = sum(COSTS[eng.fault_names[i]] for i in repaired)
            if y.mean() >= args.theta and (best is None or cost < best[0]):
                best = (cost, sorted(eng.fault_names[i] for i in repaired))
        r["optimum_point_estimate"] = {"cost": best[0] if best else None,
                                       "repair": best[1] if best else None}
        repairs[c] = r
        print(f"\n== RQ3 repair in {c} (theta={args.theta}); optimum(point)={best}")
        for k, v in r.items():
            if k != "optimum_point_estimate":
                print(f"  {k:<18} cost={v['cost']:<5} verifs={v['verifications']:<3} "
                      f"success={v['success']} mean={v['mean']:.3f} sets={v['repaired']}")
        ia = r.get("interaction_aware")
        if ia and ia["success"]:
            scenarios.append(repair_scenario(c, eng.fault_names, ia["repaired"][0],
                                             args.theta, ia["lcb"]))
        scenarios += interaction_scenarios(cd, an["pairs"])
    jdump(repairs, out / "repairs.json")
    write_scenarios(scenarios, out / "regression_scenarios.json")

    # ---- L6: observational (correlational) findings + release decisions
    obs = []
    decisions = []
    for c in args.configs:
        obs += eng.observational_findings(c)
        for faults in ([], ["postprocessor_transform"], ["retrieval_degradation"],
                       ["retrieval_degradation", "context_truncation"]):
            d = eng.arbitrate(c, faults, findings=[
                {"label": e["label"], **e["data"]} for e in eng.ledger.entries
                if e["kind"] == "interaction" and e["data"].get("config") == c
                and e["label"] == "EXPERIMENTALLY_SUPPORTED"
                and set(e["data"]["pair"]) <= set(faults)])
            decisions.append({k: v for k, v in d.items()})
            print(f"  L6 {c} faults={faults}: {d['decision']} mean={d['mean']:.3f} "
                  f"LCB={d['lcb']:.3f} repro={d['reproducibility']:.2f} ({d['reasons'][0]})")
    an["observational"] = obs
    jdump(an, out / "analysis.json")
    jdump(decisions, out / "decisions.json")
    print("\nledger:", eng.ledger.by_label(), "chain_ok:", eng.ledger.verify_chain())
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    eng.close()


if __name__ == "__main__":
    main()
