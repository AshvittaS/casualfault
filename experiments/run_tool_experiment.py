"""Generalisation: the same causal machinery on a tool-using LLM workflow (not RAG).

    T1  Qwen2.5-0.5B    T2  Qwen2.5-1.5B   (model change only)

Full 2^6 factorial over TOOL_FAULTS on 160 comparison/aggregation questions (paired),
interaction analysis with Holm, ΔI(T1->T2), minimal repair, regression scenarios.

Usage: python experiments/run_tool_experiment.py --configs T1 T2 --out results/tool
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from causalfault.agents.tool_workflow import TOOL_FAULTS, ToolWorkflowApp, build_tool_items
from causalfault.causal_engine.effects import CellData
from causalfault.core.engine import CausalFault
from causalfault.quality.regression import interaction_scenarios, write_scenarios
from causalfault.rag.pipeline import AppConfig

ROOT = Path(__file__).resolve().parents[1]
_W15 = ROOT / "models" / "Qwen2.5-1.5B-Instruct" / "model.safetensors"
M15 = str(_W15.parent) if _W15.exists() and _W15.stat().st_size > 3e9 else "Qwen/Qwen2.5-1.5B-Instruct"
CONFIGS = {"T1": AppConfig("T1", "Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=32),
           "T2": AppConfig("T2", M15, max_new_tokens=32)}
COSTS = {"tool_corruption": 3.0, "calculator_failure": 2.0, "prompt_conflict": 1.0,
         "memory_contamination": 2.0, "postprocessor_transform": 1.0,
         "guardrail_false_positive": 2.0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["T1", "T2"])
    ap.add_argument("--out", default="results/tool")
    ap.add_argument("--backend", default="hf", choices=["hf", "mock"])
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--theta", type=float, default=0.6)
    ap.add_argument("--skip-run", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    cfgs = {c: CONFIGS[c] for c in args.configs}
    eng = CausalFault(cfgs, quality_threshold=args.theta, faults=TOOL_FAULTS, results_dir=out,
                      backend=args.backend, batch_size=args.batch, app_factory=ToolWorkflowApp,
                      items_fn=build_tool_items)
    rec = eng.execute(0, args.configs[0])
    _, val, cg = eng.reconstruct_dependencies(rec.run_id)
    print("L2 graph:", val)
    (out / "graph.json").write_text(json.dumps({"validation": val, "component_edges": [
        {"from": u, "to": v, **d} for u, v, d in cg.edges(data=True)]}, indent=2))
    data = {}
    for c in args.configs:
        p = out / "celldata" / f"{c}.json"
        if args.skip_run and p.exists():
            data[c] = CellData.from_json(json.loads(p.read_text()))
        else:
            data.update(eng.discover_interactions(configurations=[c], design="full"))
    an = eng.analyze_interactions(data, reference=args.configs[0], n_boot=100)
    print("\nbaseline:", {c: round(v, 3) for c, v in an["baseline"].items()})
    print("main effects:")
    for c, m in an["mains"].items():
        print(f"  {c}: " + ", ".join(f"{k}={v['effect']:+.2f}" for k, v in m.items()))
    print("supported interactions (Holm):")
    for p in sorted(an["pairs"], key=lambda r: r["I"]):
        if p["verdict"] == "interaction_supported":
            print(f"  {p['config']}: {p['pair'][0]} x {p['pair'][1]}  I={p['I']:+.3f} "
                  f"[{p['ci'][0]:+.3f},{p['ci'][1]:+.3f}] logit_ok={p['logit_consistent']}")
    for s in an["shifts"]:
        if s["verdict"] == "interaction_supported":
            print(f"  SHIFT {s['from']}->{s['to']}: {s['pair']} {s['I_from']:+.3f} -> {s['I_to']:+.3f} "
                  f"Δ={s['delta']:+.3f} [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]")
    reps, scen = {}, []
    for c in args.configs:
        reps[c] = eng.find_minimal_repair(c, eng.fault_names, COSTS, cd=data[c], threshold=args.theta)
        print(f"repair {c}: " + "; ".join(f"{k}: cost={v['cost']} verifs={v['verifications']}"
                                          for k, v in reps[c].items()))
        scen += interaction_scenarios(data[c], an["pairs"])
    (out / "analysis.json").write_text(json.dumps(an, indent=2, default=str))
    (out / "repairs.json").write_text(json.dumps(reps, indent=2, default=str))
    write_scenarios(scen, out / "regression_scenarios.json")
    print("ledger:", eng.ledger.by_label(), "chain_ok:", eng.ledger.verify_chain())
    eng.close()


if __name__ == "__main__":
    main()
