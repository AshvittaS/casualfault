"""Real-data study: HotpotQA (official dev, distractor setting) x defect-grounded faults x
three models from two families. Full 2^6 factorial on 300 paired questions per model.

    H1  Qwen2.5-0.5B-Instruct (fp16)
    H2  Qwen2.5-1.5B-Instruct (fp16)
    H3  SmolLM2-1.7B-Instruct (8-bit)     different model family (HuggingFaceTB)

Usage: python experiments/run_hotpot_experiment.py --configs H1 H2 H3 --out results/hotpot
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import CellData
from causalfault.core.engine import CausalFault
from causalfault.quality.regression import interaction_scenarios, write_scenarios
from causalfault.rag.hotpot import HOTPOT_FAULTS, HotpotRAGApp, hotpot_items_fn
from causalfault.rag.pipeline import AppConfig

ROOT = Path(__file__).resolve().parents[1]


def local_or_hub(folder: str, hub: str, min_bytes: float) -> str:
    d = ROOT / "models" / folder
    w = d / "model.safetensors"
    if w.exists() and w.stat().st_size > min_bytes:
        return str(d)
    idx = d / "model.safetensors.index.json"  # sharded checkpoint: all shards must be present
    if idx.exists():
        shards = set(json.loads(idx.read_text())["weight_map"].values())
        if all((d / s).exists() for s in shards):
            return str(d)
    return hub


CONFIGS = {
    "H1": AppConfig("H1", "Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=24),
    "H2": AppConfig("H2", local_or_hub("Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", 3e9),
                    max_new_tokens=24),
    "H3": AppConfig("H3", local_or_hub("SmolLM2-1.7B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                                       3.3e9), max_new_tokens=24, quantize="8bit"),
}
CONFIGS["H8"] = AppConfig("H8", local_or_hub("Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct", 0),
                         max_new_tokens=24, quantize="4bit")  # Qwen2.5-3B, 4-bit NF4 (~2 GB)
# quantisation controls: the same Qwen2.5-1.5B weights as H2 in 8-bit and 4-bit
CONFIGS["H9"] = AppConfig("H9", CONFIGS["H2"].model_id, max_new_tokens=24, quantize="8bit")
CONFIGS["H10"] = AppConfig("H10", CONFIGS["H2"].model_id, max_new_tokens=24, quantize="4bit")
for _k, _v in list(CONFIGS.items()):  # MuSiQue configs M1-M3 mirror H1-H3
    CONFIGS["M" + _k[1:]] = AppConfig("M" + _k[1:], _v.model_id, max_new_tokens=_v.max_new_tokens,
                                      quantize=_v.quantize)
COSTS = {"topk_too_small": 1.0, "chunking_misconfig": 2.0, "reranker_order_bug": 2.0,
         "context_window_truncation": 1.0, "prompt_template_bug": 1.0, "strict_output_parser": 1.0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["H1", "H2", "H3"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results/hotpot")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--design", default="full", choices=["full", "pairwise"])
    ap.add_argument("--skip-run", action="store_true")
    ap.add_argument("--dataset", default="hotpot", choices=["hotpot", "musique"])
    ap.add_argument("--repair-configs", nargs="*", default=None,
                    help="configs to run the repair search for (default: all; needs full design)")
    args = ap.parse_args()
    out = Path(args.out)
    cfgs = {c: CONFIGS[c] for c in args.configs}
    eng = CausalFault(cfgs, faults=HOTPOT_FAULTS, results_dir=out, batch_size=args.batch,
                      app_factory=HotpotRAGApp, items_fn=hotpot_items_fn(args.n, dataset=args.dataset),
                      trace_limit=5)
    t0 = time.time()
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
            print(f"\n== {c}: {cfgs[c].model_id} {cfgs[c].quantize}")
            data.update(eng.discover_interactions(configurations=[c], design=args.design))
    an = eng.analyze_interactions(data, reference=args.configs[0], n_boot=100)
    print("\nhealthy F1:", {c: round(v, 3) for c, v in an["baseline"].items()})
    for c, m in an["mains"].items():
        print(f"  mains {c}: " + ", ".join(f"{k.split('_')[0]}={v['effect']:+.2f}" for k, v in m.items()))
    print("supported interactions (Holm):")
    for p in sorted(an["pairs"], key=lambda r: (r["config"], r["I"])):
        if p["verdict"] == "interaction_supported":
            print(f"  {p['config']}: {p['pair'][0]} x {p['pair'][1]}  I={p['I']:+.3f} "
                  f"[{p['ci'][0]:+.3f},{p['ci'][1]:+.3f}] logit_ok={p['logit_consistent']}")
    print("configuration shifts (Holm):")
    for s in an["shifts"]:
        if s["verdict"] == "interaction_supported":
            print(f"  {s['from']}->{s['to']}: {s['pair']} {s['I_from']:+.3f} -> {s['I_to']:+.3f} "
                  f"Δ={s['delta']:+.3f} [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]")
    reps, scen = {}, []
    for c in (args.repair_configs if args.repair_configs is not None else args.configs):
        theta = round(0.8 * an["baseline"][c], 3)  # restore >= 80% of healthy quality
        reps[c] = eng.find_minimal_repair(c, eng.fault_names, COSTS, cd=data[c], threshold=theta)
        reps[c]["theta"] = theta
        print(f"repair {c} (θ={theta}): " + "; ".join(
            f"{k}: cost={v['cost']} verifs={v['verifications']}" for k, v in reps[c].items()
            if isinstance(v, dict)))
        scen += interaction_scenarios(data[c], an["pairs"])
    (out / "analysis.json").write_text(json.dumps(an, indent=2, default=str))
    (out / "repairs.json").write_text(json.dumps(reps, indent=2, default=str))
    write_scenarios(scen, out / "regression_scenarios.json")
    print(f"ledger: {eng.ledger.by_label()} chain_ok: {eng.ledger.verify_chain()}  "
          f"total {(time.time() - t0) / 60:.1f} min")
    eng.close()


if __name__ == "__main__":
    main()
