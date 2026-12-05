"""Do the conclusions depend on the quality oracle? (spec §8.5 — oracle validity)

Re-scores every recorded answer (results/rag/runs.jsonl; no new LLM calls) with a STRICT
binary oracle (normalised exact match or gold contained in the answer; no partial token-F1
credit) and re-runs the interaction / shift analysis.

Usage: python experiments/oracle_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import CellData, analyze_pairs, analyze_shifts
from causalfault.interventions.fault_injector import RAG_FAULTS
from causalfault.quality.oracles import REFUSAL, contains_gold, exact_match, quality
from causalfault.rag.kb import build_kb

ROOT = Path(__file__).resolve().parents[1]
NAMES = [f.name for f in RAG_FAULTS]


def strict(pred: str, gold: str) -> float:
    if pred.strip() == REFUSAL:
        return 0.0
    return max(exact_match(pred, gold), contains_gold(pred, gold))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    kb = build_kb()
    gold = {q.qid: q.answer for q in kb.qa}
    last: dict[tuple, dict] = {}
    for line in open(ROOT / "results" / "rag" / "runs.jsonl", encoding="utf-8"):
        r = json.loads(line)
        last[(r["config"], tuple(r["cell"]))] = r  # latest record per (config, cell)
    data = {"soft": {}, "strict": {}}
    for (cfg, cell), r in sorted(last.items()):
        for kind, fn in (("soft", quality), ("strict", strict)):
            cd = data[kind].setdefault(cfg, CellData(cfg, len(NAMES), NAMES, r["qids"]))
            cd.add(frozenset(cell), np.array([fn(a, gold[q]) for q, a in zip(r["qids"], r["answers"])]))
    out = {}
    for kind, ds in data.items():
        pairs = {c: {f.names: f for f in analyze_pairs(cd)} for c, cd in ds.items()}
        sup = {c: sorted(" x ".join(n) for n, f in p.items()
                         if f.verdict.value == "interaction_supported") for c, p in pairs.items()}
        shifts = []
        for c in ds:
            if c != "C1":
                shifts += [s for s in analyze_shifts(ds["C1"], ds[c])
                           if s["verdict"] == "interaction_supported"]
        key = ("retrieval_degradation", "context_truncation")
        out[kind] = {
            "baseline": {c: cd.mean(frozenset()) for c, cd in ds.items()},
            "supported": sup,
            "main_pair_I": {c: [p[key].estimate.estimate, p[key].estimate.ci_low,
                                p[key].estimate.ci_high] for c, p in pairs.items()},
            "shifts": [{"from": s["from"], "to": s["to"], "pair": s["pair"], "delta": s["delta"],
                        "ci": s["ci"]} for s in shifts],
        }
        print(f"\n== oracle = {kind}")
        print("  healthy:", {c: round(v, 3) for c, v in out[kind]["baseline"].items()})
        for c in sorted(sup):
            I = out[kind]["main_pair_I"][c]
            print(f"  {c}: retrieval x truncation I={I[0]:+.3f} [{I[1]:+.3f},{I[2]:+.3f}] | "
                  f"supported: {sup[c]}")
        for s in out[kind]["shifts"]:
            print(f"  SHIFT {s['from']}->{s['to']} {s['pair']} Δ={s['delta']:+.3f} "
                  f"[{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]")
    out_path = ROOT / "results" / "oracle_validation" / "sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\nwrote", out_path)


if __name__ == "__main__":
    main()
