"""Large API models on HotpotQA (generalisation check under free-tier quotas).

    H4  Qwen3.8-27B        (Groq; same family as H1/H2, ~18x larger than 1.5B)
    H5  gpt-oss-120B       (Groq; OpenAI open-weights, reasoning_effort=low)
    H6  Gemini-3.5-Flash-Lite (Google AI Studio; closed frontier model)
    H7  Gemma-4-31B-it     (Google AI Studio; open weights; often capacity-limited)

Design: pairwise (22 fault cells; 16 unique LLM inputs) on a fixed random subset of 60 of
the 300 HotpotQA questions used for H1-H3, so every comparison is paired by question.
~960 calls per model fits a 1,000-requests/day free quota. No repair search (it needs
cells outside the pairwise design).

Usage:
  python experiments/run_hotpot_api.py --config H4          # run one model (own cache/dir)
  python experiments/run_hotpot_api.py --analyze            # combine with H1-H3 and analyse
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import (
    CellData,
    analyze_pairs,
    analyze_shifts,
    main_effects,
)
from causalfault.core.engine import CausalFault
from causalfault.rag.hotpot import HOTPOT_FAULTS, HotpotRAGApp, load_hotpot
from causalfault.rag.pipeline import AppConfig

ROOT = Path(__file__).resolve().parents[1]
API = {"H4": AppConfig("H4", "groq:qwen/qwen3.8-27b", max_new_tokens=24),
       "H5": AppConfig("H5", "groq:openai/gpt-oss-120b", max_new_tokens=24),
       "H6": AppConfig("H6", "google:gemini-3.5-flash-lite", max_new_tokens=24),
       "H7": AppConfig("H7", "google:gemma-4-31b-it", max_new_tokens=24)}
N_SUBSET, SEED = 60, 2026


def subset_items():
    items = load_hotpot(300)
    idx = sorted(np.random.default_rng(SEED).choice(len(items), N_SUBSET, replace=False))
    return [items[i] for i in idx]


def run(cfg_name: str) -> None:
    out = ROOT / "results" / f"hotpot_api_{cfg_name}"
    items = subset_items()
    eng = CausalFault({cfg_name: API[cfg_name]}, faults=HOTPOT_FAULTS, results_dir=out,
                      app_factory=HotpotRAGApp, items_fn=lambda _kb: items, trace_limit=3)
    eng.discover_interactions(configurations=[cfg_name], design="pairwise")
    eng.close()
    print("done", cfg_name)


def analyze() -> None:
    qids = [i.qid for i in subset_items()]
    data = {}
    full = ROOT / "results" / "hotpot" / "celldata"
    for c in ("H1", "H2", "H3"):
        cd = CellData.from_json(json.loads((full / f"{c}.json").read_text()))
        pos = {q: n for n, q in enumerate(cd.query_ids)}
        data[c] = cd.subset_queries(np.array([pos[q] for q in qids]))
    for c in API:
        p = ROOT / "results" / f"hotpot_api_{c}" / "celldata" / f"{c}.json"
        if p.exists():
            data[c] = CellData.from_json(json.loads(p.read_text()))
    out = {"n_questions": len(qids), "configs": {}, "pairs": [], "shifts": []}
    for c, cd in data.items():
        out["configs"][c] = {"healthy": cd.mean(frozenset()),
                             "mains": {cd.fault_names[i]: e.estimate
                                       for i, e in main_effects(cd).items()}}
        out["pairs"] += [f.as_dict() for f in analyze_pairs(cd)]
    for a, b in (("H2", "H4"), ("H1", "H4"), ("H2", "H5"), ("H3", "H5"), ("H2", "H6"), ("H2", "H7")):
        if a in data and b in data:
            out["shifts"] += analyze_shifts(data[a], data[b])
    key = {"reranker_order_bug", "context_window_truncation"}
    print(f"paired subset: {len(qids)} HotpotQA questions")
    for c, v in out["configs"].items():
        p = next(x for x in out["pairs"] if x["config"] == c and set(x["pair"]) == key)
        print(f"  {c}: healthy F1 {v['healthy']:.3f} | reranker x truncation I={p['I']:+.3f} "
              f"[{p['ci'][0]:+.3f},{p['ci'][1]:+.3f}] {p['verdict']}")
    print("supported interactions:")
    for p in out["pairs"]:
        if p["verdict"] == "interaction_supported":
            print(f"  {p['config']}: {p['pair'][0]} x {p['pair'][1]} I={p['I']:+.3f}")
    print("supported shifts:")
    for s in out["shifts"]:
        if s["verdict"] == "interaction_supported":
            print(f"  {s['from']}->{s['to']}: {s['pair']} Δ={s['delta']:+.3f}")
    (ROOT / "results" / "hotpot_api_analysis.json").write_text(json.dumps(out, indent=2, default=str))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(API))
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.config:
        run(a.config)
    if a.analyze:
        analyze()


if __name__ == "__main__":
    main()
