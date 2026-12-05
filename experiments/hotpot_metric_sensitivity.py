"""Metric sensitivity on HotpotQA: are the interaction findings robust to F1 vs exact match?

Re-scores every recorded answer (results/hotpot/runs.jsonl; no new LLM calls) with the official
exact-match metric and re-runs the pairwise analysis and configuration shifts.

Usage: python experiments/hotpot_metric_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import CellData, analyze_pairs, analyze_shifts
from causalfault.rag.hotpot import HOTPOT_FAULTS, hotpot_em, hotpot_f1, load_hotpot, load_musique

ROOT = Path(__file__).resolve().parents[1]
NAMES = [f.name for f in HOTPOT_FAULTS]


def main() -> None:
    import argparse
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpot", choices=["hotpot", "musique"])
    ds = ap.parse_args().dataset
    items = load_musique(300) if ds == "musique" else load_hotpot(300)
    gold = {i.qid: (i.answer, *i.aliases) for i in items}
    ref = "M1" if ds == "musique" else "H1"
    latest: dict = {}
    done = {p.stem for p in (ROOT / "results" / ds / "celldata").glob("*.json")}  # completed configs
    for line in open(ROOT / "results" / ds / "runs.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["config"] in done:
            latest[(r["config"], tuple(r["cell"]))] = r
    data = {"f1": {}, "em": {}}
    for (cfg, cell), r in sorted(latest.items()):
        for kind, fn in (("f1", hotpot_f1), ("em", hotpot_em)):
            cd = data[kind].setdefault(cfg, CellData(cfg, len(NAMES), NAMES, r["qids"]))
            cd.add(frozenset(cell), np.array([max(fn(a, g) for g in gold[q])
                                              for q, a in zip(r["qids"], r["answers"])]))
    out = {}
    for kind, dsets in data.items():
        sup = {c: sorted(" x ".join(f.names) for f in analyze_pairs(cd)
                         if f.verdict.value == "interaction_supported") for c, cd in dsets.items()}
        shifts = []
        for c in dsets:
            if c != ref:
                shifts += [f"{s['from']}->{s['to']} {' x '.join(s['pair'])} {s['delta']:+.3f}"
                           for s in analyze_shifts(dsets[ref], dsets[c])
                           if s["verdict"] == "interaction_supported"]
        out[kind] = {"healthy": {c: cd.mean(frozenset()) for c, cd in dsets.items()},
                     "supported": sup, "shifts": shifts}
    agree = {}
    for c in out["f1"]["supported"]:
        a, b = set(out["f1"]["supported"][c]), set(out["em"]["supported"][c])
        agree[c] = {"both": sorted(a & b), "f1_only": sorted(a - b), "em_only": sorted(b - a)}
    out["agreement"] = agree
    for kind in ("f1", "em"):
        print(f"\n== metric = {kind}  healthy " + str({c: round(v, 3) for c, v in out[kind]['healthy'].items()}))
        for c, s in out[kind]["supported"].items():
            print(f"  {c}: {s}")
        for s in out[kind]["shifts"]:
            print("  SHIFT", s)
    print("\nagreement:", json.dumps(agree, indent=1))
    p = ROOT / "results" / ds / "metric_sensitivity.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
