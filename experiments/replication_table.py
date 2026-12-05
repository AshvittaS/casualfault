"""Cross-dataset / cross-model replication of interaction findings (main evidence table).

For every fault pair: the interaction estimate and Holm verdict in every completed
configuration of HotpotQA (H*) and MuSiQue (M*), plus the configuration shifts relative to
the smallest model of each dataset. A finding "replicates" when the same pair is Holm-supported
with the same sign in >= 2 configurations, or when the same shift direction is supported on
both datasets.

Output: results/replication.json and results/replication.md

Usage: python experiments/replication_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from causalfault.causal_engine.effects import CellData, analyze_pairs, analyze_shifts

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"H1": "Qwen2.5-0.5B", "H2": "Qwen2.5-1.5B", "H3": "SmolLM2-1.7B (8-bit)",
          "H8": "Qwen2.5-3B (4-bit)", "H9": "Qwen2.5-1.5B (8-bit)", "H10": "Qwen2.5-1.5B (4-bit)",
          "H4": "Qwen3.8-27B (API)", "H5": "gpt-oss-120B (API)",
          "H6": "Gemini-3.5-Flash-Lite (API)", "H7": "Gemma-4-31B (API)"}
SHORT = {"topk_too_small": "top-k", "chunking_misconfig": "chunking",
         "reranker_order_bug": "reranker-order", "context_window_truncation": "truncation",
         "prompt_template_bug": "template", "strict_output_parser": "strict-parser"}


def cfg_key(c: str) -> tuple[str, int]:
    return (c[0], int(c[1:]) if c[1:].isdigit() else 999)


def load(dataset: str) -> dict[str, CellData]:
    out = {}
    for p in sorted((ROOT / "results" / dataset / "celldata").glob("*.json"), key=lambda x: cfg_key(x.stem)):
        out[p.stem] = CellData.from_json(json.loads(p.read_text()))
    return out


def name(cfg: str) -> str:
    return MODELS.get("H" + cfg[1:], cfg)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = {"hotpot": load("hotpot"), "musique": load("musique")}

    rows = {}
    for ds, cds in data.items():
        for c, cd in cds.items():
            for f in analyze_pairs(cd):
                key = tuple(sorted(f.names))
                rows.setdefault(key, {})[f"{ds}:{c}"] = {
                    "I": f.estimate.estimate, "ci": [f.estimate.ci_low, f.estimate.ci_high],
                    "verdict": f.verdict.value, "logit_consistent": f.logit_consistent}
    shifts = []
    for ds, cds in data.items():
        ordered = sorted(cds, key=cfg_key)
        ref = ordered[0]  # smallest model (H1 / M1)
        for c in ordered:
            if c != ref:
                for s in analyze_shifts(cds[ref], cds[c]):
                    if s["verdict"] == "interaction_supported":
                        shifts.append({"dataset": ds, "from": ref, "to": c, "pair": s["pair"],
                                       "delta": s["delta"], "ci": s["ci"]})
    # replication summary
    summary = []
    for key, cols in rows.items():
        sup = {k: v for k, v in cols.items() if v["verdict"] == "interaction_supported"}
        signs = {("+" if v["I"] > 0 else "-") for v in sup.values()}
        sh = [s for s in shifts if tuple(sorted(s["pair"])) == key]
        sh_ds = {(s["dataset"], "+" if s["delta"] > 0 else "-") for s in sh}
        shift_both = any((("hotpot", d) in sh_ds and ("musique", d) in sh_ds) for d in "+-")
        summary.append({"pair": list(key), "supported_in": sorted(sup), "n_supported": len(sup),
                        "sign_consistent": len(signs) == 1 if sup else None,
                        "datasets": sorted({k.split(":")[0] for k in sup}),
                        "shifts": len(sh), "shift_same_direction_both_datasets": shift_both})
    summary.sort(key=lambda r: (-(r["shift_same_direction_both_datasets"]), -r["n_supported"]))
    out = {"configs": {ds: {c: name(c) for c in cds} for ds, cds in data.items()},
           "pairs": {" x ".join(k): v for k, v in rows.items()}, "shifts": shifts,
           "summary": summary}
    (ROOT / "results" / "replication.json").write_text(json.dumps(out, indent=2))

    cols = [f"{ds}:{c}" for ds, cds in data.items() for c in sorted(cds, key=cfg_key)]
    L = ["# Cross-dataset replication of fault interactions", "",
         "Cells: interaction I (Holm-supported in **bold**; `~` = additive within ±0.05; "
         "blank = inconclusive). HotpotQA H*, MuSiQue M*.", "",
         "| Pair | " + " | ".join(f"{c.split(':')[1]} ({name(c.split(':')[1])})" for c in cols) +
         " | replicates? |", "|---" * (len(cols) + 2) + "|"]
    for r in summary:
        key = tuple(r["pair"])
        cells = []
        for c in cols:
            v = rows[key].get(c)
            if v is None:
                cells.append("–")
            elif v["verdict"] == "interaction_supported":
                cells.append(f"**{v['I']:+.2f}**")
            elif v["verdict"] == "no_interaction":
                cells.append("~")
            else:
                cells.append(f"{v['I']:+.2f}")
        rep = []
        if r["n_supported"] >= 2 and r["sign_consistent"]:
            rep.append(f"{r['n_supported']} models, same sign")
        if r["shift_same_direction_both_datasets"]:
            rep.append("shift on both datasets")
        L.append(f"| {SHORT[key[0]]} × {SHORT[key[1]]} | " + " | ".join(cells) + f" | {'; '.join(rep) or '–'} |")
    L += ["", "## Supported configuration shifts (vs the smallest model of each dataset)", "",
          "| Dataset | Change | Pair | ΔI | 95% CI |", "|---|---|---|---|---|"]
    for s in sorted(shifts, key=lambda s: (s["pair"], s["dataset"])):
        L.append(f"| {s['dataset']} | {name(s['from'])} → {name(s['to'])} | "
                 f"{SHORT[s['pair'][0]]} × {SHORT[s['pair'][1]]} | {s['delta']:+.3f} | "
                 f"[{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}] |")
    (ROOT / "results" / "replication.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
