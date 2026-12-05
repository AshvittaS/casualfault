"""Extract mechanistic format-compliance statistics and real paired counterfactual examples
from recorded runs (results/hotpot, results/hotpot_api_H4..H6).

Output: results/qualitative_examples.json

Usage: python experiments/qualitative_examples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from causalfault.interventions.fault_injector import FaultInjector
from causalfault.rag.hotpot import ANSWER_RE, HOTPOT_FAULTS, HotpotRAGApp, load_hotpot
from causalfault.rag.llm import GenParams, ResponseCache
from causalfault.rag.pipeline import AppConfig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
NAMES = [f.name for f in HOTPOT_FAULTS]
T_NAME, P_NAME = "prompt_template_bug", "strict_output_parser"
R_NAME, C_NAME = "reranker_order_bug", "context_window_truncation"


def load_latest(runs_path: Path, cfg_filter: str | None = None) -> dict[tuple[str, tuple[str, ...]], dict]:
    latest = {}
    with open(runs_path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if cfg_filter and r["config"] != cfg_filter:
                continue
            latest[(r["config"], tuple(sorted(r["faults"])))] = r
    return latest


def compliance_from_cache(items, cfg: AppConfig, cache: ResponseCache) -> dict[str, float]:
    """Measure raw LLM `Answer:` compliance rate in healthy {} and template-bug {T}."""
    app = HotpotRAGApp(None, None, cfg)
    params = GenParams(max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature, seed=cfg.seed)
    mid = f"{cfg.model_id}@{cfg.quantize}" if cfg.quantize in ("8bit", "4bit") else cfg.model_id
    out = {}
    for label, active in [("healthy", set()), ("template_bug", {T_NAME})]:
        inj = FaultInjector.from_specs(HOTPOT_FAULTS, active=active)
        hits, ok = 0, 0
        for it in items:
            msgs = app._pre(it, inj)[3]
            raw = cache.get(ResponseCache.make_key(mid, params, msgs))
            if raw is not None:
                hits += 1
                if ANSWER_RE.search(raw):
                    ok += 1
        out[label] = round(ok / hits, 4) if hits else None
    return out


def cell_map(latest, cfg: str, faults: tuple[str, ...]) -> dict[str, tuple[str, float]]:
    r = latest.get((cfg, tuple(sorted(faults))))
    if not r:
        return {}
    return {q: (a, float(y)) for q, a, y in zip(r["qids"], r["answers"], r["y"])}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    items = load_hotpot(300)
    qmeta = {it.qid: it for it in items}

    hp_latest = load_latest(RESULTS / "hotpot" / "runs.jsonl")
    hp_cache = ResponseCache(RESULTS / "hotpot" / "llm_cache.sqlite")

    from experiments.run_hotpot_api import API, subset_items
    from experiments.run_hotpot_confirm import MODELS as CONF_MODELS
    from experiments.run_hotpot_experiment import CONFIGS

    compliance = {}
    for c in ("H1", "H2", "H9", "H10", "H3", "H8"):
        comp = compliance_from_cache(items, CONFIGS[c], hp_cache)
        # Also compute empty-answer rate in {P} and {T, P} from runs.jsonl
        p_cell = cell_map(hp_latest, c, (P_NAME,))
        tp_cell = cell_map(hp_latest, c, (T_NAME, P_NAME))
        comp["parser_nonempty_rate"] = round(sum(1 for a, _ in p_cell.values() if a != "") / len(p_cell), 4)
        comp["both_nonempty_rate"] = round(sum(1 for a, _ in tp_cell.values() if a != "") / len(tp_cell), 4)
        comp["n"] = len(p_cell)
        compliance[c] = comp

    sub60 = subset_items()
    for c in ("H4", "H5", "H6"):
        api_latest = load_latest(RESULTS / f"hotpot_api_{c}" / "runs.jsonl", c)
        api_cache = ResponseCache(RESULTS / f"hotpot_api_{c}" / "llm_cache.sqlite")
        comp = compliance_from_cache(sub60, API[c], api_cache)
        p_cell = cell_map(api_latest, c, (P_NAME,))
        tp_cell = cell_map(api_latest, c, (T_NAME, P_NAME))
        comp["parser_nonempty_rate"] = round(sum(1 for a, _ in p_cell.values() if a != "") / len(p_cell), 4)
        comp["both_nonempty_rate"] = round(sum(1 for a, _ in tp_cell.values() if a != "") / len(tp_cell), 4)
        comp["n"] = len(p_cell)
        compliance[c] = comp

    for c_base, c_conf in (("H4", "H4C"), ("H5", "H5C"), ("H6", "H6C")):
        c_lat = load_latest(RESULTS / f"hotpot_api_{c_base}" / "runs.jsonl", c_conf)
        c_cache = ResponseCache(RESULTS / f"hotpot_api_{c_base}" / "llm_cache.sqlite")
        comp = compliance_from_cache(items, AppConfig(c_conf, CONF_MODELS[c_base], max_new_tokens=24), c_cache)
        p_cell = cell_map(c_lat, c_conf, (P_NAME,))
        tp_cell = cell_map(c_lat, c_conf, (T_NAME, P_NAME))
        comp["parser_nonempty_rate"] = round(sum(1 for a, _ in p_cell.values() if a != "") / len(p_cell), 4)
        comp["both_nonempty_rate"] = round(sum(1 for a, _ in tp_cell.values() if a != "") / len(tp_cell), 4)
        comp["n"] = len(p_cell)
        compliance[c_conf] = comp

    print("=== FORMAT COMPLIANCE (`Answer:` prefix) ===")
    for k, v in compliance.items():
        print(f"  {k:<4} n={v['n']:<3} healthy={v['healthy']}  template_bug={v['template_bug']}  "
              f"{{P}} non-empty={v['parser_nonempty_rate']}  {{T,P}} non-empty={v['both_nonempty_rate']}")

    # Case 1: emergent compounding reranker x truncation in H2
    c0 = cell_map(hp_latest, "H2", ())
    cr = cell_map(hp_latest, "H2", (R_NAME,))
    cc = cell_map(hp_latest, "H2", (C_NAME,))
    crc = cell_map(hp_latest, "H2", (R_NAME, C_NAME))
    case1 = []
    for q in c0:
        if c0[q][1] >= 0.99 and cr[q][1] >= 0.99 and cc[q][1] >= 0.99 and crc[q][1] == 0.0:
            it = qmeta[q]
            case1.append({"qid": q, "question": it.question, "gold": it.answer,
                          "healthy": c0[q], "reranker": cr[q], "truncation": cc[q], "both": crc[q]})
    h4c_latest = load_latest(RESULTS / "hotpot_api_H4" / "runs.jsonl", "H4C")
    h5c_latest = load_latest(RESULTS / "hotpot_api_H5" / "runs.jsonl", "H5C")
    h6c_latest = load_latest(RESULTS / "hotpot_api_H6" / "runs.jsonl", "H6C")
    # 4-cell decomposition for template x parser across every model
    decomp = {}
    for c, lat in [("H1", hp_latest), ("H2", hp_latest), ("H9", hp_latest), ("H10", hp_latest),
                   ("H3", hp_latest), ("H8", hp_latest),
                   ("H4C", h4c_latest), ("H5C", h5c_latest), ("H6C", h6c_latest)]:
        m0, mt, mp, mtp = (cell_map(lat, c, f) for f in ((), (T_NAME,), (P_NAME,), (T_NAME, P_NAME)))
        if not m0:
            continue
        qs = list(m0)
        decomp[c] = {
            "n": len(qs),
            "y00": round(sum(m0[q][1] for q in qs) / len(qs), 4),
            "yT": round(sum(mt[q][1] for q in qs) / len(qs), 4),
            "yP": round(sum(mp[q][1] for q in qs) / len(qs), 4),
            "yTP": round(sum(mtp[q][1] for q in qs) / len(qs), 4),
        }
    for c in ("H4", "H5", "H6"):
        lat = load_latest(RESULTS / f"hotpot_api_{c}" / "runs.jsonl", c)
        m0, mt, mp, mtp = (cell_map(lat, c, f) for f in ((), (T_NAME,), (P_NAME,), (T_NAME, P_NAME)))
        qs = list(m0)
        decomp[c] = {
            "n": len(qs),
            "y00": round(sum(m0[q][1] for q in qs) / len(qs), 4),
            "yT": round(sum(mt[q][1] for q in qs) / len(qs), 4),
            "yP": round(sum(mp[q][1] for q in qs) / len(qs), 4),
            "yTP": round(sum(mtp[q][1] for q in qs) / len(qs), 4),
        }

    # Case 2a: H2 masking examples (d_H2 >= +0.8) and Case 2b: H6C compounding examples (d_H6C <= -0.4)
    h2_0, h2_t, h2_p, h2_tp = (cell_map(hp_latest, "H2", f) for f in ((), (T_NAME,), (P_NAME,), (T_NAME, P_NAME)))
    h6_0, h6_t, h6_p, h6_tp = (cell_map(h6c_latest, "H6C", f) for f in ((), (T_NAME,), (P_NAME,), (T_NAME, P_NAME)))
    h10_0, h10_t, h10_p, h10_tp = (cell_map(hp_latest, "H10", f) for f in ((), (T_NAME,), (P_NAME,), (T_NAME, P_NAME)))
    case2_mask, case2_comp = [], []
    for q in h6_0:
        d_h2 = h2_tp[q][1] - h2_t[q][1] - h2_p[q][1] + h2_0[q][1]
        d_h6 = h6_tp[q][1] - h6_t[q][1] - h6_p[q][1] + h6_0[q][1]
        d_h10 = h10_tp[q][1] - h10_t[q][1] - h10_p[q][1] + h10_0[q][1]
        it = qmeta[q]
        rec = {
            "qid": q, "question": it.question, "gold": it.answer,
            "d_H2": round(d_h2, 3), "d_H10": round(d_h10, 3), "d_H6C": round(d_h6, 3),
            "H2_fp16": {"healthy": h2_0[q], "template": h2_t[q], "parser": h2_p[q], "both": h2_tp[q]},
            "H10_4bit": {"healthy": h10_0[q], "template": h10_t[q], "parser": h10_p[q], "both": h10_tp[q]},
            "H6C_gemini": {"healthy": h6_0[q], "template": h6_t[q], "parser": h6_p[q], "both": h6_tp[q]},
        }
        if d_h2 >= 0.8 and h2_t[q][1] == 0.0 and h2_p[q][1] == 0.0:
            case2_mask.append(rec)
        if d_h6 <= -0.4 and h6_0[q][1] >= 0.99 and h6_p[q][1] >= 0.99:
            case2_comp.append(rec)
    case2_mask.sort(key=lambda r: (-r["d_H2"], r["d_H6C"]))
    case2_comp.sort(key=lambda r: (r["d_H6C"], -r["d_H2"]))

    out = {"compliance": compliance, "template_parser_cells": decomp,
           "case1_reranker_truncation_H2": case1[:5],
           "case2_H2_masking": case2_mask[:5],
           "case2_H6C_compounding": case2_comp[:5],
           "counts": {"case1_total": len(case1), "case2_mask_total": len(case2_mask), "case2_comp_total": len(case2_comp)}}
    (RESULTS / "qualitative_examples.json").write_text(json.dumps(out, indent=2))
    print("\n=== 4-CELL MEANS FOR TEMPLATE x PARSER ===")
    for k, v in decomp.items():
        I_v = v["yTP"] - v["yT"] - v["yP"] + v["y00"]
        print(f"  {k:<4} y00={v['y00']:.3f}  yT={v['yT']:.3f}  yP={v['yP']:.3f}  yTP={v['yTP']:.3f}  I={I_v:+.3f}")
    print(f"\nCase 1 (H2 reranker x truncation d=-1.0): {len(case1)} questions")
    print(f"Case 2a (H2 masking d>=+0.8): {len(case2_mask)} questions; sample:", case2_mask[0] if case2_mask else None)
    print(f"Case 2b (H6C compounding d<=-0.4): {len(case2_comp)} questions; sample:", case2_comp[0] if case2_comp else None)


if __name__ == "__main__":
    main()
