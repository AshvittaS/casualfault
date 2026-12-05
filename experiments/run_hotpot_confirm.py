"""Confirmatory run for the large API models on ALL 300 HotpotQA questions (paired with H1-H3).

Pre-specified family of two tests (stated before running):
  T1  prompt_template_bug x strict_output_parser   (headline: sub-additive -> compounding with scale)
  T2  reranker_order_bug x context_window_truncation (compounding pair from the local models)

Cells: {}, {T}, {P}, {T,P}, {R}, {C}, {R,C}. P acts after the LLM, so {P} and {T,P} reuse the
generations of {} and {T}: only 5 cells need model calls. The template-x-parser group runs
first so that a partial daily quota already yields the headline test. Generations are shared
with the 60-question runs through the response cache (same model id => same cache keys).

Usage:
  python experiments/run_hotpot_confirm.py --config H4      # run/resume one API model
  python experiments/run_hotpot_confirm.py --analyze        # confirmatory analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


from causalfault.causal_engine.effects import CellData, analyze_shifts, pair_estimates
from causalfault.causal_engine.interaction_analyzer import holm_adjust, t_p_value
from causalfault.core.engine import CausalFault
from causalfault.rag.hotpot import HOTPOT_FAULTS, HotpotRAGApp, load_hotpot
from causalfault.rag.pipeline import AppConfig

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"H4": "groq:qwen/qwen3.8-27b", "H5": "groq:openai/gpt-oss-120b",
          "H6": "google:gemini-3.5-flash-lite", "H7": "google:gemma-4-31b-it"}
NAMES = [f.name for f in HOTPOT_FAULTS]
T, P = NAMES.index("prompt_template_bug"), NAMES.index("strict_output_parser")
R, C = NAMES.index("reranker_order_bug"), NAMES.index("context_window_truncation")
GROUPS = {"tp": [frozenset(), frozenset({T}), frozenset({P}), frozenset({T, P})],
          "rc": [frozenset({R}), frozenset({C}), frozenset({R, C})]}
TESTS = {"T1 template x parser": (T, P), "T2 reranker x truncation": (R, C)}


def out_path(base: str) -> Path:
    return ROOT / "results" / f"hotpot_api_{base}" / "celldata" / f"{base}C.json"


def run(base: str) -> None:
    name = f"{base}C"
    cfg = AppConfig(name, MODELS[base], max_new_tokens=24)
    items = load_hotpot(300)
    eng = CausalFault({name: cfg}, faults=HOTPOT_FAULTS,
                      results_dir=ROOT / "results" / f"hotpot_api_{base}",
                      app_factory=HotpotRAGApp, items_fn=lambda _kb: items, trace_limit=2)
    partial = ROOT / "results" / f"hotpot_api_{base}" / "celldata" / f"{name}_partial.json"
    for g in ("tp", "rc"):
        cd = eng.run_cells(name, GROUPS[g], seed=0)
        prev = CellData.from_json(json.loads(partial.read_text())) if partial.exists() else None
        if prev:
            cd.cells = {**prev.cells, **cd.cells}
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(cd.to_json()))
        print(f"{name}: group {g} complete", flush=True)
    partial.replace(out_path(base))
    eng.close()
    print("done", name)


def load_full(cfg: str) -> CellData | None:
    p = ROOT / "results" / "hotpot" / "celldata" / f"{cfg}.json"
    return CellData.from_json(json.loads(p.read_text())) if p.exists() else None


def analyze() -> None:
    out = {"family": list(TESTS), "models": {}, "shifts": []}
    ref = {c: load_full(c) for c in ("H1", "H2", "H3")}
    for base in MODELS:
        for p in (out_path(base), out_path(base).with_name(f"{base}C_partial.json")):
            if p.exists():
                cd = CellData.from_json(json.loads(p.read_text()))
                break
        else:
            continue
        est = pair_estimates(cd)
        keys = [(n, tuple(sorted(pr))) for n, pr in TESTS.items() if tuple(sorted(pr)) in est]
        ps = [t_p_value(est[k]) for _, k in keys]
        adj = holm_adjust(ps + [1.0] * (len(TESTS) - len(ps)))[: len(ps)]
        res = {}
        for (n, k), pa in zip(keys, adj):
            e = est[k]
            res[n] = {"I": e.estimate, "ci": [e.ci_low, e.ci_high], "p_holm2": pa,
                      "n": e.n_per_cell[0], "supported": pa < 0.05 and abs(e.estimate) >= 0.05}
        out["models"][base] = {"model": MODELS[base], "complete": out_path(base).exists(),
                               "healthy": cd.mean(frozenset()), "tests": res}
        for rc_name, rcd in ref.items():
            if rcd is None:
                continue
            for s in analyze_shifts(rcd, cd):
                if tuple(sorted(NAMES.index(x) for x in s["pair"])) in {tuple(sorted(v)) for v in TESTS.values()}:
                    out["shifts"].append({"from": rc_name, "to": base, **{k: s[k] for k in ("pair", "I_from", "I_to", "delta", "ci", "p", "p_adj", "verdict")}})
    (ROOT / "results" / "hotpot_confirm.json").write_text(json.dumps(out, indent=2, default=str))
    for b, m in out["models"].items():
        print(f"{b} {m['model']} ({'complete' if m['complete'] else 'partial'}) healthy F1 {m['healthy']:.3f}")
        for n, r in m["tests"].items():
            print(f"   {n}: I={r['I']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] n={r['n']} "
                  f"Holm(2)={r['p_holm2']:.1e} {'SUPPORTED' if r['supported'] else ''}")
    for s in out["shifts"]:
        if s["verdict"] == "interaction_supported":
            print(f"   shift {s['from']}->{s['to']} {' x '.join(s['pair'])}: {s['I_from']:+.3f} -> {s['I_to']:+.3f} Δ={s['delta']:+.3f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(MODELS))
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.config:
        run(a.config)
    if a.analyze:
        analyze()


if __name__ == "__main__":
    main()
