"""Build results/REPORT.md (+ figures) from the raw result JSONs. Never edits raw results.

Usage: python experiments/make_report.py --results results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def fmt_ci(ci):
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def heatmaps(an: dict, out: Path, fault_names: list[str]) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    configs = sorted({p["config"] for p in an["pairs"]})
    k = len(fault_names)
    short = [f.split("_")[0][:6] + "_" + f.split("_")[1][:5] for f in fault_names]
    fig, axes = plt.subplots(1, len(configs), figsize=(5.2 * len(configs), 4.2), squeeze=False,
                             gridspec_kw={"wspace": 0.55})
    for ax, c in zip(axes[0], configs):
        m = np.full((k, k), np.nan)
        for p in an["pairs"]:
            if p["config"] != c:
                continue
            i, j = fault_names.index(p["pair"][0]), fault_names.index(p["pair"][1])
            m[i, j] = m[j, i] = p["I"]
        im = ax.imshow(m, cmap="RdBu", vmin=-0.6, vmax=0.6)
        for p in an["pairs"]:
            if p["config"] == c and p["verdict"] == "interaction_supported":
                i, j = fault_names.index(p["pair"][0]), fault_names.index(p["pair"][1])
                for a, b in ((i, j), (j, i)):
                    ax.text(b, a, "*", ha="center", va="center", fontsize=14)
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(short, rotation=60, fontsize=7)
        ax.set_yticklabels(short, fontsize=7)
        ax.set_title(f"I_ij in {c}  (* = Holm-supported)", fontsize=9)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8)
    path = out / "interaction_heatmaps.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path.name


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    R = Path(args.results)
    L: list[str] = ["# CausalFault — Results Report", "",
                    "Generated from raw result files by `experiments/make_report.py`. "
                    "All claims below are backed by intervention experiments; correlational "
                    "observations are labelled as such.", ""]

    # ---------------- RAG ----------------
    an = load(R / "rag" / "analysis.json")
    if an:
        cd0 = next((R / "rag" / "celldata").glob("*.json"))
        faults = json.loads(cd0.read_text())["fault_names"]
        L += ["## 1. Real RAG application (local LLMs, 240 fictional-KB questions, full 2^6 "
              "factorial per configuration)", ""]
        L += ["| Config | Healthy quality E[Y(0)] |", "|---|---|"]
        L += [f"| {c} | {v:.3f} |" for c, v in an["baseline"].items()]
        L += ["", "### Single-fault (main) effects", "",
              "| Config | " + " | ".join(faults) + " |", "|---" * (len(faults) + 1) + "|"]
        for c, m in an["mains"].items():
            L.append(f"| {c} | " + " | ".join(f"{m[f]['effect']:+.3f}" for f in faults) + " |")
        L += ["", "### RQ1 — Interactions supported after Holm correction (paired 2x2 contrasts)",
              "", "| Config | Fault i | Fault j | I_ij | 95% CI | Holm p | main_i | main_j | "
              "logit-consistent |", "|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(an["pairs"], key=lambda r: (r["config"], r["I"])):
            if p["verdict"] == "interaction_supported":
                L.append(f"| {p['config']} | {p['pair'][0]} | {p['pair'][1]} | {p['I']:+.3f} | "
                         f"{fmt_ci(p['ci'])} | {p['p_adj']:.1e} | {p['main_i']:+.3f} | "
                         f"{p['main_j']:+.3f} | {p['logit_consistent']} |")
        verd = {}
        for p in an["pairs"]:
            verd.setdefault(p["config"], {}).setdefault(p["verdict"], 0)
            verd[p["config"]][p["verdict"]] += 1
        L += ["", "Verdict counts per configuration (15 pairs each): " +
              "; ".join(f"{c}: {v}" for c, v in verd.items()), ""]
        hm = heatmaps(an, R, faults)
        if hm:
            L += [f"![interaction heatmaps]({hm})", ""]
        L += ["### RQ2 — Configuration-dependent interactions (ΔI = I(C) − I(C1), Holm)", "",
              "| From | To | Pair | I(from) | I(to) | ΔI | 95% CI | verdict |",
              "|---|---|---|---|---|---|---|---|"]
        for s in sorted(an["shifts"], key=lambda r: -abs(r["delta"])):
            if s["verdict"] == "interaction_supported" or abs(s["delta"]) > 0.1:
                L.append(f"| {s['from']} | {s['to']} | {' x '.join(s['pair'])} | "
                         f"{s['I_from']:+.3f} | {s['I_to']:+.3f} | {s['delta']:+.3f} | "
                         f"{fmt_ci(s['ci'])} | {s['verdict']} |")
        L += ["", "### C4 — Configuration-specific evidence (pairs supported anywhere)", "",
              "| Pair | holds in | absent (additive) in | inconclusive in | config-dependent | "
              "bootstrap stability |", "|---|---|---|---|---|---|"]
        for row in an["evidence"]:
            if row["holds_in"]:
                stab = ", ".join(f"{c}:{d['stability']:.2f}" for c, d in row["configs"].items())
                L.append(f"| {' x '.join(row['pair'])} | {', '.join(row['holds_in'])} | "
                         f"{', '.join(row['absent_in']) or '-'} | "
                         f"{', '.join(row['inconclusive_in']) or '-'} | "
                         f"{row['configuration_dependent']} | {stab} |")
        ho = [(c, h) for c, rows in an["higher_order"].items() for h in rows
              if h["p_adj"] < 0.05 and abs(h["estimate"]) >= 0.05]
        if ho:
            L += ["", "### Three-way interaction terms (Möbius, Holm p<0.05, |b|>=0.05)", "",
                  "| Config | Term | b | 95% CI |", "|---|---|---|---|"]
            L += [f"| {c} | {' x '.join(h['term'])} | {h['estimate']:+.3f} | {fmt_ci(h['ci'])} |"
                  for c, h in ho]
        if an.get("observational"):
            L += ["", "### Correlational trace observations (NOT causal; never used to decide)", "",
                  "| Config | Trace feature | rate | quality gap |", "|---|---|---|---|"]
            L += [f"| {o['config']} | {o['feature']} | {o['rate']:.2f} | {o['quality_gap']:+.3f} |"
                  for o in an["observational"]]
    rep = load(R / "rag" / "repairs.json")
    if rep:
        L += ["", "### RQ3 — Minimal repair on the RAG app (all six faults present)", "",
              "| Config | Strategy | cost | replay verifications | verified mean | repair set(s) |",
              "|---|---|---|---|---|---|"]
        for c, r in rep.items():
            for k, v in r.items():
                if k == "optimum_point_estimate":
                    continue
                sets = "; ".join("+".join(s) for s in v["repaired"])
                L.append(f"| {c} | {k} | {v['cost']} | {v['verifications']} | {v['mean']:.3f} | "
                         f"{sets} |")
            L.append(f"| {c} | *point-estimate optimum* | {r['optimum_point_estimate']['cost']} "
                     f"| – | – | {'+'.join(r['optimum_point_estimate']['repair'] or [])} |")
    dec = load(R / "rag" / "decisions.json")
    if dec:
        L += ["", "### L6 — Release decisions", "",
              "| Config | Active faults | Decision | mean | LCB | UCB | reproducibility |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {d['config']} | {', '.join(d['active_faults']) or '(none)'} | "
              f"**{d['decision']}** | {d['mean']:.3f} | {d['lcb']:.3f} | {d['ucb']:.3f} | "
              f"{d['reproducibility']:.2f} |" for d in dec]

    # ---------------- synthetic ----------------
    bd = load(R / "breakdown" / "breakdown.json")
    if bd:
        L += ["", "## 2. Estimator breakdown on synthetic SCMs (20 seeds/point, exact ground truth)",
              "", "Latent-scale truth = planted β; outcome-scale truth = exact E[Y] contrast "
              "after clipping/binarisation (what the estimator actually targets).", "",
              "| Sweep | Setting | method | F1 | FDR | CI cov. | ΔI F1 | outcome F1 | "
              "outcome CI cov. |", "|---|---|---|---|---|---|---|---|---|"]
        for r in bd:
            L.append(f"| {r['sweep']} | {r['setting']} | {r['method']} | {r['f1']:.2f}±"
                     f"{r['f1_sd']:.2f} | {r['fdr']:.2f} | {r['ci_coverage']:.2f} | "
                     f"{r.get('shift_f1', float('nan')):.2f} | {r.get('outcome_f1', float('nan')):.2f}"
                     f" | {r.get('outcome_ci_coverage', float('nan')):.2f} |")
        if (R / "breakdown" / "breakdown.png").exists():
            L += ["", "![breakdown](breakdown/breakdown.png)"]
    pl = load(R / "planner" / "planner.json")
    if pl:
        L += ["", "## 3. Experiment planning (C2)", ""]
        for part, title in (("synthetic", "synthetic k=8 (cost = cell executions)"),
                            ("rag", "RAG replay (cost = LLM-call units, partial replay)")):
            if part not in pl:
                continue
            L += [f"### {title}", ""]
            for setting, res in pl[part].items():
                if setting == "prior_matrix":
                    continue
                L += [f"**{setting}**", "", "| Strategy | F1 | precision | recall | cost |",
                      "|---|---|---|---|---|"]
                L += [f"| {s} | {m['f1']:.2f}±{m['f1_sd']:.2f} | {m['precision']:.2f} | "
                      f"{m['recall']:.2f} | {m['cost']:.0f} |" for s, m in res.items()]
                L.append("")
    st = load(R / "rag_stochastic" / "stochastic.json")
    if st:
        L += ["", "### RQ4 on the real LLM — sampled decoding (T=%.1f)" % st["temperature"], "",
              "| Seed | I(retrieval x truncation) | 95% CI | healthy | healthy decision (repro) | "
              "both-faults decision |", "|---|---|---|---|---|---|"]
        for r in st["rows"]:
            h, b = r["decisions"]["healthy"], r["decisions"]["both_faults"]
            L.append(f"| {r['seed']} | {r['I']:+.3f} | {fmt_ci(r['ci'])} | {r['healthy_mean']:.3f} | "
                     f"{h['decision']} ({h['reproducibility']:.2f}) | {b['decision']} |")
        L.append(f"\nI across seeds: {st['I_mean']:+.3f} ± {st['I_sd_across_seeds']:.3f} (SD).")
    REAL = (("hotpot", "1c. Real data: HotpotQA RAG with issue-tracker-grounded faults",
             "Official HotpotQA dev (distractor setting), 300 paired questions; full 2^6 factorial "
             "(H1-H3) or pairwise design (H8, and quantisation controls H9/H10 if run); faults "
             "modelled on LangChain/LlamaIndex/Haystack defect classes (docs/FAULT_TAXONOMY.md); "
             "score = official answer F1."),
            ("musique", "1d. Second real dataset: MuSiQue (2-4 hop)",
             "MuSiQue-Ans dev, 299 paired questions stratified by hop count; same pipeline and "
             "faults; score = max answer F1 over gold answer and aliases. Small models are near "
             "the floor here, which limits power."))
    for ds_dir, ds_title, ds_blurb in REAL:
      ha = load(R / ds_dir / "analysis.json")
      if ha:
        mains = next(iter(ha["mains"].values()))
        L += ["", f"## {ds_title}", "", ds_blurb, "",
              "| Config | healthy F1 | " + " | ".join(mains) + " |",
              "|---" * (2 + len(mains)) + "|"]
        for c, m in sorted(ha["mains"].items()):
            L.append(f"| {c} | {ha['baseline'][c]:.3f} | " +
                     " | ".join(f"{v['effect']:+.3f}" for v in m.values()) + " |")
        L += ["", "| Config | Pair | I | 95% CI | Holm p | logit-consistent | stability |",
              "|---|---|---|---|---|---|---|"]
        stab = {(tuple(r["pair"]), c): d["stability"] for r in ha["evidence"]
                for c, d in r["configs"].items()}
        L += [f"| {p['config']} | {' x '.join(p['pair'])} | {p['I']:+.3f} | {fmt_ci(p['ci'])} | "
              f"{p['p_adj']:.1e} | {p['logit_consistent']} | "
              f"{stab.get((tuple(p['pair']), p['config']), float('nan')):.2f} |"
              for p in sorted(ha["pairs"], key=lambda r: (r["config"], r["I"]))
              if p["verdict"] == "interaction_supported"]
        cnt = {}
        for p in ha["pairs"]:
            cnt.setdefault(p["config"], {}).setdefault(p["verdict"], 0)
            cnt[p["config"]][p["verdict"]] += 1
        L += ["", "Verdict counts: " + "; ".join(f"{c}: {v}" for c, v in sorted(cnt.items()))]
        sh = [s for s in ha["shifts"] if s["verdict"] == "interaction_supported"]
        if sh:
            L += ["", "| Shift | Pair | I(from) | I(to) | ΔI | 95% CI |", "|---|---|---|---|---|---|"]
            L += [f"| {s['from']}→{s['to']} | {' x '.join(s['pair'])} | {s['I_from']:+.3f} | "
                  f"{s['I_to']:+.3f} | {s['delta']:+.3f} | {fmt_ci(s['ci'])} |" for s in sh]
        tri = [(c, h) for c, rows in ha["higher_order"].items() for h in rows
               if h["p_adj"] < 0.05 and abs(h["estimate"]) >= 0.05]
        if tri:
            L += ["", "| Config | 3-way term | b | 95% CI |", "|---|---|---|---|"]
            L += [f"| {c} | {' x '.join(h['term'])} | {h['estimate']:+.3f} | {fmt_ci(h['ci'])} |"
                  for c, h in tri]
        hr = load(R / ds_dir / "repairs.json")
        if hr:
            L += ["", "| Config | θ | Strategy | cost | verifications | success |",
                  "|---|---|---|---|---|---|"]
            L += [f"| {c} | {r.get('theta')} | {k} | {v['cost']} | {v['verifications']} | {v['success']} |"
                  for c, r in hr.items() for k, v in r.items() if isinstance(v, dict)]
    rep_md = R / "replication.md"
    if rep_md.exists():
        L += ["", "## 1e. Cross-dataset / cross-model replication (main evidence)", ""]
        L += [("#" + ln if ln.startswith("## ") else ln)
              for ln in rep_md.read_text(encoding="utf-8").splitlines()[1:]]
    api = load(R / "hotpot_api_analysis.json")
    if api:
        L += ["", "## 1f. Large API models on HotpotQA (paired 60-question subset, pairwise design)", "",
              "| Config | healthy F1 | reranker × truncation I | 95% CI | verdict |", "|---|---|---|---|---|"]
        key = {"reranker_order_bug", "context_window_truncation"}
        for c, v in api["configs"].items():
            p = next((x for x in api["pairs"] if x["config"] == c and set(x["pair"]) == key), None)
            if p:
                L.append(f"| {c} | {v['healthy']:.3f} | {p['I']:+.3f} | {fmt_ci(p['ci'])} | {p['verdict']} |")
        tp_key = {"prompt_template_bug", "strict_output_parser"}
        L += ["", "| Config | template × strict-parser I | 95% CI | Holm p | verdict |", "|---|---|---|---|---|"]
        for c, v in api["configs"].items():
            p = next((x for x in api["pairs"] if x["config"] == c and set(x["pair"]) == tp_key), None)
            if p:
                L.append(f"| {c} | {p['I']:+.3f} | {fmt_ci(p['ci'])} | {p['p_adj']:.1e} | {p['verdict']} |")
    conf = load(R / "hotpot_confirm.json")
    if conf and conf.get("models"):
        L += ["", "## 1g. Large API models on HotpotQA — confirmatory 300-question test", "",
              "Pre-specified family of two tests (Holm-2): T1 = prompt_template_bug × strict_output_parser; "
              "T2 = reranker_order_bug × context_window_truncation.", "",
              "| Config | Model | complete | healthy F1 | Test | I | 95% CI | Holm-2 p | n | supported |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for c, m in conf["models"].items():
            for tname, r in m["tests"].items():
                L.append(f"| {c} | {m['model']} | {m['complete']} | {m['healthy']:.3f} | {tname} | "
                         f"{r['I']:+.3f} | {fmt_ci(r['ci'])} | {r['p_holm2']:.1e} | {r['n']} | {r['supported']} |")
        sh_c = [s for s in conf.get("shifts", []) if s["verdict"] == "interaction_supported"]
        if sh_c:
            L += ["", "| Shift | Pair | I(from) | I(to) | ΔI | 95% CI | Holm p |", "|---|---|---|---|---|---|---|"]
            for s in sh_c:
                L.append(f"| {s['from']}→{s['to']} | {' × '.join(s['pair'])} | {s['I_from']:+.3f} | "
                         f"{s['I_to']:+.3f} | {s['delta']:+.3f} | {fmt_ci(s['ci'])} | {s['p_adj']:.1e} |")
    qual = load(R / "qualitative_examples.json")
    if qual and qual.get("template_parser_cells"):
        L += ["", "## 1h. Mechanistic format compliance (`Answer:` prefix, template × parser)", "",
              "| Config | n | Healthy compliance | y(∅) | y(T) | y(P) | y(T,P) | I |",
              "|---|---|---|---|---|---|---|---|"]
        for c, row in qual["template_parser_cells"].items():
            comp = qual["compliance"].get(c, {})
            rate = comp.get("parser_nonempty_rate")
            r_str = f"{rate*100:.1f}%" if rate is not None else "–"
            I_v = row["yTP"] - row["yT"] - row["yP"] + row["y00"]
            L.append(f"| {c} | {row['n']} | {r_str} | {row['y00']:.3f} | {row['yT']:.3f} | "
                     f"{row['yP']:.3f} | {row['yTP']:.3f} | {I_v:+.3f} |")
    ta = load(R / "tool" / "analysis.json")
    if ta:
        L += ["", "## 1b. Generalisation: tool-using LLM workflow (160 compare/aggregate questions, "
              "full 2^6 factorial)", "",
              "| Config | healthy | " + " | ".join(next(iter(ta["mains"].values()))) + " |",
              "|---" * (2 + len(next(iter(ta["mains"].values())))) + "|"]
        for c, m in ta["mains"].items():
            L.append(f"| {c} | {ta['baseline'][c]:.3f} | " +
                     " | ".join(f"{v['effect']:+.3f}" for v in m.values()) + " |")
        L += ["", "| Config | Pair | I | 95% CI | Holm p | logit-consistent |",
              "|---|---|---|---|---|---|"]
        L += [f"| {p['config']} | {' x '.join(p['pair'])} | {p['I']:+.3f} | {fmt_ci(p['ci'])} | "
              f"{p['p_adj']:.1e} | {p['logit_consistent']} |"
              for p in sorted(ta["pairs"], key=lambda r: r["I"])
              if p["verdict"] == "interaction_supported"]
        sh = [s for s in ta["shifts"] if s["verdict"] == "interaction_supported"]
        if sh:
            L += ["", "| Shift | Pair | I(from) | I(to) | ΔI | 95% CI |", "|---|---|---|---|---|---|"]
            L += [f"| {s['from']}→{s['to']} | {' x '.join(s['pair'])} | {s['I_from']:+.3f} | "
                  f"{s['I_to']:+.3f} | {s['delta']:+.3f} | {fmt_ci(s['ci'])} |" for s in sh]
        tr = load(R / "tool" / "repairs.json")
        if tr:
            L += ["", "| Config | Strategy | cost | verifications | success |", "|---|---|---|---|---|"]
            L += [f"| {c} | {k} | {v['cost']} | {v['verifications']} | {v['success']} |"
                  for c, r in tr.items() for k, v in r.items()]
    bl = load(R / "baselines" / "baselines.json")
    if bl:
        L += ["", "## 5. Comparison with prior-work-style methods (equal oracle, Holm-controlled)", "",
              "Re-implementations from the papers' descriptions (not the authors' code). "
              "Synthetic k=8, n=60, 20 seeds; truth = planted pairwise interactions "
              "(others healthy).", "",
              "| Regime | Method | F1 | precision | recall | cells executed | localisation@m |",
              "|---|---|---|---|---|---|---|"]
        for reg, ms in bl["synthetic"].items():
            for m, v in ms.items():
                loc = "–" if v["loc_hit"] != v["loc_hit"] else f"{v['loc_hit']:.2f}"
                L.append(f"| {reg} | {m} | {v['f1']:.2f}±{v['f1_sd']:.2f} | {v['precision']:.2f} | "
                         f"{v['recall']:.2f} | {v['cells']:.0f} | {loc} |")
        L += ["", "| Repair strategy | success | cost / optimum | verifications | cells to build model |",
              "|---|---|---|---|---|"]
        L += [f"| {m} | {v['success']:.2f} | {v['cost_ratio']:.2f} | {v['verifications']:.1f} | "
              f"{v['attribution_cells']:.0f} |" for m, v in bl["synthetic_repair"].items()]
        for key, title in (("rag", "Fictional-KB RAG"), ("hotpot", "HotpotQA RAG"), ("musique", "MuSiQue RAG")):
            if key not in bl:
                continue
            L += ["", f"{title} (no ground truth; supported pairs per method):", "",
                  "| Config | ours | Shapley exact (64 cells) | Shapley MC (22 cells) | locating array |",
                  "|---|---|---|---|---|"]
            for c, v in bl[key].items():
                f = lambda xs: "; ".join(xs) or "–"  # noqa: E731
                L.append(f"| {c} | {f(v['ours'])} | {f(v['shapley_exact'])} | "
                         f"{f(v['shapley_mc_equal_budget'])} | {f(v['locating_array'])} |")
    ov = load(R / "oracle_validation" / "judge_agreement.json")
    sens = load(R / "oracle_validation" / "sensitivity.json")
    if ov:
        L += ["", "## 6. Oracle validation", "",
              f"LLM judge (Qwen2.5-1.5B) vs deterministic Q on {ov['n']} stratified real answers: "
              f"agreement {ov['agreement']:.3f}, Cohen's κ {ov['kappa']:.3f}; strict oracle vs judge: "
              f"agreement {ov['strict_agreement']:.3f}, κ {ov['strict_kappa']:.3f}. "
              "Most disagreements are partial-credit answers (first name only, right surname/wrong "
              "first name)."]
        sheet_p = R / "oracle_validation" / "labeling_sheet.csv"
        if sheet_p.exists():
            import csv as _csv
            all_rows = list(_csv.DictReader(open(sheet_p, encoding="utf-8")))
            srows = [r for r in all_rows
                     if (r.get("human_correct") or "").strip() in ("0", "1")]
            if srows:
                h = [int(r["human_correct"].strip()) for r in srows]
                q = [int(float(r["Q"]) >= 0.5) for r in srows]
                agree = sum(a == b for a, b in zip(h, q)) / len(srows)
                ma, mb = sum(h) / len(srows), sum(q) / len(srows)
                pe = ma * mb + (1 - ma) * (1 - mb)
                kap = (agree - pe) / (1 - pe) if pe < 1 else 1.0
                L.append(f"Human validation ({len(srows)}/{len(all_rows)} "
                         f"labelled): agreement {agree:.3f}, Cohen's κ {kap:.3f}.")
        csum = load(Path("data/fault_taxonomy/coding_summary.json"))
        if csum:
            L += ["", "Issue-taxonomy coding (`data/fault_taxonomy/coding_summary.json`):", "",
                  "| Fault class | coded | relevant | bug/misconfig of relevant |", "|---|---|---|---|"]
            for cls, m in csum.items():
                if isinstance(m, dict) and "coded" in m:
                    bm = f"{m['share_bug_misconfig_of_relevant']:.0%}" if m.get("share_bug_misconfig_of_relevant") is not None else "–"
                    L.append(f"| {cls} | {m['coded']} | {m['share_relevant']:.0%} | {bm} |")
    if sens:
        L += ["", "| Oracle | Config | I(retrieval×truncation) | 95% CI | supported pairs |",
              "|---|---|---|---|---|"]
        for kind in ("soft", "strict"):
            for c, I in sorted(sens[kind]["main_pair_I"].items()):
                L.append(f"| {kind} | {c} | {I[0]:+.3f} | {fmt_ci(I[1:])} | "
                         f"{'; '.join(sens[kind]['supported'][c])} |")
        for kind in ("soft", "strict"):
            for sh in sens[kind]["shifts"]:
                L.append(f"\n*{kind}* shift {sh['from']}→{sh['to']} {' x '.join(sh['pair'])}: "
                         f"ΔI={sh['delta']:+.3f} {fmt_ci(sh['ci'])}")
    rc = load(R / "repair_calibration" / "results.json")
    if rc:
        L += ["## 4. Synthetic RQ3 (repair) and RQ4 (arbiter calibration)", "",
              "| Strategy | success | truly OK | cost/optimum | verifications | unnecessary repairs |",
              "|---|---|---|---|---|---|"]
        L += [f"| {s} | {m['success']:.2f} | {m['truly_ok']:.2f} | {m['cost_ratio']:.2f} | "
              f"{m['verifications']:.1f} | {m['unnecessary']:.2f} |" for s, m in rc["rq3"].items()]
        L += ["", "| RQ4 metric | value |", "|---|---|"]
        L += [f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |"
              for k, v in rc["rq4"].items()]
    (R / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", R / "REPORT.md")


if __name__ == "__main__":
    main()
