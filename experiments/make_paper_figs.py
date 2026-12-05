"""Generate publication figures (vector SVG, vector PDF, and PNG) directly from results/*.json.

Outputs to both paper/figs/ and paper/jmlr/figs/.
Designed so all labels remain >= 9pt at JMLR's 6.0in textwidth.

Usage: python experiments/make_paper_figs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIRS = [ROOT / "paper" / "figs", ROOT / "paper" / "jmlr" / "figs"]
PNG_ONLY_DIRS = [ROOT / "docs" / "figures"]

plt.rcParams.update({
    "svg.fonttype": "path",
    "pdf.fonttype": 42,
    "font.size": 11,
    "axes.titlesize": 11.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.5,
})

SHORT_FAULT = {
    "topk_too_small": "top-k",
    "chunking_misconfig": "chunking",
    "reranker_order_bug": "reranker",
    "context_window_truncation": "truncation",
    "prompt_template_bug": "template",
    "strict_output_parser": "parser",
}

RAG_SHORT = {
    "retrieval_degradation": "retrieval",
    "context_truncation": "truncation",
    "prompt_conflict": "prompt",
    "memory_contamination": "memory",
    "postprocessor_transform": "postproc",
    "guardrail_false_positive": "guardrail",
}


def _save_all(fig: plt.Figure, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("svg", "pdf", "png"):
            p = d / f"{stem}.{ext}"
            kw = {"dpi": 200} if ext == "png" else {}
            fig.savefig(p, format=ext, bbox_inches="tight", **kw)
            print("wrote", p)
    for d in PNG_ONLY_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{stem}.png"
        fig.savefig(p, format="png", bbox_inches="tight", dpi=200)
        print("wrote", p)


def _draw_heatmap_grid(pairs: list[dict], faults: list[str], cfgs: list[tuple[str, str]],
                       short_map: dict[str, str], vmin: float, vmax: float,
                       stem: str, ncols: int = 3) -> None:
    k = len(faults)
    short = [short_map.get(f, f) for f in faults]
    nrows = (len(cfgs) + ncols - 1) // ncols
    fig_w = 7.8 if ncols <= 2 else 8.4
    fig_h = (3.4 if ncols <= 2 else 2.85) * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h),
                             gridspec_kw={"wspace": 0.22, "hspace": 0.45})
    axes_flat = list(np.ravel(axes))
    im = None
    for idx, (ax, (c, title)) in enumerate(zip(axes_flat, cfgs)):
        m = np.full((k, k), np.nan)
        for p in pairs:
            if p["config"] != c:
                continue
            i, j = faults.index(p["pair"][0]), faults.index(p["pair"][1])
            m[i, j] = m[j, i] = p["I"]
        im = ax.imshow(m, cmap="RdBu", vmin=vmin, vmax=vmax)
        for p in pairs:
            if p["config"] == c and p["verdict"] == "interaction_supported":
                i, j = faults.index(p["pair"][0]), faults.index(p["pair"][1])
                for a, b in ((i, j), (j, i)):
                    ax.text(b, a, "*", ha="center", va="center", fontsize=14, fontweight="bold")
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(short, rotation=42, ha="right", fontsize=10.5)
        ax.set_yticklabels(short if idx % ncols == 0 else [], fontsize=10.5)
        ax.set_title(title, fontsize=11.0, pad=6)
    for ax in axes_flat[len(cfgs):]:
        ax.axis("off")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes_flat[:len(cfgs)], shrink=0.78, pad=0.03)
        cbar.set_label(r"Interaction contrast $I_{ij}$", fontsize=11)
        cbar.ax.tick_params(labelsize=10)
    _save_all(fig, stem)
    plt.close(fig)


def make_rag_heatmaps() -> None:
    p = RESULTS / "rag" / "analysis.json"
    if not p.exists():
        return
    an = json.loads(p.read_text())
    faults = list(next(iter(an["mains"].values())).keys())
    cfgs = [("C1", "C1: 0.5B, top-3, P1"), ("C2", "C2: 0.5B, top-5, P1"),
            ("C3", "C3: 1.5B, top-3, P1"), ("C4", "C4: 0.5B, top-3, P2")]
    cfgs = [(c, t) for c, t in cfgs if c in an["baseline"]]
    _draw_heatmap_grid(an["pairs"], faults, cfgs, RAG_SHORT, -0.60, 0.60, "interaction_heatmaps", ncols=2)


def make_hotpot_heatmaps() -> None:
    an = json.loads((RESULTS / "hotpot" / "analysis.json").read_text())
    faults = list(next(iter(an["mains"].values())).keys())
    cfgs = [("H1", "H1: Qwen-0.5B fp16"),
            ("H2", "H2: Qwen-1.5B fp16"),
            ("H3", "H3: SmolLM2-1.7B 8-bit"),
            ("H8", "H8: Qwen-3B 4-bit"),
            ("H9", "H9: 1.5B 8-bit (ctrl)"),
            ("H10", "H10: 1.5B 4-bit (ctrl)")]
    cfgs = [(c, t) for c, t in cfgs if c in an["baseline"]]
    _draw_heatmap_grid(an["pairs"], faults, cfgs, SHORT_FAULT, -0.25, 0.25, "hotpot_heatmaps", ncols=3)


def _find_pair(pairs: list[dict], cfg: str, f1: str, f2: str) -> dict | None:
    target = {f1, f2}
    for p in pairs:
        if p["config"] == cfg and set(p["pair"]) == target:
            return p
    return None


def make_replication_forest() -> None:
    hp = json.loads((RESULTS / "hotpot" / "analysis.json").read_text())
    mq = json.loads((RESULTS / "musique" / "analysis.json").read_text())
    api = json.loads((RESULTS / "hotpot_api_analysis.json").read_text())
    conf_p = RESULTS / "hotpot_confirm.json"
    conf = json.loads(conf_p.read_text()) if conf_p.exists() else None

    rows_a = []
    for cfg, lbl in [("H1", "H1: Qwen-0.5B (n=300)"),
                     ("H2", "H2: Qwen-1.5B fp16 (n=300)"),
                     ("H9", "H9: Qwen-1.5B 8b (n=300)"),
                     ("H10", "H10: Qwen-1.5B 4b (n=300)"),
                     ("H3", "H3: SmolLM2-1.7B (n=300)"),
                     ("H8", "H8: Qwen-3B 4b (n=300)"),
                     ("M1", "M1: MuSiQue 0.5B (n=299)"),
                     ("M2", "M2: MuSiQue 1.5B (n=299)"),
                     ("H4", "H4: Qwen3.8-27B (n=60)"),
                     ("H5", "H5: gpt-oss-120B (n=60)"),
                     ("H6", "H6: Gemini 3.5 FL (n=60)")]:
        src = hp["pairs"] if cfg in ("H1", "H2", "H3", "H8", "H9", "H10") else (
            mq["pairs"] if cfg.startswith("M") else api["pairs"])
        p = _find_pair(src, cfg, "prompt_template_bug", "strict_output_parser")
        if p:
            rows_a.append((lbl, p["I"], p["ci"][0], p["ci"][1], p["verdict"] == "interaction_supported"))
    if conf:
        for base, clbl in [("H4", "H4C: Qwen3.8-27B (n=300)"),
                           ("H5", "H5C: gpt-oss-120B (n=300)"),
                           ("H6", "H6C: Gemini 3.5 FL (n=300)")]:
            m = conf.get("models", {}).get(base, {})
            if "T1 template x parser" in m.get("tests", {}):
                t = m["tests"]["T1 template x parser"]
                rows_a.append((clbl, t["I"], t["ci"][0], t["ci"][1], t["supported"]))

    rows_b = []
    for cfg, lbl in [("H1", "H1: Qwen-0.5B (n=300)"),
                     ("H2", "H2: Qwen-1.5B fp16 (n=300)"),
                     ("H9", "H9: Qwen-1.5B 8b (n=300)"),
                     ("H10", "H10: Qwen-1.5B 4b (n=300)"),
                     ("H3", "H3: SmolLM2-1.7B (n=300)"),
                     ("H8", "H8: Qwen-3B 4b (n=300)"),
                     ("H4", "H4: Qwen3.8-27B (n=60)"),
                     ("H5", "H5: gpt-oss-120B (n=60)"),
                     ("H6", "H6: Gemini 3.5 FL (n=60)")]:
        src = hp["pairs"] if cfg in ("H1", "H2", "H3", "H8", "H9", "H10") else api["pairs"]
        p = _find_pair(src, cfg, "reranker_order_bug", "context_window_truncation")
        if p:
            rows_b.append((lbl, p["I"], p["ci"][0], p["ci"][1], p["verdict"] == "interaction_supported"))
    if conf:
        for base, clbl in [("H4", "H4C: Qwen3.8-27B (n=300)"),
                           ("H5", "H5C: gpt-oss-120B (n=300)"),
                           ("H6", "H6C: Gemini 3.5 FL (n=300)")]:
            m = conf.get("models", {}).get(base, {})
            if "T2 reranker x truncation" in m.get("tests", {}):
                t = m["tests"]["T2 reranker x truncation"]
                rows_b.append((clbl, t["I"], t["ci"][0], t["ci"][1], t["supported"]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 8.2), gridspec_kw={"hspace": 0.34})
    for ax, rows, title in [
        (ax1, rows_a, "A. Prompt template × strict parser (cross-scale sign flip)"),
        (ax2, rows_b, "B. Reranker order × context truncation (emergent compounding)"),
    ]:
        y = np.arange(len(rows))[::-1]
        ax.axvline(0, color="#555", lw=1.1, ls="--")
        ax.axvspan(-0.05, 0.05, color="#eeeeee", zorder=0)
        for yi, (_lbl, est, lo, hi, sup) in zip(y, rows):
            col = "#c0392b" if est < 0 else "#1f6fb2"
            if not sup:
                col = "#7f8c8d"
            ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o" if sup else "s",
                        color=col, ecolor=col, elinewidth=1.8, capsize=3.5, ms=6.0, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=10.5)
        ax.set_xlabel("Interaction contrast I (95% CI)", fontsize=11)
        ax.set_title(title, fontsize=11.5, pad=6)
        ax.tick_params(axis="x", labelsize=10.5)
        ax.grid(axis="x", alpha=0.28)
    _save_all(fig, "replication_forest")
    plt.close(fig)


def make_mechanistic_compliance() -> None:
    qp = RESULTS / "qualitative_examples.json"
    bp = RESULTS / "baselines" / "baselines.json"
    if not (qp.exists() and bp.exists()):
        return
    qdata = json.loads(qp.read_text())
    bl = json.loads(bp.read_text())
    comp = qdata["compliance"]
    order = [("H1", "0.5B\nfp16"), ("H2", "1.5B\nfp16"),
             ("H9", "1.5B\n8-bit"), ("H10", "1.5B\n4-bit"),
             ("H3", "SmolLM2\n8-bit"), ("H8", "3B\n4-bit"),
             ("H4C", "Qwen27B\n(n=300)"), ("H5C", "OSS-120B\n(n=300)"),
             ("H6C", "Gemini\n(n=300)")]
    labels = [lbl for k, lbl in order if k in comp]
    rates = [comp[k]["parser_nonempty_rate"] * 100 for k, _ in order if k in comp]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 7.6), gridspec_kw={"hspace": 0.52})
    x = np.arange(len(labels))
    cols = ["#7f8c8d" if r < 65 else ("#d97706" if k == "H10" else "#1f6fb2")
            for (k, _), r in zip([o for o in order if o[0] in comp], rates)]
    ax1.bar(x, rates, color=cols, width=0.60)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.8, rotation=24, ha="right")
    ax1.set_ylabel('Healthy "Answer:" compliance (%)', fontsize=11)
    ax1.set_ylim(0, 114)
    ax1.set_title("A. Format compliance explains cross-scale sign flip & 4-bit shift", fontsize=11.5)
    for xi, r in zip(x, rates):
        ax1.text(xi, r + 2, f"{r:.0f}%", ha="center", va="bottom", fontsize=10.0)
    ax1.tick_params(axis="y", labelsize=10.2)
    ax1.grid(axis="y", alpha=0.25)

    pairs_b = [
        ("H2: reranker × trunc.", "hotpot", "H2", "reranker_order_bug", "context_window_truncation"),
        ("H3: reranker × trunc.", "hotpot", "H3", "reranker_order_bug", "context_window_truncation"),
        ("H2: template × parser", "hotpot", "H2", "prompt_template_bug", "strict_output_parser"),
        ("H3: chunking × parser", "hotpot", "H3", "chunking_misconfig", "strict_output_parser"),
        ("M2: chunking × template", "musique", "M2", "chunking_misconfig", "prompt_template_bug"),
    ]
    lbls_b, ours_v, shap_v = [], [], []
    for lbl, ds, cfg, f1, f2 in pairs_b:
        if ds in bl and cfg in bl[ds]:
            for r in bl[ds][cfg]["pairs"]:
                if set(r["pair"]) == {f1, f2}:
                    lbls_b.append(lbl)
                    ours_v.append(r["I_ours"])
                    shap_v.append(r["shapley_interaction"])
                    break
    yb = np.arange(len(lbls_b))[::-1]
    ax2.axvline(0, color="#555", lw=1.1)
    ax2.barh(yb + 0.18, ours_v, height=0.34, color="#c0392b", label="CausalFault I(∅) (healthy baseline)")
    ax2.barh(yb - 0.18, shap_v, height=0.34, color="#64748b", label="CAR-style exact Shapley (context-avg.)")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(lbls_b, fontsize=10.5)
    ax2.set_xlabel("Estimated interaction strength", fontsize=11)
    ax2.set_title("B. Healthy-baseline contrast vs. Shapley on real data", fontsize=11.5)
    ax2.legend(fontsize=10.0, loc="upper right")
    ax2.tick_params(axis="x", labelsize=10.2)
    ax2.grid(axis="x", alpha=0.25)

    _save_all(fig, "mechanistic_compliance")
    plt.close(fig)


def make_breakdown() -> None:
    bp = RESULTS / "breakdown" / "breakdown.json"
    if not bp.exists():
        return
    rows = json.loads(bp.read_text())
    order = ["interaction_size", "noise", "n_per_cell", "ceiling", "binary_judge", "n_faults"]
    titles = {
        "interaction_size": "Interaction magnitude",
        "noise": "Observation noise (SD)",
        "n_per_cell": "Sample size n / cell",
        "ceiling": "Baseline ceiling b0",
        "binary_judge": "Binary judge flip rate",
        "n_faults": "Fault count k (Holm)",
    }
    sweeps = [s for s in order if any(r["sweep"] == s for r in rows)]
    fig, axes = plt.subplots(3, 2, figsize=(8.4, 9.4), gridspec_kw={"wspace": 0.24, "hspace": 0.62})
    for ax, sweep in zip(axes.flat, sweeps):
        rs = [r for r in rows if r["sweep"] == sweep and r["method"] == "holm"]
        x = np.arange(len(rs))
        for key, lab in [("f1", "interaction F1"), ("ci_coverage", "CI coverage"),
                         ("shift_f1", "ΔI F1"), ("fdr", "FDR")]:
            ax.errorbar(x, [r.get(key, np.nan) for r in rs],
                        yerr=[r.get(key + "_sd", 0) for r in rs], marker="o", capsize=2.5,
                        lw=1.6, ms=4.5, label=lab)
        ax.axhline(0.95, ls=":", c="grey", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([r["setting"] for r in rs], rotation=28, ha="right", fontsize=9.5)
        ax.set_ylim(-0.05, 1.07)
        ax.set_title(titles.get(sweep, sweep), fontsize=11.0, pad=6)
        ax.tick_params(axis="y", labelsize=9.8)
        ax.grid(axis="y", alpha=0.22)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=10.0,
               frameon=True, bbox_to_anchor=(0.5, 0.96))
    _save_all(fig, "breakdown")
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    make_rag_heatmaps()
    make_hotpot_heatmaps()
    make_replication_forest()
    make_mechanistic_compliance()
    make_breakdown()


if __name__ == "__main__":
    main()
