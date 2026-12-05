"""Evaluate ANY model with CausalFault: run the fault-interaction analysis on it.

    from causalfault.rag.llm import make_llm
    from causalfault.core.evaluate import evaluate_model
    llm = make_llm("hf", "microsoft/Phi-3-mini-4k-instruct")          # or "openai", "mock"
    report = evaluate_model(llm, n_questions=60)

Runs the RAG app on a paired design (pairwise: 1 + k + C(k,2) = 22 cells, or the full 2^6),
then reports main effects, Holm-controlled pairwise interaction verdicts, three-way terms
(full design), an interaction-aware minimal repair and a release decision. A `progress`
callback receives (done_cells, total_cells, message).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from itertools import combinations

import numpy as np

from causalfault.causal_engine.effects import (
    CellData,
    analyze_pairs,
    higher_order_effects,
    main_effects,
)
from causalfault.evidence.arbiter import ArbiterInput, arbitrate
from causalfault.interventions.design import full_factorial, pairwise_design
from causalfault.interventions.fault_injector import RAG_FAULTS, FaultInjector
from causalfault.rag.kb import build_kb
from causalfault.rag.llm import LLMBackend
from causalfault.rag.pipeline import AppConfig, RAGApplication
from causalfault.repair import strategies as rs

DEFAULT_COSTS = {"retrieval_degradation": 3.0, "context_truncation": 1.0, "prompt_conflict": 1.0,
                 "memory_contamination": 2.0, "postprocessor_transform": 1.0,
                 "guardrail_false_positive": 2.0}


def evaluate_model(llm: LLMBackend, *, n_questions: int = 60, top_k: int = 3, prompt: str = "P1",
                   design: str = "pairwise", theta: float = 0.8, alpha: float = 0.05,
                   max_new_tokens: int = 24, seed: int = 0,
                   progress: Callable[[int, int, str], None] | None = None) -> dict:
    t0 = time.time()
    kb = build_kb()
    qs = kb.qa[:n_questions]
    names = [f.name for f in RAG_FAULTS]
    k = len(names)
    cfg = AppConfig("eval", llm.model_id, top_k=top_k, prompt=prompt,
                    max_new_tokens=max_new_tokens)
    app = RAGApplication(kb, llm, cfg)
    cells = full_factorial(k) if design == "full" else pairwise_design(k)
    order = [cells[i] for i in np.random.default_rng(seed).permutation(len(cells))]
    order.sort(key=lambda c: c != frozenset())  # healthy first: fail fast if the model is broken
    cd = CellData("eval", k, names, [q.qid for q in qs])
    samples: dict[str, list] = {}
    for n, cell in enumerate(order):
        msg = "+".join(names[i] for i in sorted(cell)) or "healthy"
        if progress:
            progress(n, len(order), f"running cell {msg}")
        recs = app.run_batch(qs, FaultInjector.from_specs(RAG_FAULTS, {names[i] for i in cell}))
        cd.add(cell, np.array([r.y for r in recs]))
        if len(cell) == 0:
            samples["healthy"] = [{"question": q.question, "gold": q.answer, "answer": r.answer,
                                   "score": r.y} for q, r in zip(qs[:8], recs[:8])]
    if progress:
        progress(len(order), len(order), "analysing")

    mains = {names[i]: {"effect": e.estimate, "ci": [e.ci_low, e.ci_high], "p": e.p}
             for i, e in main_effects(cd, alpha).items()}
    pairs = sorted((f.as_dict() for f in analyze_pairs(cd, alpha=alpha)), key=lambda r: r["I"])
    triples = ([h for h in higher_order_effects(cd, 3, alpha) if h["order"] == 3
                and h["p_adj"] < alpha and abs(h["estimate"]) >= 0.05]
               if design == "full" else [])

    # interaction-aware minimal repair with all faults present (replay through the app)
    faulty = list(range(k))
    costs = {i: DEFAULT_COSTS.get(names[i], 1.0) for i in faulty}

    def replay(remaining):
        return np.array([r.y for r in app.run_batch(
            qs, FaultInjector.from_specs(RAG_FAULTS, {names[i] for i in remaining}))])

    model = rs.model_from_celldata(cd, faulty)
    rep = rs.model_guided(faulty, costs, replay, model, theta=theta, alpha=alpha)
    healthy = cd.y(frozenset())
    dec = arbitrate(ArbiterInput(healthy, theta), alpha=alpha)
    return {
        "model": llm.model_id, "n_questions": len(qs), "design": design,
        "cells": len(order), "top_k": top_k, "prompt": prompt, "theta": theta,
        "healthy_quality": float(healthy.mean()),
        "release_decision_healthy": dec.as_dict(),
        "main_effects": mains, "pairs": pairs, "three_way": triples,
        "supported": [p for p in pairs if p["verdict"] == "interaction_supported"],
        "repair": {"sets": [[names[i] for i in sorted(s)] for s in rep.repaired],
                   "cost": rep.cost, "verifications": rep.verifications,
                   "verified_mean": rep.verified_mean, "success": rep.success,
                   "fix_all_cost": float(sum(costs.values()))},
        "samples": samples.get("healthy", []),
        "llm_calls": llm.calls, "seconds": time.time() - t0,
        "pairs_tested": len(list(combinations(range(k), 2))),
    }
