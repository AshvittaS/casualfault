# CausalFault — Roadmap

Don't build all six layers at once. Each phase has a **go/no-go gate**.

Status legend: [todo] · [started] (seed code exists) · [done]

---

## Phase 0 — Related-work check & estimator validation (Weeks 1–2)

| Task | Status |
|---|---|
| Search combinatorial interaction testing, factorial DoE in software and distributed-systems fault injection for C1–C4 overlap | [started] threats listed (locating arrays vs C2; factorial RAG studies vs C1) — full reading pending |
| Run `experiments/run_synthetic_benchmark.py` across 20 seeds; report interaction F1 and CI coverage | [done] F1 1.00, coverage 0.962; breakdown curves in `results/breakdown/` |
| Add a covering-array baseline (strength 2) to the synthetic benchmark | [done] `interventions/design.py`, `planning/planner.py` |

**Gate:** CI coverage within 93–97% at α=0.05, and the related-work check is done. If no contribution survives, re-scope before going on.

## Status summary (2026-11-19)

Phases 0–6 are implemented and have been run: ablations, synthetic and real-LLM RQ1–RQ4, a tool-using-workflow generalisation, prior-work-style baselines (Shapley/CAR, LOO/CausalFlow-DoVer, locating arrays), and oracle validation against an LLM judge with strict-oracle sensitivity. Gates:
* Phase 0 gate — CI coverage 0.95 (target 93–97 %) [PASS]; at least one contribution survives the abstract-level check (C1) [PASS] — confirm by reading the full papers.
* Phase 3 gate — on synthetic data and the real RAG app, interaction-aware analysis finds the compounding pair that single-fault attribution reports as "two minor issues" (main effects −0.05 and +0.01, I = −0.53) [PASS].
* Phase 4 — C2 shows ~30 % savings on sparse synthetic k=8 problems but **no saving on the real 6-fault RAG app** (partial replay already makes pair cells cheap). Treat C2 as a weak contribution.

Done 2026-11-20: real-data benchmark (HotpotQA) with issue-grounded faults, third model family (SmolLM2, 8-bit), real-data baselines, metric sensitivity, open dataset release (139,520 executions).

Done 2026-11-22 / 2026-12-01: second real dataset (MuSiQue, 299 questions, M1-M3 + M8), Qwen2.5-3B 4-bit (H8/M8) + Qwen2.5-1.5B 8-bit/4-bit controls (H9/H10), large API models across 3 families (H4 Qwen3.8-27B, H5 gpt-oss-120B, H6 Gemini 3.5 Flash-Lite, n=60), full 300-question confirmatory study (`T1 + T2`) COMPLETE across all three large API families (`H4C`: `T1` `-0.051` / `T2` `-0.078`; `H5C`: `T1` `-0.160` / `T2` `-0.076`; `H6C`: `T1` `-0.052` / `T2` `-0.148`, all Holm-supported), CausalFault-Bench expanded (221,008 rows), and `paper/` rewritten to Q1 journal depth.

Done 2026-12-02 / 2026-12-03: human oracle validation (`200/200` answers, `96.0%` agreement, `κ = 0.920`) and manual GitHub issue coding (`140/140` coded: `85.7%` class-relevant, `57.5%` bug/misconfiguration among relevant issues).

Done 2026-12-04: Validation reports, figure scripts, and documentation finalised for code release.

## Phase 1 — Instrumented RAG application (Weeks 2–4)

| Task | Acceptance criterion |
|---|---|
| Small RAG pipeline: retriever → context builder → prompt → LLM → postprocessor → guardrail | Runs end to end on a fixed QA set (≥ 200 questions with gold answers) |
| Instrument every component with `ExecutionEvent` (L1 schema) | Every run produces a complete, parent-linked event chain |
| Persist events to SQLite + JSONL | Reload a trace and rebuild its DAG |
| Deterministic quality oracle Q (exact/F1 match + citation support check) | Q validated against ~100 human-labelled answers; agreement reported |
| Record model id, provider, sampling params, config hash per run | Present in 100% of events |

**Deliverable:** application with reproducible execution traces.

## Phase 2 — Fault injection (Weeks 4–6)

| Task | Acceptance criterion |
|---|---|
| Fault injector interface: `inject(component, fault_type, severity)` | Faults toggle without code edits (config-driven) |
| Retrieval degradation, context truncation, prompt conflict (first three) | Each single fault produces measurable but *tolerable* degradation |
| Generate 2^k cell designs for chosen fault sets | Design matrix + randomised run order produced automatically |
| Paired query sets across all cells | Same queries, same order seeds, logged |

**Deliverable:** controlled fault-injection benchmark (v0).

## Phase 3 — Interaction estimator (Weeks 6–9) -- first independently testable research algorithm

| Task | Status |
|---|---|
| Four-cell contrast with CI (independent cells) | [done] |
| Paired per-query contrast estimator | [done] |
| Verdicts: SUPPORTED / NO_EVIDENCE (equivalence) / INCONCLUSIVE | [done] |
| ΔI across configurations | [done] paired across configs, Holm |
| Multiple-comparison control (Holm / BH-FDR across all pairs) | [done] fixed family = all C(k,2) |
| Logit-scale check for bounded / binary outcomes | [done] + exact outcome-scale ground truth |
| Sparse higher-order model (hierarchical lasso) | [done] Möbius effects (exact, order ≤3) + Lasso for fractional designs; no strong heredity (D-010) |
| Apply to the real RAG benchmark across ≥ 2 configurations | [done] 4 configurations, Qwen2.5-0.5B/1.5B |

**Gate (critical):** On synthetic + RAG data, interaction-aware analysis finds interactions that single-fault attribution misses, with measurably better interaction F1. If not, write it up as a negative result and stop before Phase 4.

## Phase 4 — Adaptive experiment selection (Weeks 9–12)

- Uncertainty estimate per untested combination (posterior over β).
- Priority = EIG × Risk / Cost; compare against random, exhaustive pairwise and covering arrays.
- Metric: executions needed to reach a fixed interaction-F1.

**Deliverable:** efficient causal experiment planner.

## Phase 5 — Repair solver (Weeks 12–15)

- [done] Brute-force LCB-constrained minimal repair (`minimal_repair_solver.py`) + interaction-aware model-guided solver and 4 baselines (`repair/strategies.py`).
- [started] In-process replay of the real app via response cache + partial replay (D-008); Docker isolation deferred.
- Branch-and-bound / ILP for larger fault sets.
- [done] Regression scenarios from verified findings (`quality/regression.py`, `results/rag/regression_scenarios.json`).

**Deliverable:** interaction-aware repair engine.

## Phase 6 — Full evaluation & release (Weeks 15–20)

- Comparison with DoVer / CausalFlow / LLMRCA-style baselines where reproducible.
- Ablations: no configuration conditioning; no adaptive planning; no interaction terms in repair.
- Generalisation: one tool-using agent workflow.
- Limitations section mirrors `RESEARCH_SPEC.md §8`.

**Deliverables:** benchmark release, reproducible implementation.
