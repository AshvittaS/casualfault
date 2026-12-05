# Design Decisions Log

Append one entry per non-trivial decision. Newest at the bottom.

---

### D-001 — Start with pairwise interactions only
**Date:** 2026-11 · **Status:** accepted
2ⁿ−1 combinations is intractable; pairwise effects carry most of the signal in most fault-interaction literature. Higher-order terms are added selectively in Phase 3 via sparse regression with strong heredity.

### D-002 — Three-way verdicts, including abstention
**Date:** 2026-11 · **Status:** accepted
The estimator returns `INTERACTION_SUPPORTED`, `NO_INTERACTION` (CI inside ±equivalence margin) or `INCONCLUSIVE`. A CI that merely contains 0 is *not* evidence of no interaction. This underpins candidate contribution C4.

### D-003 — Paired designs by default
**Date:** 2026-11 · **Status:** accepted
All four cells use the same query set, so the per-query contrast removes query-difficulty variance. The independent-cell estimator is kept for cases where pairing isn't possible.

### D-004 — Repairs only in isolated replay
**Date:** 2026-11 · **Status:** accepted
The repair solver never touches production configs. The synthetic simulator stands in for replay until the Docker replay engine exists (Phase 5).

### D-005 — Quality scale
**Date:** 2026-11 · **Status:** open
Bounded [0,1] scores produce artificial interactions near the ceiling/floor. Decide in Phase 3 whether headline claims use the raw scale, logit, or both.

### D-005 — Quality scale (resolved)
**Date:** 2026-11-19 · **Status:** accepted
Headline claims use the **outcome (raw) scale** the estimator targets, and every pair also gets a logit-scale consistency flag. Breakdown result: on the outcome scale CI coverage is ≈0.95 in every sweep, but near the ceiling (b0 ≥ 1.0) and for binary outcomes, *latent* interactions and *outcome* interactions diverge (FDR vs latent truth 0.44–0.49). Interaction claims must therefore always name their scale. See VanderWeele & Knol 2014.

### D-006 — Fictional knowledge base for the RAG benchmark
**Date:** 2026-11-19 · **Status:** accepted
QA over invented entities, each with a confusable sibling, so answers must come from retrieval (no parametric-memory leakage). Fault effects are then attributable to the pipeline, not to what the model memorised. Deterministic from a seed; `dataset_version` gives a second dataset configuration.

### D-007 — Deterministic, paired fault draws
**Date:** 2026-11-19 · **Status:** accepted
Stochastic faults fire per query from `hash(fault, qid) < severity`, so every cell sees the same affected queries. Without this, the paired contrast would mix fault-sampling noise into I.

### D-008 — Response cache + partial replay as the replay engine
**Date:** 2026-11-19 · **Status:** accepted
LLM outputs are cached on (model, sampling params, prompt). Cells that differ only in downstream faults (post-processor, guardrail) re-use the recorded LLM output — an in-process counterfactual replay. This makes a full 2^6 factorial cost ~16 unique LLM-input cells per configuration. Docker isolation (spec L5) is deferred: the app has no external side effects, so in-process replay is already isolated from production.

### D-009 — Group screening, not Bayesian clearing, for the planner
**Date:** 2026-11-19 · **Status:** accepted
A first Bayesian version could never clear a pair from a group probe (a group only measures the *sum* of its pair interactions), so it ran every pair cell and cost more than exhaustive testing. Replaced by adaptive group screening: groups clear their pairs when the deviation from additivity is not significant-and-material ("screen") or lies inside ±margin ("equivalence"); failed groups are split by EIG × Risk / Cost. Explicit assumption: no sign cancellation inside a group. The equivalence rule is underpowered at n≈40 and clears nothing — reported, not hidden.

### D-010 — No strong heredity in the sparse model
**Date:** 2026-11-19 · **Status:** accepted
The interesting interactions are between individually tolerable faults (main effect ≈ 0). Strong heredity would exclude them a priori, contradicting D-001's hierarchical-lasso plan.

### D-011 — VRAM cap on Windows
**Date:** 2026-11-19 · **Status:** accepted
The Windows driver spills to shared system RAM instead of raising OOM, and generation slowed ~10×. `torch.cuda.set_per_process_memory_fraction(0.88)` turns overflow into an OOM that the backend handles by halving the batch.

### D-012 — torchaudio incompatibility workaround
**Date:** 2026-11-19 · **Status:** accepted
The `dl` env has torchaudio 2.11 with torch 2.14; transformers imports torchaudio whenever it is installed and crashes. The HF backend marks torchaudio unavailable for this process only. The user's environment is not modified.

### D-013 — Unreproducible replays block RELEASE, not REJECT
**Date:** 2026-11-19 · **Status:** accepted
Sampled decoding (T=0.7) gives ~0.8–0.9 replay agreement. The first arbiter abstained on candidates far below threshold (mean 0.40) just because of nondeterminism. The per-query CI already contains sampling variance, so low reproducibility now blocks only RELEASE. Incomplete instrumentation still forces ABSTAIN.

### D-014 — Baselines are re-implementations at equal footing
**Date:** 2026-11-19 · **Status:** accepted
CAR, CausalFlow, DoVer and locating arrays are re-implemented from their published descriptions on our fault oracle, with the same Holm-controlled detection rule. This isolates the estimand and design differences, but it is not a reproduction of the authors' systems, and the docs say so.

### D-015 — Truth for method comparison = interaction with all other faults healthy
**Date:** 2026-11-19 · **Status:** accepted
The QA question is "do these two defects compound when the rest of the app is healthy?". The Shapley interaction index averages over repair contexts, so it is a different estimand. The comparison therefore includes an unbounded regime where the two coincide; there, exact Shapley matches us, at 7× the cost.

### D-016 — Real-data benchmark: HotpotQA with issue-grounded faults
**Date:** 2026-11-20 · **Status:** accepted
Interactions between faults we designed ourselves would be unconvincing. The second RAG benchmark uses the official HotpotQA dev set (distractor setting; real look-alike paragraphs, multi-hop questions) and six faults that are representative instances of defect classes mined from the LangChain, LlamaIndex and Haystack issue trackers (docs/FAULT_TAXONOMY.md). No interaction is designed in. The score is the official answer F1.

### D-017 — Third model from a different family, in 8-bit
**Date:** 2026-11-20 · **Status:** accepted
SmolLM2-1.7B-Instruct (HuggingFaceTB, Apache-2.0) adds a second model family. In fp16 it does not fit 4 GB with activations, so it runs in bitsandbytes 8-bit (1.9 GB). Quantised outputs are cached under a separate model id (`…@8bit`). Quantisation is a confound for H3 vs H1/H2 and must be stated.

### D-018 — Environment changes in `dl`
**Date:** 2026-11-20 · **Status:** recorded
Installed `bitsandbytes` and `accelerate` (the latter with `--no-deps`). A `datasets` install upgraded `huggingface-hub` to 2.x and broke transformers; hub was pinned back to 1.33.0 and `datasets` uninstalled. Windows Smart App Control blocks pyarrow's DLL, so HotpotQA parquet → JSONL conversion runs in a throwaway Linux container.

### D-019 — Repair threshold on real data = 0.8 × healthy quality
**Date:** 2026-11-20 · **Status:** accepted
With θ = 0.9 × healthy, every strategy had to repair all six faults, so the run was uninformative. 0.8 leaves room for a minimal-repair search.
