# CausalFault — Research Specification

## 1. Problem statement

A RAG application gives a wrong answer. An evaluator reports "low faithfulness" and "low context relevance", but that doesn't establish the cause. Possible origins include the retriever, the context builder (truncation), prompt priority, model misinterpretation, or a post-processor. Each needs a different fix.

Prior work localises *single* causal steps. This project targets:

1. **Interaction:** do individually tolerable defects combine into a severe failure?
2. **Configuration dependence:** does that interaction strengthen, weaken or vanish when the model, prompt, retriever, context window or dataset changes?
3. **Minimal causal repair:** what is the cheapest verified set of component changes that restores acceptable quality?

### Motivating example

| Exp | Retrieval | Context builder | Outcome |
|---|---|---|---|
| E1 | Correct | Correct | Correct answer |
| E2 | Faulty | Correct | Mostly correct |
| E3 | Correct | Faulty | Mostly correct |
| E4 | Faulty | Faulty | Hallucinated answer |

Component-level evaluation reports "two minor issues". The actual finding is a strong negative interaction, and it may only appear under some model/prompt configurations.

## 2. Research objectives

| ID | Objective |
|---|---|
| RO1 | Reconstruct causal dependencies between LLM application components. |
| RO2 | Identify the earliest causal origin of an observed failure. |
| RO3 | Generate controlled counterfactual executions. |
| RO4 | Distinguish root causes from downstream symptoms. |
| RO5 | Quantify failure propagation **and interaction** across components. |
| RO6 | Convert verified causal explanations into reusable regression scenarios. |

## 3. Architecture (six layers)

```
LLM APPLICATION UNDER TEST  (RAG · agents · multi-step workflows · API pipelines)
        │
L1  Heterogeneous Execution Capture        → execution evidence
L2  Dynamic Causal Architecture Mapper     → typed temporal dependency graph
L3  Causal Fault Interaction Discovery     → single + combined fault experiments   [primary contribution]
L4  Configuration-Conditioned Analyzer     → I_ij(c), ΔI across configurations      [core]
L5  Minimal Causal Repair Solver           → minimal verified repair set(s)
L6  Evidence-Bounded Quality Arbiter       → RELEASE / REJECT / ABSTAIN + report
```

### L1 — Execution capture
Each event records: `run_id, component_id, event_id, parent_events, input_hash, output_hash, config_version, model_version, timestamp, evidence_ref`, plus a `dependency_confidence` flag (explicit / inferred / uncertain). **A temporal sequence is not a causal edge.** Record explicit data dependencies and component contracts; mark inferred ones. Schema: `causalfault/capture/events.py`. Plan to emit via OpenTelemetry spans later.

### L2 — Dependency graph
`G_t = (V, E_t, T)`: components and intermediate states (V), time-dependent edges (E_t), node/edge types (T).
Node types: input, retrieval, transformation, prompt, model inference, tool, memory, guardrail, output, configuration.
Edge types: data, control, configuration, temporal, uncertain/inferred.

### L3 — Fault interaction discovery
Initial fault library:

| Component | Injected defect | Severity knob |
|---|---|---|
| Retriever | Irrelevant / partially relevant documents | fraction of top-k replaced |
| Context builder | Passage truncation | % tokens dropped, position |
| Prompt | Instruction conflict | conflicting instruction strength |
| Tool | Response corruption | field drop / value perturbation |
| Model | Version / config change | model id, temperature |
| Memory | Contamination | injected stale/wrong memory items |
| Postprocessor | Answer transformation | rewrite / truncation |
| Guardrail | Incorrect policy filtering | false-positive rate |

Run single-fault and combined-fault scenarios. Start with pairwise interactions; add higher-order terms only selectively.

### L4 — Configuration-conditioned analysis
Example grid:

| Config | Model | Retriever | Prompt |
|---|---|---|---|
| C1 | Model A | Top-3 | P1 |
| C2 | Model A | Top-5 | P1 |
| C3 | Model B | Top-3 | P1 |
| C4 | Model B | Top-5 | P2 |

Vary one configuration factor at a time where possible to avoid confounding (see §8).

### L5 — Minimal repair
Candidate repairs are tested **only in isolated replay** (Docker snapshot), never in production. Report *all* minimal-cost sets that pass, not a single invented root cause.

### L6 — Arbiter
Each finding is labelled as one of: `EXPERIMENTALLY_SUPPORTED`, `CORRELATIONAL`, `UNVERIFIED_HYPOTHESIS`, `INCONCLUSIVE`. Release decision ∈ {RELEASE, REJECT, ABSTAIN}, driven by the evidence and its uncertainty. LLM-written explanations are never treated as evidence.

## 4. Mathematical formulation

### 4.1 Structural causal model
`M = (V, F, U, G)`. For component i: `X_i = f_i(PA_i, C, U_i)`. Quality: `Y = Q(X_1, …, X_n)`, where Q is a calibrated quality oracle (deterministic checks, ground-truth comparison, policy checks, validated model-based judges).

### 4.2 Pairwise interaction contrast
Fault indicator `F_i ∈ {0,1}`. Under configuration c, holding all other faults at 0:

```
I_ij(c) = E[Y(1,1,c)] − E[Y(1,0,c)] − E[Y(0,1,c)] + E[Y(0,0,c)]
```

Estimator: sample means per cell, from n_cell repeated runs on the **same query set** (paired design; see §8).
Standard error (independent cells): `SE = sqrt(Σ_cells s²_cell / n_cell)`. CI by normal approximation or a stratified bootstrap. With paired query sets, use a per-query contrast `d_q = y11 − y10 − y01 + y00` and a one-sample CI on `d_q`. This usually tightens the CI a lot.

Interpretation: `I < 0` compounding · `I ≈ 0` additive · `I > 0` masking.

**Ceiling/floor caveat:** quality scores bounded in [0,1] create artificial interactions near the bounds. Report the interaction on the raw scale *and* check a logit/probit scale for binary pass/fail outcomes. State in reports which scale each claim holds on.

### 4.3 Configuration shift
`ΔI_ij = I_ij(C2) − I_ij(C1)`, `SE_Δ = sqrt(SE₁² + SE₂²)` when the two configurations are run independently.

### 4.4 Higher-order model
```
Y(F, c) = β0(c) + Σ_i β_i(c) F_i + Σ_{i<j} β_ij(c) F_i F_j + Σ_{i<j<k} β_ijk(c) F_i F_j F_k + ε
```
Fit with sparse regression (Lasso / hierarchical-lasso respecting strong heredity) over a fractional-factorial design. In a full 2² design with others at 0, β_ij equals I_ij.

### 4.5 Minimal causal repair
```
S* = argmin_{S ⊆ faulty set} Σ_{i∈S} w_i
s.t.  LCB_{1−α}( E[Y | do(R_S), c] ) ≥ θ
```
Return all cost-tied minimal sets. Apply a multiple-comparison correction (e.g. Bonferroni or Holm over the candidate sets evaluated) to α.

### 4.6 Adaptive experiment selection (C2)
Combinations grow as 2ⁿ − 1. Proposed heuristic:
```
Priority(e) = ExpectedInformationGain(e) × Risk(e) / ExecutionCost(e)
```
Baselines: random sampling, exhaustive pairwise, covering arrays (strength-2 combinatorial testing), conventional risk-based selection. **Covering arrays are the critical baseline**: they are the standard software-testing answer to "test all pairs cheaply".

## 5. Research questions

**RQ1 — Interaction discovery.** Does CausalFault find fault pairs that cause extra degradation?
Baselines: independent single-fault evaluation; exhaustive pairwise; covering arrays.
Metrics: interaction precision, recall, F1; |Î − I| estimation error; experiments used.

**RQ2 — Configuration dependence.** Does it detect changes in I across model version, prompt template, retrieval k, context window and dataset version?
Metrics: ΔI sign/significance accuracy; configuration-sensitivity F1.

**RQ3 — Minimal repair.** With multiple simultaneous defects, compare: fix-everything; fix-highest-individual-score; conventional RCA (e.g. LLMRCA-style ranking); CausalFault solver.
Metrics: repair cost ratio vs optimal, restored quality, unnecessary interventions, success rate.

**RQ4 — Decisions under uncertainty.** Inject stochastic responses, incomplete traces, missing instrumentation, changing external APIs and unreproducible failures.
Metrics: calibration (ECE / reliability diagram), abstention precision (abstains when wrong would have been likely), coverage-vs-risk curve.

## 6. Evaluation environments

| Environment | Purpose | Ground truth |
|---|---|---|
| Synthetic SCMs | Known causal interactions; estimator validation | Exact (planted β) |
| Controlled RAG app | Component-level fault injection with a real LLM | Planted faults; empirical I from large-n runs |
| Tool-using LLM workflows | Generalisation beyond RAG | Planted faults |

Existing resources (Who&When, DoVer, LLMRCA, CausalFlow) are **comparison points**, not ground-truth multi-fault benchmarks. We must build our own planted-fault benchmark. That benchmark is a research artifact in its own right.

## 7. Metrics summary

| Metric | Definition |
|---|---|
| Fault localisation accuracy | Correctly identified faulty components |
| Interaction F1 | Correct interacting pairs vs ground truth |
| Interaction estimation error | mean \|Î − I\| |
| CI coverage | Fraction of CIs containing true I (target ≈ 1−α) |
| Configuration sensitivity | Accuracy detecting ΔI ≠ 0 |
| Minimal repair ratio | Repair cost / optimal cost |
| Quality restoration | Quality recovered after repair |
| Experiment efficiency | LLM executions per verified finding |
| Calibration | Confidence vs actual correctness |

All results: ≥ 5 seeds, CIs, significance tests with correction for multiple comparisons.

## 8. Scientific limitations (must be explicit in the system and its reports)

1. **Observability ≠ causality.** Co-occurrence in traces establishes nothing; only interventions count.
2. **LLM nondeterminism.** Use repeated trials, paired designs (same queries across all cells), CIs. Log provider, model id and sampling params. Temperature 0 does **not** guarantee determinism.
3. **Confounding.** Never change model and prompt simultaneously in one contrast. Randomise run order across cells to avoid time drift (provider-side model updates, rate-limit effects).
4. **Incomplete intervention access.** Hosted model internals and third-party services can't be intervened on. The system must distinguish identifiable causes from hypotheses and abstain otherwise.
5. **Oracle validity.** If Q is an LLM judge, its errors can create spurious interactions. Validate Q against human labels on a subset and report agreement.
6. **Bounded scales.** See the ceiling/floor caveat in §4.2.

## 9. Conceptual API (target design — not yet implemented)

```python
from causalfault import CausalFault

engine = CausalFault(application="rag_application", quality_threshold=0.85)

baseline = engine.execute(query="Explain the given research topic")          # 1. capture
graph = engine.reconstruct_dependencies(baseline.trace_id)                   # 2. L2 graph

experiments = engine.discover_interactions(                                  # 3. L3
    faults=["retrieval_degradation", "context_truncation", "prompt_conflict"],
    configurations=["config_A", "config_B"],
    interaction_order=2,
)
analysis = engine.analyze_interactions(experiments)                          # 4. L4
repair = engine.find_minimal_repair(analysis, threshold=0.85, alpha=0.05)    # 5. L5
report = engine.arbitrate(analysis, repair)                                  # 6. L6 → RELEASE/REJECT/ABSTAIN
```

## 10. Technology stack (implementation choices, not contributions)

Python 3.11+, FastAPI, NetworkX, DoWhy/EconML, SciPy/Statsmodels, Optuna, Pydantic, SQLite + JSONL evidence store, OpenTelemetry, Docker (replay isolation), React + Vite dashboard (late phase), Pytest, GitHub Actions. CPU-only is fine; the cost is repeated LLM calls, not training.

## 11. Target package layout

```
causalfault/
├── core/          execution_engine, causal_state, component_registry, configuration_manager
├── capture/       event_collector, provenance_tracker, trace_reconstructor, events (seed)
├── graph/         dependency_graph, temporal_mapper, graph_validator
├── interventions/ fault_injector, replay_engine, intervention_planner, environment_snapshot
├── causal_engine/ scm_builder, effect_estimator, interaction_analyzer (seed), configuration_analyzer, uncertainty_estimator
├── repair/        repair_candidates, minimal_repair_solver (seed), repair_validator
├── quality/       quality_oracles, security_checks, rag_checks, regression_generator
├── evidence/      evidence_ledger, causal_report, release_arbiter
├── experiments/   synthetic_scm (seed), rag_benchmark, fault_scenarios, evaluation
├── api/ · dashboard/
```
