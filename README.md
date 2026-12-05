# CausalFault

**Configuration-Conditioned Causal Fault Interaction Analysis for LLM Applications**

CausalFault measures whether individually harmless component defects in RAG pipelines and tool-using LLM workflows **compound** into severe failures when combined, whether those interactions **shift or invert sign** across models, prompts, and quantisation levels, and what **minimal verified repair** fixes them.

Full tables: [`results/REPORT.md`](results/REPORT.md) · Cross-dataset summary: [`results/replication.md`](results/replication.md) · Issue taxonomy: [`docs/FAULT_TAXONOMY.md`](docs/FAULT_TAXONOMY.md)

---

## Core Idea

```text
I_ij(c) = E[Y({i,j}, c)] - E[Y({i}, c)] - E[Y({j}, c)] + E[Y(empty, c)]
  I < 0 : faults compound      I > 0 : faults mask      Delta_I = I_ij(c') - I_ij(c)
```

Every fault configuration runs on the **exact same paired queries** with deterministic per-query fault hashing, fixed-family **Holm** error control, and explicit **INCONCLUSIVE** abstention.

---

## Architecture

```mermaid
flowchart LR
    APP["App Under Test<br/>(RAG · Tool Workflow · BYO Model)"] --> L1["L1 Execution Capture<br/>(SQLite + JSONL hashes)"]
    L1 --> L2["L2 Dependency Graph<br/>(Typed Causal vs Temporal DAG)"]
    L2 --> L3["L3 Fault Injection &amp; Cache<br/>(Paired designs, partial replay)"]
    L3 --> L4["L4 Interaction Analyser<br/>(I_ij, Delta_I, Holm, Mobius <= 3)"]
    L4 --> L5["L5 Minimal Repair Solver<br/>(LCB-verified repair subsets)"]
    L4 --> L6["L6 Evidence Ledger &amp; Arbiter<br/>(RELEASE / REJECT / ABSTAIN)"]
    L5 --> L6
```

| Layer | Module (`causalfault/`) | Role |
|---|---|---|
| L1 Capture | `capture/events.py`, `event_store.py` | Logs SHA-256 input/output digests and causal parent edges |
| L2 Graph | `graph/dependency_graph.py` | Separates data/control causal edges from temporal order |
| L3 Injection & Cache | `interventions/fault_injector.py`, `rag/llm.py` | Toggles defects via config and replays cached LLM calls |
| L4 Estimator | `causal_engine/interaction_analyzer.py`, `effects.py` | Paired `2x2` contrasts, Holm correction, logit check, `Delta_I` |
| L5 Repair | `repair/minimal_repair_solver.py`, `strategies.py` | Finds lowest-cost LCB-verified repair sets |
| L6 Evidence | `evidence/ledger.py`, `arbiter.py` | Hash-chained findings and `RELEASE` / `REJECT` / `ABSTAIN` gate |
| Apps & UI | `rag/`, `agents/tool_workflow.py`, `api/` | Fictional-KB RAG, HotpotQA/MuSiQue, tool workflow, FastAPI dashboard |

---

## Key Results

### 1. Controlled RAG & Tool Workflow
- **Fictional-KB RAG (`240` questions, `C1`–`C4`):** Retrieval demotion (`-0.05`) and context truncation (`+0.01`) appear mild alone, yet collapse accuracy together (`I = -0.53`, 95% CI `[-0.59, -0.46]`). Switching prompt `P1 -> P2` (`C1 -> C4`) weakens the interaction (`Delta_I = +0.13`), and interaction-aware repair matches exhaustive search in **`2–5`** verifications instead of `27–60`.
- **Tool Workflow (`160` questions, `T1`–`T2`):** Interactions are sub-additive (`+0.09` to `+0.18`), three shift with model size (`0.5B -> 1.5B`), and sampled decoding (`T = 0.7`) triggers arbiter abstention when replay reproducibility drops (`0.79–0.88`).

![Pairwise fault interaction contrast heatmaps across fictional-KB RAG configurations C1 to C4](docs/figures/interaction_heatmaps.png)

### 2. Real Multi-Hop QA (`HotpotQA` & `MuSiQue`)
- Six defects grounded in **444 GitHub issues** (LangChain, LlamaIndex, Haystack; `140` manually coded, `85.7%` class-relevant) with **no interaction designed in**.
- **Emergent compounding:** `reranker_order_bug x context_window_truncation` replicates across families on HotpotQA (`Qwen-1.5B` `-0.118`, `SmolLM2-1.7B` `-0.085`, `Qwen-1.5B 4-bit` `-0.084`).
- **Robust cross-dataset shift:** `prompt_template_bug x strict_output_parser` shifts in the same direction across every `<=3B` model change on both HotpotQA and MuSiQue, under both F1 and Exact Match.
- **Honest negative (repair):** On real data (mostly sub-additive pairs), interaction-aware repair does not beat greedy single-fault repair (`6–21` vs `6–7` verifications).

![HotpotQA pairwise interaction heatmaps across local models and quantisation controls](docs/figures/hotpot_heatmaps.png)

### 3. Cross-Scale Confirmation (`n = 300` API Models) & Quantisation Mechanism
- All three large API families (`Qwen3.8-27B`, `gpt-oss-120B`, `Gemini 3.5 Flash-Lite`) confirm both pre-specified `300`-question tests:
  - **`T1` (`prompt_template_bug x strict_output_parser`) flips sign** from masking in small fp16 models (`+0.204`) to **compounding** (`-0.051`, `-0.160`, `-0.052`; `p <= 3.5e-16`; `Delta_I = -0.255` to `-0.364`).
  - **`T2` (`reranker_order_bug x context_window_truncation`) compounds** across all three families (`-0.078`, `-0.076`, `-0.148`; `p <= 4.0e-3`).
- **Mechanism:** Healthy `Answer:` prefix compliance jumps from `30.7%` (Qwen-1.5B fp16) to `91%–100%` (API models) — and `4-bit NF4` quantisation on identical `1.5B` weights raises compliance to `90.0%` and flips `T1` (`Delta_I = -0.251`) at unchanged healthy F1 (`0.421` vs `0.422`).
- **Baseline comparison:** CAR-style Shapley interaction attribution attenuates under bounded `[0,1]` scores and misses `5/5` Holm-supported pairs on SmolLM2 and all pairs on MuSiQue.

![Cross-scale replication forest plot across local, quantisation, and confirmatory API runs](docs/figures/replication_forest.png)

![Format-compliance mechanism and Shapley vs CausalFault comparison](docs/figures/mechanistic_compliance.png)

### 4. Synthetic Ground Truth & Validation
- Across `20–50`-seed SCM sweeps, CI coverage stays **`0.93–0.96`**, Holm bounds FDR `<= 0.04`, and the release arbiter achieves `0.8%` selective risk (vs `6.4%` for point estimates; ECE `0.023`).
- **Oracle validation:** `96.0%` human agreement (`200/200`, `kappa = 0.920`) and `82.5%` LLM-judge agreement (`kappa = 0.650`).
- **Honest negative (planning):** Adaptive group screening saves ~`30%` cost on sparse `k = 8` synthetic tasks, but yields no net saving on the 6-fault RAG app because partial replay already makes downstream pairs cheap.

![Synthetic SCM estimator breakdown sweeps](docs/figures/breakdown.png)

---

## Quick Start

```bash
# 1. Install (Python 3.11+) and run unit tests
pip install -e ".[dev]" statsmodels matplotlib
python main.py test

# 2. Download public benchmarks (HotpotQA + MuSiQue -> data/external/)
python experiments/download_data.py

# 3. Run experiments or regenerate report
python main.py synthetic
python main.py rag --mock
python experiments/run_hotpot_experiment.py
python experiments/make_report.py
```

### Web Dashboard & Evaluate Your Own Model
```bash
python main.py serve   # http://127.0.0.1:8000 (API docs at /docs)
python main.py evaluate --backend hf --model Qwen/Qwen2.5-0.5B-Instruct
python main.py evaluate --backend openai --base-url http://localhost:11434/v1 --model llama3.2
```
API keys for hosted endpoints go in `.secrets/` (gitignored; held in memory only).

### Docker
```bash
docker compose run --rm test     # CPU test suite
docker compose run --rm demo     # synthetic + mock RAG + report -> results-docker/
docker compose up api            # dashboard & API at http://localhost:8000
```

---

## Open Dataset & Notes

- **`CausalFault-Bench` (`221,008` executions, CC BY-SA 4.0):** Built into `release/causalfault-bench/` via `python experiments/build_dataset.py` with SHA-256 checksums and dataset card.
- **Core rules:** All causal verdicts require intervention experiments (never raw correlation), fixed-family multiplicity control, isolated replay only, and explicit `ABSTAIN` / `INCONCLUSIVE` when underpowered or unreproducible.
- **Limitations:** Interaction claims depend on the outcome scale (`[0,1]` clipping); in-process cache replay assumes no external side effects; baseline comparisons reflect our re-implementations under matched oracles.
