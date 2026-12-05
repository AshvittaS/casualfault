# CausalFault

**Configuration-Conditioned Causal Fault Interaction Discovery for LLM Applications**

Research domain: AI × Software Engineering × Causal Inference
Status: research prototype. All six layers are implemented and evaluated on controlled RAG, a tool workflow, HotpotQA, MuSiQue, and large API models. Last updated: 2026-12-04

Full numbers: **[`results/REPORT.md`](results/REPORT.md)** (regenerated from raw result files). Design log: [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## 1. The question

When two individually tolerable component defects combine, do they cause a disproportionately severe failure? Does that interaction change when the model, prompt, retriever or data configuration changes? And what is the cheapest *verified* repair?

```
I_ij(c) = E[Y(1,1,c)] − E[Y(1,0,c)] − E[Y(0,1,c)] + E[Y(0,0,c)]      (I < 0: faults compound)
ΔI_ij   = I_ij(C') − I_ij(C)
```

## 2. Headline results (see REPORT.md for CIs and every table)

**Real RAG app.** Pipeline: BM25 → memory → context builder → prompt → Qwen2.5 → post-processor → guardrail. 240 questions over a fictional knowledge base. Each configuration gets a full 2^6 factorial over six injected faults, on the same questions in every cell (paired).

| Finding | Evidence |
|---|---|
| Retrieval degradation (main effect −0.05) and context truncation (+0.01) each look harmless, but together cost **I = −0.53 [−0.59, −0.46]** of quality (C1, Holm p ≈ 1e-40). Single-fault attribution would report "two minor issues". | RQ1 |
| The interaction is **configuration-dependent**: the P2 prompt template weakens it to −0.40 (**ΔI = +0.13 [+0.08, +0.18]**, Holm-significant). A weak extra interaction (retrieval × post-processor, −0.06) appears only under P2, and is flagged as fragile (bootstrap stability 0.59, logit-inconsistent). | RQ2 / C4 |
| The mock reader shows a prompt-conflict × memory-contamination interaction. The real 0.5B model does **not**: it follows stale memory notes whatever the prompt says (main effect −0.21). Mechanistic intuitions do not transfer automatically. | RQ1 |
| Swapping the model to Qwen2.5-1.5B (C3) leaves the main interaction intact (I = −0.58, ΔI n.s.). Healthy quality rises to 1.00, and two small *masking* (I > 0) interactions appear. | RQ2 |
| With all six faults present, the interaction-aware repair solver finds the same minimal-cost verified repair as exhaustive search with **2–5 replay verifications instead of 27–60** across C1–C4, and reports cost-tied alternatives. | RQ3 |
| **Generalisation, tool-using workflow** (lookup + calculator tools, 160 questions): interactions there are *sub-additive* (I = +0.09 to +0.18), and three of them are **configuration-dependent**: they appear only with the 1.5B model (ΔI = +0.12 to +0.15, Holm). Interaction-aware repair was *not* cheaper than the additive model on this workflow (5 vs 3 verifications). | RQ1/RQ2/RQ3 |
| Under sampled decoding (T = 0.7, 3 seeds) the interaction is stable (I = −0.51 ± 0.03). The arbiter's replay check sees ~0.8–0.9 reproducibility and withholds RELEASE where it should. | RQ4 |

![Pairwise fault interaction contrast heatmaps across fictional-KB RAG configurations C1 to C4](docs/figures/interaction_heatmaps.png)

*Fictional-KB RAG (`C1`–`C4`): retrieval degradation × context truncation compounds severely (`-0.40` to `-0.58`), weakens under prompt `P2` (`C4`, `ΔI = +0.13`), and shows Holm-supported masking under `1.5B` (`C3`). Stars indicate Holm-supported pairs.*

**Real data: HotpotQA with faults grounded in real bug reports** (official dev set, distractor setting, 300 paired questions, full 2⁶ factorial for each of 3 models from 2 families; faults modelled on LangChain/LlamaIndex/Haystack defect classes, see [`docs/FAULT_TAXONOMY.md`](docs/FAULT_TAXONOMY.md); no interaction designed in; official answer F1).

| Finding | Evidence |
|---|---|
| An **emergent compounding interaction** that nobody planted: reranker ordering bug × context-window truncation (the bug moves the best passage to the end, truncation cuts it). It **replicates across model families**: Qwen2.5-1.5B I = −0.118 [−0.174, −0.062]; SmolLM2-1.7B I = −0.085 [−0.136, −0.033]; absent in Qwen2.5-0.5B | Holm-supported |
| **Changing only the model shifts interactions**: 8 Holm-supported ΔI across the two model changes, several flipping sign (masking → compounding), e.g. ΔI = −0.136 for the pair above (0.5B → 1.5B) | configuration dependence on real data |
| Most real-data interactions are **sub-additive** (template × parser +0.20, chunking × parser +0.10): defects that break the same answers overlap | — |
| **Shapley credit (CAR-style) misses the compounding pair**: context-averaged −0.025 / −0.021 vs −0.118 / −0.085; exact Shapley flags 0 of 5 interactions for SmolLM2 | real-data baseline comparison |
| **Robust to the metric**: 8 of 10 interactions and the key shifts hold under exact match instead of F1 | metric sensitivity |
| **Negative result**: on real data, interaction-aware repair is *not* cheaper than greedy repair (6–21 vs 6–7 verifications), because most interactions are sub-additive | reported as-is |

![HotpotQA pairwise interaction heatmaps across local models and quantisation controls](docs/figures/hotpot_heatmaps.png)

*HotpotQA (`n = 300`, issue-grounded faults with no interaction designed in): `reranker × truncation` emerges as compounding in `Qwen-1.5B` (`-0.118`), `SmolLM2-1.7B` (`-0.085`), and `1.5B 4-bit` (`-0.084`), while `1.5B 8-bit` (`H9`) preserves `fp16` (`H2`) structure and `1.5B 4-bit` (`H10`) inverts parser-related pairs.*

**Second real dataset and replication** (MuSiQue-Ans, 299 questions, 2–4 hops; plus Qwen2.5-3B in 4-bit on both datasets). The full cross-dataset table is in [`results/replication.md`](results/replication.md).

| Finding | Evidence |
|---|---|
| **Most robust result:** the prompt-template bug × strict output parser interaction **shifts in the same direction for every model change, on both datasets, under both F1 and exact match** (HotpotQA 0.5B→1.5B +0.239, →SmolLM2 +0.090, →3B +0.123; MuSiQue 0.5B→1.5B +0.070) | Holm-supported ΔI |
| Sub-additive parser interactions replicate across 3 models (chunking × parser, template × parser) | Holm-supported |
| The reranker-order × truncation compounding pair appears in Qwen-1.5B and SmolLM2 but **not** in Qwen-3B (4-bit) or on MuSiQue: interaction is configuration-dependent and non-monotonic in model size (quantisation is a confound for 3B) | reported as-is |
| MuSiQue is near the floor for ≤3B models (healthy F1 0.12–0.20), which limits power there | limitation |
| Shapley credit detects none of the MuSiQue interactions | baseline comparison |

**Large API models & 300-question confirmation.** Qwen3.8-27B and gpt-oss-120B (Groq), and Gemini 3.5 Flash-Lite (Google AI Studio) completed both the paired 60-question HotpotQA study (`results/hotpot_api_analysis.json`) and the full 300-question confirmatory study (`results/hotpot_confirm.json`). On all 300 questions, **all three large families confirm both pre-specified tests**: `T1` (`prompt_template_bug × strict_output_parser`) flips sign to *compounding* (`H4C` $I = -0.051$, $p = 3.5 \times 10^{-16}$; `H5C` $I = -0.160$, $p = 1.2 \times 10^{-43}$; `H6C` $I = -0.052$, $p = 2.5 \times 10^{-16}$; shift vs Qwen-1.5B $\Delta I = -0.255$ to $-0.364$), and `T2` (`reranker_order_bug × context_window_truncation`) compounds across all three families (`H4C` $I = -0.078$, $p = 3.8 \times 10^{-3}$; `H5C` $I = -0.076$, $p = 4.0 \times 10^{-3}$; `H6C` $I = -0.148$, $p = 2.0 \times 10^{-6}$). Keys go in the gitignored `.secrets/` folder.

![Cross-scale replication forest plot across local, quantisation, and confirmatory API runs](docs/figures/replication_forest.png)

*Cross-scale forest plot (95% CIs): `T1` (`prompt_template_bug × strict_output_parser`) flips from sub-additive masking in small `fp16`/`8-bit` models to compounding across `1.5B 4-bit` and all three `n = 300` confirmatory API families (`H4C`, `H5C`, `H6C`), while `T2` (`reranker_order_bug × context_window_truncation`) remains consistently compounding.*

![Format-compliance mechanism and Shapley vs CausalFault comparison](docs/figures/mechanistic_compliance.png)

*Mechanism and attribution comparison: **(A)** healthy `Answer:` prefix compliance drives `T1` sign inversion across model scales and `4-bit` NF4 quantisation at unchanged healthy F1 (`0.422` vs `0.421`); **(B)** context-averaged Shapley interaction attribution attenuates under `[0,1]` bounded metrics.*

**Open dataset: CausalFault-Bench.** 221,008 executions (5 benchmarks × fault combinations × questions; answers and scores), CC BY-SA 4.0, built by `python experiments/build_dataset.py` into `release/causalfault-bench/` with a dataset card, SHA-256 checksums and a standard-library loader. Browse and download it on the website's **Dataset** page.

**Synthetic SCMs (exact ground truth, 20–50 seeds).**

| Finding | Number |
|---|---|
| CI coverage on the outcome scale | 0.93–0.96 in every sweep |
| Detection limit at n = 40/cell | F1 0.90 at \|I\| ∈ [0.05, 0.10], 0.42 at [0.03, 0.06] |
| ΔI is much harder to detect than I | ΔI-F1 0.52 vs I-F1 1.00 at \|I\| ∈ [0.10, 0.15] |
| Ceiling/binary outcomes: latent vs outcome-scale interactions diverge | latent-truth FDR 0.44–0.49 at b0 ≥ 1.05; outcome-scale coverage stays 0.95 |
| Multiplicity control is essential | uncorrected FDR 0.27 → 0.64 (k = 6 → 15); Holm/BH ≤ 0.04 |
| Adaptive group screening (C2) vs exhaustive pairwise, k = 8 | ~F1 0.95 at ~70 % of the cost; random at the same budget F1 0.65–0.74; covering array + Lasso F1 0.47–0.57 |
| C2 on the real RAG app (k = 6, partial replay) | **no cost saving**, a negative result |
| Repair (C3) | interaction-aware: cost/optimum 1.04 with 3.7 verifications; additive model 8.3; exhaustive 27.9; fix-all cost 2.6× |
| Arbiter (RQ4) | selective risk 0.8 % at 66 % coverage vs 6.4 % for point-estimate decisions; never RELEASEs with broken instrumentation or unreproducible replays; ECE 0.023 |

**Prior-work comparison and oracle checks.**

| Finding | Number |
|---|---|
| CAR-style exact Shapley interaction index equals our estimand only with unbounded outcomes | F1 1.00 vs 0.99, but 256 vs 37 cells; MC-Shapley at equal budget F1 0.35 |
| With bounded quality scores (realistic) the context-averaged Shapley estimand diverges | F1 0.14–0.55 vs ours 0.98–0.99 |
| Locating arrays (CIT) / LOO responsibility (CausalFlow/DoVer-style) | F1 0.07–0.65 / cannot name pairs (localisation 0.50–1.00) |
| Repair ordered by Shapley / LOO vs interaction-aware | cost/optimum 1.45 / 1.51 vs 1.23 |
| Oracle Q vs independent LLM judge (200 real answers) | agreement 0.825, κ 0.65; disagreements are partial-credit answers |
| Strict binary oracle re-scoring | main interaction and C1→C4 shift unchanged; weak (\|I\| < 0.1) findings change |

![Synthetic SCM estimator breakdown sweeps](docs/figures/breakdown.png)

*Estimator operating characteristics across synthetic SCM sweeps (20–50 seeds): outcome-scale CI coverage remains near `0.95`, `ΔI` needs larger samples than `I`, and Holm correction bounds FDR `≤ 0.04`.*

## 3. Architecture → code

```mermaid
flowchart LR
    APP["App Under Test<br/>(RAG · Tool Workflow · BYO Model)"] --> L1["L1 Execution Capture<br/>(SQLite + JSONL, input/output hashes)"]
    L1 --> L2["L2 Dependency Graph<br/>(Typed Causal vs Temporal DAG)"]
    L2 --> L3["L3 Fault Injection &amp; Replay Cache<br/>(Paired designs, hash-seeded defects)"]
    L3 --> L4["L4 Interaction Analyser<br/>(I_ij, ΔI, Holm, Möbius ≤ 3)"]
    L4 --> L5["L5 Minimal Repair Solver<br/>(LCB-verified candidate subsets)"]
    L4 --> L6["L6 Evidence Ledger &amp; Arbiter<br/>(Hash chain · RELEASE / REJECT / ABSTAIN)"]
    L5 --> L6
```

| Layer | Module | What it does |
|---|---|---|
| App under test | `rag/kb.py`, `rag/pipeline.py`, `rag/llm.py` | Fictional KB with confusable siblings; 8-component RAG pipeline; HF local LLM with a persistent response cache, plus a mock reader for CPU tests |
| L1 capture | `capture/events.py`, `capture/event_store.py` | Typed events with explicit/inferred/uncertain parent links; SQLite + JSONL evidence |
| L2 graph | `graph/dependency_graph.py` | Typed DAG, causal vs temporal edges, validation, component graph |
| L3 faults & designs | `interventions/fault_injector.py`, `interventions/design.py` | Config-driven faults with paired per-query draws; full/pairwise designs, covering arrays, randomised order |
| L3/L4 estimation | `causal_engine/interaction_analyzer.py`, `effects.py`, `sparse_model.py` | Paired 2×2 contrasts, Holm/BH with a fixed family, equivalence verdicts, logit check, Möbius effects of order ≤ 3, ΔI, Lasso |
| C2 planning | `planning/planner.py` | Exhaustive, covering + confirm, adaptive group screening (EIG × Risk / Cost, graph prior, replay cost model) |
| L5 repair | `repair/minimal_repair_solver.py`, `repair/strategies.py` | LCB-verified minimal repair: exhaustive, fix-all, greedy, additive, interaction-aware |
| L6 evidence | `evidence/ledger.py`, `evidence/arbiter.py`, `quality/regression.py` | Hash-chained evidence ledger with 4 labels; config-specific evidence with bootstrap stability; RELEASE/REJECT/ABSTAIN; regression scenarios |
| Generalisation | `agents/tool_workflow.py` | Tool-using LLM workflow (planner → lookup → calculator → LLM) with its own 6 faults, plugged into the same engine via `app_factory` |
| Baselines | `baselines/attribution.py` | CAR-style Shapley (exact + MC) and Shapley interaction index, CausalFlow/DoVer-style LOO responsibility, locating arrays |
| Facade | `core/engine.py` | `CausalFault`: `execute → reconstruct_dependencies → discover_interactions → analyze_interactions → find_minimal_repair → arbitrate` |
| Website + API | `api/server.py`, `api/static/` | FastAPI app: product site, model evaluation jobs, playground, results dashboard (read-only over results) |
| Bring-your-own model | `rag/llm.py` (`make_llm`, `OpenAICompatLLM`), `core/evaluate.py` | Evaluate any HF / OpenAI-compatible model |

## 4. Running it

Environment: conda env **`dl`** (Python 3.11, PyTorch + CUDA). Dependencies install via `pip install -e ".[dev]" statsmodels matplotlib`; activate with `conda activate dl`.

```bash
python main.py test          # 43 tests (CPU, mock reader)
python main.py synthetic     # seed benchmark, 20 seeds
python main.py breakdown     # estimator breakdown sweeps   -> results/breakdown/
python main.py repair        # synthetic RQ3/RQ4            -> results/repair_calibration/
python main.py rag           # real RAG, configs C1 C2 C4 C3 (GPU, ~15 min with a warm cache)
python main.py rag --mock    # same pipeline with the mock reader (CPU, ~1 min)
python experiments/run_hotpot_experiment.py  # real-data study (HotpotQA, 3 models)
python experiments/run_hotpot_experiment.py --dataset musique  # second real dataset
python experiments/replication_table.py      # cross-dataset replication table
python experiments/supervise.py --watch <file> --log <log> -- <cmd>  # watchdog for long GPU runs
python experiments/build_dataset.py          # open dataset release
python main.py planner       # C2 planner benchmark (needs results/rag)
python main.py baselines     # Shapley / LOO / locating-array comparison
python main.py oracle        # LLM-judge agreement + human labeling sheet
python main.py report        # -> results/REPORT.md
python main.py serve         # http://127.0.0.1:8000/docs
python experiments/run_rag_stochastic.py   # RQ4 with sampled decoding
python experiments/run_tool_experiment.py  # tool-using workflow, T1 (0.5B) / T2 (1.5B)
```

**4 GB VRAM notes:** one model is resident at a time. The 0.5B model peaks at ~1.4 GB. The 1.5B model is fp16, loaded from `models/Qwen2.5-1.5B-Instruct` (downloaded with resumable curl). The VRAM cap (D-011) turns Windows shared-memory spill into an OOM, which halves the batch. Use `--batch 12` or lower. The LLM response cache (`results/rag/llm_cache.sqlite`) makes re-runs cheap; delete it to force fresh generations.

## 4.0 Data and models (not stored in git)

```bash
python experiments/download_data.py   # HotpotQA (CC BY-SA 4.0) + MuSiQue (CC BY 4.0) -> data/external/
```
Models download automatically from Hugging Face on first use. API keys for the optional large-model runs go in `.secrets/` (gitignored). The open dataset (`release/causalfault-bench/`, built by `python experiments/build_dataset.py`) is distributed separately as a release asset.

## 4a. Website and bring-your-own-model evaluation

```bash
python main.py serve        # http://127.0.0.1:8000
```

| Page | What it does |
|---|---|
| **Product** | What CausalFault finds, how it works, live headline numbers |
| **Evaluate a model** | Run the full fault-interaction analysis on **any model**: a Hugging Face id or local folder (runs on your GPU), any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, llama.cpp, OpenAI, …), or the mock reader. Shows progress, the interaction map, single-fault effects, Holm verdicts, the cheapest verified repair and sample answers; keeps a history for comparing models |
| **Playground** | Pick a question and a configuration, switch faults on, and compare the healthy and faulty pipelines side by side (retrieved documents, context, memory, raw output), with any model |
| **Results** | Dashboard of the research results: per-configuration interaction maps, ΔI shifts, repairs, release decisions, the tool workflow, the evidence ledger |
| **Docs** | How to run, CLI and Python examples, the fault catalogue |

The same evaluation from the command line or Python:

```bash
python main.py evaluate --backend hf --model microsoft/Phi-3-mini-4k-instruct
python main.py evaluate --backend openai --base-url http://localhost:11434/v1 --model llama3.2
python main.py evaluate --backend openai --base-url https://api.openai.com/v1 --model gpt-4o-mini --api-key-env OPENAI_API_KEY
```
```python
from causalfault.rag.llm import make_llm
from causalfault.core.evaluate import evaluate_model
report = evaluate_model(make_llm("hf", "Qwen/Qwen2.5-0.5B-Instruct"), n_questions=60)
```
API keys are held in memory only and never written to disk or results. Evaluations are saved to `results/evaluations/`.

## 4b. Running with Docker (no local Python setup needed)

```bash
docker compose run --rm test     # 43 tests on CPU
docker compose run --rm demo     # synthetic benchmarks + mock-reader RAG + report -> results-docker/REPORT.md
docker compose up api            # website + API -> http://localhost:8000 (mock reader / API models)
docker compose up web-gpu        # website with local Hugging Face models on an NVIDIA GPU
docker compose run --rm gpu      # real-LLM RAG experiment (NVIDIA GPU + NVIDIA Container Toolkit / WSL2)
```

* `Dockerfile` — CPU image (python:3.11-slim). Add `--build-arg WITH_LLM=1` for CPU torch + transformers.
* `Dockerfile.gpu` — CUDA image (pytorch/pytorch, CUDA 12.4). Models download into the `hf-cache` volume on first run.
* Results are written to mounted folders (`results-docker/` for the demo, `results/` for the GPU run), never into the image.

## 5. Known limitations

1. The quality oracle is validated against both an LLM judge ($\kappa = 0.65$) and 200 human labels (`96.0%` agreement, $\kappa = 0.920$ via `results/oracle_validation/labeling_sheet.csv`), as well as strict-oracle re-scoring; disagreements reflect `Q = 0.5` partial-credit sibling swaps.
2. Two of the six faults are deliberately mechanistic (retrieval demotion + context truncation). That interaction is plausible by design; the method's job is to *measure* it and its configuration dependence. The other pairs are emergent.
3. Interaction verdicts are scale-dependent (D-005). Claims are on the outcome scale and carry a logit-consistency flag.
4. Replay is in-process via the response cache. Docker isolation is not implemented.
5. Group screening assumes no sign cancellation within a group.
6. The tool workflow is a fixed planner + 2 tools; there is no free-form agent loop yet.
7. The baselines are re-implementations from the methods' published descriptions, not the original authors' code.

## 6. Ground rules (unchanged)

- Every causal claim is backed by an intervention experiment, not a trace correlation. Trace associations are logged as `CORRELATIONAL` and never decide anything.
- Every reported number comes from repeated runs/seeds with CIs. Holm correction over a fixed family.
- The system can say **ABSTAIN / INCONCLUSIVE**.
- Repairs are never applied to production; they are verified in isolated replay only.
