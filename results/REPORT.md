# CausalFault — Results Report

Generated from raw result files by `experiments/make_report.py`. All claims below are backed by intervention experiments; correlational observations are labelled as such.

## 1. Real RAG application (local LLMs, 240 fictional-KB questions, full 2^6 factorial per configuration)

| Config | Healthy quality E[Y(0)] |
|---|---|
| C1 | 0.973 |
| C2 | 0.960 |
| C4 | 0.919 |
| C3 | 1.000 |

### Single-fault (main) effects

| Config | retrieval_degradation | context_truncation | prompt_conflict | memory_contamination | postprocessor_transform | guardrail_false_positive |
|---|---|---|---|---|---|---|
| C1 | -0.052 | +0.006 | +0.004 | -0.208 | -0.181 | -0.121 |
| C2 | -0.023 | +0.017 | +0.000 | -0.196 | -0.181 | -0.121 |
| C4 | -0.138 | +0.008 | +0.004 | -0.202 | -0.197 | -0.121 |
| C3 | -0.013 | +0.000 | +0.000 | -0.237 | -0.189 | -0.121 |

### RQ1 — Interactions supported after Holm correction (paired 2x2 contrasts)

| Config | Fault i | Fault j | I_ij | 95% CI | Holm p | main_i | main_j | logit-consistent |
|---|---|---|---|---|---|---|---|---|
| C1 | retrieval_degradation | context_truncation | -0.525 | [-0.587, -0.463] | 9.3e-41 | -0.052 | +0.006 | True |
| C2 | retrieval_degradation | context_truncation | -0.554 | [-0.618, -0.490] | 6.4e-42 | -0.023 | +0.017 | True |
| C3 | retrieval_degradation | context_truncation | -0.575 | [-0.637, -0.513] | 1.9e-46 | -0.012 | +0.000 | True |
| C3 | memory_contamination | guardrail_false_positive | +0.054 | [+0.025, +0.083] | 3.5e-03 | -0.238 | -0.121 | True |
| C3 | context_truncation | memory_contamination | +0.071 | [+0.031, +0.111] | 7.2e-03 | +0.000 | -0.238 | False |
| C4 | retrieval_degradation | context_truncation | -0.396 | [-0.458, -0.334] | 3.7e-27 | -0.137 | +0.008 | True |
| C4 | retrieval_degradation | postprocessor_transform | -0.061 | [-0.098, -0.024] | 1.8e-02 | -0.137 | -0.197 | False |

Verdict counts per configuration (15 pairs each): C1: {'interaction_supported': 1, 'no_interaction': 12, 'inconclusive': 2}; C2: {'interaction_supported': 1, 'no_interaction': 11, 'inconclusive': 3}; C4: {'interaction_supported': 2, 'no_interaction': 9, 'inconclusive': 4}; C3: {'interaction_supported': 3, 'no_interaction': 10, 'inconclusive': 2}

![interaction heatmaps](interaction_heatmaps.png)

### RQ2 — Configuration-dependent interactions (ΔI = I(C) − I(C1), Holm)

| From | To | Pair | I(from) | I(to) | ΔI | 95% CI | verdict |
|---|---|---|---|---|---|---|---|
| C1 | C4 | retrieval_degradation x context_truncation | -0.525 | -0.396 | +0.129 | [+0.083, +0.175] | interaction_supported |
| C1 | C4 | retrieval_degradation x postprocessor_transform | +0.012 | -0.061 | -0.073 | [-0.108, -0.038] | interaction_supported |

### C4 — Configuration-specific evidence (pairs supported anywhere)

| Pair | holds in | absent (additive) in | inconclusive in | config-dependent | bootstrap stability |
|---|---|---|---|---|---|
| retrieval_degradation x context_truncation | C1, C2, C4, C3 | - | - | True | C1:1.00, C2:1.00, C4:1.00, C3:1.00 |
| retrieval_degradation x postprocessor_transform | C4 | C1, C2, C3 | - | True | C1:1.00, C2:1.00, C4:0.59, C3:1.00 |
| context_truncation x memory_contamination | C3 | C2, C4 | C1 | False | C1:0.54, C2:0.80, C4:0.78, C3:0.75 |
| memory_contamination x guardrail_false_positive | C3 | C1, C2 | C4 | False | C1:0.78, C2:0.78, C4:0.58, C3:0.66 |

### Three-way interaction terms (Möbius, Holm p<0.05, |b|>=0.05)

| Config | Term | b | 95% CI |
|---|---|---|---|
| C1 | retrieval_degradation x context_truncation x memory_contamination | +0.096 | [+0.050, +0.142] |
| C1 | retrieval_degradation x context_truncation x postprocessor_transform | +0.092 | [+0.071, +0.112] |
| C1 | retrieval_degradation x context_truncation x guardrail_false_positive | +0.054 | [+0.025, +0.083] |
| C2 | retrieval_degradation x context_truncation x memory_contamination | +0.110 | [+0.064, +0.156] |
| C2 | retrieval_degradation x context_truncation x postprocessor_transform | +0.093 | [+0.070, +0.116] |
| C2 | retrieval_degradation x context_truncation x guardrail_false_positive | +0.062 | [+0.032, +0.093] |
| C4 | retrieval_degradation x context_truncation x memory_contamination | +0.092 | [+0.049, +0.135] |
| C4 | retrieval_degradation x context_truncation x postprocessor_transform | +0.165 | [+0.123, +0.208] |
| C3 | retrieval_degradation x context_truncation x memory_contamination | +0.067 | [+0.029, +0.104] |
| C3 | retrieval_degradation x context_truncation x postprocessor_transform | +0.101 | [+0.080, +0.122] |
| C3 | retrieval_degradation x context_truncation x guardrail_false_positive | +0.067 | [+0.035, +0.098] |

### Correlational trace observations (NOT causal; never used to decide)

| Config | Trace feature | rate | quality gap |
|---|---|---|---|
| C2 | answer_not_supported_by_context | 0.00 | -0.964 |
| C4 | answer_not_supported_by_context | 0.01 | -0.926 |

### RQ3 — Minimal repair on the RAG app (all six faults present)

| Config | Strategy | cost | replay verifications | verified mean | repair set(s) |
|---|---|---|---|---|---|
| C1 | exhaustive | 6.0 | 47 | 0.917 | context_truncation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C1 | fix_all | 10.0 | 1 | 0.973 | retrieval_degradation+context_truncation+prompt_conflict+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C1 | greedy_individual | 8.0 | 5 | 0.983 | retrieval_degradation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C1 | additive_model | 6.0 | 7 | 0.917 | context_truncation+memory_contamination+postprocessor_transform+guardrail_false_positive; retrieval_degradation+memory_contamination+postprocessor_transform |
| C1 | interaction_aware | 6.0 | 5 | 0.917 | context_truncation+memory_contamination+postprocessor_transform+guardrail_false_positive; retrieval_degradation+memory_contamination+postprocessor_transform |
| C1 | *point-estimate optimum* | 4.0 | – | – | context_truncation+memory_contamination+postprocessor_transform |
| C2 | exhaustive | 6.0 | 47 | 0.923 | context_truncation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C2 | fix_all | 10.0 | 1 | 0.960 | retrieval_degradation+context_truncation+prompt_conflict+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C2 | greedy_individual | 8.0 | 5 | 0.977 | retrieval_degradation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C2 | additive_model | 6.0 | 8 | 0.923 | context_truncation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C2 | interaction_aware | 6.0 | 5 | 0.923 | context_truncation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C2 | *point-estimate optimum* | 4.0 | – | – | context_truncation+memory_contamination+postprocessor_transform |
| C4 | exhaustive | 8.0 | 60 | 0.919 | retrieval_degradation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C4 | fix_all | 10.0 | 1 | 0.919 | retrieval_degradation+context_truncation+prompt_conflict+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C4 | greedy_individual | 8.0 | 5 | 0.919 | retrieval_degradation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C4 | additive_model | 8.0 | 4 | 0.919 | retrieval_degradation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C4 | interaction_aware | 8.0 | 3 | 0.919 | retrieval_degradation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C4 | *point-estimate optimum* | 7.0 | – | – | memory_contamination+postprocessor_transform+prompt_conflict+retrieval_degradation |
| C3 | exhaustive | 4.0 | 27 | 0.871 | context_truncation+memory_contamination+postprocessor_transform |
| C3 | fix_all | 10.0 | 1 | 1.000 | retrieval_degradation+context_truncation+prompt_conflict+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C3 | greedy_individual | 8.0 | 5 | 1.000 | retrieval_degradation+memory_contamination+postprocessor_transform+guardrail_false_positive |
| C3 | additive_model | 4.0 | 3 | 0.871 | context_truncation+memory_contamination+postprocessor_transform |
| C3 | interaction_aware | 4.0 | 2 | 0.871 | context_truncation+memory_contamination+postprocessor_transform |
| C3 | *point-estimate optimum* | 4.0 | – | – | context_truncation+memory_contamination+postprocessor_transform |

### L6 — Release decisions

| Config | Active faults | Decision | mean | LCB | UCB | reproducibility |
|---|---|---|---|---|---|---|
| C1 | (none) | **RELEASE** | 0.973 | 0.957 | 0.989 | 1.00 |
| C1 | postprocessor_transform | **ABSTAIN** | 0.792 | 0.769 | 0.814 | 1.00 |
| C1 | retrieval_degradation | **RELEASE** | 0.921 | 0.893 | 0.949 | 1.00 |
| C1 | retrieval_degradation, context_truncation | **REJECT** | 0.402 | 0.351 | 0.453 | 0.96 |
| C2 | (none) | **RELEASE** | 0.960 | 0.941 | 0.980 | 1.00 |
| C2 | postprocessor_transform | **ABSTAIN** | 0.779 | 0.754 | 0.804 | 1.00 |
| C2 | retrieval_degradation | **RELEASE** | 0.938 | 0.913 | 0.962 | 1.00 |
| C2 | retrieval_degradation, context_truncation | **REJECT** | 0.400 | 0.349 | 0.451 | 1.00 |
| C4 | (none) | **RELEASE** | 0.919 | 0.891 | 0.946 | 1.00 |
| C4 | postprocessor_transform | **REJECT** | 0.722 | 0.688 | 0.756 | 1.00 |
| C4 | retrieval_degradation | **ABSTAIN** | 0.781 | 0.738 | 0.825 | 0.96 |
| C4 | retrieval_degradation, context_truncation | **REJECT** | 0.394 | 0.343 | 0.445 | 1.00 |
| C3 | (none) | **RELEASE** | 1.000 | 1.000 | 1.000 | 1.00 |
| C3 | postprocessor_transform | **ABSTAIN** | 0.811 | 0.793 | 0.829 | 1.00 |
| C3 | retrieval_degradation | **RELEASE** | 0.988 | 0.976 | 0.999 | 1.00 |
| C3 | retrieval_degradation, context_truncation | **REJECT** | 0.412 | 0.361 | 0.464 | 1.00 |

## 2. Estimator breakdown on synthetic SCMs (20 seeds/point, exact ground truth)

Latent-scale truth = planted β; outcome-scale truth = exact E[Y] contrast after clipping/binarisation (what the estimator actually targets).

| Sweep | Setting | method | F1 | FDR | CI cov. | ΔI F1 | outcome F1 | outcome CI cov. |
|---|---|---|---|---|---|---|---|---|
| interaction_size | |I|~U(0.01, 0.03) | holm | 0.05±0.12 | 0.00 | 0.95 | 0.00 | 0.17 | 0.95 |
| interaction_size | |I|~U(0.03, 0.06) | holm | 0.42±0.26 | 0.00 | 0.95 | 0.03 | 0.42 | 0.95 |
| interaction_size | |I|~U(0.05, 0.1) | holm | 0.90±0.10 | 0.00 | 0.95 | 0.21 | 0.90 | 0.95 |
| interaction_size | |I|~U(0.1, 0.15) | holm | 1.00±0.00 | 0.00 | 0.95 | 0.52 | 1.00 | 0.95 |
| interaction_size | |I|~U(0.15, 0.25) | holm | 1.00±0.00 | 0.00 | 0.95 | 0.56 | 1.00 | 0.95 |
| interaction_size | |I|~U(0.2, 0.4) | holm | 1.00±0.00 | 0.00 | 0.95 | 0.75 | 1.00 | 0.95 |
| noise | sd=0.05 | holm | 0.97±0.07 | 0.00 | 0.95 | 0.45 | 0.97 | 0.95 |
| noise | sd=0.1 | holm | 0.67±0.20 | 0.00 | 0.95 | 0.11 | 0.67 | 0.95 |
| noise | sd=0.15 | holm | 0.37±0.26 | 0.00 | 0.95 | 0.03 | 0.37 | 0.96 |
| noise | sd=0.2 | holm | 0.16±0.21 | 0.00 | 0.95 | 0.00 | 0.16 | 0.96 |
| noise | sd=0.3 | holm | 0.08±0.15 | 0.00 | 0.96 | 0.00 | 0.08 | 0.95 |
| n_per_cell | n=10 | holm | 0.06±0.12 | 0.07 | 0.94 | 0.00 | 0.06 | 0.93 |
| n_per_cell | n=20 | holm | 0.17±0.20 | 0.12 | 0.92 | 0.00 | 0.17 | 0.92 |
| n_per_cell | n=40 | holm | 0.37±0.26 | 0.00 | 0.95 | 0.03 | 0.37 | 0.96 |
| n_per_cell | n=80 | holm | 0.72±0.17 | 0.03 | 0.93 | 0.11 | 0.72 | 0.95 |
| n_per_cell | n=160 | holm | 0.90±0.08 | 0.02 | 0.94 | 0.33 | 0.90 | 0.95 |
| n_per_cell | n=320 | holm | 0.97±0.05 | 0.00 | 0.95 | 0.52 | 0.97 | 0.96 |
| ceiling | b0=0.85 | holm | 1.00±0.00 | 0.00 | 0.95 | 0.75 | 1.00 | 0.95 |
| ceiling | b0=0.95 | holm | 1.00±0.00 | 0.00 | 0.93 | 0.75 | 1.00 | 0.96 |
| ceiling | b0=1.0 | holm | 0.94±0.08 | 0.10 | 0.68 | 0.82 | 0.71 | 0.96 |
| ceiling | b0=1.05 | holm | 0.70±0.16 | 0.44 | 0.20 | 0.81 | 0.54 | 0.94 |
| ceiling | b0=1.15 | holm | 0.65±0.19 | 0.49 | 0.14 | 0.81 | 0.67 | 0.95 |
| binary_judge | flip=0.0 | holm | 0.99±0.03 | 0.03 | 0.81 | 0.25 | 0.32 | 0.95 |
| binary_judge | flip=0.05 | holm | 0.97±0.05 | 0.03 | 0.86 | 0.28 | 0.33 | 0.95 |
| binary_judge | flip=0.1 | holm | 0.93±0.08 | 0.03 | 0.88 | 0.20 | 0.33 | 0.95 |
| binary_judge | flip=0.2 | holm | 0.61±0.23 | 0.06 | 0.92 | 0.03 | 0.25 | 0.93 |
| binary_judge | flip=0.3 | holm | 0.23±0.25 | 0.03 | 0.92 | 0.00 | 0.18 | 0.95 |
| n_faults | k=6 | none | 0.61±0.18 | 0.27 | 0.95 | 0.03 | 0.61 | 0.96 |
| n_faults | k=6 | holm | 0.37±0.26 | 0.00 | 0.95 | 0.03 | 0.37 | 0.96 |
| n_faults | k=6 | bh | 0.40±0.25 | 0.00 | 0.95 | 0.03 | 0.40 | 0.96 |
| n_faults | k=10 | none | 0.55±0.18 | 0.50 | 0.95 | 0.05 | 0.55 | 0.95 |
| n_faults | k=10 | holm | 0.34±0.23 | 0.02 | 0.95 | 0.05 | 0.34 | 0.95 |
| n_faults | k=10 | bh | 0.35±0.25 | 0.04 | 0.95 | 0.05 | 0.35 | 0.95 |
| n_faults | k=15 | none | 0.45±0.15 | 0.64 | 0.95 | 0.02 | 0.45 | 0.95 |
| n_faults | k=15 | holm | 0.15±0.14 | 0.03 | 0.95 | 0.02 | 0.15 | 0.95 |
| n_faults | k=15 | bh | 0.19±0.19 | 0.03 | 0.95 | 0.02 | 0.19 | 0.95 |

![breakdown](breakdown/breakdown.png)

## 3. Experiment planning (C2)

### synthetic k=8 (cost = cell executions)

**prior_valid(locality=0.9)**

| Strategy | F1 | precision | recall | cost |
|---|---|---|---|---|
| exhaustive | 0.99±0.04 | 1.00 | 0.98 | 1480 |
| covering+confirm | 0.46±0.26 | 0.80 | 0.33 | 790 |
| adaptive | 0.98±0.06 | 1.00 | 0.97 | 1020 |
| adaptive+graph | 0.99±0.04 | 1.00 | 0.98 | 1018 |
| adaptive-noGroups | 0.99±0.04 | 1.00 | 0.98 | 1480 |
| adaptive-equivalence | 0.99±0.04 | 1.00 | 0.98 | 1936 |
| adaptive-g4 | 0.93±0.13 | 1.00 | 0.88 | 880 |
| random@adaptive_budget | 0.72±0.24 | 0.95 | 0.62 | 1020 |
| random@adaptive+graph_budget | 0.74±0.18 | 1.00 | 0.62 | 1018 |

**prior_wrong(locality=0.0)**

| Strategy | F1 | precision | recall | cost |
|---|---|---|---|---|
| exhaustive | 0.98±0.06 | 1.00 | 0.97 | 1480 |
| covering+confirm | 0.45±0.30 | 0.75 | 0.33 | 786 |
| adaptive | 0.97±0.07 | 1.00 | 0.95 | 1038 |
| adaptive+graph | 0.97±0.07 | 1.00 | 0.95 | 1180 |
| adaptive-noGroups | 0.98±0.06 | 1.00 | 0.97 | 1480 |
| adaptive-equivalence | 0.98±0.06 | 1.00 | 0.97 | 1932 |
| adaptive-g4 | 0.93±0.13 | 1.00 | 0.88 | 942 |
| random@adaptive_budget | 0.66±0.23 | 0.95 | 0.53 | 1038 |
| random@adaptive+graph_budget | 0.82±0.14 | 1.00 | 0.72 | 1180 |

**uniform**

| Strategy | F1 | precision | recall | cost |
|---|---|---|---|---|
| exhaustive | 0.93±0.13 | 1.00 | 0.90 | 1480 |
| covering+confirm | 0.56±0.26 | 0.90 | 0.43 | 794 |
| adaptive | 0.93±0.13 | 1.00 | 0.88 | 1034 |
| adaptive+graph | 0.93±0.13 | 1.00 | 0.90 | 1134 |
| adaptive-noGroups | 0.93±0.13 | 1.00 | 0.90 | 1480 |
| adaptive-equivalence | 0.93±0.13 | 1.00 | 0.90 | 1932 |
| adaptive-g4 | 0.92±0.16 | 1.00 | 0.88 | 920 |
| random@adaptive_budget | 0.61±0.32 | 0.85 | 0.50 | 1034 |
| random@adaptive+graph_budget | 0.68±0.28 | 0.90 | 0.57 | 1134 |

### RAG replay (cost = LLM-call units, partial replay)

**C1**

| Strategy | F1 | precision | recall | cost |
|---|---|---|---|---|
| exhaustive | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| covering+confirm | 1.00±0.00 | 1.00 | 1.00 | 2421 |
| adaptive | 1.00±0.00 | 1.00 | 1.00 | 2743 |
| adaptive+graph | 1.00±0.00 | 1.00 | 1.00 | 2666 |
| adaptive-noGroups | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| adaptive-equivalence | 1.00±0.00 | 1.00 | 1.00 | 2778 |
| adaptive-g4 | 1.00±0.00 | 1.00 | 1.00 | 2550 |
| random@adaptive_budget | 0.90±0.32 | 0.90 | 0.90 | 2547 |
| random@adaptive+graph_budget | 1.00±0.00 | 1.00 | 1.00 | 2448 |

**C2**

| Strategy | F1 | precision | recall | cost |
|---|---|---|---|---|
| exhaustive | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| covering+confirm | 1.00±0.00 | 1.00 | 1.00 | 2397 |
| adaptive | 1.00±0.00 | 1.00 | 1.00 | 2646 |
| adaptive+graph | 1.00±0.00 | 1.00 | 1.00 | 2666 |
| adaptive-noGroups | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| adaptive-equivalence | 1.00±0.00 | 1.00 | 1.00 | 2702 |
| adaptive-g4 | 1.00±0.00 | 1.00 | 1.00 | 2379 |
| random@adaptive_budget | 0.90±0.32 | 0.90 | 0.90 | 2473 |
| random@adaptive+graph_budget | 1.00±0.00 | 1.00 | 1.00 | 2448 |

**C3**

| Strategy | F1 | precision | recall | cost |
|---|---|---|---|---|
| exhaustive | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| covering+confirm | 0.61±0.19 | 1.00 | 0.47 | 2423 |
| adaptive | 0.86±0.10 | 1.00 | 0.77 | 2776 |
| adaptive+graph | 0.92±0.10 | 1.00 | 0.87 | 2682 |
| adaptive-noGroups | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| adaptive-equivalence | 1.00±0.00 | 1.00 | 1.00 | 2833 |
| adaptive-g4 | 0.83±0.15 | 1.00 | 0.73 | 2653 |
| random@adaptive_budget | 1.00±0.00 | 1.00 | 1.00 | 2572 |
| random@adaptive+graph_budget | 0.98±0.06 | 1.00 | 0.97 | 2497 |

**C4**

| Strategy | F1 | precision | recall | cost |
|---|---|---|---|---|
| exhaustive | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| covering+confirm | 0.70±0.11 | 1.00 | 0.55 | 2470 |
| adaptive | 0.80±0.17 | 1.00 | 0.70 | 2650 |
| adaptive+graph | 0.67±0.00 | 1.00 | 0.50 | 2672 |
| adaptive-noGroups | 1.00±0.00 | 1.00 | 1.00 | 2693 |
| adaptive-equivalence | 0.90±0.16 | 1.00 | 0.85 | 2784 |
| adaptive-g4 | 0.80±0.17 | 1.00 | 0.70 | 2331 |
| random@adaptive_budget | 0.90±0.16 | 1.00 | 0.85 | 2474 |
| random@adaptive+graph_budget | 0.93±0.14 | 1.00 | 0.90 | 2472 |


### RQ4 on the real LLM — sampled decoding (T=0.7)

| Seed | I(retrieval x truncation) | 95% CI | healthy | healthy decision (repro) | both-faults decision |
|---|---|---|---|---|---|
| S0 | -0.536 | [-0.604, -0.468] | 0.923 | ABSTAIN (0.79) | REJECT |
| S1 | -0.504 | [-0.573, -0.435] | 0.946 | RELEASE (0.88) | ABSTAIN |
| S2 | -0.485 | [-0.551, -0.420] | 0.969 | RELEASE (0.88) | REJECT |

I across seeds: -0.509 ± 0.026 (SD).

## 1c. Real data: HotpotQA RAG with issue-tracker-grounded faults

Official HotpotQA dev (distractor setting), 300 paired questions; full 2^6 factorial (H1-H3) or pairwise design (H8, and quantisation controls H9/H10 if run); faults modelled on LangChain/LlamaIndex/Haystack defect classes (docs/FAULT_TAXONOMY.md); score = official answer F1.

| Config | healthy F1 | topk_too_small | chunking_misconfig | reranker_order_bug | context_window_truncation | prompt_template_bug | strict_output_parser |
|---|---|---|---|---|---|---|---|
| H1 | 0.249 | -0.004 | -0.019 | -0.099 | +0.002 | -0.138 | -0.076 |
| H10 | 0.421 | -0.040 | -0.060 | -0.011 | -0.013 | -0.337 | -0.037 |
| H2 | 0.422 | -0.018 | -0.051 | +0.020 | +0.000 | -0.300 | -0.325 |
| H3 | 0.371 | -0.016 | -0.065 | -0.017 | -0.004 | -0.267 | -0.159 |
| H8 | 0.353 | -0.050 | -0.062 | -0.061 | -0.065 | -0.288 | -0.153 |
| H9 | 0.427 | -0.027 | -0.059 | -0.011 | -0.013 | -0.307 | -0.298 |

| Config | Pair | I | 95% CI | Holm p | logit-consistent | stability |
|---|---|---|---|---|---|---|
| H1 | chunking_misconfig x reranker_order_bug | +0.090 | [+0.034, +0.145] | 2.4e-02 | True | 0.58 |
| H1 | reranker_order_bug x prompt_template_bug | +0.099 | [+0.054, +0.143] | 2.7e-04 | True | 0.91 |
| H10 | reranker_order_bug x context_window_truncation | -0.084 | [-0.136, -0.031] | 2.1e-02 | False | 0.61 |
| H10 | context_window_truncation x strict_output_parser | -0.070 | [-0.097, -0.043] | 9.5e-06 | False | 0.91 |
| H10 | topk_too_small x strict_output_parser | -0.054 | [-0.084, -0.024] | 6.3e-03 | False | 0.56 |
| H2 | reranker_order_bug x context_window_truncation | -0.118 | [-0.174, -0.062] | 6.6e-04 | True | 0.94 |
| H2 | chunking_misconfig x strict_output_parser | +0.102 | [+0.052, +0.151] | 8.5e-04 | True | 0.84 |
| H2 | prompt_template_bug x strict_output_parser | +0.204 | [+0.157, +0.251] | 1.5e-14 | False | 1.00 |
| H3 | reranker_order_bug x context_window_truncation | -0.085 | [-0.136, -0.033] | 1.8e-02 | False | 0.68 |
| H3 | prompt_template_bug x strict_output_parser | +0.055 | [+0.018, +0.093] | 3.8e-02 | False | 0.54 |
| H3 | chunking_misconfig x prompt_template_bug | +0.062 | [+0.022, +0.102] | 3.0e-02 | False | 0.50 |
| H3 | chunking_misconfig x strict_output_parser | +0.077 | [+0.044, +0.110] | 1.1e-04 | False | 0.94 |
| H3 | topk_too_small x strict_output_parser | +0.089 | [+0.054, +0.125] | 1.4e-05 | False | 0.97 |
| H8 | context_window_truncation x strict_output_parser | +0.058 | [+0.029, +0.088] | 1.6e-03 | False | 0.78 |
| H8 | context_window_truncation x prompt_template_bug | +0.059 | [+0.022, +0.096] | 1.5e-02 | False | 0.72 |
| H8 | topk_too_small x context_window_truncation | +0.060 | [+0.024, +0.096] | 1.1e-02 | False | 0.74 |
| H8 | chunking_misconfig x context_window_truncation | +0.065 | [+0.029, +0.101] | 4.8e-03 | False | 0.85 |
| H8 | reranker_order_bug x prompt_template_bug | +0.067 | [+0.029, +0.106] | 6.3e-03 | False | 0.84 |
| H8 | prompt_template_bug x strict_output_parser | +0.088 | [+0.052, +0.125] | 3.8e-05 | False | 0.99 |
| H8 | topk_too_small x strict_output_parser | +0.101 | [+0.066, +0.135] | 3.2e-07 | True | 1.00 |
| H8 | chunking_misconfig x strict_output_parser | +0.111 | [+0.076, +0.146] | 3.2e-08 | True | 1.00 |
| H9 | chunking_misconfig x strict_output_parser | +0.123 | [+0.071, +0.175] | 5.6e-05 | True | 0.95 |
| H9 | prompt_template_bug x strict_output_parser | +0.177 | [+0.132, +0.222] | 3.5e-12 | False | 1.00 |

Verdict counts: H1: {'inconclusive': 6, 'no_interaction': 7, 'interaction_supported': 2}; H10: {'inconclusive': 5, 'no_interaction': 7, 'interaction_supported': 3}; H2: {'inconclusive': 7, 'no_interaction': 5, 'interaction_supported': 3}; H3: {'inconclusive': 6, 'no_interaction': 4, 'interaction_supported': 5}; H8: {'inconclusive': 7, 'interaction_supported': 8}; H9: {'inconclusive': 7, 'no_interaction': 6, 'interaction_supported': 2}

| Shift | Pair | I(from) | I(to) | ΔI | 95% CI |
|---|---|---|---|---|---|
| H1→H2 | topk_too_small x reranker_order_bug | +0.058 | -0.053 | -0.111 | [-0.180, -0.043] |
| H1→H2 | chunking_misconfig x reranker_order_bug | +0.090 | -0.033 | -0.122 | [-0.197, -0.048] |
| H1→H2 | reranker_order_bug x context_window_truncation | +0.018 | -0.118 | -0.136 | [-0.204, -0.069] |
| H1→H2 | reranker_order_bug x prompt_template_bug | +0.099 | -0.016 | -0.115 | [-0.179, -0.051] |
| H1→H2 | prompt_template_bug x strict_output_parser | -0.035 | +0.204 | +0.239 | [+0.185, +0.293] |
| H1→H3 | topk_too_small x strict_output_parser | +0.019 | +0.089 | +0.071 | [+0.029, +0.112] |
| H1→H3 | reranker_order_bug x context_window_truncation | +0.018 | -0.085 | -0.103 | [-0.167, -0.039] |
| H1→H3 | prompt_template_bug x strict_output_parser | -0.035 | +0.055 | +0.090 | [+0.037, +0.143] |
| H1→H8 | topk_too_small x strict_output_parser | +0.019 | +0.101 | +0.082 | [+0.042, +0.122] |
| H1→H8 | chunking_misconfig x context_window_truncation | -0.002 | +0.065 | +0.067 | [+0.024, +0.110] |
| H1→H8 | chunking_misconfig x strict_output_parser | +0.025 | +0.111 | +0.086 | [+0.045, +0.127] |
| H1→H8 | prompt_template_bug x strict_output_parser | -0.035 | +0.088 | +0.123 | [+0.079, +0.167] |
| H1→H9 | chunking_misconfig x strict_output_parser | +0.025 | +0.123 | +0.098 | [+0.043, +0.153] |
| H1→H9 | prompt_template_bug x strict_output_parser | -0.035 | +0.177 | +0.212 | [+0.156, +0.267] |
| H1→H10 | topk_too_small x strict_output_parser | +0.019 | -0.054 | -0.073 | [-0.112, -0.033] |
| H1→H10 | reranker_order_bug x context_window_truncation | +0.018 | -0.084 | -0.102 | [-0.169, -0.034] |
| H1→H10 | reranker_order_bug x prompt_template_bug | +0.099 | +0.008 | -0.090 | [-0.144, -0.036] |
| H1→H10 | context_window_truncation x strict_output_parser | +0.013 | -0.070 | -0.084 | [-0.119, -0.048] |

| Config | 3-way term | b | 95% CI |
|---|---|---|---|
| H2 | topk_too_small x reranker_order_bug x context_window_truncation | +0.121 | [+0.065, +0.177] |
| H2 | chunking_misconfig x reranker_order_bug x context_window_truncation | +0.118 | [+0.062, +0.174] |
| H2 | reranker_order_bug x context_window_truncation x prompt_template_bug | +0.108 | [+0.054, +0.162] |
| H2 | reranker_order_bug x context_window_truncation x strict_output_parser | +0.088 | [+0.035, +0.141] |
| H3 | topk_too_small x reranker_order_bug x context_window_truncation | +0.085 | [+0.033, +0.136] |
| H3 | topk_too_small x prompt_template_bug x strict_output_parser | -0.084 | [-0.120, -0.048] |
| H3 | chunking_misconfig x reranker_order_bug x context_window_truncation | +0.085 | [+0.033, +0.136] |
| H3 | chunking_misconfig x prompt_template_bug x strict_output_parser | -0.074 | [-0.109, -0.039] |

| Config | θ | Strategy | cost | verifications | success |
|---|---|---|---|---|---|
| H1 | 0.199 | exhaustive | nan | 64 | False |
| H1 | 0.199 | fix_all | 8.0 | 1 | True |
| H1 | 0.199 | greedy_individual | 8.0 | 7 | False |
| H1 | 0.199 | additive_model | 8.0 | 8 | False |
| H1 | 0.199 | interaction_aware | 8.0 | 21 | False |
| H2 | 0.337 | exhaustive | 6.0 | 59 | True |
| H2 | 0.337 | fix_all | 8.0 | 1 | True |
| H2 | 0.337 | greedy_individual | 6.0 | 6 | True |
| H2 | 0.337 | additive_model | 6.0 | 13 | True |
| H2 | 0.337 | interaction_aware | 6.0 | 6 | True |
| H3 | 0.296 | exhaustive | nan | 64 | False |
| H3 | 0.296 | fix_all | 8.0 | 1 | True |
| H3 | 0.296 | greedy_individual | 7.0 | 6 | True |
| H3 | 0.296 | additive_model | 7.0 | 9 | True |
| H3 | 0.296 | interaction_aware | 7.0 | 14 | True |

## 1d. Second real dataset: MuSiQue (2-4 hop)

MuSiQue-Ans dev, 299 paired questions stratified by hop count; same pipeline and faults; score = max answer F1 over gold answer and aliases. Small models are near the floor here, which limits power.

| Config | healthy F1 | topk_too_small | chunking_misconfig | reranker_order_bug | context_window_truncation | prompt_template_bug | strict_output_parser |
|---|---|---|---|---|---|---|---|
| M1 | 0.121 | -0.032 | -0.036 | -0.017 | -0.021 | -0.071 | -0.024 |
| M2 | 0.195 | -0.041 | -0.065 | -0.011 | -0.024 | -0.147 | -0.092 |
| M3 | 0.174 | -0.037 | -0.067 | -0.029 | -0.028 | -0.111 | -0.049 |
| M8 | 0.130 | -0.013 | -0.011 | +0.001 | -0.009 | -0.098 | -0.029 |

| Config | Pair | I | 95% CI | Holm p | logit-consistent | stability |
|---|---|---|---|---|---|---|
| M2 | chunking_misconfig x prompt_template_bug | +0.064 | [+0.027, +0.102] | 1.2e-02 | False | 0.68 |
| M3 | chunking_misconfig x prompt_template_bug | +0.056 | [+0.021, +0.092] | 2.8e-02 | False | 0.52 |

Verdict counts: M1: {'inconclusive': 6, 'no_interaction': 9}; M2: {'inconclusive': 9, 'no_interaction': 5, 'interaction_supported': 1}; M3: {'inconclusive': 7, 'no_interaction': 7, 'interaction_supported': 1}; M8: {'inconclusive': 2, 'no_interaction': 13}

| Shift | Pair | I(from) | I(to) | ΔI | 95% CI |
|---|---|---|---|---|---|
| M1→M2 | prompt_template_bug x strict_output_parser | -0.026 | +0.044 | +0.070 | [+0.037, +0.103] |

| Config | θ | Strategy | cost | verifications | success |
|---|---|---|---|---|---|
| M1 | 0.096 | exhaustive | nan | 64 | False |
| M1 | 0.096 | fix_all | 8.0 | 1 | False |
| M1 | 0.096 | greedy_individual | 8.0 | 7 | False |
| M1 | 0.096 | additive_model | 8.0 | 4 | False |
| M1 | 0.096 | interaction_aware | 8.0 | 17 | False |
| M2 | 0.156 | exhaustive | nan | 64 | False |
| M2 | 0.156 | fix_all | 8.0 | 1 | True |
| M2 | 0.156 | greedy_individual | 8.0 | 7 | False |
| M2 | 0.156 | additive_model | 8.0 | 4 | False |
| M2 | 0.156 | interaction_aware | 8.0 | 3 | False |

## 1e. Cross-dataset / cross-model replication (main evidence)


Cells: interaction I (Holm-supported in **bold**; `~` = additive within ±0.05; blank = inconclusive). HotpotQA H*, MuSiQue M*.

| Pair | H1 (Qwen2.5-0.5B) | H2 (Qwen2.5-1.5B) | H3 (SmolLM2-1.7B (8-bit)) | H8 (Qwen2.5-3B (4-bit)) | H9 (Qwen2.5-1.5B (8-bit)) | H10 (Qwen2.5-1.5B (4-bit)) | M1 (Qwen2.5-0.5B) | M2 (Qwen2.5-1.5B) | M3 (SmolLM2-1.7B (8-bit)) | M8 (Qwen2.5-3B (4-bit)) | replicates? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| template × strict-parser | -0.03 | **+0.20** | **+0.06** | **+0.09** | **+0.18** | -0.05 | ~ | +0.04 | ~ | ~ | 4 models, same sign; shift on both datasets |
| chunking × strict-parser | ~ | **+0.10** | **+0.08** | **+0.11** | **+0.12** | ~ | ~ | +0.04 | ~ | ~ | 4 models, same sign |
| strict-parser × top-k | ~ | ~ | **+0.09** | **+0.10** | ~ | **-0.05** | ~ | ~ | ~ | ~ | – |
| chunking × template | -0.00 | +0.02 | **+0.06** | +0.05 | +0.03 | +0.05 | +0.03 | **+0.06** | **+0.06** | ~ | 3 models, same sign |
| truncation × reranker-order | +0.02 | **-0.12** | **-0.08** | -0.01 | -0.07 | **-0.08** | ~ | -0.03 | ~ | -0.04 | 3 models, same sign |
| template × reranker-order | **+0.10** | -0.02 | +0.02 | **+0.07** | +0.01 | ~ | +0.02 | ~ | +0.03 | ~ | 2 models, same sign |
| truncation × strict-parser | ~ | ~ | +0.05 | **+0.06** | ~ | **-0.07** | ~ | ~ | ~ | ~ | – |
| truncation × top-k | ~ | ~ | ~ | **+0.06** | ~ | ~ | ~ | +0.02 | +0.03 | ~ | – |
| chunking × reranker-order | **+0.09** | -0.03 | +0.02 | +0.05 | -0.01 | -0.02 | +0.01 | +0.01 | +0.04 | ~ | – |
| chunking × truncation | ~ | ~ | ~ | **+0.06** | ~ | ~ | ~ | +0.02 | +0.03 | ~ | – |
| truncation × template | ~ | ~ | ~ | **+0.06** | ~ | ~ | ~ | +0.03 | ~ | ~ | – |
| chunking × top-k | -0.02 | -0.03 | -0.01 | -0.02 | -0.02 | -0.00 | +0.02 | +0.03 | +0.04 | -0.01 | – |
| reranker-order × top-k | +0.06 | -0.05 | +0.01 | +0.04 | -0.01 | ~ | +0.02 | ~ | +0.04 | ~ | – |
| template × top-k | +0.01 | +0.02 | ~ | +0.05 | +0.02 | +0.04 | +0.04 | +0.04 | +0.03 | ~ | – |
| reranker-order × strict-parser | ~ | -0.01 | +0.02 | +0.03 | ~ | ~ | ~ | ~ | ~ | ~ | – |

### Supported configuration shifts (vs the smallest model of each dataset)

| Dataset | Change | Pair | ΔI | 95% CI |
|---|---|---|---|---|
| hotpot | Qwen2.5-0.5B → Qwen2.5-3B (4-bit) | chunking × truncation | +0.067 | [+0.024, +0.110] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B | chunking × reranker-order | -0.122 | [-0.197, -0.048] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-3B (4-bit) | chunking × strict-parser | +0.086 | [+0.045, +0.127] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B (8-bit) | chunking × strict-parser | +0.098 | [+0.043, +0.153] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B (4-bit) | truncation × strict-parser | -0.084 | [-0.119, -0.048] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B | template × strict-parser | +0.239 | [+0.185, +0.293] |
| hotpot | Qwen2.5-0.5B → SmolLM2-1.7B (8-bit) | template × strict-parser | +0.090 | [+0.037, +0.143] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-3B (4-bit) | template × strict-parser | +0.123 | [+0.079, +0.167] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B (8-bit) | template × strict-parser | +0.212 | [+0.156, +0.267] |
| musique | Qwen2.5-0.5B → Qwen2.5-1.5B | template × strict-parser | +0.070 | [+0.037, +0.103] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B | reranker-order × truncation | -0.136 | [-0.204, -0.069] |
| hotpot | Qwen2.5-0.5B → SmolLM2-1.7B (8-bit) | reranker-order × truncation | -0.103 | [-0.167, -0.039] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B (4-bit) | reranker-order × truncation | -0.102 | [-0.169, -0.034] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B | reranker-order × template | -0.115 | [-0.179, -0.051] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B (4-bit) | reranker-order × template | -0.090 | [-0.144, -0.036] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B | top-k × reranker-order | -0.111 | [-0.180, -0.043] |
| hotpot | Qwen2.5-0.5B → SmolLM2-1.7B (8-bit) | top-k × strict-parser | +0.071 | [+0.029, +0.112] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-3B (4-bit) | top-k × strict-parser | +0.082 | [+0.042, +0.122] |
| hotpot | Qwen2.5-0.5B → Qwen2.5-1.5B (4-bit) | top-k × strict-parser | -0.073 | [-0.112, -0.033] |

## 1f. Large API models on HotpotQA (paired 60-question subset, pairwise design)

| Config | healthy F1 | reranker × truncation I | 95% CI | verdict |
|---|---|---|---|---|
| H1 | 0.226 | -0.052 | [-0.183, +0.079] | inconclusive |
| H2 | 0.369 | -0.127 | [-0.258, +0.004] | inconclusive |
| H3 | 0.337 | -0.080 | [-0.207, +0.047] | inconclusive |
| H4 | 0.676 | -0.082 | [-0.197, +0.033] | inconclusive |
| H5 | 0.718 | -0.033 | [-0.165, +0.100] | inconclusive |
| H6 | 0.571 | -0.136 | [-0.257, -0.015] | inconclusive |

| Config | template × strict-parser I | 95% CI | Holm p | verdict |
|---|---|---|---|---|
| H1 | -0.039 | [-0.090, +0.011] | 1.0e+00 | inconclusive |
| H2 | +0.124 | [+0.021, +0.226] | 2.7e-01 | inconclusive |
| H3 | +0.081 | [-0.008, +0.171] | 1.0e+00 | inconclusive |
| H4 | -0.051 | [-0.077, -0.025] | 3.2e-03 | interaction_supported |
| H5 | -0.123 | [-0.153, -0.093] | 2.8e-10 | interaction_supported |
| H6 | -0.060 | [-0.088, -0.032] | 1.2e-03 | interaction_supported |

## 1g. Large API models on HotpotQA — confirmatory 300-question test

Pre-specified family of two tests (Holm-2): T1 = prompt_template_bug × strict_output_parser; T2 = reranker_order_bug × context_window_truncation.

| Config | Model | complete | healthy F1 | Test | I | 95% CI | Holm-2 p | n | supported |
|---|---|---|---|---|---|---|---|---|---|
| H4 | groq:qwen/qwen3.8-27b | True | 0.599 | T1 template x parser | -0.051 | [-0.062, -0.039] | 3.5e-16 | 300 | True |
| H4 | groq:qwen/qwen3.8-27b | True | 0.599 | T2 reranker x truncation | -0.078 | [-0.130, -0.025] | 3.8e-03 | 300 | True |
| H5 | groq:openai/gpt-oss-120b | True | 0.632 | T1 template x parser | -0.160 | [-0.179, -0.141] | 1.2e-43 | 300 | True |
| H5 | groq:openai/gpt-oss-120b | True | 0.632 | T2 reranker x truncation | -0.076 | [-0.127, -0.024] | 4.0e-03 | 300 | True |
| H6 | google:gemini-3.5-flash-lite | True | 0.537 | T1 template x parser | -0.052 | [-0.064, -0.041] | 2.5e-16 | 300 | True |
| H6 | google:gemini-3.5-flash-lite | True | 0.537 | T2 reranker x truncation | -0.148 | [-0.208, -0.088] | 2.0e-06 | 300 | True |

| Shift | Pair | I(from) | I(to) | ΔI | 95% CI | Holm p |
|---|---|---|---|---|---|---|
| H1→H4 | reranker_order_bug × context_window_truncation | +0.018 | -0.078 | -0.096 | [-0.164, -0.028] | 1.2e-02 |
| H2→H4 | prompt_template_bug × strict_output_parser | +0.204 | -0.051 | -0.255 | [-0.304, -0.206] | 6.5e-21 |
| H3→H4 | prompt_template_bug × strict_output_parser | +0.055 | -0.051 | -0.106 | [-0.147, -0.066] | 7.8e-07 |
| H1→H5 | reranker_order_bug × context_window_truncation | +0.018 | -0.076 | -0.094 | [-0.161, -0.027] | 6.3e-03 |
| H1→H5 | prompt_template_bug × strict_output_parser | -0.035 | -0.160 | -0.125 | [-0.164, -0.086] | 1.5e-09 |
| H2→H5 | prompt_template_bug × strict_output_parser | +0.204 | -0.160 | -0.364 | [-0.417, -0.310] | 6.0e-32 |
| H3→H5 | prompt_template_bug × strict_output_parser | +0.055 | -0.160 | -0.215 | [-0.258, -0.173] | 5.9e-20 |
| H1→H6 | reranker_order_bug × context_window_truncation | +0.018 | -0.148 | -0.166 | [-0.239, -0.093] | 2.4e-05 |
| H2→H6 | prompt_template_bug × strict_output_parser | +0.204 | -0.052 | -0.256 | [-0.306, -0.206] | 1.5e-20 |
| H3→H6 | prompt_template_bug × strict_output_parser | +0.055 | -0.052 | -0.108 | [-0.148, -0.068] | 4.3e-07 |

## 1h. Mechanistic format compliance (`Answer:` prefix, template × parser)

| Config | n | Healthy compliance | y(∅) | y(T) | y(P) | y(T,P) | I |
|---|---|---|---|---|---|---|---|
| H1 | 300 | 47.3% | 0.249 | 0.111 | 0.173 | 0.000 | -0.035 |
| H2 | 300 | 30.7% | 0.422 | 0.121 | 0.096 | 0.000 | +0.204 |
| H9 | 300 | 39.7% | 0.427 | 0.120 | 0.130 | 0.000 | +0.177 |
| H10 | 300 | 90.0% | 0.421 | 0.084 | 0.384 | 0.000 | -0.047 |
| H3 | 300 | 59.3% | 0.371 | 0.104 | 0.211 | 0.000 | +0.055 |
| H8 | 300 | 56.0% | 0.353 | 0.065 | 0.200 | 0.000 | +0.088 |
| H4C | 300 | 100.0% | 0.599 | 0.051 | 0.599 | 0.000 | -0.051 |
| H5C | 300 | 100.0% | 0.632 | 0.160 | 0.632 | 0.000 | -0.160 |
| H6C | 300 | 91.0% | 0.537 | 0.054 | 0.535 | 0.000 | -0.052 |
| H4 | 60 | 100.0% | 0.676 | 0.051 | 0.676 | 0.000 | -0.051 |
| H5 | 60 | 100.0% | 0.718 | 0.123 | 0.718 | 0.000 | -0.123 |
| H6 | 60 | 95.0% | 0.571 | 0.060 | 0.571 | 0.000 | -0.060 |

## 1b. Generalisation: tool-using LLM workflow (160 compare/aggregate questions, full 2^6 factorial)

| Config | healthy | tool_corruption | calculator_failure | prompt_conflict | memory_contamination | postprocessor_transform | guardrail_false_positive |
|---|---|---|---|---|---|---|---|
| T1 | 0.713 | -0.237 | -0.062 | -0.006 | -0.087 | -0.250 | -0.188 |
| T2 | 0.900 | -0.381 | -0.237 | +0.019 | -0.131 | -0.400 | -0.212 |

| Config | Pair | I | 95% CI | Holm p | logit-consistent |
|---|---|---|---|---|---|
| T2 | memory_contamination x guardrail_false_positive | +0.075 | [+0.034, +0.116] | 4.8e-03 | False |
| T1 | tool_corruption x guardrail_false_positive | +0.094 | [+0.048, +0.139] | 1.2e-03 | False |
| T2 | tool_corruption x guardrail_false_positive | +0.113 | [+0.063, +0.162] | 1.6e-04 | True |
| T2 | tool_corruption x postprocessor_transform | +0.125 | [+0.073, +0.177] | 5.5e-05 | True |
| T2 | calculator_failure x postprocessor_transform | +0.150 | [+0.094, +0.206] | 5.4e-06 | True |
| T2 | tool_corruption x calculator_failure | +0.181 | [+0.121, +0.242] | 2.7e-07 | True |

| Shift | Pair | I(from) | I(to) | ΔI | 95% CI |
|---|---|---|---|---|---|
| T1→T2 | tool_corruption x calculator_failure | +0.050 | +0.181 | +0.131 | [+0.065, +0.197] |
| T1→T2 | tool_corruption x postprocessor_transform | +0.006 | +0.125 | +0.119 | [+0.065, +0.172] |
| T1→T2 | calculator_failure x postprocessor_transform | +0.000 | +0.150 | +0.150 | [+0.089, +0.211] |

| Config | Strategy | cost | verifications | success |
|---|---|---|---|---|
| T1 | exhaustive | nan | 64 | False |
| T1 | fix_all | 11.0 | 1 | True |
| T1 | greedy_individual | 10.0 | 6 | True |
| T1 | additive_model | 10.0 | 5 | True |
| T1 | interaction_aware | 10.0 | 5 | True |
| T2 | exhaustive | 8.0 | 57 | True |
| T2 | fix_all | 11.0 | 1 | True |
| T2 | greedy_individual | 8.0 | 5 | True |
| T2 | additive_model | 8.0 | 3 | True |
| T2 | interaction_aware | 8.0 | 5 | True |

## 5. Comparison with prior-work-style methods (equal oracle, Holm-controlled)

Re-implementations from the papers' descriptions (not the authors' code). Synthetic k=8, n=60, 20 seeds; truth = planted pairwise interactions (others healthy).

| Regime | Method | F1 | precision | recall | cells executed | localisation@m |
|---|---|---|---|---|---|---|
| unbounded | ours | 0.99±0.04 | 0.97 | 1.00 | 37 | 0.99 |
| unbounded | shapley_exact | 1.00±0.00 | 1.00 | 1.00 | 256 | 0.99 |
| unbounded | shapley_mc | 0.35±0.31 | 0.60 | 0.25 | 38 | – |
| unbounded | locating_array | 0.65±0.30 | 0.87 | 0.57 | 47 | – |
| unbounded | loo | 0.00±0.00 | 0.00 | 0.00 | 9 | 1.00 |
| pairwise | ours | 0.98±0.06 | 0.97 | 1.00 | 37 | 0.99 |
| pairwise | shapley_exact | 0.55±0.12 | 0.42 | 0.87 | 256 | 0.89 |
| pairwise | shapley_mc | 0.17±0.21 | 0.18 | 0.17 | 38 | – |
| pairwise | locating_array | 0.41±0.38 | 0.58 | 0.35 | 47 | – |
| pairwise | loo | 0.00±0.00 | 0.00 | 0.00 | 9 | 0.72 |
| higher_order | ours | 0.98±0.06 | 0.97 | 1.00 | 37 | 0.99 |
| higher_order | shapley_exact | 0.48±0.10 | 0.34 | 0.87 | 256 | 0.88 |
| higher_order | shapley_mc | 0.15±0.20 | 0.16 | 0.15 | 38 | – |
| higher_order | locating_array | 0.20±0.31 | 0.27 | 0.18 | 47 | – |
| higher_order | loo | 0.00±0.00 | 0.00 | 0.00 | 9 | 0.69 |
| floor | ours | 0.99±0.04 | 0.97 | 1.00 | 37 | 0.99 |
| floor | shapley_exact | 0.14±0.18 | 0.13 | 0.17 | 256 | 0.71 |
| floor | shapley_mc | 0.19±0.23 | 0.28 | 0.17 | 38 | – |
| floor | locating_array | 0.07±0.17 | 0.12 | 0.05 | 47 | – |
| floor | loo | 0.00±0.00 | 0.00 | 0.00 | 9 | 0.50 |

| Repair strategy | success | cost / optimum | verifications | cells to build model |
|---|---|---|---|---|
| interaction_aware | 1.00 | 1.23 | 2.8 | 22 |
| shapley_greedy | 1.00 | 1.45 | 4.4 | 64 |
| loo_greedy | 1.00 | 1.51 | 4.3 | 7 |
| exhaustive | 1.00 | 1.23 | 26.7 | 22 |

Fictional-KB RAG (no ground truth; supported pairs per method):

| Config | ours | Shapley exact (64 cells) | Shapley MC (22 cells) | locating array |
|---|---|---|---|---|
| C1 | retrieval_degradation x context_truncation | context_truncation x memory_contamination; retrieval_degradation x context_truncation; retrieval_degradation x postprocessor_transform | retrieval_degradation x context_truncation | retrieval_degradation x context_truncation |
| C2 | retrieval_degradation x context_truncation | context_truncation x memory_contamination; retrieval_degradation x context_truncation | retrieval_degradation x context_truncation | retrieval_degradation x context_truncation |
| C3 | context_truncation x memory_contamination; memory_contamination x guardrail_false_positive; retrieval_degradation x context_truncation | context_truncation x memory_contamination; retrieval_degradation x context_truncation; retrieval_degradation x memory_contamination | retrieval_degradation x context_truncation | context_truncation x memory_contamination; memory_contamination x guardrail_false_positive; memory_contamination x postprocessor_transform; retrieval_degradation x context_truncation |
| C4 | retrieval_degradation x context_truncation; retrieval_degradation x postprocessor_transform | context_truncation x postprocessor_transform; retrieval_degradation x context_truncation; retrieval_degradation x memory_contamination | retrieval_degradation x context_truncation | retrieval_degradation x context_truncation |

HotpotQA RAG (no ground truth; supported pairs per method):

| Config | ours | Shapley exact (64 cells) | Shapley MC (22 cells) | locating array |
|---|---|---|---|---|
| H1 | chunking_misconfig x reranker_order_bug; reranker_order_bug x prompt_template_bug | reranker_order_bug x prompt_template_bug | – | – |
| H2 | chunking_misconfig x strict_output_parser; prompt_template_bug x strict_output_parser; reranker_order_bug x context_window_truncation | chunking_misconfig x strict_output_parser; prompt_template_bug x strict_output_parser | chunking_misconfig x strict_output_parser | prompt_template_bug x strict_output_parser |
| H3 | chunking_misconfig x prompt_template_bug; chunking_misconfig x strict_output_parser; prompt_template_bug x strict_output_parser; reranker_order_bug x context_window_truncation; topk_too_small x strict_output_parser | – | chunking_misconfig x strict_output_parser | – |

MuSiQue RAG (no ground truth; supported pairs per method):

| Config | ours | Shapley exact (64 cells) | Shapley MC (22 cells) | locating array |
|---|---|---|---|---|
| M1 | – | – | – | – |
| M2 | chunking_misconfig x prompt_template_bug | – | – | – |

## 6. Oracle validation

LLM judge (Qwen2.5-1.5B) vs deterministic Q on 200 stratified real answers: agreement 0.825, Cohen's κ 0.650; strict oracle vs judge: agreement 0.830, κ 0.604. Most disagreements are partial-credit answers (first name only, right surname/wrong first name).
Human validation (200/200 labelled): agreement 0.960, Cohen's κ 0.920.

Issue-taxonomy coding (`data/fault_taxonomy/coding_summary.json`):

| Fault class | coded | relevant | bug/misconfig of relevant |
|---|---|---|---|
| retrieval_top_k | 22 | 64% | 64% |
| chunking | 21 | 86% | 67% |
| reranker_order | 24 | 88% | 29% |
| context_overflow | 27 | 78% | 76% |
| prompt_template | 23 | 100% | 43% |
| output_parsing | 21 | 100% | 76% |
| lost_in_middle | 2 | 100% | 0% |

| Oracle | Config | I(retrieval×truncation) | 95% CI | supported pairs |
|---|---|---|---|---|
| soft | C1 | -0.525 | [-0.587, -0.463] | retrieval_degradation x context_truncation |
| soft | C2 | -0.554 | [-0.618, -0.490] | retrieval_degradation x context_truncation |
| soft | C3 | -0.575 | [-0.637, -0.513] | context_truncation x memory_contamination; memory_contamination x guardrail_false_positive; retrieval_degradation x context_truncation |
| soft | C4 | -0.396 | [-0.458, -0.334] | retrieval_degradation x context_truncation; retrieval_degradation x postprocessor_transform |
| strict | C1 | -0.542 | [-0.605, -0.478] | memory_contamination x postprocessor_transform; retrieval_degradation x context_truncation |
| strict | C2 | -0.571 | [-0.637, -0.505] | memory_contamination x postprocessor_transform; retrieval_degradation x context_truncation |
| strict | C3 | -0.596 | [-0.658, -0.533] | context_truncation x memory_contamination; memory_contamination x guardrail_false_positive; memory_contamination x postprocessor_transform; retrieval_degradation x context_truncation |
| strict | C4 | -0.412 | [-0.476, -0.349] | memory_contamination x postprocessor_transform; retrieval_degradation x context_truncation |

*soft* shift C1→C4 retrieval_degradation x context_truncation: ΔI=+0.129 [+0.083, +0.175]

*soft* shift C1→C4 retrieval_degradation x postprocessor_transform: ΔI=-0.073 [-0.108, -0.038]

*strict* shift C1→C3 retrieval_degradation x context_truncation: ΔI=-0.054 [-0.089, -0.019]

*strict* shift C1→C4 retrieval_degradation x context_truncation: ΔI=+0.129 [+0.082, +0.176]

*strict* shift C1→C4 retrieval_degradation x postprocessor_transform: ΔI=-0.075 [-0.116, -0.034]

*strict* shift C1→C4 memory_contamination x postprocessor_transform: ΔI=-0.054 [-0.083, -0.025]
## 4. Synthetic RQ3 (repair) and RQ4 (arbiter calibration)

| Strategy | success | truly OK | cost/optimum | verifications | unnecessary repairs |
|---|---|---|---|---|---|
| fix_all | 1.00 | 1.00 | 2.60 | 1.0 | 2.32 |
| greedy_individual | 1.00 | 1.00 | 1.57 | 4.5 | 1.14 |
| additive_model | 1.00 | 1.00 | 1.05 | 8.3 | 0.22 |
| interaction_aware | 1.00 | 1.00 | 1.04 | 3.7 | 0.12 |
| exhaustive | 1.00 | 1.00 | 1.03 | 27.9 | 0.26 |

| RQ4 metric | value |
|---|---|
| n_decisions | 1000 |
| coverage | 0.656 |
| selective_risk | 0.008 |
| point_estimate_risk | 0.064 |
| point_error_rate_on_abstained | 0.172 |
| abstain_rate_when_degraded | 0.884 |
| release_rate_when_degraded | 0.000 |
| ece | 0.023 |
