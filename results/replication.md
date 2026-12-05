# Cross-dataset replication of fault interactions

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

## Supported configuration shifts (vs the smallest model of each dataset)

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
