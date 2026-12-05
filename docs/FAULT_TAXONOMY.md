# Fault taxonomy for the HotpotQA benchmark: grounded in public issue trackers

**Why this exists.** The first benchmark (fictional KB) used faults we designed, and one of its
interactions is mechanistically obvious. For the real-data benchmark, each injected fault is a
configuration or code defect of a kind that practitioners report in the issue trackers of three
widely used open-source RAG frameworks. **No interaction between faults is designed in.**

**Method.** GitHub issue-search API (public, unauthenticated), `is:issue`, query terms
restricted to the issue **title**; repositories `langchain-ai/langchain`,
`run-llama/llama_index`, `deepset-ai/haystack`; retrieved 2026-11-19 (raw data:
`data/fault_taxonomy/issues.json`, script: `experiments/mine_fault_taxonomy.py`).

**Caveats.** Title matches are a coarse signal. Counts include questions, feature requests and
duplicates as well as bugs, and they are not manually validated. The examples below were
chosen by hand from the top-commented matches as *clear instances of the defect class*. A stronger validation is a manually coded sample, e.g. 30 issues per class labelled
bug / misconfiguration / question.

| Fault (our id) | Defect class | Title-matched issues (LC / LI / HS) | Clear examples | What we inject |
|---|---|---|---|---|
| `topk_too_small` | retriever `top_k` wrong / ignored | 32 (5 / 7 / 20) | LC #30369 "`top_k` and `filter` parameters don't work in AzureAISearchRetriever"; HS #2139 "`top_k` … has no effect"; LI #8635 hybrid retriever cannot retrieve `top_k>10` | keep 2 instead of 4 chunks (also LlamaIndex's default `similarity_top_k=2`) |
| `chunking_misconfig` | chunk size / overlap | 85 (42 / 42 / 1) | LC #10410 "CharacterTextSplitter doesn't break down text into specified chunk sizes"; LI #904 "larger chunk overlap than chunk size"; LI #294 "Chunk size sometimes exceeds max model size" | 120-character chunks, no overlap (healthy 600/100) |
| `reranker_order_bug` | document ordering / position | reranker 67 (17 / 46 / 4); position 2 (LongContextReorder) | LC #10834 "how to use LongContextReorder …"; LI #12908 LongContextReorder vs reranker; HS #12941 LostInTheMiddleRanker validation bug | kept chunks returned in ascending relevance. **Grounding is weaker**: reranker-titled issues are mostly integration errors; this fault stands for the position/ordering class |
| `context_window_truncation` | context length / token limit | 117 (66 / 43 / 8) | LC #2133 RetrievalQAWithSourcesChain exceeds maximum context length; LI #11416 "PromptHelper not adjusting Context window"; HS #2688 answer context cut short | context budget misconfigured to 40%, tail cut |
| `prompt_template_bug` | custom prompt templates | 64 (49 / 12 / 3) | LC #1800 overriding the default prompt template errors; LC #39743 "Prompt templates silently misrender …"; HS #4211 generator ignores custom template | custom template drops the answer-format instruction |
| `strict_output_parser` | output parsing | 77 (65 / 11 / 1) | LC #5876 "OutputParserException: Could not parse LLM output"; LI #16296 output_parser fails on a simple request; LI #13498 parser fails on unexpected format | parser requires `Answer:`; on mismatch the exception is swallowed and the answer is empty |

LC = LangChain, LI = LlamaIndex, HS = Haystack. Issue numbers link to
`https://github.com/<repo>/issues/<n>`.

**Mapping is to defect *classes*, not to reproduced bugs.** We do not claim these exact issues
occur in our pipeline; we inject a representative, parameterised instance of each class into a
LangChain/LlamaIndex-style pipeline on real data, and measure what interacts.

**Manual validation (`data/fault_taxonomy/coding_sheet.csv`, `n = 140` coded issues).**
Overall `120 / 140` (`85.7%`) are relevant to their target defect class, and `69 / 120` (`57.5%`) of
relevant matches are bugs or misconfigurations (`coding_summary.json`):

| Fault class | Coded | Relevant | Bug / misconfig of relevant |
|---|---:|---:|---:|
| `retrieval_top_k` | 22 | 64% (14) | 64% (9) |
| `chunking` | 21 | 86% (18) | 67% (12) |
| `reranker_order` | 24 | 88% (21) | 29% (6) |
| `context_overflow` | 27 | 78% (21) | 76% (16) |
| `prompt_template` | 23 | 100% (23) | 43% (10) |
| `output_parsing` | 21 | 100% (21) | 76% (16) |
| `lost_in_middle` | 2 | 100% (2) | 0% (0) |
