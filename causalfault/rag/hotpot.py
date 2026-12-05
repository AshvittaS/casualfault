"""Realistic RAG pipeline on HotpotQA (distractor setting) with defect-grounded faults.

Data: the official HotpotQA dev set (distractor setting; CC BY-SA 4.0): each question comes
with 10 Wikipedia paragraphs, 2 gold (supporting) and 8 retrieved distractors that are real
look-alikes. Multi-hop questions need BOTH gold paragraphs.

Pipeline (LangChain/LlamaIndex-style):
  chunker -> BM25 retriever (top-n candidates) -> reranker (keep top-k) -> context assembler
  (token budget) -> prompt template -> LLM -> output parser -> evaluator (official HotpotQA F1)

Faults are modelled on defect classes mined from public issue trackers of LangChain,
LlamaIndex and Haystack (docs/FAULT_TAXONOMY.md). They are configuration / code bugs, not
semantic sabotage, and NO interaction between them is designed in.
"""

from __future__ import annotations

import json
import math
import re
import string
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np

from causalfault.capture.events import (
    ComponentType,
    DependencyKind,
    ExecutionEvent,
    ParentLink,
    content_hash,
)
from causalfault.interventions.fault_injector import FaultInjector, FaultSpec
from causalfault.rag.llm import GenParams, LLMBackend
from causalfault.rag.pipeline import AppConfig, RunRecord

HOTPOT_PATH = Path(__file__).resolve().parents[2] / "data" / "external" / "hotpotqa" / \
    "hotpot_dev_distractor.jsonl"

HOTPOT_FAULTS: list[FaultSpec] = [
    FaultSpec("topk_too_small", "retriever",
              "retriever keeps top-2 instead of top-4 chunks (cf. LlamaIndex default "
              "similarity_top_k=2; 'top_k ignored' issues)", 1.0),
    FaultSpec("chunking_misconfig", "chunker",
              "chunk_size 120 chars with chunk_overlap 0 instead of 600/100: facts split "
              "across chunks", 1.0),
    FaultSpec("reranker_order_bug", "reranker",
              "reranker returns the kept chunks in ascending instead of descending relevance",
              1.0),
    FaultSpec("context_window_truncation", "context_builder",
              "context token budget misconfigured to 40%: tail of the context is cut", 1.0),
    FaultSpec("prompt_template_bug", "prompt",
              "custom prompt template drops the answer-format instruction", 1.0),
    FaultSpec("strict_output_parser", "output_parser",
              "parser requires an 'Answer:' prefix and returns empty on mismatch "
              "(OutputParserException swallowed)", 1.0),
]

SYSTEM_OK = ("Answer the question using the context. Give the shortest possible answer "
             "(a few words, or yes/no). Reply in the format 'Answer: <answer>'.")
SYSTEM_BUG = "You are a helpful assistant."
HEALTHY = dict(chunk_size=600, chunk_overlap=100, candidates=8, top_k=4, budget_words=520)


@dataclass(frozen=True)
class HotpotItem:
    qid: str
    question: str
    answer: str
    qtype: str
    level: str
    gold_titles: tuple[str, ...]
    paragraphs: tuple[tuple[str, str], ...]   # (title, text)
    aliases: tuple[str, ...] = ()             # extra gold answers (MuSiQue answer_aliases)


def load_hotpot(n: int = 300, seed: int = 0, path: Path = HOTPOT_PATH) -> list[HotpotItem]:
    """Deterministic, type-stratified sample of the official dev set."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    rng = np.random.default_rng(seed)
    by_type: dict[str, list] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    pick = []
    types = sorted(by_type)
    for t in types:  # proportional allocation
        k = round(n * len(by_type[t]) / len(rows))
        idx = rng.choice(len(by_type[t]), k, replace=False)
        pick += [by_type[t][i] for i in sorted(idx)]
    pick = pick[:n]
    out = []
    for r in pick:
        paras = tuple((t, " ".join(s)) for t, s in zip(r["context"]["title"],
                                                        r["context"]["sentences"]))
        out.append(HotpotItem(r["id"], r["question"], r["answer"], r["type"], r["level"],
                              tuple(sorted(set(r["supporting_facts"]["title"]))), paras))
    return out


MUSIQUE_PATH = Path(__file__).resolve().parents[2] / "data" / "external" / "musique" /     "musique_ans_v1.0_dev.jsonl"


def load_musique(n: int = 300, seed: int = 0, path: Path = MUSIQUE_PATH) -> list[HotpotItem]:
    """MuSiQue-Ans dev (Trivedi et al., TACL 2022; CC BY 4.0): 2-4 hop questions, 20
    paragraphs each (supporting + distractors). Deterministic hop-stratified sample."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    rows = [r for r in rows if r.get("answerable", True)]
    rng = np.random.default_rng(seed)
    by_hops: dict[int, list] = {}
    for r in rows:
        by_hops.setdefault(len(r["question_decomposition"]), []).append(r)
    pick = []
    for h in sorted(by_hops):
        k = round(n * len(by_hops[h]) / len(rows))
        idx = rng.choice(len(by_hops[h]), min(k, len(by_hops[h])), replace=False)
        pick += [by_hops[h][i] for i in sorted(idx)]
    pick = pick[:n]
    out = []
    for r in pick:
        paras = tuple((p["title"], p["paragraph_text"]) for p in r["paragraphs"])
        gold = tuple(sorted({p["title"] for p in r["paragraphs"] if p["is_supporting"]}))
        out.append(HotpotItem(r["id"], r["question"], r["answer"],
                              f"{len(r['question_decomposition'])}hop", "", gold, paras,
                              tuple(r.get("answer_aliases") or ())))
    return out


# ---------------------------------------------------------------- official HotpotQA metric
def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def hotpot_f1(pred: str, gold: str) -> float:
    """Official HotpotQA answer F1 (yes/no/noanswer must match exactly)."""
    p, g = _norm(pred), _norm(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        return float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    pr, rc = same / len(pt), same / len(gt)
    return 2 * pr * rc / (pr + rc)


def hotpot_em(pred: str, gold: str) -> float:
    return float(_norm(pred) == _norm(gold))


# ---------------------------------------------------------------- components
def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def chunk(paragraphs, size: int, overlap: int) -> list[tuple[str, str]]:
    """Character splitter on word boundaries (RecursiveCharacterTextSplitter-like)."""
    out = []
    for title, text in paragraphs:
        words = text.split()
        i = 0
        while i < len(words):
            piece = []
            length = 0
            j = i
            while j < len(words) and length + len(words[j]) + 1 <= size:
                piece.append(words[j])
                length += len(words[j]) + 1
                j += 1
            if not piece:  # single very long word
                piece, j = [words[i]], i + 1
            out.append((title, " ".join(piece)))
            if j >= len(words):
                break
            # step back by `overlap` characters worth of words
            back, k = 0, j
            while overlap and k > i + 1 and back + len(words[k - 1]) + 1 <= overlap:
                k -= 1
                back += len(words[k]) + 1
            i = k
    return out


def bm25_rank(query: str, chunks: list[tuple[str, str]], k1=1.5, b=0.75) -> list[float]:
    docs = [_tok(t + " " + c) for t, c in chunks]
    avg = sum(map(len, docs)) / max(1, len(docs))
    df = Counter()
    for d in docs:
        df.update(set(d))
    n = len(docs)
    q = _tok(query)
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for w in q:
            if tf[w]:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores.append(s)
    return scores


def rerank_scores(query: str, chunks: list[tuple[str, str]]) -> list[float]:
    """Lexical cross-scorer: query-term coverage of title+chunk (stand-in for a cross-encoder)."""
    q = set(_tok(query)) - {"the", "a", "an", "of", "is", "was", "what", "which", "who", "in",
                            "and", "did", "does", "are", "were", "to", "for", "on", "by"}
    out = []
    for t, c in chunks:
        toks = set(_tok(t + " " + c))
        out.append(len(q & toks) / max(1, len(q)) + 0.25 * len(q & set(_tok(t))) / max(1, len(q)))
    return out


ANSWER_RE = re.compile(r"answer\s*[:\-]\s*(.+)", re.I)


def parse_lenient(raw: str) -> str:
    m = ANSWER_RE.search(raw)
    a = m.group(1) if m else raw.strip().split("\n")[0]
    return a.strip().split("\n")[0].strip().rstrip(".").strip()


def parse_strict(raw: str) -> str:
    m = ANSWER_RE.search(raw)
    if not m:
        return ""  # OutputParserException swallowed by the chain -> empty answer
    return m.group(1).strip().split("\n")[0].strip().rstrip(".").strip()


# ---------------------------------------------------------------- application
class HotpotRAGApp:
    COMPONENTS = ["input", "chunker", "retriever", "reranker", "context_builder", "prompt", "llm",
                  "output_parser", "evaluator"]

    def __init__(self, kb, llm: LLMBackend, config: AppConfig, store=None,
                 trace_limit: int | None = None):
        self.llm, self.cfg, self.store, self.trace_limit = llm, config, store, trace_limit

    def _pre(self, it: HotpotItem, inj: FaultInjector):
        h = HEALTHY
        size, ov = ((120, 0) if inj.is_on("chunking_misconfig") else (h["chunk_size"], h["chunk_overlap"]))
        chunks = chunk(it.paragraphs, size, ov)
        bm = bm25_rank(it.question, chunks)
        cand = sorted(range(len(chunks)), key=lambda i: -bm[i])[: h["candidates"]]
        rr = rerank_scores(it.question, [chunks[i] for i in cand])
        order = [cand[i] for i in sorted(range(len(cand)), key=lambda i: -rr[i])]
        k = 2 if inj.is_on("topk_too_small") else h["top_k"]
        kept = order[:k]
        if inj.is_on("reranker_order_bug"):
            kept = kept[::-1]  # ascending relevance
        ctx_parts, used = [], 0
        budget = int(h["budget_words"] * (0.4 if inj.is_on("context_window_truncation") else 1.0))
        for n, i in enumerate(kept):
            t, c = chunks[i]
            words = c.split()
            room = budget - used
            if room <= 0:
                break
            words = words[:room]
            used += len(words)
            ctx_parts.append(f"[{n + 1}] {t}: {' '.join(words)}")
        ctx = "\n".join(ctx_parts)
        system = SYSTEM_BUG if inj.is_on("prompt_template_bug") else SYSTEM_OK
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {it.question}"}]
        gold_cov = sum(any(chunks[i][0] == g for i in kept) for g in it.gold_titles) / max(1, len(it.gold_titles))
        return chunks, kept, ctx, msgs, gold_cov

    def run_batch(self, items: list[HotpotItem], inj: FaultInjector,
                  cell_tag: str = "") -> list[RunRecord]:
        pre = [self._pre(it, inj) for it in items]
        raws = self.llm.generate([p[3] for p in pre],
                                 GenParams(self.cfg.max_new_tokens, self.cfg.temperature,
                                           self.cfg.seed))
        out = []
        faults = tuple(sorted(inj.active))
        for n, (it, (chunks, kept, ctx, msgs, cov), raw) in enumerate(zip(items, pre, raws)):
            ans = parse_strict(raw) if inj.is_on("strict_output_parser") else parse_lenient(raw)
            y = max(hotpot_f1(ans, g) for g in (it.answer, *it.aliases))
            run_id = f"{self.cfg.name}:{cell_tag or '+'.join(faults) or 'healthy'}:{it.qid}:{uuid4().hex[:8]}"
            rec = RunRecord(run_id, it.qid, self.cfg.name, faults, ans, raw, y,
                            max(hotpot_em(ans, g) for g in (it.answer, *it.aliases)), cov, cov == 1.0,
                            [f"{chunks[i][0]}" for i in kept])
            if self.store is not None and (self.trace_limit is None or n < self.trace_limit):
                self._emit(rec, it, chunks, kept, ctx, msgs, raw, ans, inj)
            out.append(rec)
        return out

    def _emit(self, rec, it, chunks, kept, ctx, msgs, raw, ans, inj):
        st, cv = self.store, self.cfg.version

        def ev(comp, ctype, inp, outp, parents, model=None, meta=None):
            e = ExecutionEvent(run_id=rec.run_id, component_id=comp, component_type=ctype,
                               input_hash=content_hash(inp), output_hash=content_hash(outp),
                               parent_events=parents, config_version=cv, model_version=model,
                               injected_faults=inj.for_component(comp),
                               evidence_ref=st.write_evidence({"run": rec.run_id, "c": comp}),
                               metadata=meta or {})
            st.add(e)
            return e

        def dep(e, kind=DependencyKind.DATA):
            return ParentLink(event_id=e.event_id, kind=kind)

        e_cfg = ev("configuration", ComponentType.CONFIGURATION, None, asdict(self.cfg), [])
        e_in = ev("input", ComponentType.INPUT, it.qid, it.question, [])
        e_ch = ev("chunker", ComponentType.TRANSFORMATION, it.paragraphs, len(chunks),
                  [dep(e_in)], meta={"n_chunks": len(chunks)})
        e_rt = ev("retriever", ComponentType.RETRIEVAL, it.question, kept, [dep(e_ch), dep(e_in)])
        e_rr = ev("reranker", ComponentType.TRANSFORMATION, kept, kept, [dep(e_rt)])
        e_cb = ev("context_builder", ComponentType.TRANSFORMATION, kept, ctx, [dep(e_rr)],
                  meta={"words": len(ctx.split())})
        e_pr = ev("prompt", ComponentType.PROMPT, ctx, msgs,
                  [dep(e_cb), dep(e_in), dep(e_cfg, DependencyKind.CONFIGURATION)])
        e_llm = ev("llm", ComponentType.MODEL_INFERENCE, msgs, raw,
                   [dep(e_pr), dep(e_cfg, DependencyKind.CONFIGURATION)], model=self.cfg.model_id)
        e_op = ev("output_parser", ComponentType.TRANSFORMATION, raw, ans, [dep(e_llm)])
        ev("evaluator", ComponentType.EVALUATOR, [ans, it.answer], rec.y, [dep(e_op)],
           meta={"f1": rec.y, "em": rec.em})


def hotpot_items_fn(n: int = 300, seed: int = 0, dataset: str = "hotpot"):
    cache: dict = {}

    def f(_kb):
        if "items" not in cache:
            cache["items"] = (load_musique if dataset == "musique" else load_hotpot)(n, seed)
        return cache["items"]
    return f
