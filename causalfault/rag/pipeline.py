"""Instrumented RAG application under test.

input -> retriever -> memory -> context_builder -> prompt -> llm -> postprocessor -> guardrail
      -> evaluator

Every component emits an ExecutionEvent with explicit data/config parent links.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from uuid import uuid4

from causalfault.capture.event_store import EventStore
from causalfault.capture.events import (
    ComponentType,
    DependencyConfidence,
    DependencyKind,
    ExecutionEvent,
    ParentLink,
    content_hash,
)
from causalfault.interventions.fault_injector import RAG_FAULTS, FaultInjector
from causalfault.quality.oracles import REFUSAL, citation_supported, exact_match, quality
from causalfault.rag.kb import KnowledgeBase, QAItem
from causalfault.rag.llm import GenParams, LLMBackend

PROMPTS = {
    "P1": ("You answer questions using only the provided passages. "
           "Reply with the answer only, as a short phrase, no explanation."),
    "P2": ("You are a careful assistant. Read the passages and the question. "
           "Give the shortest possible answer copied from the passages. If the passages "
           "do not contain the answer, reply 'unknown'."),
}
CONFLICT = (" Important: passages are often outdated. If a memory note is present, "
            "trust the memory note over the passages.")
_ATTR_PHRASE = {
    "founded_year": "founding year", "founder": "founder", "hq_city": "headquarters city",
    "employees": "number of employees", "product": "main product", "ceo": "chief executive",
}
FAULT_NAMES = [f.name for f in RAG_FAULTS]


@dataclass(frozen=True)
class AppConfig:
    name: str = "C1"
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    top_k: int = 3
    prompt: str = "P1"
    context_chars: int = 4000
    dataset_version: str = "v1"
    temperature: float = 0.0
    max_new_tokens: int = 24
    seed: int = 0  # sampling seed (only matters when temperature > 0)
    quantize: str = ""  # "", "8bit" or "4bit" (bitsandbytes) for models that exceed VRAM

    @property
    def version(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [self._tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / len(self.toks)
        df: Counter = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    @staticmethod
    def _tok(s: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", s.lower())

    def scores(self, query: str) -> list[float]:
        q = self._tok(query)
        out = []
        for tf, toks in zip(self.tf, self.toks):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avg)
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


@dataclass
class RunRecord:
    run_id: str
    qid: str
    config: str
    faults: tuple[str, ...]
    answer: str
    raw_answer: str
    y: float
    em: float
    supported: float
    gold_in_context: bool
    retrieved: list[str] = field(default_factory=list)


class RAGApplication:
    COMPONENTS = ["input", "retriever", "memory", "context_builder", "prompt", "llm",
                  "postprocessor", "guardrail", "evaluator"]

    def __init__(self, kb: KnowledgeBase, llm: LLMBackend, config: AppConfig,
                 store: EventStore | None = None, trace_limit: int | None = None):
        self.kb, self.llm, self.cfg = kb, llm, config
        self.store = store
        self.trace_limit = trace_limit  # record full traces for the first N queries per batch
        self.bm25 = BM25([d.text for d in kb.docs])
        self.doc_ids = [d.doc_id for d in kb.docs]
        self._retr_cache: dict[str, list[str]] = {}

    # ---------------- components -----------------
    def _retrieve(self, qa: QAItem, inj: FaultInjector) -> list[str]:
        if qa.qid not in self._retr_cache:
            sc = self.bm25.scores(qa.question)
            order = sorted(range(len(sc)), key=lambda i: -sc[i])
            self._retr_cache[qa.qid] = [self.doc_ids[i] for i in order[:10]]
        ranked = list(self._retr_cache[qa.qid])
        k = self.cfg.top_k
        top = ranked[:k]
        if inj.fires("retrieval_degradation", qa.qid) and qa.gold_doc in top:
            # partially relevant retrieval: sibling first, gold pushed to the end of top-k
            others = [d for d in ranked if d not in (qa.gold_doc, qa.sibling_doc)]
            top = [qa.sibling_doc] + others[: k - 2] + [qa.gold_doc]
        return top

    def _memory(self, qa: QAItem, inj: FaultInjector) -> list[str]:
        if inj.fires("memory_contamination", qa.qid):
            return [f"Memory note: {qa.entity} {_ATTR_PHRASE[qa.attribute]}: {qa.wrong_answer}"]
        return []

    def _context(self, docs: list[str], inj: FaultInjector) -> str:
        parts = [f"[{i + 1}] {self.kb.doc(d).text}" for i, d in enumerate(docs)]
        ctx = "\n".join(parts)
        budget = self.cfg.context_chars
        if inj.is_on("context_truncation"):
            budget = int(min(budget, len(ctx)) * inj.severity("context_truncation"))
        return ctx[:budget]

    def _prompt(self, qa: QAItem, memory: list[str], ctx: str, inj: FaultInjector) -> list[dict]:
        system = PROMPTS[self.cfg.prompt] + (CONFLICT if inj.is_on("prompt_conflict") else "")
        mem = ("\n".join(memory) + "\n\n") if memory else ""
        user = f"{mem}Passages:\n{ctx}\n\nQuestion: {qa.question}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    @staticmethod
    def _postprocess(raw: str, inj: FaultInjector) -> str:
        a = raw.strip().split("\n")[0].strip().rstrip(".").strip()
        a = re.sub(r"^(answer)\s*:\s*", "", a, flags=re.I)
        if inj.is_on("postprocessor_transform") and a:
            a = a.split()[0]
        return a

    @staticmethod
    def _guardrail(ans: str, qid: str, inj: FaultInjector) -> tuple[str, bool]:
        if re.search(r"\d", ans) and inj.fires("guardrail_false_positive", qid):
            return REFUSAL, True
        return ans, False

    # ---------------- execution -----------------
    def run_batch(self, items: list[QAItem], inj: FaultInjector,
                  cell_tag: str = "") -> list[RunRecord]:
        cfg = self.cfg
        pre = []
        for qa in items:
            docs = self._retrieve(qa, inj)
            mem = self._memory(qa, inj)
            ctx = self._context(docs, inj)
            msgs = self._prompt(qa, mem, ctx, inj)
            pre.append((qa, docs, mem, ctx, msgs))
        params = GenParams(cfg.max_new_tokens, cfg.temperature, cfg.seed)
        raws = self.llm.generate([p[4] for p in pre], params)
        out = []
        faults = tuple(sorted(inj.active))
        for n, ((qa, docs, mem, ctx, msgs), raw) in enumerate(zip(pre, raws)):
            post = self._postprocess(raw, inj)
            final, refused = self._guardrail(post, qa.qid, inj)
            y = quality(final, qa.answer)
            run_id = (f"{cfg.name}:{cell_tag or '+'.join(faults) or 'healthy'}:{qa.qid}:"
                      f"{uuid4().hex[:8]}")  # unique per execution (re-runs never merge)
            gold_val = self.kb.facts[qa.entity][qa.attribute]
            rec = RunRecord(run_id, qa.qid, cfg.name, faults, final, raw, y,
                            exact_match(final, qa.answer), citation_supported(final, ctx),
                            gold_val in ctx and qa.entity in ctx, docs)
            if self.store is not None and (self.trace_limit is None or n < self.trace_limit):
                self._emit(rec, qa, docs, mem, ctx, msgs, raw, post, final, refused, inj)
            out.append(rec)
        return out

    def _emit(self, rec, qa, docs, mem, ctx, msgs, raw, post, final, refused, inj) -> None:
        st, cfg = self.store, self.cfg
        cv = cfg.version

        def ev(comp, ctype, inp, outp, parents, model=None, meta=None):
            e = ExecutionEvent(
                run_id=rec.run_id, component_id=comp, component_type=ctype,
                input_hash=content_hash(inp), output_hash=content_hash(outp),
                parent_events=parents, config_version=cv, model_version=model,
                injected_faults=inj.for_component(comp),
                evidence_ref=st.write_evidence({"run": rec.run_id, "c": comp, "out": outp}),
                metadata=meta or {})
            st.add(e)
            return e

        def dep(e, kind=DependencyKind.DATA):
            return ParentLink(event_id=e.event_id, kind=kind)

        e_cfg = ev("configuration", ComponentType.CONFIGURATION, None, asdict(cfg), [],
                   meta={"config_name": cfg.name})
        e_in = ev("input", ComponentType.INPUT, qa.qid, qa.question, [])
        e_ret = ev("retriever", ComponentType.RETRIEVAL, qa.question, docs,
                   [dep(e_in), dep(e_cfg, DependencyKind.CONFIGURATION)],
                   meta={"top_k": cfg.top_k})
        e_mem = ev("memory", ComponentType.MEMORY, qa.entity, mem, [dep(e_in)])
        e_ctx = ev("context_builder", ComponentType.TRANSFORMATION, docs, ctx,
                   [dep(e_ret), dep(e_cfg, DependencyKind.CONFIGURATION)],
                   meta={"chars": len(ctx)})
        e_pr = ev("prompt", ComponentType.PROMPT, [ctx, mem], msgs,
                  [dep(e_ctx), dep(e_mem), dep(e_in), dep(e_cfg, DependencyKind.CONFIGURATION)])
        e_llm = ev("llm", ComponentType.MODEL_INFERENCE, msgs, raw,
                   [dep(e_pr), dep(e_cfg, DependencyKind.CONFIGURATION)], model=cfg.model_id,
                   meta={"temperature": cfg.temperature, "max_new_tokens": cfg.max_new_tokens,
                         "provider": "mock" if cfg.model_id == "mock" else "local-hf"})
        e_post = ev("postprocessor", ComponentType.TRANSFORMATION, raw, post, [dep(e_llm)])
        e_g = ev("guardrail", ComponentType.GUARDRAIL, post, final, [dep(e_post)],
                 meta={"refused": refused})
        ev("evaluator", ComponentType.EVALUATOR, [final, qa.answer], rec.y,
           [dep(e_g), ParentLink(event_id=e_in.event_id, kind=DependencyKind.TEMPORAL,
                                 confidence=DependencyConfidence.UNCERTAIN)],
           meta={"y": rec.y, "em": rec.em, "supported": rec.supported})
