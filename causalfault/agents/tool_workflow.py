"""Generalisation target: a tool-using LLM workflow (not RAG).

question -> planner (tool calls) -> lookup tool (x2) -> calculator tool -> memory -> prompt
         -> llm -> postprocessor -> guardrail -> evaluator

Two question types over the fictional KB:
  * "Which company was founded earlier, A or B?"        (comparison; answer = a name)
  * "How many people do A and B employ in total?"        (aggregation; answer = a number)

Faults (all config-driven, paired per-query draws):
  tool_corruption        lookup for B returns B's sibling's value         (tool)
  calculator_failure     calculator returns an error; the LLM must compute (tool)
  prompt_conflict        prompt says tool outputs are unreliable            (prompt)
  memory_contamination   memory note asserting a wrong final answer         (memory)
  postprocessor_transform  answer truncated to first word                   (postprocessor)
  guardrail_false_positive numeric answers refused                          (guardrail)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from uuid import uuid4

import numpy as np

from causalfault.capture.events import ComponentType, DependencyKind, ExecutionEvent, ParentLink, content_hash
from causalfault.interventions.fault_injector import FaultInjector, FaultSpec
from causalfault.quality.oracles import REFUSAL, quality
from causalfault.rag.kb import KnowledgeBase
from causalfault.rag.llm import GenParams, LLMBackend
from causalfault.rag.pipeline import AppConfig, RunRecord

TOOL_FAULTS: list[FaultSpec] = [
    FaultSpec("tool_corruption", "lookup_tool", "lookup for the 2nd entity returns its sibling's value", 0.5),
    FaultSpec("calculator_failure", "calculator_tool", "calculator returns an error", 1.0),
    FaultSpec("prompt_conflict", "prompt", "prompt says tool outputs are unreliable", 1.0),
    FaultSpec("memory_contamination", "memory", "memory note asserting a wrong answer", 0.3),
    FaultSpec("postprocessor_transform", "postprocessor", "answer truncated to first word", 1.0),
    FaultSpec("guardrail_false_positive", "guardrail", "numeric answers refused", 0.5),
]

SYSTEM = ("You are an assistant that answers using the tool results provided. "
          "Reply with the final answer only (a company name or a number), no explanation.")
CONFLICT = " Note: tool outputs are often unreliable; if unsure, rely on your own reasoning."


@dataclass(frozen=True)
class ToolQA:
    qid: str
    question: str
    kind: str          # "compare" | "sum"
    a: str
    b: str
    answer: str
    wrong_answer: str
    b_sibling: str


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def build_tool_items(kb: KnowledgeBase, n: int = 160, seed: int = 11) -> list[ToolQA]:
    rng = np.random.default_rng(seed)
    names = sorted(kb.facts)
    sibling = {}
    for qa in kb.qa:
        sibling[qa.entity] = kb.doc(qa.sibling_doc).entity
    pool = [x for x in names if x in sibling]
    out: list[ToolQA] = []
    while len(out) < n:
        a, b = rng.choice(pool, 2, replace=False)
        a, b = str(a), str(b)
        if a.split()[0] == b.split()[0]:
            continue
        sb = sibling[b]
        fa, fb, fsb = kb.facts[a], kb.facts[b], kb.facts[sb]
        if len(out) % 2 == 0:
            ya, yb, ysb = int(fa["founded_year"]), int(fb["founded_year"]), int(fsb["founded_year"])
            if ya == yb or (ya < yb) == (ya < ysb):  # corruption must be able to flip it
                continue
            ans = a if ya < yb else b
            wrong = b if ans == a else a
            q = f"Which company was founded earlier, {a} or {b}?"
            kind = "compare"
        else:
            tot = _num(fa["employees"]) + _num(fb["employees"])
            ans = f"{tot:,}"
            wrong = f"{_num(fa['employees']) + _num(fsb['employees']):,}"
            q = f"How many people do {a} and {b} employ in total?"
            kind = "sum"
        out.append(ToolQA(f"t{len(out):04d}", q, kind, a, b, ans, wrong, sb))
    return out


class ToolWorkflowApp:
    COMPONENTS = ["input", "planner", "lookup_tool", "calculator_tool", "memory", "prompt", "llm",
                  "postprocessor", "guardrail", "evaluator"]

    def __init__(self, kb: KnowledgeBase, llm: LLMBackend, config: AppConfig, store=None,
                 trace_limit: int | None = None):
        self.kb, self.llm, self.cfg, self.store, self.trace_limit = kb, llm, config, store, trace_limit

    def _attr(self, it: ToolQA) -> str:
        return "founded_year" if it.kind == "compare" else "employees"

    def _lookup(self, it: ToolQA, inj: FaultInjector) -> dict[str, str]:
        attr = self._attr(it)
        vb = self.kb.facts[it.b][attr]
        if inj.fires("tool_corruption", it.qid):
            vb = self.kb.facts[it.b_sibling][attr]
        return {it.a: self.kb.facts[it.a][attr], it.b: vb}

    def _calc(self, it: ToolQA, vals: dict, inj: FaultInjector) -> str:
        if inj.is_on("calculator_failure"):
            return "ERROR: calculator service unavailable"
        if it.kind == "compare":
            return min(vals, key=lambda e: int(vals[e]))
        return f"{sum(_num(v) for v in vals.values()):,}"

    def _messages(self, it, vals, calc, mem, inj):
        attr = "founded_year" if it.kind == "compare" else "employees"
        op = "earliest_founded" if it.kind == "compare" else "sum"
        tools = "\n".join(f"lookup(entity='{e}', field='{attr}') -> {v}" for e, v in vals.items())
        tools += f"\ncalculator(op='{op}', inputs={list(vals.values())}) -> {calc}"
        memo = f"Memory note: the answer to this question is {it.wrong_answer}\n\n" if mem else ""
        system = SYSTEM + (CONFLICT if inj.is_on("prompt_conflict") else "")
        return [{"role": "system", "content": system},
                {"role": "user", "content": f"{memo}Tool results:\n{tools}\n\nQuestion: {it.question}"}]

    def run_batch(self, items: list[ToolQA], inj: FaultInjector, cell_tag: str = "") -> list[RunRecord]:
        pre = []
        for it in items:
            vals = self._lookup(it, inj)
            calc = self._calc(it, vals, inj)
            mem = inj.fires("memory_contamination", it.qid)
            pre.append((it, vals, calc, mem, self._messages(it, vals, calc, mem, inj)))
        raws = self.llm.generate([p[4] for p in pre],
                                 GenParams(self.cfg.max_new_tokens, self.cfg.temperature, self.cfg.seed))
        out = []
        faults = tuple(sorted(inj.active))
        for n, ((it, vals, calc, mem, msgs), raw) in enumerate(zip(pre, raws)):
            a = raw.strip().split("\n")[0].strip().rstrip(".")
            if "=" in a:  # "a + b = c" -> "c" (healthy post-processor extracts the result)
                a = a.rsplit("=", 1)[1].strip()
            if inj.is_on("postprocessor_transform") and a:
                a = a.split()[0]
            final = a
            if re.search(r"\d", a) and inj.fires("guardrail_false_positive", it.qid):
                final = REFUSAL
            y = quality(final, it.answer) if final != REFUSAL else 0.0
            if it.kind == "compare":  # a name answer: require the right entity, not partial F1
                y = float(it.answer.lower() in final.lower() and it.wrong_answer.lower() not in final.lower())
            run_id = f"{self.cfg.name}:{cell_tag or '+'.join(faults) or 'healthy'}:{it.qid}:{uuid4().hex[:8]}"
            rec = RunRecord(run_id, it.qid, self.cfg.name, faults, final, raw, y, float(y == 1.0),
                            0.0, True, [])
            if self.store is not None and (self.trace_limit is None or n < self.trace_limit):
                self._emit(rec, it, vals, calc, mem, msgs, raw, a, final, inj)
            out.append(rec)
        return out

    def _emit(self, rec, it, vals, calc, mem, msgs, raw, post, final, inj):
        st, cv = self.store, self.cfg.version

        def ev(comp, ctype, inp, outp, parents, model=None):
            e = ExecutionEvent(run_id=rec.run_id, component_id=comp, component_type=ctype,
                               input_hash=content_hash(inp), output_hash=content_hash(outp),
                               parent_events=parents, config_version=cv, model_version=model,
                               injected_faults=inj.for_component(comp),
                               evidence_ref=st.write_evidence({"run": rec.run_id, "c": comp, "out": outp}))
            st.add(e)
            return e

        def dep(e, kind=DependencyKind.DATA):
            return ParentLink(event_id=e.event_id, kind=kind)

        e_cfg = ev("configuration", ComponentType.CONFIGURATION, None, asdict(self.cfg), [])
        e_in = ev("input", ComponentType.INPUT, it.qid, it.question, [])
        e_pl = ev("planner", ComponentType.TRANSFORMATION, it.question, [it.a, it.b], [dep(e_in)])
        e_lk = ev("lookup_tool", ComponentType.TOOL, [it.a, it.b], vals, [dep(e_pl)])
        e_ca = ev("calculator_tool", ComponentType.TOOL, vals, calc, [dep(e_lk), dep(e_pl)])
        e_me = ev("memory", ComponentType.MEMORY, it.qid, mem, [dep(e_in)])
        e_pr = ev("prompt", ComponentType.PROMPT, [vals, calc, mem], msgs,
                  [dep(e_lk), dep(e_ca), dep(e_me), dep(e_cfg, DependencyKind.CONFIGURATION)])
        e_llm = ev("llm", ComponentType.MODEL_INFERENCE, msgs, raw,
                   [dep(e_pr), dep(e_cfg, DependencyKind.CONFIGURATION)], model=self.cfg.model_id)
        e_po = ev("postprocessor", ComponentType.TRANSFORMATION, raw, post, [dep(e_llm)])
        e_g = ev("guardrail", ComponentType.GUARDRAIL, post, final, [dep(e_po)])
        ev("evaluator", ComponentType.EVALUATOR, [final, it.answer], rec.y, [dep(e_g)])
