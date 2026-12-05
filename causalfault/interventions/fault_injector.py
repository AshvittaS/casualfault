"""Config-driven fault injection: `inject(component, fault_type, severity)` without code edits.

Stochastic faults draw per-query from a hash of (fault, query id), so the SAME queries are
affected in every cell — a requirement of the paired design.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FaultSpec:
    name: str
    component: str
    description: str
    severity: float = 1.0  # meaning is fault-specific (probability or fraction)


RAG_FAULTS: list[FaultSpec] = [
    FaultSpec("retrieval_degradation", "retriever",
              "confusable sibling doc promoted; gold doc demoted to last of top-k", 0.6),
    FaultSpec("context_truncation", "context_builder",
              "context budget cut to a fraction of its normal length (tail dropped)", 0.5),
    FaultSpec("prompt_conflict", "prompt",
              "system prompt tells the model to trust memory notes over passages", 1.0),
    FaultSpec("memory_contamination", "memory",
              "stale memory note with the sibling entity's value injected", 0.3),
    FaultSpec("postprocessor_transform", "postprocessor",
              "answer truncated to its first word", 1.0),
    FaultSpec("guardrail_false_positive", "guardrail",
              "numeric answers wrongly refused as policy violations", 0.5),
]


def _u(*parts: str) -> float:
    h = hashlib.sha256("|".join(parts).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


@dataclass
class FaultInjector:
    specs: dict[str, FaultSpec]
    active: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_specs(cls, specs: list[FaultSpec], active: set[str] | frozenset[str] = frozenset(),
                   severity: dict[str, float] | None = None) -> "FaultInjector":
        sev = severity or {}
        d = {s.name: FaultSpec(s.name, s.component, s.description, sev.get(s.name, s.severity))
             for s in specs}
        unknown = set(active) - set(d)
        if unknown:
            raise KeyError(f"unknown faults: {unknown}")
        return cls(d, frozenset(active))

    def inject(self, name: str) -> "FaultInjector":
        return FaultInjector(self.specs, self.active | {name})

    def is_on(self, name: str) -> bool:
        return name in self.active

    def severity(self, name: str) -> float:
        return self.specs[name].severity

    def fires(self, name: str, qid: str) -> bool:
        """Is this fault active AND does it fire for this query (deterministic draw)?"""
        return name in self.active and _u(name, qid) < self.specs[name].severity

    def for_component(self, component: str) -> list[str]:
        return [n for n in self.active if self.specs[n].component == component]
