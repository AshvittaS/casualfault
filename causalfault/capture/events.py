"""Layer 1 — Heterogeneous Execution Capture: event schema.

A temporal sequence is NOT a causal edge. Each parent link carries the kind of
dependency and how confident we are that it is real.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class DependencyKind(str, Enum):
    DATA = "data"
    CONTROL = "control"
    CONFIGURATION = "configuration"
    TEMPORAL = "temporal"


class DependencyConfidence(str, Enum):
    EXPLICIT = "explicit"      # declared by component contract / provenance
    INFERRED = "inferred"      # reconstructed (e.g. hash match), plausible
    UNCERTAIN = "uncertain"    # only temporal co-occurrence


class ParentLink(BaseModel):
    event_id: str
    kind: DependencyKind = DependencyKind.DATA
    confidence: DependencyConfidence = DependencyConfidence.EXPLICIT


class ComponentType(str, Enum):
    INPUT = "input"
    RETRIEVAL = "retrieval"
    TRANSFORMATION = "transformation"
    PROMPT = "prompt"
    MODEL_INFERENCE = "model_inference"
    TOOL = "tool"
    MEMORY = "memory"
    GUARDRAIL = "guardrail"
    OUTPUT = "output"
    CONFIGURATION = "configuration"
    EVALUATOR = "evaluator"


def content_hash(obj: Any) -> str:
    """Stable SHA-256 of a JSON-serialisable object."""
    payload = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ExecutionEvent(BaseModel):
    run_id: str
    component_id: str
    component_type: ComponentType
    event_id: str = Field(default_factory=lambda: uuid4().hex)
    parent_events: list[ParentLink] = Field(default_factory=list)
    input_hash: str
    output_hash: str
    config_version: str
    model_version: str | None = None
    injected_faults: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    evidence_ref: str | None = None  # pointer to raw payload (JSONL offset, blob path…)
    metadata: dict[str, Any] = Field(default_factory=dict)


def causal_parents(event: ExecutionEvent) -> list[str]:
    """Parents usable as causal edges: explicit or inferred, never temporal-only."""
    return [
        p.event_id
        for p in event.parent_events
        if p.confidence != DependencyConfidence.UNCERTAIN
        and p.kind != DependencyKind.TEMPORAL
    ]
