"""Layer 6 — evidence ledger and configuration-specific causal evidence (candidate C4).

Every finding carries an evidence label:

    EXPERIMENTALLY_SUPPORTED  intervention experiment, CI excludes 0 after multiplicity control
                              (or, for 'additive' claims, CI inside the equivalence margin)
    CORRELATIONAL             derived from observational traces only
    UNVERIFIED_HYPOTHESIS     plausible (graph structure, assumption-laden inference) but untested
    INCONCLUSIVE              tested; evidence insufficient either way -> abstain

LLM-written explanations are never evidence. The ledger is append-only JSONL with a
SHA-256 hash chain so results cannot be silently edited.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import CellData, analyze_pairs
from causalfault.causal_engine.interaction_analyzer import Verdict


class EvidenceLabel(str, Enum):
    EXPERIMENTALLY_SUPPORTED = "EXPERIMENTALLY_SUPPORTED"
    CORRELATIONAL = "CORRELATIONAL"
    UNVERIFIED_HYPOTHESIS = "UNVERIFIED_HYPOTHESIS"
    INCONCLUSIVE = "INCONCLUSIVE"


class EvidenceLedger:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        self._prev = "0" * 64
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                self.entries.append(e)
                self._prev = e["hash"]

    def append(self, kind: str, label: EvidenceLabel | str, claim: str, data: dict) -> dict:
        body = {"seq": len(self.entries), "time": datetime.now(timezone.utc).isoformat(),
                "kind": kind, "label": str(getattr(label, "value", label)), "claim": claim,
                "data": data, "prev": self._prev}
        h = hashlib.sha256(json.dumps(body, sort_keys=True, default=_jsonable).encode()).hexdigest()
        body["hash"] = h
        self._prev = h
        self.entries.append(body)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, default=_jsonable) + "\n")
        return body

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for e in self.entries:
            body = {k: v for k, v in e.items() if k != "hash"}
            if body["prev"] != prev:
                return False
            h = hashlib.sha256(json.dumps(body, sort_keys=True, default=_jsonable).encode()).hexdigest()
            if h != e["hash"]:
                return False
            prev = h
        return True

    def by_label(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.entries:
            out[e["label"]] = out.get(e["label"], 0) + 1
        return out


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Enum):
        return o.value
    return str(o)


def verdict_stability(cd: CellData, n_boot: int = 200, seed: int = 0, **kw) -> dict:
    """Bootstrap over queries: fraction of resamples reproducing each pair's verdict."""
    rng = np.random.default_rng(seed)
    ref = {f.pair: f.verdict for f in analyze_pairs(cd, **kw)}
    agree = {p: 0 for p in ref}
    n = len(cd.query_ids)
    for _ in range(n_boot):
        sub = cd.subset_queries(rng.integers(0, n, n))
        for f in analyze_pairs(sub, **kw):
            agree[f.pair] += f.verdict == ref[f.pair]
    return {p: agree[p] / n_boot for p in ref}


def configuration_evidence(datasets: dict[str, CellData], shifts: list[dict],
                           n_boot: int = 200, **kw) -> list[dict]:
    """C4: for every fault pair, which configurations the interaction holds / is absent /
    is inconclusive in, with estimate, CI, adjusted p, scale check and bootstrap stability."""
    per_pair: dict[tuple, dict] = {}
    for cname, cd in datasets.items():
        stab = verdict_stability(cd, n_boot=n_boot, **kw)
        for f in analyze_pairs(cd, **kw):
            row = per_pair.setdefault(f.names, {"pair": list(f.names), "configs": {}})
            label = (EvidenceLabel.EXPERIMENTALLY_SUPPORTED
                     if f.verdict in (Verdict.INTERACTION_SUPPORTED, Verdict.NO_INTERACTION)
                     else EvidenceLabel.INCONCLUSIVE)
            row["configs"][cname] = {
                "verdict": f.verdict.value, "label": label.value, "I": f.estimate.estimate,
                "ci": [f.estimate.ci_low, f.estimate.ci_high], "p_adj": f.p_adj,
                "logit_consistent": f.logit_consistent, "stability": stab[f.pair],
                "n": f.estimate.n_per_cell[0]}
    for s in shifts:
        key = tuple(s["pair"])
        if key in per_pair:
            per_pair[key].setdefault("shifts", []).append(
                {k: s[k] for k in ("from", "to", "delta", "ci", "p_adj", "verdict")})
    out = []
    for row in per_pair.values():
        v = {c: d["verdict"] for c, d in row["configs"].items()}
        row["holds_in"] = [c for c, x in v.items() if x == Verdict.INTERACTION_SUPPORTED.value]
        row["absent_in"] = [c for c, x in v.items() if x == Verdict.NO_INTERACTION.value]
        row["inconclusive_in"] = [c for c, x in v.items() if x == Verdict.INCONCLUSIVE.value]
        row["configuration_dependent"] = any(
            s["verdict"] == Verdict.INTERACTION_SUPPORTED.value for s in row.get("shifts", []))
        out.append(row)
    out.sort(key=lambda r: min(d["I"] for d in r["configs"].values()))
    return out
