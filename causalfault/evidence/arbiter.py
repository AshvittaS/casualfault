"""Layer 6 — evidence-bounded release arbiter: RELEASE / REJECT / ABSTAIN.

Decision for a release candidate (a configuration + its currently active faults):

  ABSTAIN  if instrumentation is incomplete (trace completeness < min_completeness), or the
           replay reproducibility check fails, or the quality CI straddles theta.
  RELEASE  if LCB_{1-a}(E[Y]) >= theta.
  REJECT   if UCB_{1-a}(E[Y]) <  theta.

Every decision lists the experimentally supported findings that bear on it, and the
reasons for abstaining. Correlational findings are reported but never decide.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy import stats


class Decision(str, Enum):
    RELEASE = "RELEASE"
    REJECT = "REJECT"
    ABSTAIN = "ABSTAIN"


@dataclass
class ArbiterInput:
    y: np.ndarray                       # per-query quality of the release candidate (replay)
    theta: float
    trace_completeness: float = 1.0     # fraction of runs with a complete, valid causal trace
    reproducibility: float = 1.0        # fraction of queries with identical replay outputs
    findings: list[dict] = field(default_factory=list)


@dataclass
class ArbiterDecision:
    decision: Decision
    mean: float
    lcb: float
    ucb: float
    reasons: list[str]
    supporting: list[dict]
    confidence: float  # P(E[Y] >= theta) under a t approximation (for calibration studies)

    def as_dict(self) -> dict:
        return {"decision": self.decision.value, "mean": self.mean, "lcb": self.lcb,
                "ucb": self.ucb, "reasons": self.reasons, "confidence": self.confidence,
                "supporting_findings": self.supporting}


def arbitrate(inp: ArbiterInput, *, alpha: float = 0.05, min_completeness: float = 0.95,
              min_reproducibility: float = 0.8) -> ArbiterDecision:
    y = np.asarray(inp.y, dtype=float)
    n = y.size
    m = float(y.mean())
    se = float(y.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    t = stats.t.ppf(1 - alpha, max(n - 1, 1))
    lcb, ucb = m - t * se, m + t * se
    conf = float(stats.t.cdf((m - inp.theta) / se, max(n - 1, 1))) if se > 0 else float(m >= inp.theta)
    reasons: list[str] = []
    supporting = [f for f in inp.findings if f.get("label") == "EXPERIMENTALLY_SUPPORTED"]
    if inp.trace_completeness < min_completeness:
        reasons.append(f"trace completeness {inp.trace_completeness:.2f} < {min_completeness}")
        return ArbiterDecision(Decision.ABSTAIN, m, lcb, ucb, reasons, supporting, conf)
    unreproducible = inp.reproducibility < min_reproducibility
    if unreproducible and ucb >= inp.theta:
        # nondeterminism blocks a RELEASE; a clear REJECT (UCB < theta) is still allowed,
        # because the per-query CI already contains the sampling variance (D-013)
        reasons.append(f"replay reproducibility {inp.reproducibility:.2f} < {min_reproducibility}")
        return ArbiterDecision(Decision.ABSTAIN, m, lcb, ucb, reasons, supporting, conf)
    if lcb >= inp.theta:
        return ArbiterDecision(Decision.RELEASE, m, lcb, ucb,
                               [f"LCB {lcb:.3f} >= theta {inp.theta}"], supporting, conf)
    if ucb < inp.theta:
        return ArbiterDecision(Decision.REJECT, m, lcb, ucb,
                               [f"UCB {ucb:.3f} < theta {inp.theta}"], supporting, conf)
    return ArbiterDecision(Decision.ABSTAIN, m, lcb, ucb,
                           [f"CI [{lcb:.3f}, {ucb:.3f}] straddles theta {inp.theta}"],
                           supporting, conf)
