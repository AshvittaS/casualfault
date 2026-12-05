"""RO6 — turn verified causal findings into reusable regression scenarios.

Each EXPERIMENTALLY_SUPPORTED compounding interaction becomes a scenario: the fault pair,
the configuration it holds in, the queries where the per-query contrast was most negative,
and an assertion that the joint degradation must not exceed the additive prediction by more
than `tolerance`. A verified repair becomes a scenario asserting LCB >= theta after repair.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from causalfault.causal_engine.effects import CellData


def interaction_scenarios(cd: CellData, findings: list[dict], top_q: int = 20,
                          tolerance: float = 0.05) -> list[dict]:
    out = []
    name_to_idx = {n: i for i, n in enumerate(cd.fault_names)}
    for f in findings:
        if f["config"] != cd.config or f["verdict"] != "interaction_supported" or f["I"] >= 0:
            continue
        i, j = (name_to_idx[x] for x in f["pair"])
        d = cd.y({i, j}) - cd.y({i}) - cd.y({j}) + cd.y(frozenset())
        worst = np.argsort(d)[:top_q]
        out.append({
            "id": f"interaction::{cd.config}::{f['pair'][0]}x{f['pair'][1]}",
            "type": "no_super_additive_degradation", "config": cd.config,
            "faults": f["pair"], "query_ids": [cd.query_ids[q] for q in worst],
            "observed_I": f["I"], "assert": f"I_ij >= -{tolerance}",
            "rationale": "verified compounding interaction; a fix must remove the excess loss",
        })
    return out


def repair_scenario(config: str, faulty: list[str], repaired: list[str], theta: float,
                    lcb: float) -> dict:
    return {"id": f"repair::{config}::{'+'.join(sorted(repaired))}", "type": "repair_restores_quality",
            "config": config, "faults_present": faulty, "repair": repaired,
            "assert": f"LCB(E[Y]) >= {theta}", "verified_lcb": lcb}


def check_interaction_scenario(scn: dict, run_cell) -> dict:
    """Re-run the scenario: run_cell(fault_names: list[str], query_ids) -> per-query Y."""
    a, b = scn["faults"]
    q = scn["query_ids"]
    y00, y10 = run_cell([], q), run_cell([a], q)
    y01, y11 = run_cell([b], q), run_cell([a, b], q)
    i_hat = float(np.mean(y11 - y10 - y01 + y00))
    tol = float(scn["assert"].split("-")[-1])
    return {"id": scn["id"], "I": i_hat, "passed": i_hat >= -tol}


def write_scenarios(scenarios: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
