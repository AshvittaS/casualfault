from itertools import combinations

import numpy as np
import pytest

from causalfault.capture.event_store import EventStore
from causalfault.causal_engine.effects import (
    CellData,
    analyze_pairs,
    higher_order_effects,
    mobius_effect,
)
from causalfault.causal_engine.interaction_analyzer import (
    FourCell,
    Verdict,
    bh_adjust,
    estimate_interaction,
    logit_scale_check,
)
from causalfault.evidence.arbiter import ArbiterInput, Decision, arbitrate
from causalfault.evidence.ledger import EvidenceLabel, EvidenceLedger
from causalfault.experiments.evaluation import collect
from causalfault.experiments.synthetic_scm import make_benchmark
from causalfault.graph.dependency_graph import build_graph, validate
from causalfault.interventions.design import covering_array, full_factorial, pairwise_design
from causalfault.interventions.fault_injector import RAG_FAULTS, FaultInjector
from causalfault.planning.planner import (
    AdaptiveConfig,
    Runner,
    run_adaptive,
    run_exhaustive,
    score_verdicts,
)
from causalfault.quality.oracles import quality, token_f1
from causalfault.quality.regression import interaction_scenarios
from causalfault.rag.kb import build_kb
from causalfault.rag.llm import MockReaderLLM
from causalfault.rag.pipeline import AppConfig, RAGApplication
from causalfault.repair import strategies as rs


# ---------------- statistics -----------------
def test_bh_adjust_monotone_and_bounded():
    q = bh_adjust([0.01, 0.02, 0.03, 0.5])
    assert all(0 <= x <= 1 for x in q)
    assert q[0] == pytest.approx(0.04)
    assert q[3] == pytest.approx(0.5)


def test_logit_check_flags_ceiling_artefact():
    rng = np.random.default_rng(0)
    # additive on the logit scale but non-additive on the raw scale near the ceiling
    def cell(p, n=4000):
        return (rng.random(n) < p).astype(float)
    lg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    c = FourCell(cell(lg(3)), cell(lg(1.5)), cell(lg(1.5)), cell(lg(0)))
    sc = logit_scale_check(c)
    assert sc.raw < -0.1          # big raw-scale "interaction"
    assert abs(sc.logit) < 0.4    # ~0 on the logit scale


def test_mobius_order2_equals_four_cell_contrast():
    scm = make_benchmark(seed=1)
    cd = collect(scm, "C1", 50, 3)
    for i, j in combinations(range(6), 2):
        m = mobius_effect(cd, (i, j))
        e = estimate_interaction(FourCell(cd.y(frozenset()), cd.y({i}), cd.y({j}),
                                          cd.y({i, j})), paired=True)
        assert m.estimate == pytest.approx(e.estimate)
        assert m.ci_low == pytest.approx(e.ci_low)


def test_higher_order_needs_triple_cells():
    scm = make_benchmark(seed=1)
    cd = collect(scm, "C1", 30, 3)
    assert higher_order_effects(cd, 3) and all(h["order"] == 2 for h in higher_order_effects(cd, 3))


# ---------------- designs -----------------
def test_covering_array_covers_all_pairs():
    k = 7
    rows = covering_array(k, 2, seed=0)
    for i, j in combinations(range(k), 2):
        seen = {(int(i in r), int(j in r)) for r in rows}
        assert seen == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert len(rows) < 2 ** k


def test_designs_sizes():
    assert len(full_factorial(4)) == 16
    assert len(pairwise_design(4)) == 1 + 4 + 6


# ---------------- planner -----------------
def test_adaptive_planner_finds_planted_interactions_cheaper():
    k, n = 8, 60
    found_ad, found_ex, cost_ad, cost_ex = 0, 0, 0, 0
    for seed in range(3):
        scm = make_benchmark(n_faults=k, n_interactions=2, seed=seed,
                             interaction_range=(0.2, 0.3), noise_sd=0.05)
        truth = set(scm.configs["C1"].pair)
        orc = scm.replay_oracle("C1", n, seed)
        pairs = list(combinations(range(k), 2))
        r1 = Runner(orc, k, scm.fault_names, [f"q{i}" for i in range(n)])
        t1 = run_adaptive(r1, AdaptiveConfig(), seed=seed)
        r2 = Runner(orc, k, scm.fault_names, [f"q{i}" for i in range(n)])
        t2 = run_exhaustive(r2, seed=seed)
        found_ad += score_verdicts(t1[-1].verdicts, truth, pairs)["tp"]
        found_ex += score_verdicts(t2[-1].verdicts, truth, pairs)["tp"]
        cost_ad += t1[-1].cost
        cost_ex += t2[-1].cost
    assert found_ad == found_ex == 6  # 2 planted pairs x 3 seeds
    assert cost_ad < cost_ex


# ---------------- repair -----------------
def test_interaction_aware_repair_uses_fewer_verifications():
    scm = make_benchmark(n_faults=5, n_interactions=2, seed=4, configs=("C1",),
                         interaction_range=(0.2, 0.3), noise_sd=0.03)
    cd = collect(scm, "C1", 60, 1)
    model = rs.model_from_celldata(cd, list(range(5)))
    rng = np.random.default_rng(0)

    def ev(rem):
        v = np.zeros(5, dtype=int)
        v[list(rem)] = 1
        return scm.sample(v, "C1", 80, rng)
    costs = {i: 1.0 for i in range(5)}
    ia = rs.model_guided(range(5), costs, ev, model, theta=0.6)
    ex = rs.exhaustive(range(5), costs, ev, theta=0.6)
    assert ia.success and ex.success
    assert ia.cost == ex.cost
    assert ia.verifications < ex.verifications


# ---------------- evidence -----------------
def test_ledger_hash_chain_detects_tampering(tmp_path):
    led = EvidenceLedger(tmp_path / "l.jsonl")
    led.append("interaction", EvidenceLabel.EXPERIMENTALLY_SUPPORTED, "a x b", {"I": -0.3})
    led.append("trace", EvidenceLabel.CORRELATIONAL, "c", {})
    assert EvidenceLedger(tmp_path / "l.jsonl").verify_chain()
    led.entries[0]["data"]["I"] = 0.0
    assert not led.verify_chain()


def test_arbiter_three_outcomes():
    hi = np.full(50, 0.95) + np.random.default_rng(0).normal(0, 0.01, 50)
    lo = np.full(50, 0.4) + np.random.default_rng(1).normal(0, 0.01, 50)
    mid = np.random.default_rng(2).normal(0.8, 0.3, 20)
    assert arbitrate(ArbiterInput(hi, 0.8)).decision == Decision.RELEASE
    assert arbitrate(ArbiterInput(lo, 0.8)).decision == Decision.REJECT
    assert arbitrate(ArbiterInput(mid, 0.8)).decision == Decision.ABSTAIN
    assert arbitrate(ArbiterInput(hi, 0.8, trace_completeness=0.5)).decision == Decision.ABSTAIN


# ---------------- RAG app (mock reader, CPU) -----------------
@pytest.fixture(scope="module")
def mock_app():
    kb = build_kb(n_families=30, n_questions=80)
    return kb, RAGApplication(kb, MockReaderLLM(), AppConfig(model_id="mock"), EventStore(None))


def test_quality_oracle():
    assert quality("1,875", "1875") == 1.0
    assert quality("I cannot answer that.", "1875") == 0.0
    assert token_f1("Orla", "Orla Menhir") == pytest.approx(2 / 3)


def test_rag_traces_are_complete_and_acyclic(mock_app):
    kb, app = mock_app
    recs = app.run_batch(kb.qa[:3], FaultInjector.from_specs(RAG_FAULTS))
    v = validate(build_graph(app.store.trace(recs[0].run_id)))
    assert v["complete"] and v["sinks"] == ["evaluator"]


def test_fault_draws_are_paired_across_cells():
    inj1 = FaultInjector.from_specs(RAG_FAULTS, {"retrieval_degradation"})
    inj2 = FaultInjector.from_specs(RAG_FAULTS, {"retrieval_degradation", "context_truncation"})
    assert [inj1.fires("retrieval_degradation", f"q{i}") for i in range(50)] == \
           [inj2.fires("retrieval_degradation", f"q{i}") for i in range(50)]


def test_rag_mock_recovers_mechanistic_interaction(mock_app):
    kb, app = mock_app
    names = [f.name for f in RAG_FAULTS]
    cd = CellData("M", len(names), names, [q.qid for q in kb.qa])
    for cell in pairwise_design(len(names)):
        inj = FaultInjector.from_specs(RAG_FAULTS, {names[i] for i in cell})
        cd.add(cell, np.array([r.y for r in app.run_batch(kb.qa, inj)]))
    sup = {f.names for f in analyze_pairs(cd) if f.verdict == Verdict.INTERACTION_SUPPORTED}
    assert ("retrieval_degradation", "context_truncation") in sup
    scn = interaction_scenarios(cd, [f.as_dict() for f in analyze_pairs(cd)])
    assert any(s["faults"] == ["retrieval_degradation", "context_truncation"] for s in scn)


def test_expected_outcome_matches_simulation():
    scm = make_benchmark(seed=0, b0=0.95)
    rng = np.random.default_rng(0)
    v = np.zeros(6, dtype=int)
    v[0] = 1
    sim = scm.sample(v, "C1", 200_000, rng).mean()
    assert scm.expected_outcome(v, "C1") == pytest.approx(sim, abs=0.003)


# ---------------- tool-using workflow (generalisation) -----------------
def test_tool_workflow_runs_and_tool_corruption_hurts():
    import re as _re

    from causalfault.agents.tool_workflow import TOOL_FAULTS, ToolWorkflowApp, build_tool_items
    from causalfault.rag.llm import LLMBackend

    class CalcCopier(LLMBackend):
        model_id = "calc-copier"

        def _generate(self, batch, params):
            out = []
            for m in batch:
                hit = _re.search(r"calculator\(.*\) -> (.+)", m[1]["content"])
                out.append(hit.group(1) if hit else "unknown")
            return out

    kb = build_kb(n_families=30, n_questions=80)
    items = build_tool_items(kb, n=40)
    app = ToolWorkflowApp(kb, CalcCopier(), AppConfig(model_id="calc-copier"), EventStore(None))
    healthy = np.mean([r.y for r in app.run_batch(items, FaultInjector.from_specs(TOOL_FAULTS))])
    corrupt = np.mean([r.y for r in app.run_batch(
        items, FaultInjector.from_specs(TOOL_FAULTS, {"tool_corruption"}))])
    assert healthy == 1.0
    assert corrupt < 0.9
    recs = app.run_batch(items[:1], FaultInjector.from_specs(TOOL_FAULTS))
    assert validate(build_graph(app.store.trace(recs[0].run_id)))["complete"]


# ---------------- prior-work-style baselines -----------------
def test_shapley_interaction_equals_planted_beta_when_unbounded():
    from causalfault.baselines.attribution import CachedOracle, shapley_exact
    scm = make_benchmark(n_faults=5, n_interactions=2, seed=3, outcome="unbounded",
                         noise_sd=0.0, query_sd=0.0)
    orc = CachedOracle(scm.replay_oracle("C1", 4, seed=0))
    phi, inter = shapley_exact(orc, list(range(5)))
    for (i, j), v in inter.items():
        assert float(v.mean()) == pytest.approx(scm.true_interaction(i, j, "C1"), abs=1e-9)
    # efficiency: sum of Shapley values = v(all) = Y(healthy) - Y(all faults)
    total = sum(float(p.mean()) for p in phi.values())
    assert total == pytest.approx(float((orc(frozenset()) - orc(frozenset(range(5)))).mean()))


def test_locating_array_locates_single_pair():
    from causalfault.baselines.attribution import CachedOracle, locate_pairs, locating_array
    scm = make_benchmark(n_faults=6, n_interactions=1, seed=2, outcome="unbounded",
                         interaction_range=(0.4, 0.5), noise_sd=0.02, configs=("C1", "C2"))
    truth = set(scm.configs["C1"].pair)
    found = locate_pairs(CachedOracle(scm.replay_oracle("C1", 40)), 6, locating_array(6, seed=0))
    assert found == truth


# ---------------- bring-your-own-model backends -----------------
def test_openai_compatible_backend_against_stub_endpoint():
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from causalfault.rag.llm import GenParams, make_llm
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = _json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["auth"] = self.headers.get("Authorization")
            seen["path"] = self.path
            seen["model"] = body["model"]
            out = {"choices": [{"message": {"content": "1911"}}]}
            data = _json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = make_llm("openai", "my-model", f"http://127.0.0.1:{srv.server_port}/v1", "secret-key")
        out = llm.generate([[{"role": "user", "content": "hi"}]] * 3, GenParams())
        assert out == ["1911"] * 3
        assert seen == {"auth": "Bearer secret-key", "path": "/v1/chat/completions", "model": "my-model"}
        assert "secret" not in llm.model_id
        assert llm.calls == 1  # identical prompts deduplicated
    finally:
        srv.shutdown()


def test_evaluate_model_end_to_end_with_mock():
    from causalfault.core.evaluate import evaluate_model
    from causalfault.rag.llm import make_llm
    r = evaluate_model(make_llm("mock"), n_questions=40)
    pairs = {tuple(p["pair"]) for p in r["supported"]}
    assert ("retrieval_degradation", "context_truncation") in pairs
    assert r["repair"]["success"] and r["cells"] == 22
