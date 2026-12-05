"""CausalFault engine — the conceptual API of RESEARCH_SPEC section 9, implemented.

    engine = CausalFault(configs, quality_threshold=0.85)
    rec    = engine.execute(qid, config="C1")                       # L1 capture
    graph  = engine.reconstruct_dependencies(rec.run_id)            # L2
    exps   = engine.discover_interactions(faults, ["C1", "C2"])     # L3
    an     = engine.analyze_interactions(exps)                      # L4
    rep    = engine.find_minimal_repair("C1", faulty, costs)        # L5
    dec    = engine.arbitrate("C1", active_faults)                  # L6

Only one HF model is resident on the GPU at a time (4 GB VRAM budget).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np

from causalfault.capture.event_store import EventStore
from causalfault.causal_engine.effects import (
    CellData,
    analyze_pairs,
    analyze_shifts,
    higher_order_effects,
    main_effects,
)
from causalfault.evidence.arbiter import ArbiterInput, arbitrate
from causalfault.evidence.ledger import EvidenceLabel, EvidenceLedger, configuration_evidence
from causalfault.graph.dependency_graph import build_graph, component_graph, validate
from causalfault.interventions.design import full_factorial, pairwise_design
from causalfault.interventions.fault_injector import RAG_FAULTS, FaultInjector, FaultSpec
from causalfault.rag.kb import KnowledgeBase, build_kb
from causalfault.rag.llm import HFLocalLLM, LazyHFLLM, MockReaderLLM, ResponseCache
from causalfault.rag.pipeline import AppConfig, RAGApplication
from causalfault.repair import strategies as rs


class CausalFault:
    def __init__(self, configs: dict[str, AppConfig], *, quality_threshold: float = 0.85,
                 faults: list[FaultSpec] = RAG_FAULTS, results_dir: str | Path = "results",
                 backend: str = "hf", n_queries: int | None = None, kb_seed: int = 7,
                 batch_size: int = 16, record_events: bool = True, alpha: float = 0.05,
                 min_effect: float = 0.05, equivalence: float = 0.05,
                 trace_limit: int | None = 10, app_factory=None, items_fn=None):
        self.trace_limit = trace_limit
        self.app_factory = app_factory or RAGApplication   # any app with run_batch()
        self.items_fn = items_fn or (lambda kb: kb.qa)     # kb -> list of query items
        self.configs = configs
        self.theta = quality_threshold
        self.faults = faults
        self.fault_names = [f.name for f in faults]
        self.results = Path(results_dir)
        self.results.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.batch_size = batch_size
        self.alpha, self.min_effect, self.equivalence = alpha, min_effect, equivalence
        self.cache = ResponseCache(self.results / "llm_cache.sqlite")
        self.store = EventStore(self.results / "events") if record_events else None
        self.ledger = EvidenceLedger(self.results / "evidence_ledger.jsonl")
        self._kbs: dict[str, KnowledgeBase] = {}
        self.kb_seed = kb_seed
        self.n_queries = n_queries
        self._llm = None
        self._llm_id = None
        self._apps: dict[str, RAGApplication] = {}
        self.run_log = self.results / "runs.jsonl"
        self.llm_calls = 0

    # ---------------- infrastructure -----------------
    def kb(self, version: str) -> KnowledgeBase:
        if version not in self._kbs:
            self._kbs[version] = build_kb(seed=self.kb_seed, dataset_version=version)
        return self._kbs[version]

    def _get_llm(self, model_id: str, quantize: str = ""):
        if model_id.startswith(("openrouter:", "groq:", "google:")):  # API model, e.g. "groq:qwen/qwen3.8-27b"
            provider, api_model = model_id.split(":", 1)
            key = (provider, model_id)
            if self._llm_id != key:
                from causalfault.rag.llm import make_llm
                if hasattr(self._llm, "unload"):
                    self._llm.unload()
                self._llm = make_llm(provider, api_model, cache=self.cache)
                self._llm_id = key
                self._apps.clear()
            return self._llm
        if self.backend == "mock" or model_id == "mock":
            if self._llm_id != "mock":
                self._llm, self._llm_id = MockReaderLLM(self.cache), "mock"
            return self._llm
        if self._llm_id != (model_id, quantize):
            if hasattr(self._llm, "unload"):
                self.llm_calls += self._llm.calls
                self._llm.unload()
            self._llm = LazyHFLLM(model_id, self.cache, batch_size=self.batch_size,
                                   quantize=quantize)
            self._llm_id = (model_id, quantize)
            self._apps.clear()
        return self._llm

    def app(self, config: str) -> RAGApplication:
        cfg = self.configs[config]
        llm = self._get_llm(cfg.model_id, cfg.quantize)
        if config not in self._apps or self._apps[config].llm is not llm:
            self._apps[config] = self.app_factory(self.kb(cfg.dataset_version), llm, cfg,
                                                  self.store, self.trace_limit)
        return self._apps[config]

    def queries(self, config: str):
        key = ("items", self.configs[config].dataset_version)
        if key not in self._kbs:
            self._kbs[key] = self.items_fn(self.kb(self.configs[config].dataset_version))
        qa = self._kbs[key]
        return qa[: self.n_queries] if self.n_queries else qa

    def injector(self, cell) -> FaultInjector:
        return FaultInjector.from_specs(self.faults, {self.fault_names[i] for i in cell})

    # ---------------- L1 / L2 -----------------
    def execute(self, qid: str | int = 0, config: str = "C1", faults=()):
        qs = self.queries(config)
        qa = qs[qid] if isinstance(qid, int) else next(q for q in qs if q.qid == qid)
        idx = {self.fault_names.index(f) for f in faults}
        return self.app(config).run_batch([qa], self.injector(idx), cell_tag="probe")[0]

    def reconstruct_dependencies(self, run_id: str):
        if self.store is None:
            raise RuntimeError("event recording disabled")
        g = build_graph(self.store.trace(run_id))
        return g, validate(g), component_graph(g)

    def trace_completeness(self, sample: int = 50) -> float:
        if self.store is None:
            return 0.0
        ids = self.store.run_ids(sample)
        ok = [validate(build_graph(self.store.trace(r)))["complete"] for r in ids]
        return float(np.mean(ok)) if ok else 0.0

    # ---------------- L3 -----------------
    def run_cells(self, config: str, cells, seed: int = 0) -> CellData:
        app = self.app(config)
        qs = self.queries(config)
        cd = CellData(config, len(self.fault_names), self.fault_names, [q.qid for q in qs])
        rng = np.random.default_rng(seed)
        order = [cells[i] for i in rng.permutation(len(cells))]  # randomised cell order
        t0 = time.time()
        calls0 = app.llm.calls
        for cell in order:
            recs = app.run_batch(qs, self.injector(cell), cell_tag=cd.name(cell))
            cd.add(cell, np.array([r.y for r in recs]))
            self._log_run(config, cell, recs, seed)
        if self.store:
            self.store.flush()
        print(f"  [{config}] {len(cells)} cells x {len(qs)} queries in {time.time() - t0:.0f}s "
              f"({app.llm.calls - calls0} new LLM calls, cache hits {self.cache.hits})")
        return cd

    def _log_run(self, config, cell, recs, seed) -> None:
        cfg = self.configs[config]
        rec = {"config": config, "config_version": cfg.version, "app_config": asdict(cfg),
               "cell": sorted(cell), "faults": [self.fault_names[i] for i in sorted(cell)],
               "seed": seed, "git": None, "provider": "local-hf" if self.backend == "hf" else "mock",
               "y": [r.y for r in recs], "qids": [r.qid for r in recs],
               "answers": [r.answer for r in recs]}
        with open(self.run_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def oracle(self, config: str):
        """cell -> per-query Y; executes the app (with response cache) — used by planners."""
        app, qs = self.app(config), self.queries(config)

        def f(cell):
            return np.array([r.y for r in app.run_batch(qs, self.injector(cell))])
        return f

    def discover_interactions(self, faults: list[str] | None = None,
                              configurations: list[str] | None = None,
                              interaction_order: int = 2, design: str = "pairwise",
                              seed: int = 0) -> dict[str, CellData]:
        idx = [self.fault_names.index(f) for f in (faults or self.fault_names)]
        k = len(self.fault_names)
        if design == "full":
            cells = [c for c in full_factorial(k) if c <= frozenset(idx)]
        else:
            pairs = list(combinations(idx, 2))
            cells = pairwise_design(k, pairs)
            if interaction_order >= 3:
                cells = sorted(set(cells) | {frozenset(t) for t in combinations(idx, 3)},
                               key=lambda c: (len(c), sorted(c)))
        out = {}
        for c in configurations or list(self.configs):
            out[c] = self.run_cells(c, cells, seed)
            (self.results / "celldata").mkdir(exist_ok=True)
            (self.results / "celldata" / f"{c}.json").write_text(json.dumps(out[c].to_json()))
        return out

    # ---------------- L4 -----------------
    def analyze_interactions(self, datasets: dict[str, CellData], reference: str | None = None,
                             n_boot: int = 200) -> dict:
        kw = dict(alpha=self.alpha, min_effect=self.min_effect, equivalence=self.equivalence)
        configs = list(datasets)
        ref = reference or configs[0]
        out: dict = {"pairs": [], "mains": {}, "shifts": [], "higher_order": {}, "baseline": {}}
        for c, cd in datasets.items():
            out["baseline"][c] = cd.mean(frozenset())
            out["mains"][c] = {cd.fault_names[i]: {"effect": e.estimate,
                                                   "ci": [e.ci_low, e.ci_high], "p": e.p}
                               for i, e in main_effects(cd, self.alpha).items()}
            out["pairs"] += [f.as_dict() for f in analyze_pairs(cd, **kw)]
            out["higher_order"][c] = [h for h in higher_order_effects(cd, 3, self.alpha)
                                      if h["order"] == 3]
        for c in configs:
            if c != ref:
                out["shifts"] += analyze_shifts(datasets[ref], datasets[c], **kw)
        out["evidence"] = configuration_evidence(datasets, out["shifts"], n_boot=n_boot, **kw)
        for row in out["evidence"]:
            for c, d in row["configs"].items():
                if d["verdict"] == "interaction_supported":
                    self.ledger.append("interaction", d["label"],
                                       f"{row['pair'][0]} x {row['pair'][1]} interact in {c}",
                                       {"pair": row["pair"], "config": c, **d})
                elif d["verdict"] == "no_interaction":
                    self.ledger.append("additivity", d["label"],
                                       f"{row['pair'][0]} x {row['pair'][1]} additive in {c}",
                                       {"pair": row["pair"], "config": c, **d})
                else:
                    self.ledger.append("interaction", EvidenceLabel.INCONCLUSIVE,
                                       f"{row['pair'][0]} x {row['pair'][1]} undetermined in {c}",
                                       {"pair": row["pair"], "config": c, **d})
            if row.get("configuration_dependent"):
                self.ledger.append("config_shift", EvidenceLabel.EXPERIMENTALLY_SUPPORTED,
                                   f"interaction {row['pair']} changes across configurations",
                                   {"shifts": row["shifts"]})
        return out

    def observational_findings(self, config: str) -> list[dict]:
        """CORRELATIONAL findings from healthy-run traces (no intervention). Reported, never
        used for decisions."""
        app, qs = self.app(config), self.queries(config)
        recs = app.run_batch(qs, self.injector(frozenset()))
        y = np.array([r.y for r in recs])
        feats = {
            "sibling_ranked_above_gold": np.array(
                [q.sibling_doc in r.retrieved and (q.gold_doc not in r.retrieved or
                 r.retrieved.index(q.sibling_doc) < r.retrieved.index(q.gold_doc))
                 for q, r in zip(qs, recs)]),
            "gold_not_in_context": np.array([not r.gold_in_context for r in recs]),
            "answer_not_supported_by_context": np.array([r.supported == 0 for r in recs]),
        }
        out = []
        for name, f in feats.items():
            if f.any() and (~f).any():
                diff = float(y[f].mean() - y[~f].mean())
                d = {"feature": name, "config": config, "rate": float(f.mean()),
                     "quality_gap": diff}
                self.ledger.append("trace_association", EvidenceLabel.CORRELATIONAL,
                                   f"low quality co-occurs with {name}", d)
                out.append(d)
        return out

    # ---------------- L5 -----------------
    def find_minimal_repair(self, config: str, faulty: list[str], costs: dict[str, float],
                            cd: CellData | None = None, threshold: float | None = None,
                            alpha: float | None = None) -> dict:
        theta = threshold if threshold is not None else self.theta
        a = alpha if alpha is not None else self.alpha
        idx = [self.fault_names.index(f) for f in faulty]
        cidx = {self.fault_names.index(f): c for f, c in costs.items()}
        app, qs = self.app(config), self.queries(config)

        def evaluate(remaining):  # isolated replay of the app with `remaining` faults active
            return np.array([r.y for r in app.run_batch(qs, self.injector(remaining))])

        res = {"exhaustive": rs.exhaustive(idx, cidx, evaluate, theta=theta, alpha=a),
               "fix_all": rs.fix_all(idx, cidx, evaluate, theta=theta, alpha=a)}
        if cd is not None:
            model = rs.model_from_celldata(cd, idx)
            res["greedy_individual"] = rs.greedy_individual(idx, cidx, evaluate, model.main,
                                                            theta=theta, alpha=a)
            res["additive_model"] = rs.model_guided(idx, cidx, evaluate, model, theta=theta,
                                                    alpha=a, use_interactions=False)
            res["interaction_aware"] = rs.model_guided(idx, cidx, evaluate, model, theta=theta,
                                                       alpha=a, use_interactions=True)
        names = self.fault_names
        out = {}
        for k, r in res.items():
            out[k] = {"repaired": [[names[i] for i in sorted(s)] for s in r.repaired],
                      "cost": r.cost, "mean": r.verified_mean, "lcb": r.verified_lcb,
                      "verifications": r.verifications, "success": r.success}
        best = res.get("interaction_aware", res["exhaustive"])
        if best.success:
            self.ledger.append("repair", EvidenceLabel.EXPERIMENTALLY_SUPPORTED,
                               f"repair {out[best.strategy]['repaired']} restores Y>={theta}",
                               {"config": config, **out[best.strategy]})
        return out

    # ---------------- L6 -----------------
    def arbitrate(self, config: str, active_faults: list[str], findings: list[dict] | None = None,
                  theta: float | None = None, check_reproducibility: bool = True) -> dict:
        idx = {self.fault_names.index(f) for f in active_faults}
        app, qs = self.app(config), self.queries(config)
        recs = app.run_batch(qs, self.injector(idx), cell_tag="release_candidate")
        repro = 1.0
        if check_reproducibility:  # replay a sample bypassing the response cache
            sample = qs[: min(24, len(qs))]
            msgs = [app._prompt(q, app._memory(q, self.injector(idx)),
                                app._context(app._retrieve(q, self.injector(idx)),
                                             self.injector(idx)), self.injector(idx))
                    for q in sample]
            from causalfault.rag.llm import GenParams
            p = GenParams(app.cfg.max_new_tokens, app.cfg.temperature, seed=app.cfg.seed + 1)
            again = app.llm._generate(msgs, p)
            repro = float(np.mean([a.strip() == r.raw_answer.strip()
                                   for a, r in zip(again, recs[: len(sample)])]))
        dec = arbitrate(ArbiterInput(np.array([r.y for r in recs]), theta or self.theta,
                                     self.trace_completeness(), repro, findings or []),
                        alpha=self.alpha)
        d = dec.as_dict()
        d.update({"config": config, "active_faults": active_faults, "reproducibility": repro})
        self.ledger.append("release_decision", EvidenceLabel.EXPERIMENTALLY_SUPPORTED
                           if dec.decision.value != "ABSTAIN" else EvidenceLabel.INCONCLUSIVE,
                           f"{dec.decision.value} for {config} with faults {active_faults}",
                           {k: v for k, v in d.items() if k != "supporting_findings"})
        return d

    def close(self) -> None:
        if self.store:
            self.store.close()
