import numpy as np

from causalfault.capture.events import (
    ComponentType,
    DependencyConfidence,
    DependencyKind,
    ExecutionEvent,
    ParentLink,
    causal_parents,
    content_hash,
)
from causalfault.experiments.synthetic_scm import ConfigParams, SyntheticSCM, make_benchmark
from causalfault.repair.minimal_repair_solver import find_minimal_repair


def test_interaction_aware_repair_fixes_one_of_the_interacting_pair():
    # A and B interact strongly; C is mild. Fixing either A or B removes the interaction.
    scm = SyntheticSCM(
        n_faults=3,
        configs={"C1": ConfigParams(b0=0.9, main=np.array([-0.05, -0.05, -0.05]),
                                    pair={(0, 1): -0.4})},
        noise_sd=0.03, query_sd=0.02,
    )

    def evaluate(remaining, n, rng):
        f = np.zeros(3, dtype=int)
        for x in remaining:
            f[x] = 1
        return scm.sample(f, "C1", n, rng)

    res = find_minimal_repair([0, 1, 2], {0: 1.0, 1: 1.0, 2: 1.0}, evaluate, theta=0.7, n=100)
    sets = {tuple(sorted(c.repaired)) for c in res.minimal_sets}
    assert res.feasible
    assert sets == {(0,), (1,)}  # both alternatives reported; C alone is not enough


def test_infeasible_when_threshold_unreachable():
    scm = make_benchmark(n_faults=3, n_interactions=1, seed=0)

    def evaluate(remaining, n, rng):
        return scm.sample(np.zeros(3, dtype=int), "C1", n, rng)

    res = find_minimal_repair([0, 1], {0: 1, 1: 1}, evaluate, theta=0.99, n=50)
    assert not res.feasible and res.minimal_sets == []


def test_benchmark_ground_truth_and_vanishing_interaction():
    scm = make_benchmark(n_faults=6, n_interactions=3, seed=0)
    assert len(scm.configs["C1"].pair) == 3
    assert len(scm.configs["C2"].pair) < 3  # at least one interaction vanishes in C2


def test_event_schema_excludes_temporal_only_parents():
    e = ExecutionEvent(
        run_id="001", component_id="llm", component_type=ComponentType.MODEL_INFERENCE,
        input_hash=content_hash({"ctx": "x"}), output_hash=content_hash("ans"),
        config_version="cfg1",
        parent_events=[
            ParentLink(event_id="ctx_builder"),
            ParentLink(event_id="logger", kind=DependencyKind.TEMPORAL,
                       confidence=DependencyConfidence.UNCERTAIN),
        ],
    )
    assert causal_parents(e) == ["ctx_builder"]


def test_end_to_end_benchmark_recovers_planted_interactions():
    import importlib.util, pathlib
    path = pathlib.Path(__file__).parents[1] / "experiments" / "run_synthetic_benchmark.py"
    spec = importlib.util.spec_from_file_location("bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.run(seed=0, n=40, n_faults=6, n_interactions=3, verbose=False)
    assert out["f1"] >= 0.8
    assert out["ci_coverage"] >= 0.85
