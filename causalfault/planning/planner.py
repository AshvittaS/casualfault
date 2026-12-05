"""Layer 3 planning — which fault cells to execute (candidate contribution C2).

Strategies (all return a trajectory of (cost, verdicts) so they can be compared at
equal budget):

* exhaustive   — healthy + singles + every pair cell, in random order (= random baseline
                 when truncated at a budget).
* covering     — strength-2 covering array rows + healthy + singles, screened with a Lasso
                 main+pair model (standard combinatorial-interaction-testing baseline);
                 optional `confirm` step runs the 2x2 cells of Lasso-implicated pairs.
* adaptive     — Bayesian linear model over pair coefficients; picks the next cell by
                     Priority(e) = EIG(e) x Risk(e) / Cost(e)
                 Candidates are pair cells and *group probes* (cells with g faults whose
                 deviation from additivity bounds all C(g,2) pairs at once). Prior SD per
                 pair can come from the L2 dependency graph (graph proximity).

Assumption made explicit: a group probe that looks additive is evidence that its pairs are
negligible only if interactions within a group do not cancel (same-sign). Pairs cleared
this way are labelled `cleared_by_group`, never "experimentally established".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy import stats

from causalfault.causal_engine.effects import CellData, analyze_pairs
from causalfault.causal_engine.interaction_analyzer import Verdict
from causalfault.causal_engine.sparse_model import fit_sparse
from causalfault.interventions.design import covering_array

Cell = frozenset[int]
Oracle = Callable[[Cell], np.ndarray]
CostFn = Callable[[Cell, set], float]


def unit_cost(cell: Cell, executed: set) -> float:
    return 1.0


def replay_cost_model(upstream: set[int], cheap: float = 0.02) -> CostFn:
    """Cost = 1 if the cell's LLM input is new; `cheap` if only downstream faults differ
    from an executed cell (they can be replayed from the recorded LLM output)."""
    def cost(cell: Cell, executed: set) -> float:
        up = frozenset(cell) & upstream
        return cheap if any(frozenset(c) & upstream == up for c in executed) else 1.0
    return cost


@dataclass
class Runner:
    oracle: Oracle
    k: int
    fault_names: list[str]
    query_ids: list[str]
    cost_fn: CostFn = unit_cost
    config: str = "C"
    spent: float = 0.0
    executions: int = 0
    data: CellData = field(init=False)

    def __post_init__(self):
        self.data = CellData(self.config, self.k, self.fault_names, self.query_ids)

    def run(self, cell) -> np.ndarray:
        cell = frozenset(cell)
        if not self.data.has(cell):
            self.spent += self.cost_fn(cell, set(self.data.cells)) * len(self.query_ids)
            self.executions += len(self.query_ids)
            self.data.add(cell, self.oracle(cell))
        return self.data.y(cell)


@dataclass
class Snapshot:
    cost: float
    executions: int
    verdicts: dict[tuple[int, int], str]
    n_cells: int


def _direct_verdicts(data: CellData, alpha, min_effect, equivalence) -> dict:
    return {f.pair: f.verdict.value for f in
            analyze_pairs(data, alpha=alpha, min_effect=min_effect, equivalence=equivalence)}


def run_exhaustive(runner: Runner, seed: int = 0, alpha=0.05, min_effect=0.05,
                   equivalence=0.05) -> list[Snapshot]:
    rng = np.random.default_rng(seed)
    traj = []
    for c in [frozenset()] + [frozenset({i}) for i in range(runner.k)]:
        runner.run(c)
    pairs = list(combinations(range(runner.k), 2))
    for idx in rng.permutation(len(pairs)):
        runner.run(frozenset(pairs[idx]))
        traj.append(Snapshot(runner.spent, runner.executions,
                             _direct_verdicts(runner.data, alpha, min_effect, equivalence),
                             len(runner.data.cells)))
    return traj


def run_covering(runner: Runner, seed: int = 0, confirm: bool = True, alpha=0.05,
                 min_effect=0.05, equivalence=0.05) -> list[Snapshot]:
    for c in [frozenset()] + [frozenset({i}) for i in range(runner.k)]:
        runner.run(c)
    for row in covering_array(runner.k, 2, seed=seed):
        runner.run(row)
    fit = fit_sparse(runner.data, order=2, seed=seed)
    flagged = {p: c for p, c in fit.pair_coefs().items() if abs(c) >= min_effect}
    screen = {p: (Verdict.INTERACTION_SUPPORTED.value if p in flagged
                  else Verdict.NO_INTERACTION.value)
              for p in combinations(range(runner.k), 2)}
    traj = [Snapshot(runner.spent, runner.executions, dict(screen), len(runner.data.cells))]
    if confirm:
        for p in sorted(flagged, key=lambda q: flagged[q]):
            runner.run(frozenset(p))
            v = dict(screen)
            direct = _direct_verdicts(runner.data, alpha, min_effect, equivalence)
            for q in flagged:  # flagged-but-unconfirmed stay "screened"; confirmed use 2x2
                v[q] = direct.get(q, Verdict.INCONCLUSIVE.value)
            traj.append(Snapshot(runner.spent, runner.executions, v, len(runner.data.cells)))
    return traj


@dataclass
class AdaptiveConfig:
    prior_sd: np.ndarray | None = None   # (k,k) prior SD per pair (e.g. from the L2 graph)
    tau: float = 0.15                    # uniform prior SD when prior_sd is None
    group_size: int = 3
    use_groups: bool = True
    near_threshold: float | None = None  # pairs with prior SD >= this are tested directly
    min_effect: float = 0.05
    equivalence: float = 0.05
    alpha: float = 0.05
    clear_rule: str = "screen"           # "screen": not significantly non-additive
                                         # "equivalence": CI inside +/- min_effect (stricter)
    max_steps: int = 10_000


def _group_cover(pairs_to_cover: list[tuple[int, int]], k: int, g: int, weight: dict,
                 rng: np.random.Generator) -> list[Cell]:
    """Greedy g-sets covering every listed pair at least once (pair covering design).
    Prefers sets made of low-risk pairs (weight), since a group's job is to clear pairs."""
    todo = set(pairs_to_cover)
    groups: list[Cell] = []
    while todo:
        best, best_val = None, -1.0
        for _ in range(60):
            a, b = list(todo)[rng.integers(len(todo))]
            s = {a, b}
            while len(s) < g:
                rest = [x for x in range(k) if x not in s]
                if not rest:
                    break
                # add the fault covering most uncovered low-risk pairs
                gains = [sum((min(x, y), max(x, y)) in todo for y in s)
                         - 2.0 * sum(weight.get((min(x, y), max(x, y)), 0) for y in s)
                         + rng.random() * 0.1 for x in rest]
                s.add(rest[int(np.argmax(gains))])
            covered = [p for p in combinations(sorted(s), 2) if p in todo]
            val = len(covered) - sum(weight.get(p, 0) for p in covered)
            if val > best_val:
                best, best_val = frozenset(s), val
        groups.append(best)
        todo -= set(combinations(sorted(best), 2))
    return groups


def run_adaptive(runner: Runner, cfg: AdaptiveConfig | None = None, seed: int = 0,
                 budget: float | None = None) -> list[Snapshot]:
    """Graph-informed adaptive group screening for pairwise interactions.

    1. healthy + single-fault cells.
    2. high-prior pairs (graph-near, if a prior is given) are queued for direct 2x2 tests;
       all other pairs are covered by group probes of size g.
    3. a group whose per-query deviation from additivity has a (1-alpha) CI inside
       ±min_effect clears all its untested pairs (label `cleared_by_group`; assumes no
       sign-cancellation inside the group). Otherwise its pairs join the direct-test queue.
    4. queued pair cells are run in order of Priority = EIG x Risk / Cost, where Risk is the
       prior probability that |I| > min_effect, EIG = 0.5 log(1 + tau^2 / var(contrast)).
       After each test, a failed group's *remainder* (deviation minus tested pairs) is
       re-checked, so the rest of the group can be cleared once the culprit is found.
    """
    cfg = cfg or AdaptiveConfig()
    k = runner.k
    rng = np.random.default_rng(seed)
    pairs = list(combinations(range(k), 2))
    tau = {p: (cfg.prior_sd[p] if cfg.prior_sd is not None else cfg.tau) for p in pairs}
    for c in [frozenset()] + [frozenset({i}) for i in range(k)]:
        runner.run(c)
    data = runner.data
    n = len(runner.query_ids)
    base = data.y(frozenset())
    single = {i: data.y({i}) - base for i in range(k)}
    t_crit = stats.t.ppf(1 - cfg.alpha / 2, n - 1)

    def resid(cell) -> np.ndarray:
        return data.y(cell) - base - sum(single[i] for i in cell)

    def contrast(p) -> np.ndarray:
        return resid(frozenset(p))

    def inside(v: np.ndarray) -> bool:
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(v.size)
        lo, hi = m - t_crit * se, m + t_crit * se
        if cfg.clear_rule == "equivalence":
            return lo >= -cfg.min_effect and hi <= cfg.min_effect
        return not ((lo > 0 or hi < 0) and abs(m) >= cfg.min_effect)

    sd0 = float(np.sqrt(2 * np.mean([s.var(ddof=1) for s in single.values()])) + 1e-6)

    def priority(p) -> float:
        var_c = sd0**2 / n
        eig = 0.5 * np.log1p(tau[p] ** 2 / var_c)
        risk = 2 * stats.norm.sf(cfg.min_effect / tau[p])
        return eig * risk / max(runner.cost_fn(frozenset(p), set(data.cells)) * n, 1e-9)

    thr = cfg.near_threshold
    if thr is None and cfg.prior_sd is not None:
        thr = float(np.max(cfg.prior_sd)) - 1e-9 if np.ptp(cfg.prior_sd) > 0 else np.inf
    direct = {p for p in pairs if thr is not None and tau[p] >= thr}
    if not cfg.use_groups:
        direct = set(pairs)
    weight = {p: float(2 * stats.norm.sf(cfg.min_effect / tau[p])) for p in pairs}
    to_group = [p for p in pairs if p not in direct]
    groups = (_group_cover(to_group, k, cfg.group_size, weight, rng)
              if to_group and cfg.group_size > 2 else [])
    if cfg.group_size <= 2:
        direct |= set(to_group)
    cleared: set = set()
    failed_groups: list[Cell] = []
    queue: set = set(direct)
    traj: list[Snapshot] = []

    def snapshot():
        v = _direct_verdicts(data, cfg.alpha, cfg.min_effect, cfg.equivalence)
        for p in pairs:
            if p not in v:
                v[p] = "cleared_by_group" if p in cleared else Verdict.INCONCLUSIVE.value
        traj.append(Snapshot(runner.spent, runner.executions, v, len(data.cells)))

    def affordable(cell) -> bool:
        return budget is None or runner.spent + runner.cost_fn(cell, set(data.cells)) * n <= budget

    def recheck_groups():
        for g in failed_groups:
            open_pairs = [p for p in combinations(sorted(g), 2)
                          if not data.has(frozenset(p)) and p not in cleared]
            if not open_pairs:
                continue
            rem = resid(g) - sum(contrast(p) for p in combinations(sorted(g), 2)
                                 if data.has(frozenset(p)))
            if inside(rem):
                cleared.update(open_pairs)
                queue.difference_update(open_pairs)

    # stage 2: direct tests for high-prior pairs first (by priority), then group probes
    steps = 0
    for g in groups:
        if steps >= cfg.max_steps or not affordable(g):
            break
        runner.run(g)
        steps += 1
        open_pairs = [p for p in combinations(sorted(g), 2) if not data.has(frozenset(p))]
        if inside(resid(g)):
            cleared.update(open_pairs)
        else:
            failed_groups.append(g)
            queue.update(p for p in open_pairs if p not in cleared)
        snapshot()
    # stage 3: prioritised direct tests
    while queue and steps < cfg.max_steps:
        p = max(queue, key=priority)
        queue.discard(p)
        if data.has(frozenset(p)) or p in cleared:
            continue
        if not affordable(frozenset(p)):
            break
        runner.run(frozenset(p))
        steps += 1
        recheck_groups()
        snapshot()
    if not traj:
        snapshot()
    return traj


def score_verdicts(verdicts: dict, truth: set, all_pairs: list) -> dict:
    found = {p for p, v in verdicts.items() if v == Verdict.INTERACTION_SUPPORTED.value}
    tp = len(found & truth)
    fp = len(found - truth)
    fn = len(truth - found)
    p = tp / (tp + fp) if tp + fp else (1.0 if not truth else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    undecided = sum(1 for q in all_pairs if verdicts.get(q, "inconclusive") == "inconclusive")
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "undecided": undecided}


def graph_prior(k: int, components: list[str], comp_graph, tau_near: float = 0.2,
                tau_far: float = 0.06, ignore=("configuration", "input", "evaluator")) -> np.ndarray:
    """Prior SD per fault pair from L2 graph proximity: faults on adjacent components, or
    on co-parents of a common child (both feed the same component), get tau_near."""
    import networkx as nx
    g = comp_graph.copy()
    g.remove_nodes_from([n for n in ignore if n in g])
    ug = g.to_undirected()
    prior = np.full((k, k), tau_far)
    for i in range(k):
        for j in range(k):
            a, b = components[i], components[j]
            if a not in g or b not in g or i == j:
                continue
            near = a == b or ug.has_edge(a, b)
            near |= bool(set(g.successors(a)) & set(g.successors(b)))
            try:
                near |= nx.shortest_path_length(ug, a, b) <= 2 and (
                    nx.has_path(g, a, b) or nx.has_path(g, b, a))
            except nx.NetworkXNoPath:
                pass
            prior[i, j] = tau_near if near else tau_far
    return prior
