"""Synthetic structural causal model with planted, configuration-dependent fault interactions.

    Y*(F, c) = b0(c) + sum_i b_i(c) F_i + sum_{i<j} b_ij(c) F_i F_j + q_effect + eps
    Y        = clip(Y*, 0, 1)                         (outcome="continuous")
             = 1[Y* > 0.5], then judge flips w.p. r  (outcome="binary")

Ground truth is exact on the unclipped scale. Near the bounds, clipping creates
apparent interactions that are NOT in the ground truth (ceiling/floor artefacts) —
the breakdown experiment measures exactly that.

Faults are attached to components of a linear pipeline; `locality` controls whether
planted interactions are between nearby components (used to test graph-informed planning).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

Pair = tuple[int, int]


@dataclass
class ConfigParams:
    b0: float
    main: np.ndarray                      # shape (k,), usually <= 0
    pair: dict[Pair, float] = field(default_factory=dict)  # planted interactions only
    triple: dict[tuple[int, int, int], float] = field(default_factory=dict)  # 3-way terms


@dataclass
class SyntheticSCM:
    n_faults: int
    configs: dict[str, ConfigParams]
    noise_sd: float = 0.05
    query_sd: float = 0.05                # per-query difficulty shared across cells (pairing helps)
    fault_names: list[str] | None = None
    outcome: str = "continuous"           # or "binary"
    judge_flip: float = 0.0               # binary outcome: oracle label-flip rate
    positions: np.ndarray | None = None   # component position of each fault in the pipeline

    def true_interaction(self, i: int, j: int, config: str) -> float:
        a, b = sorted((i, j))
        return self.configs[config].pair.get((a, b), 0.0)

    def quality_mean(self, faults: np.ndarray | list[int], config: str) -> float:
        f = np.asarray(faults, dtype=float)
        p = self.configs[config]
        mu = p.b0 + float(p.main @ f)
        for (a, b), beta in p.pair.items():
            mu += beta * f[a] * f[b]
        for (a, b, c), beta in p.triple.items():
            mu += beta * f[a] * f[b] * f[c]
        return mu

    def sample(self, faults, config: str, n: int, rng: np.random.Generator,
               query_effects: np.ndarray | None = None) -> np.ndarray:
        mu = self.quality_mean(faults, config)
        q = query_effects if query_effects is not None else rng.normal(0, self.query_sd, n)
        y = mu + q + rng.normal(0, self.noise_sd, n)
        if self.outcome == "binary":
            y = (y > 0.5).astype(float)
            if self.judge_flip > 0:
                flip = rng.random(n) < self.judge_flip
                y = np.where(flip, 1 - y, y)
            return y
        if self.outcome == "unbounded":
            return y
        return np.clip(y, 0.0, 1.0)

    def expected_outcome(self, faults, config: str) -> float:
        """Exact E[Y] on the OUTCOME scale (after clipping / binarisation / judge flips)."""
        from scipy.stats import norm
        m = self.quality_mean(faults, config)
        s = float(np.hypot(self.query_sd, self.noise_sd))
        if self.outcome == "unbounded":
            return m
        if self.outcome == "binary":
            p = float(norm.sf((0.5 - m) / s))
            return p * (1 - self.judge_flip) + (1 - p) * self.judge_flip
        a, b = (0 - m) / s, (1 - m) / s  # E[clip(X,0,1)], X ~ N(m, s^2)
        inner = m * (norm.cdf(b) - norm.cdf(a)) + s * (norm.pdf(a) - norm.pdf(b))
        return float(inner + norm.sf(b))

    def true_outcome_interaction(self, i: int, j: int, config: str) -> float:
        def e(fs):
            v = np.zeros(self.n_faults)
            v[list(fs)] = 1
            return self.expected_outcome(v, config)
        return e({i, j}) - e({i}) - e({j}) + e(set())

    def replay_oracle(self, config: str, n: int, seed: int = 0):
        """Deterministic cell -> y over a fixed query set (re-running a cell replays it)."""
        q = np.random.default_rng(seed).normal(0, self.query_sd, n)

        def f(cell) -> np.ndarray:
            vec = np.zeros(self.n_faults, dtype=int)
            for i in cell:
                vec[i] = 1
            key = f"{seed}|{config}|{sorted(cell)}".encode()
            s = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
            return self.sample(vec, config, n, np.random.default_rng(s), query_effects=q)
        return f


DEFAULT_FAULTS = [
    "retrieval_degradation",
    "context_truncation",
    "prompt_conflict",
    "tool_corruption",
    "memory_contamination",
    "postprocessor_transform",
]


def make_benchmark(
    n_faults: int = 6,
    n_interactions: int = 3,
    configs: tuple[str, ...] = ("C1", "C2"),
    seed: int = 0,
    interaction_range: tuple[float, float] = (0.2, 0.4),
    main_range: tuple[float, float] = (0.05, 0.15),
    b0: float = 0.85,
    noise_sd: float = 0.05,
    query_sd: float = 0.05,
    outcome: str = "continuous",
    judge_flip: float = 0.0,
    locality: float | None = None,
    positive_fraction: float = 0.0,
    n_triples: int = 0,
    triple_range: tuple[float, float] = (0.1, 0.25),
) -> SyntheticSCM:
    """Random sparse benchmark. Each planted pair has a config-dependent strength;
    in roughly half of the pairs the interaction disappears in the last configuration
    (to exercise dI detection).

    locality: if set, each planted pair is drawn from adjacent pipeline components with
    this probability (else from non-adjacent ones). None = uniform over all pairs.
    positive_fraction: share of planted interactions that are sub-additive (masking, I > 0).
    """
    rng = np.random.default_rng(seed)
    all_pairs = list(combinations(range(n_faults), 2))
    positions = np.arange(n_faults)
    if locality is None:
        chosen = [all_pairs[k] for k in rng.choice(len(all_pairs), n_interactions, replace=False)]
    else:
        near = [p for p in all_pairs if abs(p[0] - p[1]) == 1]
        far = [p for p in all_pairs if abs(p[0] - p[1]) > 1]
        chosen = []
        while len(chosen) < n_interactions:
            pool = near if rng.random() < locality else far
            cand = [p for p in pool if p not in chosen] or [p for p in all_pairs if p not in chosen]
            chosen.append(cand[rng.integers(len(cand))])
    main = -rng.uniform(*main_range, n_faults)  # individually tolerable

    params: dict[str, ConfigParams] = {}
    # only consume RNG draws when needed, so default benchmarks match the seed-0 baseline
    signs = ([(+1 if rng.random() < positive_fraction else -1) for _ in chosen]
             if positive_fraction > 0 else [-1] * len(chosen))
    for ci, c in enumerate(configs):
        pair: dict[Pair, float] = {}
        for idx, pr in enumerate(chosen):
            strength = signs[idx] * rng.uniform(*interaction_range)
            vanishes_here = (idx % 2 == 1) and ci == len(configs) - 1
            if not vanishes_here:
                pair[pr] = strength
        params[c] = ConfigParams(b0=b0, main=main.copy(), pair=pair)
    if n_triples:  # drawn after everything else so default benchmarks are unchanged
        trng = np.random.default_rng(seed + 10_000)
        trips = list(combinations(range(n_faults), 3))
        chosen3 = [trips[t] for t in trng.choice(len(trips), n_triples, replace=False)]
        vals = {t: float(trng.choice([-1, 1]) * trng.uniform(*triple_range)) for t in chosen3}
        for c in params.values():
            c.triple = dict(vals)

    names = (DEFAULT_FAULTS + [f"fault_{i}" for i in range(len(DEFAULT_FAULTS), n_faults)])[:n_faults]
    return SyntheticSCM(n_faults=n_faults, configs=params, fault_names=names,
                        noise_sd=noise_sd, query_sd=query_sd, outcome=outcome,
                        judge_flip=judge_flip, positions=positions)


def chain_prior(k: int, tau_near: float = 0.2, tau_far: float = 0.06) -> np.ndarray:
    """Graph prior for a linear pipeline: adjacent components get the wide prior."""
    pr = np.full((k, k), tau_far)
    for i in range(k - 1):
        pr[i, i + 1] = pr[i + 1, i] = tau_near
    return pr
