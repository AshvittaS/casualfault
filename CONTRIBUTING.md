# Contributing / Conventions

## Code
- Python 3.11+, type hints everywhere, `ruff` for lint/format.
- Pure, seedable functions in `causal_engine/` and `repair/`. No hidden global RNG; pass `np.random.Generator` or `seed`.
- Every estimator returns a dataclass carrying point estimate, SE, CI, n and verdict. Never a bare float.
- New modules come with tests in `tests/`. `pytest -q` must pass before merging.

## Experiments
- Every experiment run writes a JSONL record with: git commit, config hash, model id/provider, sampling params, seed, design matrix, raw per-query scores.
- Never overwrite raw results; derived tables are regenerated from raw JSONL.
- Report ≥ 5 seeds with CIs. State α and the multiple-comparison correction used.
- Randomise the run order across fault cells. Don't run all `(1,1)` cells last.

## Claims
- Words such as "causes", "root cause" or "interaction" in reports or docs need an intervention experiment behind them. Otherwise write "correlated with" or "hypothesised".
- Log design choices in `docs/DECISIONS.md`.

## Branching
- `main` stays green. Feature branches: `phaseN/<short-name>`. Small PRs.
