"""CausalFault command line.

    python main.py test                 # pytest suite
    python main.py verify               # check the LLMs: location, GPU, VRAM, sample answers
    python main.py synthetic            # seed benchmark (20 seeds)
    python main.py breakdown            # estimator breakdown sweeps
    python main.py rag [--mock]         # real RAG experiment (GPU) or mock reader (CPU)
    python main.py tool                 # tool-using workflow (T1 0.5B, T2 1.5B)
    python main.py stochastic           # RQ4 with sampled decoding on the real LLM
    python main.py planner              # adaptive planning benchmark
    python main.py baselines            # Shapley / LOO / locating-array comparison
    python main.py oracle               # oracle validation (LLM judge + human sheet) + sensitivity
    python main.py repair               # synthetic RQ3/RQ4
    python main.py report               # regenerate results/REPORT.md
    python main.py evaluate --backend hf --model <id>   # evaluate ANY model (see --help)
    python main.py serve                # website + API: http://127.0.0.1:8000
    python main.py all [--mock]         # everything, in order
"""

from __future__ import annotations

import subprocess
import sys

PY = sys.executable
STEPS = {
    "test": [PY, "-m", "pytest", "-q"],
    "verify": [PY, "experiments/verify_models.py"],
    "synthetic": [PY, "experiments/run_synthetic_benchmark.py", "--seeds", "20"],
    "breakdown": [PY, "experiments/run_breakdown.py", "--seeds", "20"],
    "rag": [PY, "experiments/run_rag_experiment.py", "--configs", "C1", "C2", "C4", "C3"],
    "tool": [PY, "experiments/run_tool_experiment.py", "--configs", "T1", "T2"],
    "stochastic": [PY, "experiments/run_rag_stochastic.py"],
    "planner": [PY, "experiments/run_planner_benchmark.py", "--seeds", "20"],
    "baselines": [PY, "experiments/run_baselines.py", "--seeds", "20"],
    "oracle": [PY, "experiments/validate_oracle.py", "--n", "200"],
    "oracle_sensitivity": [PY, "experiments/oracle_sensitivity.py"],
    "repair": [PY, "experiments/run_repair_calibration.py", "--seeds", "50"],
    "report": [PY, "experiments/make_report.py"],
    "evaluate": [PY, "experiments/evaluate_model.py"],
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in [*STEPS, "all", "serve"]:
        print(__doc__)
        return 1
    cmd = sys.argv[1]
    mock = "--mock" in sys.argv
    if cmd == "serve":
        import uvicorn
        import os
        host = os.environ.get("CAUSALFAULT_HOST", "127.0.0.1")
        print(f"CausalFault website: http://{'localhost' if host == '0.0.0.0' else host}:8000"
              "   (API reference: /docs)", flush=True)
        uvicorn.run("causalfault.api.server:app",
                    host=os.environ.get("CAUSALFAULT_HOST", "127.0.0.1"), port=8000)
        return 0
    todo = [s for s in STEPS if s != "evaluate"] if cmd == "all" else [cmd]
    extra = [a for a in sys.argv[2:] if a != "--mock"] if cmd != "all" else []
    for step in todo:
        args = list(STEPS[step]) + extra
        if step == "rag" and mock:
            args = [PY, "experiments/run_rag_experiment.py", "--backend", "mock",
                    "--configs", "C1", "C2", "C4", "--out", "results/rag_mock"]
        print(f"\n>>> {' '.join(args[1:])}", flush=True)
        rc = subprocess.call(args)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
