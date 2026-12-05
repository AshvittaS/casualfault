"""Verify the LLMs used by the experiments: location, device, VRAM, and one real answer.

Usage: python experiments/verify_models.py            (both models)
       python experiments/verify_models.py --only 0.5B
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_W15 = ROOT / "models" / "Qwen2.5-1.5B-Instruct" / "model.safetensors"
MODELS = {
    "0.5B": "Qwen/Qwen2.5-0.5B-Instruct",  # downloaded to the Hugging Face cache on first use
    "1.5B": str(_W15.parent) if _W15.exists() and _W15.stat().st_size > 3e9
    else "Qwen/Qwen2.5-1.5B-Instruct",
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(MODELS))
    args = ap.parse_args()
    import torch

    from causalfault.interventions.fault_injector import RAG_FAULTS, FaultInjector
    from causalfault.rag.kb import build_kb
    from causalfault.rag.llm import HFLocalLLM, ResponseCache
    from causalfault.rag.pipeline import AppConfig, RAGApplication

    print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}"
          + (f" | GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    kb = build_kb()
    qa = kb.qa[:4]
    for name, mid in MODELS.items():
        if args.only and name != args.only:
            continue
        t0 = time.time()
        llm = HFLocalLLM(mid, ResponseCache(None), batch_size=4)  # no cache: real generation
        p = next(llm.model.parameters())
        n_params = sum(x.numel() for x in llm.model.parameters()) / 1e6
        print(f"\n== Qwen2.5-{name}: {mid}")
        print(f"   parameters: {n_params:.0f}M | device: {p.device} | dtype: {p.dtype} | "
              f"load: {time.time() - t0:.1f}s")
        app = RAGApplication(kb, llm, AppConfig(name, mid))
        t0 = time.time()
        recs = app.run_batch(qa, FaultInjector.from_specs(RAG_FAULTS))
        for q, r in zip(qa, recs):
            print(f"   Q: {q.question}\n      model: {r.answer!r} | gold: {q.answer!r} | score {r.y:.2f}")
        if torch.cuda.is_available():
            print(f"   peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB | "
                  f"4 answers in {time.time() - t0:.1f}s")
        llm.unload() if torch.cuda.is_available() else None
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
