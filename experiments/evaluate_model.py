"""Evaluate any model with CausalFault from the command line.

Examples
  # any Hugging Face model (id or local folder), runs on your GPU
  python experiments/evaluate_model.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct
  python experiments/evaluate_model.py --backend hf --model D:/models/my-finetune

  # any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, OpenAI, ...)
  python experiments/evaluate_model.py --backend openai --base-url http://localhost:11434/v1 --model llama3.2
  python experiments/evaluate_model.py --backend openai --base-url https://api.openai.com/v1 \
      --model gpt-4o-mini --api-key-env OPENAI_API_KEY

  # no model at all (instant demo)
  python experiments/evaluate_model.py --backend mock

Results: results/evaluations/<model-slug>.json  (API keys are never written).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from causalfault.core.evaluate import evaluate_model
from causalfault.rag.llm import make_llm


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hf", choices=["hf", "openai", "openrouter", "groq", "google", "mock"])
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key-env", default="", help="name of the env var holding the API key")
    ap.add_argument("--api-key-file", default="", help="file holding the API key (first line)")
    ap.add_argument("--n", type=int, default=60, help="number of questions (max 240)")
    ap.add_argument("--design", default="pairwise", choices=["pairwise", "full"])
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--prompt", default="P1", choices=["P1", "P2"])
    ap.add_argument("--theta", type=float, default=0.8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="results/evaluations")
    args = ap.parse_args()
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if not key and args.api_key_file:
        from causalfault.rag.llm import read_api_key
        key = read_api_key("__none__", args.api_key_file)
    llm = make_llm(args.backend, args.model, args.base_url, key, batch_size=args.batch)

    def progress(done, total, msg):
        print(f"  [{done:>2}/{total}] {msg}", flush=True)

    r = evaluate_model(llm, n_questions=args.n, design=args.design, top_k=args.top_k,
                       prompt=args.prompt, theta=args.theta, progress=progress)
    print(f"\nmodel: {r['model']}   healthy quality: {r['healthy_quality']:.3f}   "
          f"({r['n_questions']} questions, {r['cells']} cells, {r['seconds']:.0f}s)")
    print("main effects:", ", ".join(f"{k}={v['effect']:+.2f}" for k, v in r["main_effects"].items()))
    print(f"supported interactions ({len(r['supported'])} of {r['pairs_tested']} pairs, Holm):")
    for p in r["supported"]:
        print(f"  {p['pair'][0]} x {p['pair'][1]}: I={p['I']:+.3f} [{p['ci'][0]:+.3f},{p['ci'][1]:+.3f}]")
    rp = r["repair"]
    print(f"minimal verified repair: {rp['sets']} cost {rp['cost']} (fix-all {rp['fix_all_cost']}), "
          f"{rp['verifications']} verifications")
    print("healthy release decision:", r["release_decision_healthy"]["decision"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", r["model"])[-80:]
    (out / f"{slug}.json").write_text(json.dumps(r, indent=2, default=str))
    print("saved", out / f"{slug}.json")


if __name__ == "__main__":
    main()
