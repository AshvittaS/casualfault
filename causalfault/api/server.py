"""CausalFault web app + API (FastAPI).

    python main.py serve        -> http://127.0.0.1:8000        (website + dashboard)
                                   http://127.0.0.1:8000/docs   (API reference)

Result endpoints are read-only: they serve the raw evidence in results/ and never apply
repairs. The playground runs single questions through the RAG app in-process (mock reader by
default; the real local model if torch/transformers and the weights are available).
"""

from __future__ import annotations

import json
import os
import threading
from itertools import combinations
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from causalfault.evidence.ledger import EvidenceLedger

RESULTS = Path(os.environ.get("CAUSALFAULT_RESULTS", "results"))
ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="CausalFault", version="0.1.0",
              description="Configuration-conditioned causal fault interaction discovery "
                          "for LLM applications.")

EXPERIMENTS = {
    "breakdown": "breakdown/breakdown.json",
    "planner": "planner/planner.json",
    "baselines": "baselines/baselines.json",
    "repair_calibration": "repair_calibration/results.json",
    "oracle": "oracle_validation/judge_agreement.json",
    "oracle_sensitivity": "oracle_validation/sensitivity.json",
    "stochastic": "rag_stochastic/stochastic.json",
    "tool_analysis": "tool/analysis.json",
    "tool_repairs": "tool/repairs.json",
    "hotpot_api": "hotpot_api_analysis.json",
    "hotpot_confirm": "hotpot_confirm.json",
}


def _json(rel: str):
    p = RESULTS / rel
    if not p.exists():
        raise HTTPException(404, f"{rel} not found — run the experiments first")
    return json.loads(p.read_text(encoding="utf-8"))


def _try(rel: str):
    p = RESULTS / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------ results (read-only)
@app.get("/health")
def health():
    return {"ok": True, "results_dir": str(RESULTS.resolve()),
            "has_rag_results": (RESULTS / "rag" / "analysis.json").exists()}


@app.get("/rag/analysis")
def analysis():
    return _json("rag/analysis.json")


@app.get("/rag/interactions")
def interactions(config: str | None = None, verdict: str | None = None):
    rows = _json("rag/analysis.json")["pairs"]
    return [r for r in rows if (config is None or r["config"] == config)
            and (verdict is None or r["verdict"] == verdict)]


@app.get("/rag/evidence")
def evidence():
    return _json("rag/analysis.json")["evidence"]


@app.get("/rag/repairs")
def repairs():
    return _json("rag/repairs.json")


@app.get("/rag/decisions")
def decisions():
    return _json("rag/decisions.json")


@app.get("/rag/graph")
def graph():
    return _json("rag/graph.json")


@app.get("/ledger")
def ledger(label: str | None = None, limit: int = 200):
    led = EvidenceLedger(RESULTS / "rag" / "evidence_ledger.jsonl")
    rows = [e for e in led.entries if label is None or e["label"] == label]
    return {"chain_valid": led.verify_chain(), "counts": led.by_label(), "entries": rows[-limit:]}


BENCHMARKS = {
    "rag": {"label": "Fictional-KB RAG", "dir": "rag",
            "blurb": "Instrumented RAG app over a fictional knowledge base · 240 paired questions · "
                     "configs C1–C4 (Qwen2.5-0.5B/1.5B, top-k, prompt)"},
    "hotpot": {"label": "HotpotQA RAG (real data)", "dir": "hotpot",
               "blurb": "Official HotpotQA dev (distractor) · 300 paired questions · faults grounded in "
                        "LangChain/LlamaIndex/Haystack issues · two model families"},
    "musique": {"label": "MuSiQue RAG (real data, 2–4 hop)", "dir": "musique",
                "blurb": "MuSiQue-Ans dev · 299 paired questions · same issue-grounded faults · "
                         "Qwen2.5-0.5B/1.5B/3B and SmolLM2"},
    "tool": {"label": "Tool-using workflow", "dir": "tool",
             "blurb": "Lookup + calculator tools · 160 paired questions · T1 0.5B vs T2 1.5B"},
}


@app.get("/api/benchmarks")
def benchmarks():
    return [{"id": k, **{x: v[x] for x in ("label", "blurb")}}
            for k, v in BENCHMARKS.items() if (RESULTS / v["dir"] / "analysis.json").exists()]


@app.get("/api/benchmarks/{bench}/{what}")
def benchmark_file(bench: str, what: str):
    if bench not in BENCHMARKS or what not in ("analysis", "repairs", "decisions"):
        raise HTTPException(404, "unknown benchmark or file")
    return _json(f"{BENCHMARKS[bench]['dir']}/{what}.json")


@app.get("/api/experiments/{name}")
def experiment(name: str):
    if name not in EXPERIMENTS:
        raise HTTPException(404, f"unknown experiment {name}; choose from {sorted(EXPERIMENTS)}")
    return _json(EXPERIMENTS[name])


@app.get("/api/summary")
def summary():
    """Headline numbers for the overview page (whatever results exist)."""
    an = _try("rag/analysis.json")
    out: dict = {"available": {k: (RESULTS / v).exists() for k, v in EXPERIMENTS.items()},
                 "rag": None}
    if an:
        sup = [p for p in an["pairs"] if p["verdict"] == "interaction_supported"]
        top = min(sup, key=lambda p: p["I"]) if sup else None
        out["rag"] = {
            "configs": sorted(an["baseline"]),
            "baseline": an["baseline"],
            "n_pairs": len(an["pairs"]),
            "n_supported": len(sup),
            "n_additive": sum(p["verdict"] == "no_interaction" for p in an["pairs"]),
            "n_inconclusive": sum(p["verdict"] == "inconclusive" for p in an["pairs"]),
            "top_interaction": top,
            "n_shifts": sum(s["verdict"] == "interaction_supported" for s in an["shifts"]),
            "n_queries": top["n"] if top else None,
        }
    rep = _try("rag/repairs.json")
    if rep:
        out["repair"] = {c: {"interaction_aware": r.get("interaction_aware", {}).get("verifications"),
                             "exhaustive": r["exhaustive"]["verifications"],
                             "cost": r.get("interaction_aware", r["exhaustive"])["cost"]}
                         for c, r in rep.items()}
    led = RESULTS / "rag" / "evidence_ledger.jsonl"
    if led.exists():
        L = EvidenceLedger(led)
        out["ledger"] = {"chain_valid": L.verify_chain(), "counts": L.by_label()}
    return out


# ------------------------------------------------------------------ playground
_M05 = "Qwen/Qwen2.5-0.5B-Instruct"
_L15 = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
_M15 = str(_L15) if (_L15 / "model.safetensors").exists() else "Qwen/Qwen2.5-1.5B-Instruct"
PLAY_CONFIGS = {
    "C1": {"model": _M05, "top_k": 3, "prompt": "P1", "label": "Qwen2.5-0.5B · top-3 · prompt P1"},
    "C2": {"model": _M05, "top_k": 5, "prompt": "P1", "label": "Qwen2.5-0.5B · top-5 · prompt P1"},
    "C3": {"model": _M15, "top_k": 3, "prompt": "P1", "label": "Qwen2.5-1.5B · top-3 · prompt P1"},
    "C4": {"model": _M05, "top_k": 3, "prompt": "P2", "label": "Qwen2.5-0.5B · top-3 · prompt P2"},
}
_lock = threading.Lock()
_state: dict = {"kb": None, "llms": {}}


def _kb():
    if _state["kb"] is None:
        from causalfault.rag.kb import build_kb
        _state["kb"] = build_kb()
    return _state["kb"]


def _llm(backend: str, model_id: str, base_url: str = "", api_key: str | None = None):
    """mock | hf (any HF id or local folder) | openai (any OpenAI-compatible endpoint)."""
    from causalfault.rag.llm import MockReaderLLM, ResponseCache, make_llm
    if backend == "mock":
        return _state["llms"].setdefault("mock", MockReaderLLM(ResponseCache(None)))
    key = f"{backend}|{base_url}|{model_id}"
    if key not in _state["llms"]:
        try:
            if backend == "hf":  # one local model on the GPU at a time
                for k in [k for k in _state["llms"] if k.startswith("hf|")]:
                    _state["llms"].pop(k).unload()
            cache = (ResponseCache(RESULTS / "rag" / "llm_cache.sqlite")
                     if backend == "hf" and (RESULTS / "rag" / "llm_cache.sqlite").exists()
                     else None)
            _state["llms"][key] = make_llm(backend, model_id, base_url, api_key, cache,
                                           batch_size=2)
        except Exception as e:  # torch / transformers / weights / endpoint missing
            raise HTTPException(503, f"model unavailable ({type(e).__name__}: {e}). Use the mock "
                                     "reader, install the [llm] extra, or check the endpoint.") from e
    return _state["llms"][key]


@app.get("/api/playground/meta")
def playground_meta():
    from causalfault.interventions.fault_injector import RAG_FAULTS
    kb = _kb()
    return {
        "configs": {k: v["label"] for k, v in PLAY_CONFIGS.items()},
        "faults": [{"name": f.name, "component": f.component, "description": f.description,
                    "severity": f.severity} for f in RAG_FAULTS],
        "questions": [{"qid": q.qid, "question": q.question, "attribute": q.attribute}
                      for q in kb.qa],
    }


class RunRequest(BaseModel):
    qid: str = "q0000"
    config: str = "C1"          # retrieval depth + prompt template (and model for "preset")
    faults: list[str] = []
    backend: str = "mock"       # "mock" | "preset" (the config's Qwen model) | "hf" | "openai"
    model: str = ""             # for hf / openai
    base_url: str = ""          # for openai
    api_key: str | None = None  # for openai; never stored or returned


def _run_one(req: RunRequest, faults: list[str]) -> dict:
    from causalfault.interventions.fault_injector import RAG_FAULTS, FaultInjector
    from causalfault.rag.pipeline import AppConfig, RAGApplication
    pc = PLAY_CONFIGS[req.config]
    if req.backend == "preset":
        llm = _llm("hf", pc["model"])
    elif req.backend in ("hf", "openai"):
        if not req.model or (req.backend == "openai" and not req.base_url):
            raise HTTPException(400, "enter a model (and base URL for an OpenAI-compatible endpoint)")
        llm = _llm(req.backend, req.model, req.base_url, req.api_key)
    else:
        llm = _llm("mock", "mock")
    cfg = AppConfig(req.config, llm.model_id, top_k=pc["top_k"], prompt=pc["prompt"])
    kb = _kb()
    qa = next((q for q in kb.qa if q.qid == req.qid), None)
    if qa is None:
        raise HTTPException(404, f"unknown question {req.qid}")
    app_ = RAGApplication(kb, llm, cfg)
    inj = FaultInjector.from_specs(RAG_FAULTS, set(faults))
    docs = app_._retrieve(qa, inj)
    mem = app_._memory(qa, inj)
    ctx = app_._context(docs, inj)
    msgs = app_._prompt(qa, mem, ctx, inj)
    rec = app_.run_batch([qa], inj, cell_tag="playground")[0]
    fired = {f: inj.fires(f, qa.qid) if f in ("retrieval_degradation", "memory_contamination",
                                              "guardrail_false_positive") else f in faults
             for f in faults}
    return {
        "model": llm.model_id, "faults": faults, "fired": fired, "answer": rec.answer, "raw_answer": rec.raw_answer,
        "gold": qa.answer, "score": rec.y, "gold_in_context": rec.gold_in_context,
        "retrieved": [{"doc_id": d, "entity": kb.doc(d).entity,
                       "is_gold": d == qa.gold_doc, "is_sibling": d == qa.sibling_doc}
                      for d in docs],
        "memory": mem, "context": ctx, "context_chars": len(ctx),
        "system_prompt": msgs[0]["content"],
    }


@app.post("/api/playground/run")
def playground_run(req: RunRequest):
    if req.config not in PLAY_CONFIGS:
        raise HTTPException(400, f"config must be one of {sorted(PLAY_CONFIGS)}")
    with _lock:
        healthy = _run_one(req, [])
        faulty = _run_one(req, sorted(req.faults)) if req.faults else None
    known = []
    an = _try("rag/analysis.json")
    if an and len(req.faults) >= 2:
        for a, b in combinations(sorted(req.faults), 2):
            for p in an["pairs"]:
                if p["config"] == req.config and set(p["pair"]) == {a, b}:
                    known.append({"pair": p["pair"], "I": p["I"], "ci": p["ci"],
                                  "verdict": p["verdict"], "n": p["n"]})
    return {"question": next(q.question for q in _kb().qa if q.qid == req.qid),
            "config": req.config, "config_label": PLAY_CONFIGS[req.config]["label"],
            "backend": req.backend, "model": healthy["model"], "healthy": healthy, "faulty": faulty,
            "known_interactions": known}


# ------------------------------------------------------------------ evaluate ANY model
class EvalRequest(BaseModel):
    backend: str = "mock"          # "mock" | "hf" | "openai"
    model: str = ""                # HF id / local folder, or the endpoint's model name
    base_url: str = ""             # OpenAI-compatible endpoint, e.g. http://localhost:11434/v1
    api_key: str | None = None     # kept in memory only, never stored or returned
    n_questions: int = 60
    design: str = "pairwise"       # "pairwise" (22 cells) | "full" (64 cells)
    top_k: int = 3
    prompt: str = "P1"
    theta: float = 0.8


_jobs: dict[str, dict] = {}
_eval_lock = threading.Lock()  # one evaluation at a time (one GPU)


def _slug(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[-80:]


def _run_eval(job_id: str, req: EvalRequest) -> None:
    job = _jobs[job_id]
    try:
        with _eval_lock:
            job.update(status="loading model", progress=0.0)
            from causalfault.core.evaluate import evaluate_model
            from causalfault.rag.llm import make_llm
            llm = make_llm(req.backend, req.model, req.base_url, req.api_key, batch_size=8)

            def prog(done, total, msg):
                job.update(status=msg, progress=done / max(total, 1))
            res = evaluate_model(llm, n_questions=max(10, min(req.n_questions, 240)),
                                 design=req.design, top_k=req.top_k, prompt=req.prompt,
                                 theta=req.theta, progress=prog)
            if hasattr(llm, "unload"):
                llm.unload()
        res["backend"] = req.backend
        job.update(status="done", progress=1.0, result=res)
        try:  # persist (no API key anywhere in the result)
            out = RESULTS / "evaluations"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{_slug(res['model'])}.json").write_text(json.dumps(res, indent=2, default=str))
        except OSError:
            pass  # read-only results mount
    except Exception as e:
        job.update(status="error", error=f"{type(e).__name__}: {e}")


@app.post("/api/evaluate")
def start_evaluation(req: EvalRequest):
    import uuid
    if req.backend not in ("mock", "hf", "openai"):
        raise HTTPException(400, "backend must be mock, hf or openai")
    if req.backend == "hf" and not req.model:
        raise HTTPException(400, "enter a Hugging Face model id or a local folder path")
    if req.backend == "openai" and not (req.model and req.base_url):
        raise HTTPException(400, "enter the endpoint base URL and the model name")
    job_id = uuid.uuid4().hex[:12]
    label = req.model or "mock-reader"
    _jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0.0, "model": label,
                     "backend": req.backend, "queued_behind": _eval_lock.locked()}
    threading.Thread(target=_run_eval, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/evaluate/{job_id}")
def evaluation_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "unknown job")
    return _jobs[job_id]


@app.get("/api/evaluations")
def evaluations():
    d = RESULTS / "evaluations"
    rows = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows.append({"file": p.name, "model": r["model"], "backend": r.get("backend"),
                     "healthy_quality": r["healthy_quality"], "n_questions": r["n_questions"],
                     "supported": [{"pair": s["pair"], "I": s["I"]} for s in r["supported"]],
                     "repair_cost": r["repair"]["cost"], "seconds": r["seconds"]})
    return rows


@app.get("/api/evaluations/{file}")
def evaluation_detail(file: str):
    if "/" in file or "\\" in file or not file.endswith(".json"):
        raise HTTPException(400, "bad file name")
    return _json(f"evaluations/{file}")


# ------------------------------------------------------------------ open dataset release
RELEASE = Path(os.environ.get("CAUSALFAULT_RELEASE", ROOT / "release" / "causalfault-bench"))


@app.get("/api/dataset")
def dataset():
    if not (RELEASE / "SHA256SUMS.json").exists():
        raise HTTPException(404, "dataset not built yet: python experiments/build_dataset.py")
    sums = json.loads((RELEASE / "SHA256SUMS.json").read_text())
    files = [{"path": k, "sha256": v, "bytes": (RELEASE / k).stat().st_size} for k, v in sums.items()]
    subsets = {}
    for f in files:
        if f["path"].startswith("outcomes/"):
            with open(RELEASE / f["path"], encoding="utf-8") as fh:
                subsets[f["path"][9:-6]] = sum(1 for _ in fh)
    return {"files": files, "subsets": subsets, "license": "CC BY-SA 4.0",
            "total_rows": sum(subsets.values())}


if RELEASE.exists():
    app.mount("/dataset-files", StaticFiles(directory=RELEASE), name="dataset")


# ------------------------------------------------------------------ website (last: catch-all)
if STATIC.exists():
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="site")
