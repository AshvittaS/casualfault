"""Tests for the robustness/infrastructure added for the real-data and API studies."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_supervisor_restarts_a_hung_process(tmp_path):
    """A child that never makes progress must be killed and restarted (max-restarts honoured)."""
    log = tmp_path / "sup.log"
    watch = tmp_path / "progress.txt"
    child = [sys.executable, "-c", "import time; time.sleep(60)"]
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "supervise.py"), "--watch",
                        str(watch), "--log", str(log), "--stall-min", "0.02", "--poll", "0.3",
                        "--max-restarts", "1", "--", *child], capture_output=True, text=True,
                       timeout=60)
    text = log.read_text()
    assert text.count("STALL") == 2 and "attempt 1" in text
    assert "giving up" in r.stdout


def test_supervisor_finishes_ok(tmp_path):
    log = tmp_path / "sup.log"
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "supervise.py"), "--watch",
                        str(tmp_path / "w"), "--log", str(log), "--poll", "0.2", "--",
                        sys.executable, "-c", "print('hi')"], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0 and "finished OK" in log.read_text()


def test_lazy_hf_llm_never_loads_when_cached():
    from causalfault.rag.llm import GenParams, LazyHFLLM, ResponseCache
    llm = LazyHFLLM("some/model-that-does-not-exist", ResponseCache(None), quantize="4bit")
    assert llm.model_id == "some/model-that-does-not-exist@4bit"
    msgs = [[{"role": "user", "content": "q"}]]
    key = ResponseCache.make_key(llm.model_id, GenParams(), msgs[0])
    llm.cache.put_many([(key, "cached answer")])
    assert llm.generate(msgs, GenParams()) == ["cached answer"]
    assert llm._inner is None          # the (non-existent) model was never loaded


def test_provider_backends_configuration():
    from causalfault.rag.llm import GOOGLE_URL, GROQ_URL, OpenAICompatLLM, make_llm
    g = make_llm("groq", "openai/gpt-oss-120b", api_key="dummy")
    assert isinstance(g, OpenAICompatLLM) and g.base_url == GROQ_URL
    assert g.extra == {"reasoning_effort": "low"} and g.min_tokens >= 400
    q = make_llm("groq", "qwen/qwen3.8-27b", api_key="dummy")
    assert q.extra == {} and q.min_tokens == 0
    m = make_llm("google", "gemini-3.5-flash-lite", api_key="dummy")
    assert m.base_url == GOOGLE_URL and "dummy" not in m.model_id
    with pytest.raises(ValueError):
        make_llm("nonexistent-provider", "x")


def test_rate_limit_retry_after_then_success():
    from causalfault.rag.llm import GenParams, OpenAICompatLLM
    calls = {"n": 0}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            calls["n"] += 1
            if calls["n"] == 1:  # first: per-minute rate limit with retry-after
                body = b'{"error":{"message":"rate limit tokens per minute"}}'
                self.send_response(429)
                self.send_header("retry-after", "0")
            else:
                body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = OpenAICompatLLM("m", f"http://127.0.0.1:{srv.server_port}/v1", "k", workers=1)
        assert llm.generate([[{"role": "user", "content": "x"}]], GenParams()) == ["ok"]
        assert calls["n"] == 2
    finally:
        srv.shutdown()


def test_daily_quota_stops_cleanly():
    from causalfault.rag.llm import GenParams, OpenAICompatLLM

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"error":{"message":"Rate limit reached on tokens per day (TPD)"}}'
            self.send_response(429)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = OpenAICompatLLM("m", f"http://127.0.0.1:{srv.server_port}/v1", "k", workers=1)
        with pytest.raises(RuntimeError, match="daily"):
            llm.generate([[{"role": "user", "content": "x"}]], GenParams())
    finally:
        srv.shutdown()


def test_musique_loader_aliases_and_hops(tmp_path):
    from causalfault.rag.hotpot import load_musique
    rows = []
    for k in range(4):
        rows.append({"id": f"m{k}", "question": f"Q{k}?", "answer": "Paris",
                     "answer_aliases": ["City of Light"], "answerable": True,
                     "question_decomposition": [{}] * (2 + k % 2),
                     "paragraphs": [{"idx": 0, "title": "T", "paragraph_text": "Paris text",
                                     "is_supporting": True},
                                    {"idx": 1, "title": "U", "paragraph_text": "other",
                                     "is_supporting": False}]})
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    items = load_musique(4, path=p)
    assert len(items) == 4 and items[0].aliases == ("City of Light",)
    assert {i.qtype for i in items} == {"2hop", "3hop"} and items[0].gold_titles == ("T",)
