"""LLM backends.

* HFLocalLLM   — small instruct model on local GPU (fits 4 GB VRAM in fp16 up to ~1.5B).
* MockReaderLLM — deterministic rule-based reader for CPU-only tests.

All backends go through a persistent response cache keyed on
(model_id, sampling params, prompt). Identical prompts across fault cells (e.g. a
post-processor fault does not change the LLM input) are therefore executed once,
which is what makes full 2^k factorial designs affordable.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GenParams:
    max_new_tokens: int = 24
    temperature: float = 0.0
    seed: int = 0

    def key(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)


class ResponseCache:
    def __init__(self, path: str | Path | None):
        self.path = str(path) if path else ":memory:"
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self.hits = self.misses = 0

    @staticmethod
    def make_key(model_id: str, params: GenParams, messages: list[dict]) -> str:
        raw = json.dumps([model_id, params.key(), messages], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, k: str) -> str | None:
        with self._lock:
            row = self.conn.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def put_many(self, items: list[tuple[str, str]]) -> None:
        with self._lock:
            self.conn.executemany("INSERT OR REPLACE INTO cache VALUES (?,?)", items)
            self.conn.commit()


class LLMBackend:
    model_id: str = "base"

    def __init__(self, cache: ResponseCache | None = None):
        self.cache = cache or ResponseCache(None)
        self.calls = 0  # real (uncached) generations

    def _generate(self, batch: list[list[dict]], params: GenParams) -> list[str]:
        raise NotImplementedError

    def generate(self, batch: list[list[dict]], params: GenParams) -> list[str]:
        keys = [ResponseCache.make_key(self.model_id, params, m) for m in batch]
        out: list[str | None] = [self.cache.get(k) for k in keys]
        todo = [i for i, o in enumerate(out) if o is None]
        # dedupe identical prompts inside the batch
        uniq: dict[str, int] = {}
        for i in todo:
            uniq.setdefault(keys[i], i)
        if uniq:
            idxs = list(uniq.values())
            got: dict[str, str] = {}
            step = 32  # persist every 32 generations: a hung/killed run loses almost nothing
            for s in range(0, len(idxs), step):
                part = idxs[s:s + step]
                gens = self._generate([batch[i] for i in part], params)
                self.calls += len(part)
                self.cache.put_many([(keys[i], g) for i, g in zip(part, gens)])
                got.update({keys[i]: g for i, g in zip(part, gens)})
            for i in todo:
                out[i] = got[keys[i]]
        self.cache.hits += len(batch) - len(todo)
        self.cache.misses += len(uniq)
        return [o or "" for o in out]


def _disable_broken_torchaudio() -> None:
    """transformers imports torchaudio whenever it is installed; a torchaudio build that does
    not match the installed torch (e.g. 2.11 vs 2.14) crashes model loading. Text models do
    not need audio, so tell transformers it is unavailable when it fails to import."""
    try:
        import torchaudio  # noqa: F401
    except Exception:
        import transformers.utils as tu
        import transformers.utils.import_utils as iu
        iu.is_torchaudio_available = lambda: False
        tu.is_torchaudio_available = lambda: False


class HFLocalLLM(LLMBackend):
    def __init__(self, model_id: str, cache: ResponseCache | None = None, batch_size: int = 16,
                 device: str | None = None, dtype: str = "float16", quantize: str = ""):
        super().__init__(cache)
        import torch
        _disable_broken_torchaudio()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            # On Windows the driver silently spills to shared system RAM instead of raising
            # OOM, which makes generation crawl. Cap VRAM so overflow raises and the batch
            # size is halved instead (4 GB laptop GPUs).
            torch.cuda.set_per_process_memory_fraction(0.88)
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        torch_dtype = getattr(torch, dtype) if self.device == "cuda" else torch.float32
        if quantize in ("8bit", "4bit") and self.device == "cuda":
            from transformers import BitsAndBytesConfig
            q = (BitsAndBytesConfig(load_in_8bit=True) if quantize == "8bit" else
                 BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                    bnb_4bit_quant_type="nf4"))
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=q, device_map={"": 0}, dtype=torch_dtype).eval()
            self.model_id = f"{model_id}@{quantize}"  # quantised outputs are cached separately
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype)
            self.model.to(self.device).eval()
        self.batch_size = batch_size

    def _render(self, messages: list[dict]) -> str:
        """Chat template when the model has one; plain-text fallback for base models."""
        if getattr(self.tok, "chat_template", None):
            try:
                return self.tok.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True)
            except Exception:
                pass
        parts = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
        return "\n\n".join(parts) + "\n\nAssistant (short answer):"

    def _generate(self, batch: list[list[dict]], params: GenParams) -> list[str]:
        torch = self.torch
        texts = [self._render(m) for m in batch]
        order = sorted(range(len(texts)), key=lambda t: len(texts[t]))  # less padding
        texts = [texts[t] for t in order]
        outs: list[str] = []
        bs = self.batch_size
        i = 0
        while i < len(texts):
            chunk = texts[i:i + bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True).to(self.device)
            kw = dict(max_new_tokens=params.max_new_tokens, pad_token_id=self.tok.pad_token_id)
            if params.temperature > 0:
                torch.manual_seed(params.seed)
                kw.update(do_sample=True, temperature=params.temperature, top_p=1.0)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            try:
                with torch.inference_mode():
                    gen = self.model.generate(**enc, **kw)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue
            new = gen[:, enc["input_ids"].shape[1]:]
            outs.extend(self.tok.batch_decode(new, skip_special_tokens=True))
            i += len(chunk)
        result = [""] * len(outs)
        for pos, t in enumerate(order):
            result[t] = outs[pos].strip()
        return result

    def unload(self) -> None:
        import gc
        del self.model
        gc.collect()  # quantised (bitsandbytes) weights are only released after collection
        self.torch.cuda.empty_cache()


class LazyHFLLM(LLMBackend):
    """HFLocalLLM that loads the model only when an uncached generation is actually needed,
    so fully cached replays (re-analysis, repair on recorded cells) never touch the GPU."""

    def __init__(self, model_id: str, cache: ResponseCache | None = None, batch_size: int = 16,
                 quantize: str = ""):
        super().__init__(cache)
        self._args = (model_id, batch_size, quantize)
        self.model_id = f"{model_id}@{quantize}" if quantize in ("8bit", "4bit") else model_id
        self._inner: HFLocalLLM | None = None

    def _generate(self, batch, params):
        if self._inner is None:
            m, bs, q = self._args
            self._inner = HFLocalLLM(m, self.cache, batch_size=bs, quantize=q)
        return self._inner._generate(batch, params)

    def unload(self) -> None:
        if self._inner is not None:
            self._inner.unload()
            self._inner = None


_ATTR_PATTERNS = {
    "founded": r"established in the year (\d{4})",
    "founded_by": r"started by ([A-Z]\w+ [A-Z]\w+)",
    "headquartered": r"headquarters are located in the city of (\w+)",
    "employ": r"employs ([\d,]+) people",
    "making": r"best known for making ([a-z ]+?)\.",
    "chief": r"chief executive is ([A-Z]\w+ [A-Z]\w+)",
}


class OpenAICompatLLM(LLMBackend):
    """Any OpenAI-compatible chat endpoint: Ollama (http://localhost:11434/v1), vLLM, LM Studio,
    llama.cpp server, OpenAI, Together, ... Uses only the standard library.

    The API key is held in memory only; it is never written to the cache key, logs or results.
    """

    def __init__(self, model: str, base_url: str, api_key: str | None = None,
                 cache: ResponseCache | None = None, workers: int = 4, timeout: float = 120,
                 extra: dict | None = None, min_tokens: int = 0, max_retries: int = 12):
        super().__init__(cache)
        self.model_id = f"openai-compat:{base_url.rstrip('/')}/{model}"
        self.model, self.base_url = model, base_url.rstrip("/")
        self._key = api_key
        self.workers, self.timeout = workers, timeout
        self.extra = extra or {}          # e.g. {"reasoning_effort": "low"} for reasoning models
        self.min_tokens = min_tokens      # reasoning models need room to think before answering
        self.max_retries = max_retries

    def _one(self, messages: list[dict], params: GenParams) -> str:
        import urllib.error
        import urllib.request
        body = {"model": self.model, "messages": messages,
                "max_tokens": max(params.max_new_tokens, self.min_tokens),
                "temperature": params.temperature, **self.extra}
        if params.temperature > 0:
            body["seed"] = params.seed
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              # some gateways (Cloudflare) reject urllib's default UA
                                              "User-Agent": "causalfault/0.2",
                                              **({"Authorization": f"Bearer {self._key}"}
                                                 if self._key else {})})
        import time as _t
        last = None
        unavailable = 0  # consecutive 503s: provider overloaded -> fail fast, retry in a later run
        for attempt in range(self.max_retries):
            wait = min(60.0, 2.0 ** min(attempt, 6))
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode())
                return (data["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as e:
                last = e
                if e.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"endpoint returned HTTP {e.code}: "
                                       f"{e.read().decode(errors='replace')[:300]}") from e
                if e.code == 503:
                    unavailable += 1
                    if unavailable >= 4:
                        raise RuntimeError(f"service unavailable (provider overloaded): {e}") from e
                ra = e.headers.get("retry-after") if e.headers else None
                try:  # honour the server's per-minute token / request window
                    wait = max(wait, float(ra) + 0.5) if ra else wait
                except ValueError:
                    pass
                body_txt = e.read().decode(errors="replace")
                if e.code == 429 and ("per day" in body_txt.lower() or "rpd" in body_txt.lower()):
                    raise RuntimeError(f"daily request quota exhausted: {body_txt[:200]}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                last = e
            _t.sleep(wait)
        raise RuntimeError(f"endpoint unreachable after retries: {last}")

    def _generate(self, batch: list[list[dict]], params: GenParams) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda m: self._one(m, params), batch))


OPENROUTER_URL = "https://openrouter.ai/api/v1"
GROQ_URL = "https://api.groq.com/openai/v1"
GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
# per-model request options for reasoning models (they must think before they answer)
MODEL_OPTIONS = {
    "openai/gpt-oss-120b": {"extra": {"reasoning_effort": "low"}, "min_tokens": 400},
    "openai/gpt-oss-20b": {"extra": {"reasoning_effort": "low"}, "min_tokens": 400},
}


def read_api_key(env_var: str = "OPENROUTER_API_KEY", key_file: str | None = None) -> str | None:
    """API key from an environment variable or a local key file (first non-empty line).
    The default file is .secrets/openrouter.key in the project root (gitignored)."""
    import os
    if os.environ.get(env_var):
        return os.environ[env_var].strip()
    path = Path(key_file) if key_file else Path(__file__).resolve().parents[2] / ".secrets" / "openrouter.key"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                return line.strip()
    return None


def make_llm(backend: str, model: str = "", base_url: str = "", api_key: str | None = None,
             cache: ResponseCache | None = None, batch_size: int = 8) -> LLMBackend:
    """Factory for any model the user wants to evaluate.

    backend = "mock"  -> deterministic rule-based reader (no model)
              "hf"    -> any Hugging Face model id or local folder (runs locally, GPU if present)
              "openai"-> any OpenAI-compatible endpoint (base_url + model [+ api_key])
    """
    if backend == "mock":
        return MockReaderLLM(cache)
    if backend == "hf":
        if not model:
            raise ValueError("hf backend needs a model id or local path")
        return HFLocalLLM(model, cache, batch_size=batch_size)
    if backend == "groq":
        key = api_key or read_api_key("GROQ_API_KEY", str(Path(__file__).resolve().parents[2]
                                                          / ".secrets" / "groq.key"))
        if not key:
            raise ValueError("no Groq key: put it in .secrets/groq.key or set GROQ_API_KEY")
        opts = MODEL_OPTIONS.get(model, {})
        return OpenAICompatLLM(model, base_url or GROQ_URL, key, cache, workers=2, **opts)
    if backend == "google":
        key = api_key or read_api_key("GOOGLE_API_KEY", str(Path(__file__).resolve().parents[2]
                                                            / ".secrets" / "google.key"))
        if not key:
            raise ValueError("no Google AI Studio key: put it in .secrets/google.key")
        return OpenAICompatLLM(model, base_url or GOOGLE_URL, key, cache, workers=2,
                               **MODEL_OPTIONS.get(model, {}))
    if backend == "openrouter":
        key = api_key or read_api_key()
        if not key:
            raise ValueError("no OpenRouter key: put it in .secrets/openrouter.key or set OPENROUTER_API_KEY")
        return OpenAICompatLLM(model, base_url or OPENROUTER_URL, key, cache, workers=2)
    if backend == "openai":
        if not (model and base_url):
            raise ValueError("openai backend needs base_url and model")
        return OpenAICompatLLM(model, base_url, api_key, cache)
    raise ValueError(f"unknown backend {backend!r}; use mock | hf | openai | openrouter | groq | google")


class MockReaderLLM(LLMBackend):
    """Rule-based reader: first passage mentioning the entity that states the attribute.

    It follows a 'trust memory' instruction if one is present, which gives the
    benchmark a known mechanistic interaction for CPU-only tests.
    """

    model_id = "mock-reader"

    def _generate(self, batch: list[list[dict]], params: GenParams) -> list[str]:
        return [self._answer(m) for m in batch]

    def _answer(self, messages: list[dict]) -> str:
        text = "\n".join(m["content"] for m in messages)
        q = re.search(r"Question: (.*)", text)
        question = q.group(1) if q else ""
        ent = re.search(r"(?:was|founded|of|does|for|is) ([A-Z]\w+ [A-Z]\w+)", question)
        entity = ent.group(1) if ent else ""
        if "founded?" in question:
            key = "founded"
        elif "Who founded" in question:
            key = "founded_by"
        else:
            key = next((k for k in ("headquartered", "employ", "making", "chief")
                        if k in question), "founded")
        pat = _ATTR_PATTERNS[key]
        if "trust the memory note" in text:
            m = re.search(r"Memory note: .*?: (.+)", text)
            if m:
                return m.group(1).strip()
        passages = re.findall(r"\[\d+\] (.*)", text)
        for p in passages:
            if entity and entity in p:
                m = re.search(pat, p)
                if m:
                    return m.group(1)
        for p in passages:  # fall back to any matching passage (sibling confusion)
            m = re.search(pat, p)
            if m:
                return m.group(1)
        return "unknown"
