"""Ground the injected faults in real-world RAG defects reported in public issue trackers.

For each defect class, query the GitHub issue search API (public, unauthenticated) in three
widely used open-source RAG frameworks and record the number of matching issues and example
links. Keyword search is a coarse signal: counts are upper bounds that include duplicates and
questions; the example links are for manual validation (see docs/FAULT_TAXONOMY.md).

Usage: python experiments/mine_fault_taxonomy.py  -> data/fault_taxonomy/issues.json
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPOS = ["langchain-ai/langchain", "run-llama/llama_index", "deepset-ai/haystack"]
# defect class -> (fault id in our benchmark, query terms)
CLASSES = {  # title-restricted queries: an issue counts only if its TITLE names the defect
    "retrieval_top_k": ("F1 top-k too small / ignored", 'top_k in:title'),
    "chunking": ("F2 chunk size / overlap", '"chunk_overlap" OR "chunk size" OR "text splitter" in:title'),
    "reranker_order": ("F3 reranker / ordering", 'rerank OR reranker in:title'),
    "context_overflow": ("F4 context-window truncation",
                         '"context length" OR "context window" OR "token limit" in:title'),
    "prompt_template": ("F5 prompt template", '"prompt template" in:title'),
    "output_parsing": ("F6 output parser", '"OutputParserException" OR "output parser" in:title'),
    "lost_in_middle": ("F5b document position", '"LongContextReorder" OR "lost in the middle" OR "LostInTheMiddle" in:title'),
}


def search(repo: str, terms: str) -> dict:
    q = f"repo:{repo} is:issue {terms}"
    url = "https://api.github.com/search/issues?" + urllib.parse.urlencode(
        {"q": q, "per_page": 3, "sort": "comments"})
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "research-script"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read().decode())
            return {"count": d.get("total_count", 0),
                    "examples": [{"title": i["title"], "url": i["html_url"],
                                  "comments": i.get("comments", 0)} for i in d.get("items", [])]}
        except Exception as e:  # rate limit -> wait
            time.sleep(15 * (attempt + 1))
            last = e
    return {"count": None, "error": str(last), "examples": []}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "repos": REPOS,
           "method": "GitHub issue search API; issues (not PRs) whose title matches the query", "classes": {}}
    for cls, (fault, terms) in CLASSES.items():
        row = {"fault": fault, "query": terms, "per_repo": {}}
        for repo in REPOS:
            row["per_repo"][repo] = search(repo, terms)
            time.sleep(7)  # stay under the unauthenticated search rate limit
        row["total"] = sum(v["count"] or 0 for v in row["per_repo"].values())
        out["classes"][cls] = row
        print(f"{cls:<18} {fault:<36} total={row['total']:>5}  " +
              "  ".join(f"{r.split('/')[1]}={v['count']}" for r, v in row["per_repo"].items()),
              flush=True)
    p = Path("data/fault_taxonomy")
    p.mkdir(parents=True, exist_ok=True)
    (p / "issues.json").write_text(json.dumps(out, indent=2))
    print("wrote", p / "issues.json")


if __name__ == "__main__":
    main()
