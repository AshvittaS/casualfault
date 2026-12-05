"""Build a manual-coding sheet: ~30 GitHub issues per fault class (validates FAULT_TAXONOMY.md).

For each defect class, takes the title-matched issues (same queries as mine_fault_taxonomy.py)
from LangChain, LlamaIndex and Haystack, most-commented first, ~10 per repository, and writes
data/fault_taxonomy/coding_sheet.csv with empty columns for the human coder:

  code        one of: bug | misconfiguration | question | feature_request | other
  relevant    1 if the issue is really about this fault class, else 0
  notes       free text

Then: python experiments/score_issue_coding.py

Usage: python experiments/build_issue_coding_sheet.py --per-repo 10
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_fault_taxonomy import CLASSES, REPOS  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "fault_taxonomy" / "coding_sheet.csv"


def search(repo: str, terms: str, n: int) -> list[dict]:
    q = f"repo:{repo} is:issue {terms}"
    url = "https://api.github.com/search/issues?" + urllib.parse.urlencode(
        {"q": q, "per_page": n, "sort": "comments"})
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "research-script"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode()).get("items", [])
        except Exception:
            time.sleep(20 * (attempt + 1))
    return []


def excerpt(body: str | None, n: int = 300) -> str:
    t = re.sub(r"```.*?```", " [code] ", body or "", flags=re.S)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:n] + ("…" if len(t) > n else "")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-repo", type=int, default=10)
    a = ap.parse_args()
    rows, seen = [], set()
    for cls, (fault, terms) in CLASSES.items():
        k = 0
        for repo in REPOS:
            for it in search(repo, terms, a.per_repo):
                if it["html_url"] in seen:
                    continue
                seen.add(it["html_url"])
                rows.append({"id": len(rows), "fault_class": cls, "fault": fault,
                             "repo": repo.split("/")[1], "number": it["number"],
                             "title": it["title"], "url": it["html_url"],
                             "state": it["state"], "comments": it["comments"],
                             "created": it["created_at"][:10],
                             "body_excerpt": excerpt(it.get("body")),
                             "code": "", "relevant": "", "notes": ""})
                k += 1
            time.sleep(7)  # unauthenticated search rate limit
        print(f"{cls:<18} {k} issues", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig: opens cleanly in Excel
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} issues)")


if __name__ == "__main__":
    main()
