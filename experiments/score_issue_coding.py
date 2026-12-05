"""Summarise the manual coding of mined issues (and inter-rater agreement if a 2nd coder exists).

Reads data/fault_taxonomy/coding_sheet.csv (filled by a human). Optional second coder:
data/fault_taxonomy/coding_sheet_coder2.csv (same rows, own `code`/`relevant` columns).

Reports per fault class: #coded, share relevant, share bug|misconfiguration among relevant,
and Cohen's kappa between coders on `relevant` and on `code`.

Usage: python experiments/score_issue_coding.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data" / "fault_taxonomy"
CODES = {"bug", "misconfiguration", "question", "feature_request", "other"}


def load(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = load(D / "coding_sheet.csv")
    coded = [r for r in rows if r["code"].strip().lower() in CODES and r["relevant"].strip() in ("0", "1")]
    if not coded:
        print("no coded rows yet: fill `code` (bug|misconfiguration|question|feature_request|other) "
              "and `relevant` (1/0)")
        return
    by = defaultdict(list)
    for r in coded:
        by[r["fault_class"]].append(r)
    out = {}
    print(f"{'class':<18} {'coded':>5} {'relevant':>9} {'bug/misconfig of relevant':>27}")
    for cls, rs in by.items():
        rel = [r for r in rs if r["relevant"].strip() == "1"]
        bm = [r for r in rel if r["code"].strip().lower() in ("bug", "misconfiguration")]
        out[cls] = {"coded": len(rs), "relevant": len(rel), "bug_or_misconfig": len(bm),
                    "share_relevant": len(rel) / len(rs),
                    "share_bug_misconfig_of_relevant": len(bm) / len(rel) if rel else None}
        s = f"{len(bm) / len(rel):.0%}" if rel else "–"
        print(f"{cls:<18} {len(rs):>5} {len(rel) / len(rs):>9.0%} {s:>27}")
    p2 = D / "coding_sheet_coder2.csv"
    if p2.exists():
        r2 = {r["id"]: r for r in load(p2)}
        both = [(r, r2[r["id"]]) for r in coded if r["id"] in r2
                and r2[r["id"]]["code"].strip().lower() in CODES]
        if both:
            out["agreement"] = {
                "n": len(both),
                "kappa_relevant": kappa([a["relevant"] for a, _ in both], [b["relevant"] for _, b in both]),
                "kappa_code": kappa([a["code"].lower() for a, _ in both], [b["code"].lower() for _, b in both])}
            print("inter-rater:", out["agreement"])
    (D / "coding_summary.json").write_text(json.dumps(out, indent=2))
    print("wrote", D / "coding_summary.json")


if __name__ == "__main__":
    main()
