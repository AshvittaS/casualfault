"""Local web UI for effortless human labeling of the two validation sheets.

Auto-saves every click directly to:
  - results/oracle_validation/labeling_sheet.csv   (column: human_correct in {0, 1})
  - data/fault_taxonomy/coding_sheet.csv           (columns: relevant in {0, 1}, code, notes)

Usage:
  python experiments/label_ui.py
  python experiments/label_ui.py --port 8765 --no-open
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
import webbrowser
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE = ROOT / "results" / "oracle_validation" / "labeling_sheet.csv"
DEFAULT_CODING = ROOT / "data" / "fault_taxonomy" / "coding_sheet.csv"
HTML_PATH = Path(__file__).resolve().with_name("label_ui.html")
CODES = ("bug", "misconfiguration", "question", "feature_request", "other")


def _read_csv(path: Path, encoding: str) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding=encoding, newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]], encoding: str) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding=encoding, newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _kappa_binary(a: list[int], b: list[int]) -> float:
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ma, mb = sum(a) / n, sum(b) / n
    pe = ma * mb + (1 - ma) * (1 - mb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score_oracle(path: Path) -> dict[str, Any]:
    _, rows = _read_csv(path, "utf-8")
    lab = [r for r in rows if (r.get("human_correct") or "").strip() in ("0", "1")]
    if not lab:
        return {"labeled": 0, "total": len(rows), "message": "No rows labeled yet (human_correct in {0, 1})."}
    h = [int(r["human_correct"].strip()) for r in lab]
    q = [int(float(r["Q"]) >= 0.5) for r in lab]
    agree = sum(x == y for x, y in zip(h, q)) / len(lab)
    return {"labeled": len(lab), "total": len(rows), "agreement": round(agree, 4),
            "kappa": round(_kappa_binary(h, q), 4)}


def score_coding(path: Path) -> dict[str, Any]:
    _, rows = _read_csv(path, "utf-8-sig")
    coded = [r for r in rows
             if (r.get("code") or "").strip().lower() in CODES
             and (r.get("relevant") or "").strip() in ("0", "1")]
    if not coded:
        return {"coded": 0, "total": len(rows),
                "message": "No rows coded yet (need both relevant in {0, 1} and code)."}
    by: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in coded:
        by[r["fault_class"]].append(r)
    summary: dict[str, Any] = {}
    for cls, rs in by.items():
        rel = [r for r in rs if r["relevant"].strip() == "1"]
        bm = [r for r in rel if r["code"].strip().lower() in ("bug", "misconfiguration")]
        summary[cls] = {
            "coded": len(rs),
            "relevant": len(rel),
            "bug_or_misconfig": len(bm),
            "share_relevant": len(rel) / len(rs),
            "share_bug_misconfig_of_relevant": len(bm) / len(rel) if rel else None,
        }
    (path.parent / "coding_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"coded": len(coded), "total": len(rows), "classes": summary,
            "summary_path": str(path.parent / "coding_summary.json")}


class LabelStore:
    """Thread-safe reader/writer around both CSV validation sheets."""

    def __init__(self, oracle_path: Path = DEFAULT_ORACLE, coding_path: Path = DEFAULT_CODING,
                 with_kb: bool = True):
        self.oracle_path = Path(oracle_path)
        self.coding_path = Path(coding_path)
        self._lock = threading.Lock()
        self._kb_docs: dict[str, str] = {}
        if with_kb:
            try:
                from causalfault.rag.kb import build_kb
                kb = build_kb()
                self._kb_docs = {q.question: kb.doc(q.gold_doc).text for q in kb.qa}
            except (ImportError, OSError):
                self._kb_docs = {}

    def payload(self) -> dict[str, Any]:
        with self._lock:
            _, o_rows = _read_csv(self.oracle_path, "utf-8")
            _, c_rows = _read_csv(self.coding_path, "utf-8-sig")
        if self._kb_docs:
            o_rows = [{**r, "source_doc": self._kb_docs.get(r["question"], "")} for r in o_rows]
        o_done = sum(1 for r in o_rows if (r.get("human_correct") or "").strip() in ("0", "1"))
        c_done = sum(1 for r in c_rows
                     if (r.get("code") or "").strip().lower() in CODES
                     and (r.get("relevant") or "").strip() in ("0", "1"))
        return {
            "oracle": {"rows": o_rows, "filled": o_done, "total": len(o_rows),
                       "path": str(self.oracle_path)},
            "coding": {"rows": c_rows, "filled": c_done, "total": len(c_rows),
                       "path": str(self.coding_path)},
            "codes": list(CODES),
        }

    def update_oracle(self, row_id: str, human_correct: str) -> dict[str, Any]:
        val = str(human_correct).strip()
        if val not in ("", "0", "1"):
            raise ValueError(f"invalid human_correct: {val!r}")
        with self._lock:
            cols, rows = _read_csv(self.oracle_path, "utf-8")
            hit = next((r for r in rows if str(r["id"]) == str(row_id)), None)
            if hit is None:
                raise KeyError(row_id)
            hit["human_correct"] = val
            _write_csv(self.oracle_path, cols, rows, "utf-8")
            done = sum(1 for r in rows if (r.get("human_correct") or "").strip() in ("0", "1"))
            return {"ok": True, "filled": done, "total": len(rows)}

    def update_coding(self, row_id: str, relevant: str, code: str, notes: str = "") -> dict[str, Any]:
        rel = str(relevant).strip()
        cd = str(code).strip().lower()
        if rel not in ("", "0", "1"):
            raise ValueError(f"invalid relevant: {rel!r}")
        if cd != "" and cd not in CODES:
            raise ValueError(f"invalid code: {cd!r}")
        with self._lock:
            cols, rows = _read_csv(self.coding_path, "utf-8-sig")
            hit = next((r for r in rows if str(r["id"]) == str(row_id)), None)
            if hit is None:
                raise KeyError(row_id)
            hit["relevant"] = rel
            hit["code"] = cd
            hit["notes"] = notes
            _write_csv(self.coding_path, cols, rows, "utf-8-sig")
            done = sum(1 for r in rows
                       if (r.get("code") or "").strip().lower() in CODES
                       and (r.get("relevant") or "").strip() in ("0", "1"))
            return {"ok": True, "filled": done, "total": len(rows)}


def make_handler(store: LabelStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/data":
                self._json(200, store.payload())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            try:
                if self.path == "/api/oracle":
                    self._json(200, store.update_oracle(data["id"], data["human_correct"]))
                elif self.path == "/api/coding":
                    self._json(200, store.update_coding(data["id"], data.get("relevant", ""),
                                                         data.get("code", ""), data.get("notes", "")))
                elif self.path == "/api/score/oracle":
                    self._json(200, score_oracle(store.oracle_path))
                elif self.path == "/api/score/coding":
                    self._json(200, score_coding(store.coding_path))
                else:
                    self._json(404, {"error": "not found"})
            except (KeyError, ValueError) as exc:
                self._json(400, {"error": str(exc)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    store = LabelStore()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    url = f"http://{args.host}:{args.port}/"
    print(f"CausalFault Human Labeling UI running at {url}")
    print("Saves live to labeling_sheet.csv and coding_sheet.csv. Press Ctrl+C to stop.")
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
