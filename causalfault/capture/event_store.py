"""Layer 1 persistence: events in SQLite, raw payloads (evidence) in JSONL."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from causalfault.capture.events import ExecutionEvent


class EventStore:
    def __init__(self, root: str | Path | None):
        self.root = Path(root) if root else None
        self._lock = threading.Lock()
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.root / "events.sqlite", check_same_thread=False)
            self.evidence_path = self.root / "evidence.jsonl"
            self._fh = open(self.evidence_path, "a", encoding="utf-8")
            self._offset = self.evidence_path.stat().st_size
        else:
            self.conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._fh = None
            self._mem: list[str] = []
            self._offset = 0
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, run_id TEXT, "
            "component_id TEXT, config_version TEXT, faults TEXT, body TEXT)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS ix_run ON events(run_id)")
        self._pending: list[tuple] = []

    def write_evidence(self, payload: dict[str, Any]) -> str:
        line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            ref = f"evidence.jsonl@{self._offset}"
            if self._fh:
                self._fh.write(line)
                self._offset += len(line.encode("utf-8"))
            else:
                self._mem.append(line)
                ref = f"mem@{len(self._mem) - 1}"
        return ref

    def read_evidence(self, ref: str) -> dict:
        if ref.startswith("mem@"):
            return json.loads(self._mem[int(ref[4:])])
        self._fh and self._fh.flush()
        off = int(ref.split("@")[1])
        with open(self.evidence_path, "rb") as fh:
            fh.seek(off)
            return json.loads(fh.readline().decode("utf-8"))

    def add(self, ev: ExecutionEvent) -> None:
        self._pending.append((ev.event_id, ev.run_id, ev.component_id, ev.config_version,
                              ",".join(sorted(ev.injected_faults)), ev.model_dump_json()))
        if len(self._pending) >= 2000:
            self.flush()

    def flush(self) -> None:
        with self._lock:
            if self._pending:
                self.conn.executemany("INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?)",
                                      self._pending)
                self.conn.commit()
                self._pending.clear()
            if self._fh:
                self._fh.flush()

    def trace(self, run_id: str) -> list[ExecutionEvent]:
        self.flush()
        rows = self.conn.execute("SELECT body FROM events WHERE run_id=?", (run_id,)).fetchall()
        evs = [ExecutionEvent.model_validate_json(r[0]) for r in rows]
        return sorted(evs, key=lambda e: e.timestamp)

    def run_ids(self, limit: int | None = None) -> list[str]:
        self.flush()
        q = "SELECT DISTINCT run_id FROM events" + (f" LIMIT {int(limit)}" if limit else "")
        return [r[0] for r in self.conn.execute(q).fetchall()]

    def close(self) -> None:
        self.flush()
        if self._fh:
            self._fh.close()
        self.conn.close()
