"""Tests for reporting, replication sorting, and mechanistic analysis scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_replication_table_numeric_order():
    from experiments.replication_table import MODELS, cfg_key

    ordered = sorted(["H1", "H10", "H2", "H3", "H8", "H9"], key=cfg_key)
    assert ordered == ["H1", "H2", "H3", "H8", "H9", "H10"]
    assert "H9" in MODELS and "H10" in MODELS


def test_make_report_includes_confirmatory_and_compliance(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    (res / "hotpot_confirm.json").write_text(json.dumps({
        "family": ["T1 template x parser"],
        "models": {"H6": {"model": "google:gemini-3.5-flash-lite", "complete": False,
                          "healthy": 0.537,
                          "tests": {"T1 template x parser": {"I": -0.052, "ci": [-0.064, -0.041],
                                                             "p_holm2": 2.5e-16, "n": 300, "supported": True}}}},
        "shifts": [],
    }))
    (res / "qualitative_examples.json").write_text(json.dumps({
        "compliance": {"H2": {"parser_nonempty_rate": 0.3067}},
        "template_parser_cells": {"H2": {"n": 300, "y00": 0.422, "yT": 0.121, "yP": 0.096, "yTP": 0.0}},
    }))
    r = subprocess.run([sys.executable, str(ROOT / "experiments" / "make_report.py"),
                        "--results", str(res)], capture_output=True, text=True, check=True)
    assert "REPORT.md" in r.stdout
    md = (res / "REPORT.md").read_text(encoding="utf-8")
    assert "confirmatory 300-question" in md
    assert "Mechanistic format compliance" in md
    assert "30.7%" in md


def test_api_server_confirmatory_endpoints(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from causalfault.api import server

    (tmp_path / "hotpot_api_analysis.json").write_text(json.dumps({"configs": {"H4": {"healthy": 0.676}}}), encoding="utf-8")
    (tmp_path / "hotpot_confirm.json").write_text(json.dumps({"models": {"H6": {"healthy": 0.537}}}), encoding="utf-8")
    monkeypatch.setattr(server, "RESULTS", tmp_path)

    client = TestClient(server.app)
    assert client.get("/health").json()["ok"] is True
    assert client.get("/api/summary").json()["available"]["hotpot_confirm"] is True
    assert client.get("/api/experiments/hotpot_api").json()["configs"]["H4"]["healthy"] == 0.676
    assert client.get("/api/experiments/hotpot_confirm").json()["models"]["H6"]["healthy"] == 0.537
