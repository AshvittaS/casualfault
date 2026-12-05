import csv
import json
import threading
import urllib.request
from http.server import HTTPServer

from experiments.label_ui import LabelStore, make_handler, score_coding, score_oracle


def _post(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def test_label_store_roundtrip_and_scoring(tmp_path):
    o_csv = tmp_path / "labeling_sheet.csv"
    with open(o_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "config", "faults", "question", "gold", "answer", "Q", "human_correct"])
        w.writeheader()
        w.writerow({"id": "0", "config": "C1", "faults": "healthy", "question": "Q0?", "gold": "A", "answer": "A", "Q": "1.0", "human_correct": ""})
        w.writerow({"id": "1", "config": "C1", "faults": "healthy", "question": "Q1?", "gold": "B", "answer": "C", "Q": "0.0", "human_correct": ""})

    c_csv = tmp_path / "coding_sheet.csv"
    with open(c_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "fault_class", "fault", "repo", "number", "title", "url", "state", "comments", "created", "body_excerpt", "code", "relevant", "notes"])
        w.writeheader()
        w.writerow({"id": "0", "fault_class": "retrieval_top_k", "fault": "F1", "repo": "langchain", "number": "1", "title": "T0", "url": "https://example.com", "state": "closed", "comments": "1", "created": "2026-01-01", "body_excerpt": "desc", "code": "", "relevant": "", "notes": ""})

    store = LabelStore(o_csv, c_csv)
    srv = HTTPServer(("127.0.0.1", 0), make_handler(store))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert b"CausalFault Labeling Studio" in r.read()
        init = json.loads(urllib.request.urlopen(f"{base}/api/data").read().decode("utf-8"))
        assert init["oracle"]["total"] == 2 and init["oracle"]["filled"] == 0
        assert init["coding"]["total"] == 1 and init["coding"]["filled"] == 0

        res_o = _post(f"{base}/api/oracle", {"id": "0", "human_correct": "1"})
        assert res_o["filled"] == 1
        _post(f"{base}/api/oracle", {"id": "1", "human_correct": "0"})
        sc_o = _post(f"{base}/api/score/oracle")
        assert sc_o["agreement"] == 1.0 and sc_o["kappa"] == 1.0

        res_c = _post(f"{base}/api/coding", {"id": "0", "relevant": "1", "code": "bug", "notes": "verified"})
        assert res_c["filled"] == 1
        sc_c = _post(f"{base}/api/score/coding")
        assert sc_c["coded"] == 1
        assert sc_c["classes"]["retrieval_top_k"]["share_relevant"] == 1.0
        assert (tmp_path / "coding_summary.json").exists()
    finally:
        srv.shutdown()
        srv.server_close()

    assert score_oracle(o_csv)["labeled"] == 2
    assert score_coding(c_csv)["coded"] == 1
