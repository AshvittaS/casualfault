"""Download the third-party QA datasets used by the real-data benchmarks (not stored in git).

  MuSiQue-Ans dev  (Trivedi et al., TACL 2022; CC BY 4.0)  -> data/external/musique/
  HotpotQA dev, distractor setting (Yang et al., EMNLP 2018; CC BY-SA 4.0) -> data/external/hotpotqa/

HotpotQA is distributed as parquet on the Hugging Face Hub; it is converted to JSONL with
pyarrow. If pyarrow is not importable (e.g. blocked on Windows by Smart App Control), the
script prints a one-line Docker command that performs the conversion in a Linux container.

Usage: python experiments/download_data.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
HF = "https://huggingface.co/datasets"
FILES = {
    EXT / "musique" / "musique_ans_v1.0_dev.jsonl":
        f"{HF}/bdsaglam/musique/resolve/main/musique_ans_v1.0_dev.jsonl",
    EXT / "hotpotqa" / "validation.parquet":
        f"{HF}/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet",
}


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print("exists:", dest.relative_to(ROOT))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "causalfault/0.2"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh)


def convert_hotpot() -> None:
    src = EXT / "hotpotqa" / "validation.parquet"
    dst = EXT / "hotpotqa" / "hotpot_dev_distractor.jsonl"
    if dst.exists() and dst.stat().st_size > 0:
        print("exists:", dst.relative_to(ROOT))
        return
    try:
        import pyarrow.parquet as pq
        rows = pq.read_table(src).to_pylist()
        with open(dst, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"converted {len(rows)} HotpotQA rows -> {dst.relative_to(ROOT)}")
    except Exception as e:  # pyarrow missing or blocked
        d = (EXT / "hotpotqa").resolve()
        print(f"pyarrow unavailable ({type(e).__name__}); convert with Docker instead:\n"
              f'  docker run --rm -v "{d}:/d" python:3.11-slim sh -c "pip install -q pyarrow && '
              "python -c \\\"import pyarrow.parquet as pq,json;"
              "f=open('/d/hotpot_dev_distractor.jsonl','w');"
              "[f.write(json.dumps(r)+'\\\\n') for r in pq.read_table('/d/validation.parquet').to_pylist()]\\\"\"")
        sys.exit(1)


def main() -> None:
    for dest, url in FILES.items():
        fetch(url, dest)
    convert_hotpot()
    print("done. HotpotQA: CC BY-SA 4.0 (cite Yang et al. 2018); MuSiQue: CC BY 4.0 (cite Trivedi et al. 2022)")
    del subprocess


if __name__ == "__main__":
    main()
