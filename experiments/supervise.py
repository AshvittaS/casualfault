"""Watchdog for long GPU runs on Windows/WDDM, where CUDA processes can hang silently.

Runs a command, watches a progress file (its size or mtime must change), and if it does not
change for --stall-min minutes, kills the process tree and restarts it. Experiments cache every
LLM generation, so a restart resumes almost exactly where the hung run stopped.

Usage:
  python experiments/supervise.py --watch results/musique/llm_cache.sqlite --log results/musique_run.log \
      --stall-min 8 -- python -u experiments/run_hotpot_experiment.py --dataset musique ...
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def stamp(p: Path) -> tuple:
    return (p.stat().st_size, p.stat().st_mtime) if p.exists() else (0, 0)


def kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.call(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", nargs="+", required=True, help="files whose change = progress")
    ap.add_argument("--log", required=True)
    ap.add_argument("--stall-min", type=float, default=8)
    ap.add_argument("--max-restarts", type=int, default=10)
    ap.add_argument("--poll", type=float, default=20, help="seconds between progress checks")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    watch = [Path(w) for w in a.watch]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for attempt in range(a.max_restarts + 1):
        with open(a.log, "a", encoding="utf-8") as log:
            log.write(f"\n[supervise] attempt {attempt} start {time.strftime('%H:%M:%S')}\n")
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            last, t_last = [stamp(w) for w in watch], time.time()
            while proc.poll() is None:
                time.sleep(a.poll)
                now = [stamp(w) for w in watch]
                if now != last:
                    last, t_last = now, time.time()
                elif time.time() - t_last > a.stall_min * 60:
                    log.write(f"\n[supervise] STALL {a.stall_min} min -> restart "
                              f"{time.strftime('%H:%M:%S')}\n")
                    log.flush()
                    kill_tree(proc)
                    proc.wait()
                    break
            if proc.returncode == 0:
                log.write(f"[supervise] finished OK {time.strftime('%H:%M:%S')}\n")
                print("supervise: finished OK")
                return 0
            if proc.returncode not in (None, 1, 15, -9) and attempt == 0:
                pass
        time.sleep(min(5, a.poll))
    print("supervise: giving up after restarts")
    return 1


if __name__ == "__main__":
    sys.exit(main())
