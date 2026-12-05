"""Oracle validation (spec §8.5, Phase 1 acceptance criterion).

1. Draw a stratified sample of real (question, gold, answer) triples from results/rag/runs.jsonl
   across configurations and fault cells (balanced between Q>=0.5 and Q<0.5).
2. Write `results/oracle_validation/labeling_sheet.csv` for HUMAN labels (column
   `human_correct`: 1/0). Re-run with --score-human once it is filled in.
3. Proxy validation now: an independent LLM judge (Qwen2.5-1.5B, greedy) labels each triple;
   report agreement and Cohen's kappa between the deterministic oracle Q (binarised at 0.5)
   and the judge, plus a disagreement table to read by hand.

A judge is NOT ground truth; this only bounds how much Q could be off. Human labels decide.

Usage: python experiments/validate_oracle.py --n 200
       python experiments/validate_oracle.py --score-human
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from causalfault.rag.kb import build_kb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "oracle_validation"
JUDGE = ROOT / "models" / "Qwen2.5-1.5B-Instruct"


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(int), b.astype(int)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def sample(n: int, seed: int = 0) -> list[dict]:
    kb = build_kb()
    qa = {q.qid: q for q in kb.qa}
    recs = []
    for line in open(ROOT / "results" / "rag" / "runs.jsonl", encoding="utf-8"):
        r = json.loads(line)
        for qid, a, y in zip(r["qids"], r["answers"], r["y"]):
            recs.append({"config": r["config"], "faults": "+".join(r["faults"]) or "healthy",
                         "qid": qid, "question": qa[qid].question, "gold": qa[qid].answer,
                         "answer": a, "Q": y})
    seen, uniq = set(), []
    for r in recs:  # identical (question, answer) pairs need one label
        key = (r["qid"], r["answer"])
        if key not in seen and r["answer"] != "I cannot answer that.":
            seen.add(key)
            uniq.append(r)
    rng = np.random.default_rng(seed)
    pos = [r for r in uniq if r["Q"] >= 0.5]
    neg = [r for r in uniq if r["Q"] < 0.5]
    pick = ([pos[i] for i in rng.choice(len(pos), n // 2, replace=False)] +
            [neg[i] for i in rng.choice(len(neg), n - n // 2, replace=False)])
    rng.shuffle(pick)
    return pick


def judge(rows: list[dict]) -> list[int]:
    from causalfault.rag.llm import GenParams, HFLocalLLM, ResponseCache
    llm = HFLocalLLM(str(JUDGE), ResponseCache(OUT / "judge_cache.sqlite"), batch_size=8)
    msgs = [[{"role": "system", "content": "You grade answers. Reply with exactly one word: "
              "yes or no."},
             {"role": "user", "content": f"Question: {r['question']}\nReference answer: {r['gold']}\n"
              f"Predicted answer: {r['answer']}\nDoes the predicted answer mean the same as the "
              "reference answer (ignore formatting such as commas or capitalisation)?"}]
            for r in rows]
    outs = llm.generate(msgs, GenParams(max_new_tokens=3))
    return [int(o.strip().lower().startswith("yes")) for o in outs]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--score-human", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = OUT / "labeling_sheet.csv"
    if args.score_human:
        rows = list(csv.DictReader(open(sheet, encoding="utf-8")))
        lab = [r for r in rows if r["human_correct"].strip() in ("0", "1")]
        if not lab:
            print("no human labels yet — fill the human_correct column with 1/0")
            return
        h = np.array([int(r["human_correct"]) for r in lab])
        q = np.array([float(r["Q"]) >= 0.5 for r in lab])
        print(f"human-labelled: {len(lab)}  agreement={float((h == q).mean()):.3f}  "
              f"kappa={kappa(h, q):.3f}")
        return
    rows = sample(args.n)
    with open(sheet, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "config", "faults", "question", "gold", "answer",
                                           "Q", "human_correct"])
        w.writeheader()
        for n, r in enumerate(rows):
            w.writerow({"id": n, **{k: r[k] for k in ("config", "faults", "question", "gold",
                                                      "answer", "Q")}, "human_correct": ""})
    print("wrote", sheet)
    j = np.array(judge(rows))
    q = np.array([r["Q"] >= 0.5 for r in rows])
    from causalfault.quality.oracles import contains_gold, exact_match
    strict = np.array([max(exact_match(r["answer"], r["gold"]),
                           contains_gold(r["answer"], r["gold"])) >= 1 for r in rows])
    res = {"n": len(rows), "agreement": float((j == q).mean()), "kappa": kappa(j, q),
           "strict_agreement": float((j == strict).mean()), "strict_kappa": kappa(j, strict),
           "judge_labels": j.tolist(),
           "Q_pos_judge_neg": int(((q == 1) & (j == 0)).sum()),
           "Q_neg_judge_pos": int(((q == 0) & (j == 1)).sum()),
           "disagreements": [{**r, "judge": int(jj)} for r, jj in zip(rows, j) if jj != (r["Q"] >= 0.5)]}
    (OUT / "judge_agreement.json").write_text(json.dumps(res, indent=2))
    print(f"Q vs LLM judge: n={res['n']} agreement={res['agreement']:.3f} kappa={res['kappa']:.3f} "
          f"(Q+/judge-: {res['Q_pos_judge_neg']}, Q-/judge+: {res['Q_neg_judge_pos']})")
    print(f"strict oracle vs LLM judge: agreement={res['strict_agreement']:.3f} "
          f"kappa={res['strict_kappa']:.3f}")
    for d in res["disagreements"][:15]:
        print(f"  Q={d['Q']:.2f} judge={d['judge']} | gold={d['gold']!r} | answer={d['answer']!r}")


if __name__ == "__main__":
    main()
