"""Build a self-contained labelling page for the human oracle validation.

Writes results/oracle_validation/label.html (open it in any browser; works offline). It shows one
answer at a time, keys 1 = correct / 0 = wrong / Backspace = back, keeps progress in the browser,
and downloads `labeling_sheet.csv` (with the human_correct column filled) when finished.
The automatic score Q is NOT shown, to avoid biasing the labeller.

Usage: python experiments/make_labeling_page.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "results" / "oracle_validation"

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Answer labelling</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#16181d;--mut:#6b7080;--line:#e3e1db;--ok:#1f8a5b;--bad:#c2412d;--acc:#2f5fb3}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#171a21;--ink:#eceef2;--mut:#9aa0ab;--line:#2a2f3a;--ok:#4cc38a;--bad:#f2785f;--acc:#7aa2f7}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:760px;margin:0 auto;padding:24px 16px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin:8px 0 20px}.bar>div{height:100%;background:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px}
.lab{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin-top:14px}
.q{font-size:19px;font-weight:600}.gold{font-size:22px;font-weight:700;color:var(--ok)}.ans{font-size:22px;font-weight:700}
.btns{display:flex;gap:12px;margin-top:22px;flex-wrap:wrap}
button{font:inherit;font-weight:700;padding:14px 22px;border-radius:10px;border:2px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer;flex:1;min-width:140px}
.b1{border-color:var(--ok);color:var(--ok)}.b0{border-color:var(--bad);color:var(--bad)}
.small{font-size:13px;color:var(--mut)}.done{text-align:center}
.chip{display:inline-block;padding:2px 10px;border-radius:99px;font-size:13px;font-weight:700}
.c1{background:color-mix(in srgb,var(--ok) 18%,transparent);color:var(--ok)}.c0{background:color-mix(in srgb,var(--bad) 18%,transparent);color:var(--bad)}
</style></head><body><main>
<h2 style="margin:0">Is the system's answer correct?</h2>
<div class="small">Press <b>1</b> = correct (same meaning as the gold answer) · <b>0</b> = wrong · <b>Backspace</b> = previous. Formatting differences (case, commas, "the") are fine; a different or partial entity is wrong.</div>
<div class="bar"><div id="prog"></div></div>
<div id="view"></div>
<p class="small" id="foot"></p>
</main><script>
const ROWS = __ROWS__;
const KEY = "cw-labels-v1";
let labels = {}; try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let i = ROWS.findIndex(r => !(r.id in labels)); if (i < 0) i = ROWS.length;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function save(){ try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} }
function render(){
  const n = Object.keys(labels).length;
  document.getElementById("prog").style.width = (100*n/ROWS.length) + "%";
  document.getElementById("foot").textContent = `${n} of ${ROWS.length} labelled · progress is saved in this browser`;
  const v = document.getElementById("view");
  if (i >= ROWS.length) {
    v.innerHTML = `<div class="card done"><h2>All ${ROWS.length} done</h2><p>Download the file and save it as <b>results/oracle_validation/labeling_sheet.csv</b> (replace the old one).</p>
    <div class="btns"><button class="b1" onclick="dl()">Download labeling_sheet.csv</button><button onclick="i=ROWS.length-1;render()">Review last item</button></div></div>`;
    return;
  }
  const r = ROWS[i], cur = labels[r.id];
  v.innerHTML = `<div class="card"><div class="small">Item ${i+1} / ${ROWS.length} ${cur!==undefined?`· current label <span class="chip c${cur}">${cur}</span>`:""}</div>
   <div class="lab">Question</div><div class="q">${esc(r.question)}</div>
   <div class="lab">Gold answer (correct)</div><div class="gold">${esc(r.gold)}</div>
   <div class="lab">System answer</div><div class="ans">${esc(r.answer) || "<i>(empty)</i>"}</div>
   <div class="btns"><button class="b1" onclick="set(1)">1 · Correct</button><button class="b0" onclick="set(0)">0 · Wrong</button></div></div>`;
}
function set(x){ if (i>=ROWS.length) return; labels[ROWS[i].id] = x; save(); i++; render(); }
function dl(){
  const cols = Object.keys(ROWS[0]).filter(c => c !== "human_correct").concat(["human_correct"]);
  const q = s => `"${String(s ?? "").replace(/"/g,'""')}"`;
  const lines = [cols.join(",")].concat(ROWS.map(r => cols.map(c => c==="human_correct" ? (labels[r.id] ?? "") : q(r[c])).join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\r\n")], {type:"text/csv"}));
  a.download = "labeling_sheet.csv"; a.click();
}
document.addEventListener("keydown", e => {
  if (e.key === "1") set(1); else if (e.key === "0") set(0);
  else if (e.key === "Backspace" && i > 0) { e.preventDefault(); i--; render(); }
});
render();
</script></body></html>"""


def main() -> None:
    with open(D / "labeling_sheet.csv", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")  # safe inside <script>
    (D / "label.html").write_text(PAGE.replace("__ROWS__", data), encoding="utf-8")
    print("wrote", D / "label.html", f"({len(rows)} items)")


if __name__ == "__main__":
    main()
