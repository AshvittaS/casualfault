/* CausalFault web app — vanilla JS, no external dependencies. */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "–"
  : (x > 0 ? "+" : "") + Number(x).toFixed(d);
const pct = (x) => (x * 100).toFixed(1) + "%";
const short = (n) => String(n).replace("retrieval_degradation", "retrieval")
  .replace("context_truncation", "truncation").replace("prompt_conflict", "prompt conflict")
  .replace("memory_contamination", "memory").replace("postprocessor_transform", "post-processor")
  .replace("guardrail_false_positive", "guardrail").replace("tool_corruption", "tool corruption")
  .replace("calculator_failure", "calculator").replace("topk_too_small", "top-k too small")
  .replace("chunking_misconfig", "chunking").replace("reranker_order_bug", "reranker order")
  .replace("context_window_truncation", "context window").replace("prompt_template_bug", "prompt template")
  .replace("strict_output_parser", "strict parser");

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.status + " " + r.statusText;
    try { const j = await r.json(); msg = j.detail || msg; } catch (_) { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}
const store = {
  get(k, d) { try { const v = localStorage.getItem("cw:" + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
  set(k, v) { try { localStorage.setItem("cw:" + k, JSON.stringify(v)); } catch (_) { /* ignore */ } },
};

/* ------------------------------------------------------------------ theme */
(function theme() {
  const t = store.get("theme", null);
  if (t) document.documentElement.dataset.theme = t;
  $("#theme").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme ||
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const nxt = cur === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = nxt;
    store.set("theme", nxt);
  });
})();

/* ------------------------------------------------------------------ shared widgets */
function verdictPill(v) {
  if (v === "interaction_supported") return '<span class="pill bad">interaction</span>';
  if (v === "no_interaction") return '<span class="pill good">additive</span>';
  return '<span class="pill warn">inconclusive</span>';
}
function heatColor(v) {
  if (v === null || v === undefined) return "transparent";
  const a = Math.min(1, Math.abs(v) / 0.6);
  return v < 0 ? `rgba(var(--neg), ${0.12 + 0.88 * a})` : `rgba(var(--pos), ${0.12 + 0.88 * a})`;
}
function heatmap(names, pairs) {
  const k = names.length;
  const m = {}; const sup = {};
  for (const p of pairs) {
    const [a, b] = p.pair;
    m[a + "|" + b] = m[b + "|" + a] = p.I;
    if (p.verdict === "interaction_supported") sup[a + "|" + b] = sup[b + "|" + a] = true;
  }
  let h = `<div class="heat" style="grid-template-columns: 110px repeat(${k}, minmax(0,1fr))">`;
  h += "<div></div>" + names.map((n) => `<div class="lab collab">${esc(short(n))}</div>`).join("");
  for (const r of names) {
    h += `<div class="lab">${esc(short(r))}</div>`;
    for (const c of names) {
      if (r === c) { h += '<div class="cell diag"></div>'; continue; }
      const v = m[r + "|" + c];
      const dark = v !== undefined && Math.abs(v) > 0.3;
      h += `<div class="cell ${sup[r + "|" + c] ? "sup" : ""}" title="${esc(short(r))} × ${esc(short(c))}: I = ${fmt(v)}"
            style="background:${heatColor(v)};${dark ? "color:#fff" : ""}">${v === undefined ? "" : Math.abs(v) >= 0.05 ? fmt(v, 2) : ""}</div>`;
    }
  }
  h += "</div>";
  h += `<div class="legend"><span>compounding</span><span class="ramp"></span><span>masking</span>
        <span>· outlined = Holm-supported interaction</span></div>`;
  return h;
}
function effectBars(mains) {
  const rows = Object.entries(mains);
  const max = Math.max(0.3, ...rows.map(([, v]) => Math.abs(v.effect)));
  return rows.map(([n, v]) => {
    const w = (Math.abs(v.effect) / max) * 50;
    const left = v.effect < 0 ? 50 - w : 50;
    const col = v.effect < 0 ? "var(--bad)" : "var(--good)";
    return `<div class="hbar"><span>${esc(short(n))}</span>
      <div class="track"><div class="zero"></div><div class="fill" style="left:${left}%;width:${w}%;background:${col}"></div></div>
      <span class="mono">${fmt(v.effect, 2)}</span></div>`;
  }).join("");
}
function loading(msg = "Loading…") { return `<div class="empty"><span class="spinner"></span> ${esc(msg)}</div>`; }
function noResults(what) {
  return `<div class="card empty"><h3>No ${esc(what)} yet</h3>
    <p>Run the experiments first (<code>python main.py all</code>), or evaluate your own model on the
    <a href="#/evaluate">Evaluate</a> page.</p></div>`;
}

/* ------------------------------------------------------------------ pages */
const pages = {};

pages.home = async (el) => {
  el.innerHTML = `
  <section class="hero">
    <div>
      <span class="eyebrow">LLM application quality</span>
      <h1>Harmless defects don't stay harmless.</h1>
      <p class="lede">CausalFault finds the failures that component-level evaluation misses:
      two individually tolerable defects that <b>compound</b> into a severe failure, and how that changes
      when you swap the model, prompt or retriever. Every finding is backed by a controlled intervention
      experiment, with confidence intervals and an honest <i>inconclusive</i> when the evidence is thin.</p>
      <div class="cta">
        <a class="btn primary" href="#/evaluate">Evaluate your model →</a>
        <a class="btn" href="#/playground">Try the playground</a>
        <a class="btn" href="#/results">See the results</a>
      </div>
    </div>
    <div class="card">
      <h3 style="margin-bottom:2px">Two "minor issues", one broken answer</h3>
      <p class="small muted" id="hero-cap">Measured on a real RAG app (Qwen2.5-0.5B, 240 questions).</p>
      <div class="compound" id="compound">${loading()}</div>
    </div>
  </section>

  <section class="section">
    <div class="grid g4" id="stats"></div>
  </section>

  <section class="section">
    <div class="section-head"><h2>How it works</h2></div>
    <div class="grid g3 steps">
      <div class="card step"><h3>Instrument</h3><p>Every component (retriever, context builder, prompt, model, guardrail …) emits typed events with explicit data dependencies. Time order is never mistaken for causation.</p></div>
      <div class="card step"><h3>Inject faults in combination</h3><p>Controlled faults are switched on alone and in pairs on the <i>same</i> questions (a paired factorial design), so query difficulty cancels out.</p></div>
      <div class="card step"><h3>Measure interactions</h3><p>For every pair, I = Y(both) − Y(i) − Y(j) + Y(none), with Holm-corrected confidence intervals: compounding, additive, or inconclusive.</p></div>
      <div class="card step"><h3>Compare configurations</h3><p>Change one thing (model, prompt, retriever depth) and test whether each interaction shifts (ΔI), not just whether average quality moves.</p></div>
      <div class="card step"><h3>Find the cheapest verified fix</h3><p>An interaction-aware solver proposes the cheapest set of component repairs and verifies it in isolated replay, using a fraction of the experiments of a brute-force search.</p></div>
      <div class="card step"><h3>Decide with evidence</h3><p>RELEASE, REJECT or ABSTAIN from confidence bounds. Findings are written to a tamper-evident evidence ledger; correlations never decide.</p></div>
    </div>
  </section>

  <section class="section">
    <div class="section-head"><h2>Bring any model</h2></div>
    <div class="grid g3">
      <div class="card"><h3>Hugging Face</h3><p>Any model id (<code>microsoft/Phi-3-mini-4k-instruct</code>) or a local folder. Runs on your GPU; one model at a time to fit small cards.</p></div>
      <div class="card"><h3>OpenAI-compatible APIs</h3><p>Ollama, vLLM, LM Studio, llama.cpp server, OpenAI and others: give a base URL, model name and optional key. The key is never stored.</p></div>
      <div class="card"><h3>No model at all</h3><p>A deterministic mock reader shows the whole pipeline in seconds, useful for demos, CI and teaching.</p></div>
    </div>
  </section>`;

  try {
    const s = await api("/api/summary");
    const r = s.rag;
    if (!r || !r.top_interaction) { $("#compound").innerHTML = '<p class="muted">Run the RAG experiment to see live numbers.</p>'; return; }
    const t = r.top_interaction;
    const [y00, y10, y01, y11] = t.cell_means;
    const bars = [["Healthy", y00, "healthy"], [short(t.pair[0]) + " only", y10, "minor"],
                  [short(t.pair[1]) + " only", y01, "minor"], ["Both", y11, "joint"]];
    $("#compound").innerHTML = bars.map(([l, v, c]) => `
      <div class="bar-col"><span class="bar-val">${v.toFixed(2)}</span>
        <div class="bar ${c}" style="height:${Math.max(4, v * 160)}px"></div>
        <span class="bar-lab">${esc(l)}</span></div>`).join("");
    $("#hero-cap").textContent = `Quality on ${r.n_queries} paired questions, ${t.config}. Interaction I = ${fmt(t.I)} (95% CI ${fmt(t.ci[0])} … ${fmt(t.ci[1])}).`;
    const rep = s.repair ? Object.values(s.repair) : [];
    const ia = rep.reduce((a, x) => a + (x.interaction_aware || 0), 0);
    const ex = rep.reduce((a, x) => a + (x.exhaustive || 0), 0);
    $("#stats").innerHTML = `
      <div class="card stat"><div class="num bad">${fmt(t.I, 2)}</div><div class="lab">extra quality lost when both defects co-occur</div></div>
      <div class="card stat"><div class="num">${r.n_supported}<span class="muted" style="font-size:18px"> / ${r.n_pairs}</span></div><div class="lab">pair × configuration interactions supported (Holm)</div></div>
      <div class="card stat"><div class="num">${r.n_shifts}</div><div class="lab">interactions that shift when the configuration changes</div></div>
      <div class="card stat"><div class="num good">${ex ? (ex / Math.max(ia, 1)).toFixed(0) + "×" : "–"}</div><div class="lab">fewer replay verifications than brute-force repair search</div></div>`;
  } catch (e) {
    $("#compound").innerHTML = `<p class="muted">Live numbers unavailable (${esc(e.message)}).</p>`;
  }
};

/* ---- evaluate any model */
pages.evaluate = async (el) => {
  const saved = store.get("eval-form", { backend: "hf", model: "Qwen/Qwen2.5-0.5B-Instruct", base_url: "http://localhost:11434/v1", n_questions: 60, design: "pairwise", top_k: 3, prompt: "P1", theta: 0.8 });
  el.innerHTML = `
  <div class="section-head"><div><h2>Evaluate a model</h2>
    <p class="muted" style="margin:0">Run the full fault-interaction analysis on any model: 6 injected faults, paired design, Holm-controlled verdicts, verified minimal repair.</p></div></div>
  <div class="grid g2" style="align-items:start">
    <form class="card" id="evalform" autocomplete="off">
      <div class="field"><label>Model source</label>
        <div class="seg" id="backend">
          <button type="button" data-b="hf">Hugging Face / local</button>
          <button type="button" data-b="openai">OpenAI-compatible API</button>
          <button type="button" data-b="mock">Mock reader</button>
        </div></div>
      <div class="field" id="f-model"><label for="model">Model</label>
        <input type="text" id="model" placeholder="e.g. Qwen/Qwen2.5-1.5B-Instruct or D:\\models\\my-model">
        <div class="hint" id="model-hint"></div></div>
      <div class="field" id="f-url"><label for="base_url">Base URL</label>
        <input type="text" id="base_url" placeholder="http://localhost:11434/v1">
        <div class="hint">Ollama: http://localhost:11434/v1 (from Docker: http://host.docker.internal:11434/v1) · LM Studio: http://localhost:1234/v1 · vLLM: http://localhost:8001/v1 · OpenAI: https://api.openai.com/v1</div></div>
      <div class="field" id="f-key"><label for="api_key">API key <span class="muted">(optional)</span></label>
        <input type="password" id="api_key" placeholder="sk-…">
        <div class="hint">Sent once to the local server, kept in memory, never written to disk.</div></div>
      <div class="row">
        <div class="field"><label for="n_questions">Questions: <span id="nq-val"></span></label>
          <input type="range" id="n_questions" min="20" max="240" step="10" style="width:100%"></div>
        <div class="field"><label for="design">Design</label>
          <select id="design"><option value="pairwise">Pairwise (22 cells)</option><option value="full">Full factorial (64 cells)</option></select></div>
      </div>
      <div class="row">
        <div class="field"><label for="top_k">Retriever top-k</label><select id="top_k"><option>3</option><option>5</option></select></div>
        <div class="field"><label for="prompt">Prompt template</label><select id="prompt"><option value="P1">P1 · terse</option><option value="P2">P2 · careful</option></select></div>
        <div class="field"><label for="theta">Quality bar θ</label><input type="number" id="theta" min="0.1" max="1" step="0.05"></div>
      </div>
      <p class="small muted" id="cost-est"></p>
      <button class="btn primary" id="go" type="submit">Run evaluation</button>
      <div id="job" style="margin-top:16px"></div>
    </form>
    <div class="card"><div class="section-head" style="margin-bottom:8px"><h3 style="margin:0">Evaluated models</h3>
      <button class="btn" id="refresh" type="button" style="padding:5px 10px">Refresh</button></div>
      <div id="history">${loading()}</div></div>
  </div>
  <div id="eval-result" class="section"></div>`;

  let backend = saved.backend;
  const setBackend = (b) => {
    backend = b;
    for (const x of el.querySelectorAll("#backend button")) x.classList.toggle("on", x.dataset.b === b);
    $("#f-model").style.display = b === "mock" ? "none" : "";
    $("#f-url").style.display = b === "openai" ? "" : "none";
    $("#f-key").style.display = b === "openai" ? "" : "none";
    $("#model").placeholder = b === "openai" ? "e.g. llama3.2, qwen2.5:7b, gpt-4o-mini" : "e.g. Qwen/Qwen2.5-1.5B-Instruct or D:\\models\\my-model";
    $("#model-hint").textContent = b === "hf" ? "Downloads on first use into the Hugging Face cache. Needs enough GPU memory (≈2 GB per 1B parameters in fp16)." : "The model name as the endpoint knows it.";
    estimate();
  };
  for (const x of el.querySelectorAll("#backend button")) x.addEventListener("click", () => setBackend(x.dataset.b));
  for (const k of ["model", "base_url", "n_questions", "design", "top_k", "prompt", "theta"]) {
    $("#" + k).value = saved[k];
    $("#" + k).addEventListener("input", estimate);
  }
  function estimate() {
    const n = +$("#n_questions").value, cells = $("#design").value === "full" ? 64 : 22;
    $("#nq-val").textContent = n;
    $("#cost-est").textContent = backend === "mock" ? "Takes a few seconds." :
      `≈ ${(n * cells).toLocaleString()} pipeline runs; repeated prompts are cached, so roughly ${(n * (cells === 64 ? 16 : 11)).toLocaleString()} model calls.`;
  }
  setBackend(backend);

  $("#evalform").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const body = { backend, model: $("#model").value.trim(), base_url: $("#base_url").value.trim(),
      api_key: $("#api_key").value || null, n_questions: +$("#n_questions").value, design: $("#design").value,
      top_k: +$("#top_k").value, prompt: $("#prompt").value, theta: +$("#theta").value };
    const { api_key, ...persist } = body; store.set("eval-form", persist);
    $("#go").disabled = true;
    try {
      const { job_id } = await api("/api/evaluate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      $("#api_key").value = "";
      poll(job_id);
    } catch (e) { $("#job").innerHTML = `<p class="err">${esc(e.message)}</p>`; $("#go").disabled = false; }
  });

  async function poll(id) {
    let j;
    try { j = await api("/api/evaluate/" + id); } catch (e) { $("#job").innerHTML = `<p class="err">${esc(e.message)}</p>`; $("#go").disabled = false; return; }
    $("#job").innerHTML = `<div class="small" style="margin-bottom:6px"><b>${esc(j.model)}</b> · ${esc(j.status)}</div>
      <div class="progress"><div style="width:${(j.progress * 100).toFixed(0)}%"></div></div>`;
    if (j.status === "done") { $("#go").disabled = false; renderEval($("#eval-result"), j.result); loadHistory(); $("#eval-result").scrollIntoView({ behavior: "smooth" }); return; }
    if (j.status === "error") { $("#job").innerHTML += `<p class="err" style="margin-top:8px">${esc(j.error)}</p>`; $("#go").disabled = false; return; }
    setTimeout(() => poll(id), 1500);
  }

  async function loadHistory() {
    try {
      const rows = await api("/api/evaluations");
      if (!rows.length) { $("#history").innerHTML = '<p class="muted small">None yet. Your evaluations will be listed here for comparison.</p>'; return; }
      $("#history").innerHTML = `<div class="table-wrap"><table><thead><tr><th>Model</th><th class="num">Healthy Q</th><th>Strongest interaction</th><th></th></tr></thead><tbody>
        ${rows.map((r) => { const s = [...r.supported].sort((a, b) => a.I - b.I)[0];
          return `<tr><td><b>${esc(r.model.replace(/^openai-compat:/, ""))}</b><div class="muted small">${esc(r.backend || "")} · ${r.n_questions} q</div></td>
          <td class="num">${r.healthy_quality.toFixed(3)}</td>
          <td>${s ? `${esc(short(s.pair[0]))} × ${esc(short(s.pair[1]))} <span class="mono">${fmt(s.I, 2)}</span>` : '<span class="muted">none</span>'}</td>
          <td><button class="btn" data-f="${esc(r.file)}" style="padding:4px 9px">View</button></td></tr>`; }).join("")}
        </tbody></table></div>`;
      for (const b of el.querySelectorAll("#history button[data-f]")) b.addEventListener("click", async () => {
        renderEval($("#eval-result"), await api("/api/evaluations/" + encodeURIComponent(b.dataset.f)));
        $("#eval-result").scrollIntoView({ behavior: "smooth" });
      });
    } catch (e) { $("#history").innerHTML = `<p class="err small">${esc(e.message)}</p>`; }
  }
  $("#refresh").addEventListener("click", loadHistory);
  loadHistory();
};

function renderEval(el, r) {
  const names = Object.keys(r.main_effects);
  const rep = r.repair;
  el.innerHTML = `
  <div class="section-head"><div><h2>${esc(r.model.replace(/^openai-compat:/, ""))}</h2>
    <p class="muted" style="margin:0">${r.n_questions} questions · ${r.cells} cells (${esc(r.design)}) · top-${r.top_k} · prompt ${esc(r.prompt)} · ${Math.round(r.seconds)} s</p></div>
    ${r.release_decision_healthy ? `<span class="pill ${r.release_decision_healthy.decision === "RELEASE" ? "good" : r.release_decision_healthy.decision === "REJECT" ? "bad" : "warn"}">healthy app: ${esc(r.release_decision_healthy.decision)}</span>` : ""}</div>
  <div class="grid g4">
    <div class="card stat"><div class="num">${r.healthy_quality.toFixed(3)}</div><div class="lab">quality with no faults</div></div>
    <div class="card stat"><div class="num ${r.supported.length ? "bad" : "good"}">${r.supported.length}</div><div class="lab">supported interactions of ${r.pairs_tested} pairs</div></div>
    <div class="card stat"><div class="num">${rep.success ? rep.cost : "–"}<span class="muted" style="font-size:16px"> / ${rep.fix_all_cost}</span></div><div class="lab">cheapest verified repair vs fix-all cost</div></div>
    <div class="card stat"><div class="num">${rep.verifications}</div><div class="lab">replay verifications used</div></div>
  </div>
  <div class="grid g2 section" style="margin-top:16px">
    <div class="card"><h3>Pairwise interactions</h3>${heatmap(names, r.pairs)}</div>
    <div class="card"><h3>Single-fault effects</h3><p class="small muted">What a per-component evaluation would see.</p>${effectBars(r.main_effects)}</div>
  </div>
  <div class="card"><h3>All pairs</h3><div class="table-wrap"><table><thead><tr><th>Pair</th><th class="num">I</th><th>95% CI</th><th class="num">Holm p</th><th>Verdict</th><th>Scale</th></tr></thead><tbody>
    ${r.pairs.map((p) => `<tr><td>${esc(short(p.pair[0]))} × ${esc(short(p.pair[1]))}</td><td class="num mono">${fmt(p.I)}</td>
      <td class="mono">[${fmt(p.ci[0])}, ${fmt(p.ci[1])}]</td><td class="num mono">${p.p_adj < 0.001 ? p.p_adj.toExponential(1) : p.p_adj.toFixed(3)}</td>
      <td>${verdictPill(p.verdict)}</td><td>${p.logit_consistent ? '<span class="muted small">consistent</span>' : '<span class="pill warn">scale-dependent</span>'}</td></tr>`).join("")}
  </tbody></table></div></div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h3>Minimal verified repair</h3>
      ${rep.success ? rep.sets.map((s) => `<div class="docs-list">${s.map((x) => `<span class="pill info">fix ${esc(short(x))}</span>`).join("")}</div>`).join('<div class="small muted">or (same cost)</div>')
        + `<p class="small muted" style="margin-top:8px">Verified mean quality ${rep.verified_mean.toFixed(3)} ≥ θ = ${r.theta}, with the remaining faults still present.</p>`
        : '<p class="muted">No repair reached the quality bar with a verified lower confidence bound.</p>'}</div>
    <div class="card"><h3>Sample answers (no faults)</h3><div class="table-wrap"><table><tbody>
      ${(r.samples || []).map((s) => `<tr><td class="small">${esc(s.question)}</td><td class="small"><b>${esc(s.answer)}</b><div class="muted">gold: ${esc(s.gold)}</div></td><td class="num">${s.score.toFixed(2)}</td></tr>`).join("")}
    </tbody></table></div></div>
  </div>`;
}

/* ---- playground */
pages.playground = async (el) => {
  el.innerHTML = loading("Loading questions…");
  let meta;
  try { meta = await api("/api/playground/meta"); } catch (e) { el.innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  const st = store.get("play", { qid: "q0000", config: "C1", backend: "mock", faults: ["retrieval_degradation", "context_truncation"], model: "", base_url: "http://localhost:11434/v1" });
  el.innerHTML = `
  <div class="section-head"><div><h2>Playground</h2>
    <p class="muted" style="margin:0">Pick a question, switch faults on, and compare the answer with the healthy pipeline, side by side.</p></div></div>
  <div class="card">
    <div class="row">
      <div class="field" style="flex:3 1 320px"><label for="q">Question</label><select id="q">${meta.questions.map((q) => `<option value="${q.qid}">${esc(q.question)}</option>`).join("")}</select></div>
      <div class="field"><label for="cfg">Retriever & prompt</label><select id="cfg">${Object.entries(meta.configs).map(([k, v]) => `<option value="${k}">${k} · ${esc(v)}</option>`).join("")}</select></div>
    </div>
    <div class="field"><label>Model</label><div class="seg" id="pb">
      <button type="button" data-b="mock">Mock reader</button><button type="button" data-b="preset">Config's Qwen model</button>
      <button type="button" data-b="hf">Any Hugging Face model</button><button type="button" data-b="openai">OpenAI-compatible API</button></div></div>
    <div class="row" id="pmodel-row">
      <div class="field" id="pm-f"><label for="pm">Model</label><input type="text" id="pm" placeholder="model id / folder / endpoint model name"></div>
      <div class="field" id="pu-f"><label for="pu">Base URL</label><input type="text" id="pu"></div>
      <div class="field" id="pk-f"><label for="pk">API key (optional)</label><input type="password" id="pk"></div>
    </div>
    <label>Faults</label>
    <div class="faults" id="faults">${meta.faults.map((f) => `<label class="fault" data-f="${f.name}"><input type="checkbox" value="${f.name}">
      <div><b>${esc(short(f.name))}</b><span>${esc(f.description)}${f.severity < 1 ? ` · fires on ${Math.round(f.severity * 100)}% of questions` : ""}</span></div></label>`).join("")}</div>
    <div style="margin-top:14px"><button class="btn primary" id="run">Run</button> <span class="small muted" id="runmsg"></span></div>
  </div>
  <div id="pout" class="section"></div>`;
  $("#q").value = st.qid; $("#cfg").value = st.config; $("#pm").value = st.model; $("#pu").value = st.base_url;
  let backend = st.backend;
  const setB = (b) => {
    backend = b;
    for (const x of el.querySelectorAll("#pb button")) x.classList.toggle("on", x.dataset.b === b);
    $("#pmodel-row").style.display = (b === "hf" || b === "openai") ? "" : "none";
    $("#pu-f").style.display = $("#pk-f").style.display = b === "openai" ? "" : "none";
  };
  for (const x of el.querySelectorAll("#pb button")) x.addEventListener("click", () => setB(x.dataset.b));
  setB(backend);
  for (const box of el.querySelectorAll("#faults input")) {
    box.checked = st.faults.includes(box.value);
    box.closest(".fault").classList.toggle("on", box.checked);
    box.addEventListener("change", () => box.closest(".fault").classList.toggle("on", box.checked));
  }
  $("#run").addEventListener("click", async () => {
    const faults = [...el.querySelectorAll("#faults input:checked")].map((x) => x.value);
    const body = { qid: $("#q").value, config: $("#cfg").value, faults, backend, model: $("#pm").value.trim(), base_url: $("#pu").value.trim(), api_key: $("#pk").value || null };
    const { api_key, ...persist } = body; store.set("play", persist);
    $("#run").disabled = true;
    $("#runmsg").innerHTML = '<span class="spinner"></span> ' + (backend === "mock" ? "running…" : "running (first call loads the model)…");
    try { renderPlay($("#pout"), await api("/api/playground/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })); $("#runmsg").textContent = ""; }
    catch (e) { $("#runmsg").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
    $("#run").disabled = false;
  });
};

function playSide(title, r) {
  if (!r) return `<div class="card"><h3>${esc(title)}</h3><p class="muted">Switch on at least one fault to compare.</p></div>`;
  const ok = r.score >= 0.99, mid = r.score > 0 && r.score < 0.99;
  return `<div class="card"><div class="section-head" style="margin-bottom:4px"><h3 style="margin:0">${esc(title)}</h3>
      <span class="pill ${ok ? "good" : mid ? "warn" : "bad"}">score ${r.score.toFixed(2)}</span></div>
    ${r.faults.length ? `<div class="docs-list">${r.faults.map((f) => `<span class="pill ${r.fired[f] ? "bad" : "neutral"}" title="${r.fired[f] ? "fired on this question" : "did not fire on this question"}">${esc(short(f))}${r.fired[f] ? "" : " (not fired)"}</span>`).join("")}</div>` : ""}
    <div class="answer">${esc(r.answer || "∅")}</div>
    <div class="small muted">gold answer: <b>${esc(r.gold)}</b></div>
    <dl class="kv" style="margin-top:12px">
      <dt>retrieved</dt><dd><div class="docs-list">${r.retrieved.map((d) => `<span class="pill ${d.is_gold ? "good" : d.is_sibling ? "bad" : "neutral"}" title="${esc(d.doc_id)}">${esc(d.entity)}${d.is_gold ? " (gold)" : d.is_sibling ? " (look-alike)" : ""}</span>`).join("")}</div></dd>
      <dt>gold fact in context</dt><dd>${r.gold_in_context ? '<span class="pill good">yes</span>' : '<span class="pill bad">no, lost</span>'}</dd>
      <dt>context</dt><dd>${r.context_chars.toLocaleString()} characters</dd>
      ${r.memory.length ? `<dt>memory</dt><dd class="small">${esc(r.memory.join(" "))}</dd>` : ""}
      <dt>raw model output</dt><dd class="small mono">${esc(r.raw_answer)}</dd>
    </dl>
    <details style="margin-top:10px"><summary class="small">Prompt & context the model saw</summary>
      <pre class="ctx">${esc(r.system_prompt)}\n\n${esc(r.context)}</pre></details></div>`;
}
function renderPlay(el, d) {
  const known = (d.known_interactions || []).map((k) => `<div class="callout ${k.verdict === "interaction_supported" ? "" : "info"}">
      <b>${esc(short(k.pair[0]))} × ${esc(short(k.pair[1]))}</b> in ${esc(d.config)} (Qwen preset, ${k.n} questions):
      I = <b>${fmt(k.I)}</b> [${fmt(k.ci[0])}, ${fmt(k.ci[1])}] → ${verdictPill(k.verdict)}</div>`).join("");
  el.innerHTML = `<p class="small muted">${esc(d.question)} · ${esc(d.config_label)} · model <span class="mono">${esc(d.model || d.backend)}</span></p>
    ${known}
    <div class="compare">${playSide("Healthy pipeline", d.healthy)}${playSide("With your faults", d.faulty)}</div>
    <p class="small muted" style="margin-top:10px">One question is an anecdote, not evidence. Interactions are established on the
    <a href="#/evaluate">Evaluate</a> page or in the <a href="#/results">results</a>, over hundreds of paired questions.</p>`;
}

/* ---- research results dashboard */
pages.results = async (el) => {
  el.innerHTML = loading("Loading results…");
  let benches;
  try { benches = await api("/api/benchmarks"); } catch (e) { benches = []; }
  if (!benches.length) { el.innerHTML = noResults("results"); return; }
  let bench = store.get("res-bench", benches[0].id);
  if (!benches.some((b) => b.id === bench)) bench = benches[0].id;
  const B = benches.find((b) => b.id === bench);
  let an;
  try { an = await api(`/api/benchmarks/${bench}/analysis`); } catch (e) { el.innerHTML = noResults("results"); return; }
  const configs = Object.keys(an.baseline).sort();
  const names = Object.keys(an.mains[configs[0]]);
  const [rep, dec, led] = await Promise.all([
    api(`/api/benchmarks/${bench}/repairs`).catch(() => null), api(`/api/benchmarks/${bench}/decisions`).catch(() => null),
    bench === "rag" ? api("/ledger?limit=12").catch(() => null) : Promise.resolve(null)]);
  const tool = null;
  let cur = store.get("res-config-" + bench, configs[0]);
  if (!configs.includes(cur)) cur = configs[0];
  el.innerHTML = `
  <div class="tabs" id="btabs" style="margin-bottom:18px">${benches.map((b) => `<button class="btn ${b.id === bench ? "primary" : ""}" data-b="${b.id}">${esc(b.label)}</button>`).join("")}</div>
  <div class="section-head"><div><h2>${esc(B.label)}</h2>
    <p class="muted" style="margin:0">${esc(B.blurb)} · Holm-controlled.</p></div>
    <div class="tabs" id="ctabs">${configs.map((c) => `<button class="btn" data-c="${c}">${c}</button>`).join("")}</div></div>
  <div id="cfgview"></div>
  <div class="section"><div class="card"><h3>Configuration shifts (ΔI relative to ${esc(configs[0])})</h3>
    <p class="small muted">Change one thing at a time. A supported shift means the interaction itself changed, not just the average.</p>
    <div class="table-wrap"><table><thead><tr><th>Change</th><th>Pair</th><th class="num">I before</th><th class="num">I after</th><th class="num">ΔI</th><th>95% CI</th><th>Verdict</th></tr></thead><tbody>
    ${an.shifts.filter((s) => s.verdict === "interaction_supported" || Math.abs(s.delta) > 0.05).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).map((s) => `
      <tr><td>${esc(s.from)} → ${esc(s.to)}</td><td>${esc(short(s.pair[0]))} × ${esc(short(s.pair[1]))}</td><td class="num mono">${fmt(s.I_from)}</td><td class="num mono">${fmt(s.I_to)}</td>
      <td class="num mono"><b>${fmt(s.delta)}</b></td><td class="mono">[${fmt(s.ci[0])}, ${fmt(s.ci[1])}]</td><td>${s.verdict === "interaction_supported" ? '<span class="pill bad">shift supported</span>' : verdictPill(s.verdict)}</td></tr>`).join("") || '<tr><td colspan="7" class="muted">No material shifts.</td></tr>'}
    </tbody></table></div></div></div>
  ${dec ? `<div class="section"><div class="card"><h3>Release decisions</h3><div class="table-wrap"><table><thead><tr><th>Config</th><th>Active faults</th><th>Decision</th><th class="num">Mean</th><th>Bounds</th><th>Why</th></tr></thead><tbody>
    ${dec.map((d) => `<tr><td>${esc(d.config)}</td><td>${d.active_faults.length ? d.active_faults.map((f) => esc(short(f))).join(" + ") : '<span class="muted">none</span>'}</td>
      <td><span class="pill ${d.decision === "RELEASE" ? "good" : d.decision === "REJECT" ? "bad" : "warn"}">${esc(d.decision)}</span></td>
      <td class="num mono">${d.mean.toFixed(3)}</td><td class="mono small">[${d.lcb.toFixed(3)}, ${d.ucb.toFixed(3)}]</td><td class="small muted">${esc(d.reasons[0] || "")}</td></tr>`).join("")}
    </tbody></table></div></div></div>` : ""}
  ${tool ? `<div class="section"><div class="card"><h3>Generalisation: tool-using workflow</h3>
    <p class="small muted">Lookup + calculator tools. Here interactions are sub-additive and appear only with the larger model.</p>
    <div class="grid g2">${Object.keys(tool.baseline).map((c) => `<div><b>${esc(c)}</b> <span class="muted small">healthy ${tool.baseline[c].toFixed(3)}</span>
      ${heatmap(Object.keys(tool.mains[c]), tool.pairs.filter((p) => p.config === c))}</div>`).join("")}</div></div></div>` : ""}
  ${led ? `<div class="section"><div class="card"><div class="section-head" style="margin-bottom:6px"><h3 style="margin:0">Evidence ledger</h3>
    <span class="pill ${led.chain_valid ? "good" : "bad"}">${led.chain_valid ? "hash chain verified" : "hash chain BROKEN"}</span></div>
    <p class="small muted">${Object.entries(led.counts).map(([k, v]) => `${esc(k)}: <b>${v}</b>`).join(" · ")}. Correlational findings are recorded but never used to decide.</p>
    <div class="table-wrap"><table><thead><tr><th>#</th><th>Label</th><th>Claim</th></tr></thead><tbody>
    ${led.entries.slice().reverse().map((e) => `<tr><td class="mono small">${e.seq}</td><td><span class="pill ${e.label === "EXPERIMENTALLY_SUPPORTED" ? "good" : e.label === "CORRELATIONAL" ? "info" : "warn"}">${esc(e.label.toLowerCase().replace(/_/g, " "))}</span></td><td class="small">${esc(e.claim)}</td></tr>`).join("")}
    </tbody></table></div></div></div>` : ""}`;

  for (const b of el.querySelectorAll("#btabs button")) b.addEventListener("click", () => { store.set("res-bench", b.dataset.b); pages.results(el); });
  const draw = (c) => {
    cur = c; store.set("res-config-" + bench, c);
    for (const b of el.querySelectorAll("#ctabs button")) b.classList.toggle("primary", b.dataset.c === c);
    const pairs = an.pairs.filter((p) => p.config === c);
    const r = rep && rep[c];
    $("#cfgview").innerHTML = `
    <div class="grid g4">
      <div class="card stat"><div class="num">${an.baseline[c].toFixed(3)}</div><div class="lab">healthy quality</div></div>
      <div class="card stat"><div class="num bad">${pairs.filter((p) => p.verdict === "interaction_supported").length}</div><div class="lab">supported interactions</div></div>
      <div class="card stat"><div class="num good">${pairs.filter((p) => p.verdict === "no_interaction").length}</div><div class="lab">pairs proven additive</div></div>
      <div class="card stat"><div class="num">${pairs.filter((p) => p.verdict === "inconclusive").length}</div><div class="lab">inconclusive (abstain)</div></div>
    </div>
    <div class="grid g2" style="margin-top:16px">
      <div class="card"><h3>Interaction map · ${esc(c)}</h3>${heatmap(names, pairs)}</div>
      <div class="card"><h3>Single-fault effects · ${esc(c)}</h3><p class="small muted">What per-component evaluation reports.</p>${effectBars(an.mains[c])}</div>
    </div>
    ${r ? `<div class="card" style="margin-top:16px"><h3>Repair with all six faults present (θ = ${r.theta ?? 0.8})</h3><div class="table-wrap"><table><thead><tr><th>Strategy</th><th class="num">Cost</th><th class="num">Replay verifications</th><th>Repair set(s)</th></tr></thead><tbody>
      ${Object.entries(r).filter(([k, v]) => k !== "optimum_point_estimate" && v && typeof v === "object").map(([k, v]) => `<tr ${k === "interaction_aware" ? 'style="background:var(--accent-soft)"' : ""}><td><b>${esc(k.replace(/_/g, " "))}</b></td><td class="num">${v.cost ?? "–"}</td><td class="num">${v.verifications}</td>
        <td class="small">${v.repaired.map((s) => s.map(short).map(esc).join(" + ")).join(" <span class='muted'>or</span> ")}</td></tr>`).join("")}
    </tbody></table></div></div>` : ""}`;
  };
  for (const b of el.querySelectorAll("#ctabs button")) b.addEventListener("click", () => draw(b.dataset.c));
  draw(cur);
};

/* ---- open dataset */
pages.dataset = async (el) => {
  el.innerHTML = loading("Loading dataset index…");
  let d;
  try { d = await api("/api/dataset"); } catch (e) {
    el.innerHTML = `<div class="card empty"><h3>Dataset not built yet</h3><p>Run <code>python experiments/build_dataset.py</code>.</p></div>`; return; }
  const kb = (b) => b > 1e6 ? (b / 1e6).toFixed(1) + " MB" : (b / 1e3).toFixed(1) + " kB";
  el.innerHTML = `
  <div class="section-head"><div><h2>CausalFault-Bench</h2>
    <p class="muted" style="margin:0">Open dataset: per-question outcomes of LLM applications under every combination of injected component faults. Licence: ${esc(d.license)}.</p></div>
    <a class="btn primary" href="/dataset-files/README.md" target="_blank" rel="noopener">Dataset card</a></div>
  <div class="grid g4">
    <div class="card stat"><div class="num">${d.total_rows.toLocaleString()}</div><div class="lab">executions (rows)</div></div>
    ${Object.entries(d.subsets).map(([k, v]) => `<div class="card stat"><div class="num" style="font-size:24px">${v.toLocaleString()}</div><div class="lab">${esc(k)}</div></div>`).join("")}
  </div>
  <div class="grid g2 section" style="align-items:start">
    <div class="card"><h3>Load it (standard library only)</h3>
<pre>import json
rows = [json.loads(l) for l in open("outcomes/hotpotqa_rag.jsonl", encoding="utf-8")]
# each row: benchmark, config, model, faults, qid, question, gold, answer, score</pre>
      <p class="small muted"><code>load_example.py</code> in the release re-estimates an interaction with a confidence interval in about 20 lines.</p></div>
    <div class="card"><h3>Uses</h3><ul class="small" style="color:var(--ink-2);padding-left:18px;margin:0">
      <li>Fault-interaction estimation and configuration-shift tests</li>
      <li>Benchmarking root-cause analysis and attribution methods against full-factorial ground truth</li>
      <li>Experiment-planning research: replay any subset of fault cells</li>
      <li>Minimal-repair search: every repair set is a recorded cell</li></ul></div>
  </div>
  <div class="card"><h3>Files</h3><div class="table-wrap"><table><thead><tr><th>File</th><th class="num">Size</th><th>SHA-256</th></tr></thead><tbody>
    ${d.files.map((f) => `<tr><td><a href="/dataset-files/${encodeURI(f.path)}" download>${esc(f.path)}</a></td><td class="num">${kb(f.bytes)}</td><td class="mono small muted">${esc(f.sha256.slice(0, 16))}…</td></tr>`).join("")}
  </tbody></table></div></div>`;
};

/* ---- docs */
pages.docs = async (el) => {
  el.innerHTML = `
  <div class="section-head"><h2>Getting started</h2></div>
  <div class="grid g2" style="align-items:start">
    <div class="card"><h3>Run locally</h3>
      <pre>conda activate dl            # or any Python 3.11 env
pip install -e ".[dev,api,llm]"
python main.py serve         # this website: http://127.0.0.1:8000</pre>
      <h3>Run with Docker</h3>
      <pre>docker compose up api        # website + API on http://localhost:8000
docker compose run --rm test # 30 tests
docker compose run --rm demo # full pipeline on CPU, mock reader
docker compose run --rm gpu  # real-LLM experiments (NVIDIA GPU)</pre></div>
    <div class="card"><h3>Evaluate any model from the command line</h3>
      <pre># Hugging Face id or local folder (GPU if available)
python experiments/evaluate_model.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct

# Ollama / vLLM / LM Studio / OpenAI (OpenAI-compatible)
python experiments/evaluate_model.py --backend openai \\
    --base-url http://localhost:11434/v1 --model llama3.2

# API key from an environment variable (never stored)
python experiments/evaluate_model.py --backend openai \\
    --base-url https://api.openai.com/v1 --model gpt-4o-mini \\
    --api-key-env OPENAI_API_KEY</pre></div>
    <div class="card"><h3>Reproduce the research</h3>
      <pre>python main.py verify      # check the models, GPU, VRAM
python main.py all         # every experiment, then the report
python main.py report      # results/REPORT.md</pre></div>
    <div class="card"><h3>Use it from Python</h3>
      <pre>from causalfault.rag.llm import make_llm
from causalfault.core.evaluate import evaluate_model

llm = make_llm("hf", "Qwen/Qwen2.5-0.5B-Instruct")
report = evaluate_model(llm, n_questions=60)
print(report["supported"])</pre>
      <p class="small muted">Full HTTP API: <a href="/docs" target="_blank" rel="noopener">/docs</a> (OpenAPI).</p></div>
  </div>
  <div class="section card"><h3>What the six injected faults are</h3><div id="faultlist">${loading()}</div></div>`;
  try {
    const m = await api("/api/playground/meta");
    $("#faultlist").innerHTML = `<div class="table-wrap"><table><thead><tr><th>Fault</th><th>Component</th><th>What it does</th></tr></thead><tbody>
      ${m.faults.map((f) => `<tr><td><b>${esc(short(f.name))}</b></td><td>${esc(f.component)}</td><td class="small">${esc(f.description)}${f.severity < 1 ? ` (fires on ${Math.round(f.severity * 100)}% of questions)` : ""}</td></tr>`).join("")}</tbody></table></div>`;
  } catch (e) { $("#faultlist").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
};

/* ------------------------------------------------------------------ router */
async function route() {
  const name = (location.hash.replace(/^#\/?/, "").split("?")[0] || "home");
  const page = pages[name] ? name : "home";
  for (const a of document.querySelectorAll("#nav a")) a.classList.toggle("active", a.dataset.route === page);
  const el = $("#app");
  el.innerHTML = "";
  window.scrollTo(0, 0);
  try { await pages[page](el); } catch (e) { el.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}
addEventListener("hashchange", route);
route();
