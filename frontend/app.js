/* AI Benchmark Lab — frontend logic (vanilla JS, no external deps) */
"use strict";

const App = (() => {
  const api = async (path, opts = {}) => {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  };
  const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (n, d = 2) => (n === null || n === undefined || isNaN(n)) ? "—" : Number(n).toFixed(d);
  const gb = (b) => (b === null || b === undefined) ? "—" : (b / 1e9).toFixed(2) + " GB";

  function toast(msg, type = "") {
    const t = document.createElement("div");
    t.className = "toast " + type;
    t.textContent = msg;
    $("toasts").appendChild(t);
    setTimeout(() => t.remove(), 4200);
  }

  // ---------------- navigation ----------------
  function initNav() {
    document.querySelectorAll(".nav-item").forEach((el) => {
      el.onclick = () => {
        document.querySelectorAll(".nav-item").forEach((n) => n.classList.remove("active"));
        document.querySelectorAll(".page").forEach((p) => p.classList.remove("active"));
        el.classList.add("active");
        $("page-" + el.dataset.page).classList.add("active");
        const route = {
          dashboard: refreshDashboard, discover: () => {}, recommend: () => {},
          installed: loadInstalled, benchmark: () => {}, capabilities: loadCapCategories,
          queue: loadQueues, lab: () => {}, leaderboard: loadLeaderboard,
          history: loadHistory, diagnostics: loadDiagnostics,
        }[el.dataset.page];
        if (route) route();
      };
    });
  }

  // ---------------- dashboard ----------------
  let hwProfile = null;
  async function refreshHardware() {
    try {
      hwProfile = await api("/api/hardware?refresh=1");
      renderHwStats();
      renderCaps();
      renderStorage();
    } catch (e) { toast("Hardware: " + e.message, "error"); }
  }
  function renderHwStats() {
    const p = hwProfile;
    const cpu = p.cpu, ram = p.ram;
    const cards = [
      { val: cpu.cores + "c/" + cpu.threads + "t", lbl: "CPU", sub: cpu.model },
      { val: ram.total_gb + " GB", lbl: "System RAM", sub: fmt(ram.available_gb) + " GB available" },
      { val: p.gpu_count, lbl: "GPUs", sub: p.gpu.map(g => g.name).join(", ") || "none" },
      { val: p.storage.free_gb + " GB", lbl: "Model Storage Free", sub: "of " + p.storage.total_gb + " GB" },
    ];
    $("hwStats").innerHTML = cards.map(c => `
      <div class="card"><div class="stat">
        <div class="val">${esc(c.val)}</div><div class="lbl">${esc(c.lbl)}</div>
        <div class="sub truncate" title="${esc(c.sub)}">${esc(c.sub)}</div>
      </div></div>`).join("");
    $("gpuCountBadge").textContent = p.gpu_count + " GPU" + (p.gpu_count === 1 ? "" : "s");
  }
  function renderCaps() {
    const c = hwProfile.capabilities;
    const map = { cuda: "CUDA", rocm: "ROCm", vulkan: "Vulkan", cpu: "CPU" };
    $("capPills").innerHTML = Object.entries(c).map(([k, v]) =>
      `<span class="badge ${v ? "green" : ""}">${v ? "✓" : "✕"} ${map[k] || k}</span>`).join("");
  }
  function renderStorage() {
    const s = hwProfile.storage;
    const pct = (s.used_bytes / s.total_bytes) * 100;
    $("storageMon").innerHTML = `
      <div class="kv"><div class="k">Free</div><div>${s.free_gb} GB</div>
      <div class="k">Used</div><div>${(s.used_gb || (s.total_gb - s.free_gb)).toFixed(1)} GB (${pct.toFixed(0)}%)</div></div>
      <div class="progress" style="margin-top:8px"><span style="width:${pct}%"></span></div>`;
  }
  async function refreshDashboard() {
    await refreshHardware();
    await tickTelemetry();
  }

  let teleTimer = null;
  async function tickTelemetry() {
    try {
      const t = await api("/api/telemetry");
      renderGpuMon(t.gpus);
      renderSysMon(t);
    } catch (e) { /* ignore */ }
  }
  function renderGpuMon(gpus) {
    if (!gpus || !gpus.length) { $("gpuMon").innerHTML = '<div class="empty">No GPU telemetry available.</div>'; return; }
    $("gpuMon").innerHTML = gpus.map(g => {
      const vp = g.vram_total_mb ? (g.vram_used_mb / g.vram_total_mb) * 100 : 0;
      const up = g.utilization_pct || 0;
      const tp = g.temperature_c ? Math.min(100, (g.temperature_c / 90) * 100) : 0;
      return `<div class="gpu-card">
        <div class="top"><span class="name">GPU ${g.index} · ${esc(g.name)}</span>
          <span class="badge ${g.utilization_pct > 50 ? "green" : ""}">${fmt(g.utilization_pct, 0)}% util</span></div>
        <div class="dim" style="font-size:11px">VRAM ${fmt(g.vram_used_mb, 0)} / ${fmt(g.vram_total_mb, 0)} MB</div>
        <div class="meter vram"><span style="width:${vp}%"></span></div>
        <div class="dim" style="font-size:11px">Temp ${fmt(g.temperature_c, 0)}°C · Power ${fmt(g.power_draw_w, 0)}W / ${fmt(g.power_limit_w, 0)}W</div>
        <div class="meter temp"><span style="width:${tp}%"></span></div>
      </div>`;
    }).join("");
  }
  function renderSysMon(t) {
    const cpu = t.cpu || {}, ram = t.ram || {};
    $("sysMon").innerHTML = `
      <div class="kv">
        <div class="k">CPU Util</div><div>${fmt(cpu.utilization_pct, 1)}%</div>
        <div class="k">RAM Used</div><div>${gb(ram.used_bytes)} (${fmt(ram.used_pct, 1)}%)</div>
        <div class="k">RAM Avail</div><div>${gb(ram.available_bytes)}</div>
      </div>
      <div class="progress green" style="margin-top:8px"><span style="width:${ram.used_pct || 0}%"></span></div>`;
  }

  // ---------------- discovery ----------------
  let discTab = "huggingface";
  const DISC_TABS = ["huggingface", "ollama", "lmstudio", "ollama_library", "openai_compatible"];
  function renderDisc() {
    const items = (window.__disc && window.__disc[discTab]) || [];
    if (!items.length) { $("discResults").innerHTML = `<div class="empty">No ${discTab} models.</div>`; return; }
    $("discResults").innerHTML = `<table><thead><tr><th>Name</th><th>Params</th><th>Quant</th><th>Size</th><th>License</th><th>Source</th></tr></thead><tbody>` +
      items.map(m => `<tr>
        <td class="truncate" title="${esc(m.url || m.name)}">${m.url ? `<a href="${esc(m.url)}" target="_blank" rel="noopener">${esc(m.name)}</a>` : esc(m.name)}</td>
        <td class="num">${m.parameter_count_b ? fmt(m.parameter_count_b, 1) + "B" : "—"}</td>
        <td>${esc(m.quantization || (m.quantizations || []).join(",") || "—")}</td>
        <td class="num">${m.size_bytes ? (m.size_bytes / 1e9).toFixed(2) + "GB" : (m.total_size_bytes ? (m.total_size_bytes / 1e9).toFixed(2) + "GB" : "—")}</td>
        <td>${esc(m.license || "—")}</td>
        <td><span class="badge">${esc(m.source)}</span></td></tr>`).join("") + "</tbody></table>";
  }
  async function discover() {
    const q = $("discQuery").value;
    $("discResults").innerHTML = '<div class="empty">Querying live sources…</div>';
    try {
      const res = await post("/api/discover", { query: q, hf: true, ollama_library: $("discOllamaLib").checked });
      window.__disc = res;
      $("discTabs").innerHTML = DISC_TABS.map(t =>
        `<div class="tab ${t === discTab ? "active" : ""}" data-tab="${t}">${t.replace(/_/g, " ")} (${(res.counts?.[t] || 0)})</div>`).join("");
      document.querySelectorAll("#discTabs .tab").forEach(el => el.onclick = () => { discTab = el.dataset.tab; renderDisc(); });
      renderDisc();
      if (Object.values(res.errors || {}).some(Boolean)) toast("Some sources reported errors (see Diagnostics).", "error");
    } catch (e) { $("discResults").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }

  // ---------------- recommendations ----------------
  async function recommend() {
    const body = {
      priority: $("recPriority").value,
      context: parseInt($("recContext").value) || 8192,
      limit: parseInt($("recLimit").value) || 8,
      sources: ["ollama", "lmstudio", "huggingface", "catalog"],
    };
    $("recResults").innerHTML = '<div class="empty">Computing hardware-aware recommendations…</div>';
    try {
      const res = await post("/api/recommend", body);
      const recs = res.recommendations || [];
      if (!recs.length) { $("recResults").innerHTML = '<div class="empty">No candidates. Run discovery first.</div>'; return; }
      const clsBadge = { full_gpu: "green", multi_gpu: "cyan", hybrid: "yellow", cpu: "orange", insufficient: "red", unknown: "" };
      $("recResults").innerHTML = recs.map((r, i) => {
        const ev = r.classification.evidence || {};
        const chips = [];
        if (ev.estimated_total_gb != null) chips.push(`need ~${ev.estimated_total_gb}GB`);
        if (ev.weights_gb != null) chips.push(`weights ${ev.weights_gb}GB`);
        if (ev.kv_cache_gb_estimate != null) chips.push(`KV ~${ev.kv_cache_gb_estimate}GB`);
        if (ev.largest_gpu_free_gb != null) chips.push(`max GPU free ${ev.largest_gpu_free_gb}GB`);
        if (ev.gpu_count >= 2) chips.push(`${ev.gpu_count} GPUs · combined ${ev.sum_gpu_free_gb}GB`);
        return `<div class="rec-item">
          <div class="rec-rank">${i + 1}</div>
          <div class="rec-body">
            <div class="name">${esc(r.model.name)}</div>
            <div><span class="badge ${clsBadge[r.classification.class] || ""}">${esc(r.classification.label)}</span>
              <span class="badge purple">score ${fmt(r.rank_score, 1)}</span>
              <span class="badge">est. speed ${fmt(r.estimated_speed_score, 1)}</span></div>
            <div class="expl">${esc(r.explanation)}</div>
            <div class="evidence">${chips.map(c => `<span class="chip">${esc(c)}</span>`).join("")}</div>
          </div></div>`;
      }).join("") + `<p class="dim" style="font-size:12px">Hardware fingerprint: <span class="mono">${esc(res.hardware_fingerprint)}</span>. Compatibility is estimated, not a verified benchmark.</p>`;
    } catch (e) { $("recResults").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }

  // ---------------- installed ----------------
  async function loadInstalled() {
    $("installedList").innerHTML = '<div class="empty">Loading…</div>';
    try {
      const res = await api("/api/models/installed");
      if (!res.length) { $("installedList").innerHTML = '<div class="empty">No installed models detected.</div>'; return; }
      $("installedList").innerHTML = `<table><thead><tr><th>Name</th><th>Source</th><th>Params</th><th>Quant</th><th>Size</th><th></th></tr></thead><tbody>` +
        res.map(m => `<tr>
          <td class="truncate" title="${esc(m.name)}">${esc(m.name)}</td>
          <td><span class="badge">${esc(m.source)}</span></td>
          <td class="num">${m.parameter_count_b ? fmt(m.parameter_count_b, 1) + "B" : "—"}</td>
          <td>${esc(m.quantization || "—")}</td>
          <td class="num">${m.size_bytes ? (m.size_bytes / 1e9).toFixed(2) + "GB" : "—"}</td>
          <td>${m.source === "ollama" ? `<button class="btn sm danger" onclick="App.confirmDelete('${esc(m.name)}')">Delete</button>` : ""}</td>
        </tr>`).join("") + "</tbody></table>";
    } catch (e) { $("installedList").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }
  async function confirmDelete(name) {
    if (!confirm(`Delete model "${name}"? This cannot be undone.`)) return;
    try {
      const r = await post("/api/models/delete", { name, source: "ollama", confirm: true });
      toast(r.message, r.ok ? "success" : "error");
      loadInstalled();
    } catch (e) { toast(e.message, "error"); }
  }

  // ---------------- downloads ----------------
  let dlJobId = null;
  function onDlSourceChange() {
    const hf = $("dlSource").value === "huggingface";
    $("dlHfRow").style.display = hf ? "flex" : "none";
  }
  async function startDownload() {
    const source = $("dlSource").value;
    const body = { source, confirm: true, base_url: "http://localhost:11434" };
    if (source === "ollama") {
      body.target = $("dlTarget").value.trim();
      if (!body.target) return toast("Enter a model name to pull.", "error");
      if (!confirm(`Download (pull) Ollama model "${body.target}"?`)) return;
    } else {
      body.repo = $("dlTarget").value.trim();
      body.filename = $("dlFilename").value.trim();
      if (!body.repo || !body.filename) return toast("Enter repo and filename.", "error");
      if (!confirm(`Download ${body.filename} from ${body.repo}?`)) return;
    }
    try {
      const res = await post("/api/download", body);
      dlJobId = res.job_id;
      $("dlProgress").innerHTML = '<div class="empty">Starting download…</div>';
      pollDownload();
    } catch (e) { toast(e.message, "error"); }
  }
  async function pollDownload() {
    if (!dlJobId) return;
    try {
      const j = await api(`/api/jobs/${dlJobId}`);
      const pct = Math.round((j.progress || 0) * 100);
      $("dlProgress").innerHTML = `
        <div class="kv"><div class="k">Status</div><div>${esc(j.status)}</div>
        <div class="k">Progress</div><div>${pct}%</div>
        <div class="k">Current</div><div>${esc(j.current || "")}</div></div>
        <div class="progress" style="margin:8px 0"><span style="width:${pct}%"></span></div>
        ${j.status === "running" ? `<button class="btn sm danger" onclick="App.cancelJob('${dlJobId}')">Cancel</button>` : ""}`;
      if (j.status === "completed") { toast("Download complete.", "success"); dlJobId = null; loadInstalled(); return; }
      if (j.status === "failed") { toast("Download failed: " + j.error, "error"); dlJobId = null; return; }
      if (j.status === "cancelled") { toast("Download cancelled.", ""); dlJobId = null; return; }
      setTimeout(pollDownload, 1200);
    } catch (e) { toast(e.message, "error"); }
  }

  // ---------------- benchmark ----------------
  let benchJobId = null, benchPoll = null;
  async function startBenchmark() {
    const body = {
      model: $("benchModel").value.trim(),
      backend: $("benchBackend").value,
      profile: $("benchProfile").value,
      trials: parseInt($("benchTrials").value) || 2,
      base_url: $("benchUrl").value.trim(),
      cold: true,
      config: {
        max_tokens: parseInt($("benchMaxTok").value) || 200,
        context: parseInt($("benchCtx").value) || 4096,
        temperature: parseFloat($("benchTemp").value) || 0.7,
      },
    };
    if (!body.model) return toast("Enter a model name.", "error");
    try {
      const res = await post("/api/benchmark", body);
      benchJobId = res.job_id;
      $("benchLive").innerHTML = '<div class="empty">Starting…</div>';
      pollBench();
    } catch (e) { toast(e.message, "error"); }
  }
  async function pollBench() {
    if (!benchJobId) return;
    try {
      const j = await api(`/api/jobs/${benchJobId}`);
      const pct = Math.round((j.progress || 0) * 100);
      $("benchLive").innerHTML = `
        <div class="kv"><div class="k">Status</div><div>${esc(j.status)}</div>
        <div class="k">Progress</div><div>${pct}%</div></div>
        <div class="progress" style="margin:10px 0"><span style="width:${pct}%"></span></div>
        <div class="code">${esc((j.log || []).map(l => l.msg).join("\n") || "running…")}</div>
        ${j.status === "running" || j.status === "paused" ? `<div style="margin-top:10px"><button class="btn sm" onclick="App.pauseJob('${benchJobId}')">Pause</button> <button class="btn sm danger" onclick="App.cancelJob('${benchJobId}')">Cancel</button></div>` : ""}`;
      if (j.status === "completed" && j.result) { renderBenchResult(j.result); benchJobId = null; return; }
      if (j.status === "failed") { toast("Benchmark failed: " + j.error, "error"); benchJobId = null; return; }
      if (j.status === "cancelled") { toast("Benchmark cancelled.", ""); benchJobId = null; return; }
      benchPoll = setTimeout(pollBench, 1000);
    } catch (e) { toast(e.message, "error"); }
  }
  function renderBenchResult(r) {
    const m = r.metrics, t = r.telemetry || {};
    const vram = Object.entries(t.per_gpu_vram_peak_mb || {}).map(([i, v]) => `GPU${i}: ${fmt(v, 0)}MB`).join(" · ") || "—";
    const temp = Object.entries(t.per_gpu_temp_peak_c || {}).map(([i, v]) => `GPU${i}: ${fmt(v, 0)}°C`).join(" · ") || "—";
    const power = Object.entries(t.per_gpu_power_peak_w || {}).map(([i, v]) => `GPU${i}: ${fmt(v, 0)}W`).join(" · ") || "—";
    const row = (k, v) => `<tr><td class="k">${k}</td><td class="mono">${v}</td></tr>`;
    $("benchResult").innerHTML = `
      <div class="grid cols-2">
        <div class="kv">
          ${row("Status", `<span class="badge ${r.status === "complete" ? "green" : "yellow"}">${esc(r.status)}</span>`)}
          ${row("Cold load", fmt(m.load_time_s) + " s")}
          ${row("Cold TTFT", fmt(m.cold_ttft_s) + " s")}
          ${row("Warm TTFT", fmt(m.warm_ttft_s) + " s")}
          ${row("Prompt processing", fmt(m.prompt_tokens_per_s, 1) + " tok/s")}
          ${row("Generation speed", "<b>" + fmt(m.gen_tokens_per_s, 1) + " tok/s</b>")}
          ${row("Gen tokens", m.gen_tokens)}
          ${row("Total duration", fmt(m.total_duration_s) + " s")}
          ${row("Total throughput", fmt(m.throughput_total_tokens_per_s, 1) + " tok/s (incl. prompt)")}
        </div>
        <div class="kv">
          ${row("Peak RAM", gb(t.ram_peak_bytes))}
          ${row("Peak CPU util", fmt(t.cpu_util_avg, 1) + "% avg")}
          ${row("Peak VRAM / GPU", vram)}
          ${row("GPU util avg", Object.entries(t.per_gpu_util_avg || {}).map(([i, v]) => `GPU${i}: ${fmt(v, 0)}%`).join(" · ") || "—")}
          ${row("Peak temp", temp)}
          ${row("Peak power", power)}
          ${row("Trials", m.trials)}
          ${row("Errors", m.errors?.length ? esc(m.errors.join("; ")) : "none")}
        </div>
      </div>
      ${m.sample_text ? `<hr/><label>Sample output</label><div class="code">${esc(m.sample_text)}</div>` : ""}`;
  }
  async function pauseJob(id) { await api(`/api/jobs/${id}/pause`, { method: "POST" }); }
  async function cancelJob(id) { await api(`/api/jobs/${id}/cancel`, { method: "POST" }); }

  // ---------------- capabilities ----------------
  const CAP_CATS = ["logical_reasoning","mathematics","programming","debugging","instruction_following","structured_json","tool_calling_text","context_retention","reading_comprehension","factual_accuracy","creative_writing","multi_step","hallucination_resistance","agentic"];
  let capSel = new Set(CAP_CATS), capJobId = null;
  function loadCapCategories() {
    $("capCategories").innerHTML = CAP_CATS.map(c =>
      `<label class="check" style="margin:0"><input type="checkbox" ${capSel.has(c) ? "checked" : ""} onchange="App.toggleCap('${c}',this.checked)"/> ${c.replace(/_/g, " ")}</label>`).join("");
  }
  function toggleCap(c, on) { on ? capSel.add(c) : capSel.delete(c); }
  async function startCapabilities() {
    const body = {
      model: $("capModel").value.trim(),
      backend: $("capBackend").value,
      config: { max_tokens: 300, temperature: 0.0, context: 4096 },
      categories: [...capSel],
    };
    if (!body.model) return toast("Enter a model name.", "error");
    try {
      const res = await post("/api/capabilities", body);
      capJobId = res.job_id;
      $("capResult").innerHTML = '<div class="empty">Running capability suite…</div>';
      pollCap();
    } catch (e) { toast(e.message, "error"); }
  }
  async function pollCap() {
    if (!capJobId) return;
    const j = await api(`/api/jobs/${capJobId}`);
    const pct = Math.round((j.progress || 0) * 100);
    $("capResult").innerHTML = `<div class="kv"><div class="k">Status</div><div>${esc(j.status)}</div><div class="k">Current</div><div>${esc(j.current || "…")}</div></div>
      <div class="progress" style="margin:10px 0"><span style="width:${pct}%"></span></div>`;
    if (j.status === "completed" && j.result) { renderCapResult(j.result); capJobId = null; return; }
    if (j.status === "failed") { toast("Suite failed: " + j.error, "error"); capJobId = null; return; }
    setTimeout(pollCap, 1000);
  }
  function renderCapResult(r) {
    const rows = r.results.map(x => `<tr>
      <td>${esc(x.category)}</td>
      <td class="num">${fmt(x.score, 2)}/${fmt(x.max_score, 0)}</td>
      <td>${x.passed ? '<span class="badge green">pass</span>' : '<span class="badge red">fail</span>'}</td>
      <td>${x.subjective ? '<span class="badge purple">subjective</span>' : '<span class="badge">objective</span>'}</td>
      <td class="truncate" title="${esc(x.response)}">${esc(x.response.slice(0, 80))}</td>
      <td class="dim" style="font-size:11px">${esc(JSON.stringify(x.scoring).slice(0, 80))}</td>
    </tr>`).join("");
    $("capResult").innerHTML = `
      <div class="grid cols-3" style="margin-bottom:14px">
        <div class="stat"><div class="val">${fmt(r.objective_pct, 1)}%</div><div class="lbl">Objective score</div></div>
        <div class="stat"><div class="val">${r.passed}/${r.total_objective}</div><div class="lbl">Objective passed</div></div>
        <div class="stat"><div class="val">${r.subjective_results.length}</div><div class="lbl">Subjective (labeled)</div></div>
      </div>
      <table><thead><tr><th>Category</th><th>Score</th><th>Result</th><th>Type</th><th>Response</th><th>Scoring</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="dim" style="font-size:12px;margin-top:10px">Subjective results are labeled and excluded from the objective score.</p>`;
  }

  // ---------------- queue ----------------
  async function createQueue() {
    const models = $("queueModels").value.split("\n").map(s => s.trim()).filter(Boolean);
    if (!models.length) return toast("Add at least one model.", "error");
    const spec = {
      models: models.map(n => ({ name: n })),
      backend: $("queueBackend").value,
      mode: $("queueMode").value,
      trials: parseInt($("queueTrials").value) || 2,
      capabilities: $("queueCap").checked,
      config: {},
      base_url: "http://localhost:11434",
    };
    try {
      const res = await post("/api/queue", { name: $("queueName").value || "queue", spec });
      toast("Queue started.", "success");
      loadQueues();
      pollQueue(res.queue_id);
    } catch (e) { toast(e.message, "error"); }
  }
  async function loadQueues() {
    try {
      const res = await api("/api/queues");
      if (!res.items.length) { $("queueList").innerHTML = '<div class="empty">No queues yet.</div>'; return; }
      $("queueList").innerHTML = res.items.map(q => `<div class="card" style="margin-bottom:10px">
        <div style="display:flex;justify-content:space-between"><b>${esc(q.name)}</b><span class="badge ${q.status === "completed" ? "green" : q.status === "failed" ? "red" : "yellow"}">${esc(q.status)}</span></div>
        <div class="progress" style="margin:8px 0"><span style="width:${Math.round((q.progress || 0) * 100)}%"></span></div>
        <div class="dim" style="font-size:12px">${esc(q.current || "")} · ${(q.spec.models || []).length} models</div>
        <div style="margin-top:8px"><button class="btn sm" onclick="App.pauseJob('${q.job_id || ""}')">Pause</button>
        <button class="btn sm danger" onclick="App.cancelJob('${q.job_id || ""}')">Cancel</button></div>
      </div>`).join("");
    } catch (e) { $("queueList").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }
  async function pollQueue(qid) {
    const q = await api(`/api/queue/${qid}`);
    if (q.status === "running" || q.status === "paused") { loadQueues(); setTimeout(() => pollQueue(qid), 2000); }
    else { toast(`Queue ${q.status}.`, q.status === "completed" ? "success" : ""); loadQueues(); }
  }

  // ---------------- lab ----------------
  let labJobId = null;
  async function startOptimize() {
    const body = { model: $("labModel").value.trim(), backend: $("labBackend").value, quick: true };
    if (!body.model) return toast("Enter a model name.", "error");
    try {
      const res = await post("/api/optimize", body);
      labJobId = res.job_id;
      $("labResult").innerHTML = '<div class="empty">Optimizing…</div>';
      pollLab();
    } catch (e) { toast(e.message, "error"); }
  }
  async function pollLab() {
    if (!labJobId) return;
    const j = await api(`/api/jobs/${labJobId}`);
    $("labResult").innerHTML = `<div class="kv"><div class="k">Status</div><div>${esc(j.status)}</div></div>
      <div class="progress" style="margin:10px 0"><span style="width:${Math.round((j.progress || 0) * 100)}%"></span></div>`;
    if (j.status === "completed" && j.result) { renderLab(j.result); labJobId = null; return; }
    if (j.status === "failed") { toast("Lab failed: " + j.error, "error"); labJobId = null; return; }
    setTimeout(pollLab, 1200);
  }
  function renderLab(r) {
    const rows = r.runs.map((x, i) => `<tr>
      <td>${i === 0 ? '<span class="badge green">best</span>' : i + 1}</td>
      <td class="mono">${esc(x.config.profile_name || JSON.stringify(x.config))}</td>
      <td class="num">${fmt(x.gen_tokens_per_s, 1)}</td>
      <td class="num">${fmt(x.ttft_s, 3)}</td>
      <td class="num">${fmt(x.score, 2)}</td>
      <td>${esc(x.status)}</td></tr>`).join("");
    $("labResult").innerHTML = `<p class="dim">Best configuration for <b>${esc(r.model)}</b> on hardware <span class="mono">${esc(r.hardware_fingerprint)}</span>:</p>
      <table><thead><tr><th>Rank</th><th>Config</th><th class="num">Gen tok/s</th><th class="num">TTFT s</th><th class="num">Score</th><th>Status</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="dim" style="font-size:12px;margin-top:10px">${esc(r.note)}</p>`;
  }

  // ---------------- leaderboard ----------------
  const LB_TABS = [["overall","Overall"],["fastest","Fastest"],["best_coding","Coding"],["best_reasoning","Reasoning"],["best_tool_calling","Tool calling"],["best_instruction_following","Instruction following"],["memory_efficiency","Memory efficiency"],["performance_per_parameter","Perf / parameter"],["best_for_hardware","This hardware"]];
  let lbData = null, lbTab = "overall";
  async function loadLeaderboard() {
    try {
      lbData = await api("/api/leaderboard");
      $("lbTabs").innerHTML = LB_TABS.map(([k, n]) => `<div class="tab ${k === lbTab ? "active" : ""}" data-tab="${k}">${n}</div>`).join("");
      document.querySelectorAll("#lbTabs .tab").forEach(el => el.onclick = () => { lbTab = el.dataset.tab; loadLeaderboard.render(); });
      loadLeaderboard.render();
    } catch (e) { $("lbBody").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }
  loadLeaderboard.render = () => {
    const board = (lbData.boards || {})[lbTab] || [];
    if (!Array.isArray(board) || !board.length) { $("lbBody").innerHTML = `<div class="empty">No measured results for this board yet. Run benchmarks first.</div>`; return; }
    let head, body;
    if (lbTab === "overall") {
      head = "<th>Model</th><th class=num>Composite</th><th class=num>Gen tok/s</th><th class=num>Objective %</th>";
      body = board.map((r, i) => `<tr><td>${i + 1}. ${esc(r.model)}</td><td class="num">${fmt(r.composite, 3)}</td><td class="num">${fmt(r.gen_tokens_per_s, 1)}</td><td class="num">${fmt(r.objective_pct, 1)}</td></tr>`).join("");
    } else if (lbTab === "fastest") {
      head = "<th>Model</th><th class=num>Gen tok/s</th><th class=num>Runs</th>";
      body = board.map((r, i) => `<tr><td>${i + 1}. ${esc(r.model)}</td><td class="num">${fmt(r.gen_tokens_per_s, 1)}</td><td class="num">${r.runs}</td></tr>`).join("");
    } else if (lbTab === "memory_efficiency") {
      head = "<th>Model</th><th class=num>tok/s per GB</th><th class=num>Peak VRAM MB</th>";
      body = board.map((r, i) => `<tr><td>${i + 1}. ${esc(r.model)}</td><td class="num">${fmt(r.tokens_per_s_per_gb, 2)}</td><td class="num">${fmt(r.peak_vram_mb, 0)}</td></tr>`).join("");
    } else if (lbTab === "performance_per_parameter") {
      head = "<th>Model</th><th class=num>tok/s per B param</th><th class=num>Params B</th>";
      body = board.map((r, i) => `<tr><td>${i + 1}. ${esc(r.model)}</td><td class="num">${fmt(r.tokens_per_s_per_b_param, 3)}</td><td class="num">${fmt(r.parameter_count_b, 1)}</td></tr>`).join("");
    } else if (lbTab === "best_for_hardware") {
      head = "<th>Model</th>";
      body = board.map(r => `<tr><td>${esc(r.model)}</td></tr>`).join("");
      $("lbBody").innerHTML = `<p class="dim">Hardware fingerprint: <span class="mono">${esc(board.hardware_fingerprint || "")}</span></p><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>` + untested();
      return;
    } else {
      head = "<th>Model</th><th class=num>Score %</th>";
      body = board.map((r, i) => `<tr><td>${i + 1}. ${esc(r.model)}</td><td class="num">${fmt(r.score, 1)}</td></tr>`).join("");
    }
    $("lbBody").innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>` + chartFor(lbTab, board) + untested();
  };
  function barChart(items, key, unit) {
    const vals = items.map(r => Number(r[key])).filter(v => !isNaN(v));
    if (!vals.length) return "";
    const max = Math.max(...vals, 1);
    const rows = items.slice(0, 12).map(r => {
      const v = Number(r[key]);
      if (isNaN(v)) return "";
      const w = Math.max(2, (v / max) * 100);
      const label = String(r.model).split(":").pop().slice(0, 22);
      return `<div class="bar-row"><div class="truncate" title="${esc(r.model)}">${esc(label)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${w}%"></div></div>
        <div class="bar-val">${fmt(v, 1)}${unit || ""}</div></div>`;
    }).join("");
    return `<hr/><h3>Comparison chart</h3><div class="bars">${rows}</div>`;
  }
  function chartFor(tab, board) {
    if (tab === "fastest") return barChart(board, "gen_tokens_per_s", " tok/s");
    if (tab === "memory_efficiency") return barChart(board, "tokens_per_s_per_gb", "");
    if (tab === "performance_per_parameter") return barChart(board, "tokens_per_s_per_b_param", "");
    if (tab === "overall") return barChart(board, "composite", "");
    if (["best_coding", "best_reasoning", "best_tool_calling", "best_instruction_following"].includes(tab))
      return barChart(board, "score", "%");
    return "";
  }
  function untested() {
    const c = lbData.untested_candidates || [];
    if (!c.length) return "";
    return `<hr/><h3>Recommended candidates (untested — not ranked)</h3>
      <div class="pill-row">${c.slice(0, 24).map(m => `<span class="badge">${esc(m.name)}</span>`).join("")}</div>`;
  }

  // ---------------- history ----------------
  async function loadHistory() {
    try {
      const res = await api("/api/benchmarks");
      if (!res.items.length) { $("historyList").innerHTML = '<div class="empty">No benchmark history yet.</div>'; return; }
      $("historyList").innerHTML = `<table><thead><tr><th>Model</th><th>Backend</th><th>Profile</th><th class=num>Gen tok/s</th><th class=num>TTFT s</th><th>Status</th><th>Fingerprint</th></tr></thead><tbody>` +
        res.items.map(b => `<tr>
          <td class="truncate">${esc(b.model)}</td><td>${esc(b.backend)}</td><td>${esc(b.profile)}</td>
          <td class="num">${fmt(b.metrics?.gen_tokens_per_s, 1)}</td><td class="num">${fmt(b.metrics?.ttft_s, 3)}</td>
          <td><span class="badge ${b.status === "complete" ? "green" : b.status === "error" ? "red" : "yellow"}">${esc(b.status)}</span></td>
          <td class="mono dim" style="font-size:11px">${esc((b.config_fingerprint || "").slice(0, 16))}</td></tr>`).join("") + "</tbody></table>"
        + barChart(res.items.filter(b => b.metrics?.gen_tokens_per_s).map(b => ({ model: b.model, gen_tokens_per_s: b.metrics.gen_tokens_per_s })), "gen_tokens_per_s", " tok/s");
    } catch (e) { $("historyList").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }
  async function exportData(fmt) {
    try {
      const res = await api(`/api/benchmarks/export?format=${fmt}`);
      toast(fmt === "csv" ? "CSV exported." : `Exported ${res.count} rows to ${res.export_file}`, "success");
    } catch (e) { toast(e.message, "error"); }
  }

  // ---------------- diagnostics ----------------
  async function loadDiagnostics() {
    try {
      const d = await api("/api/diagnostics");
      const src = d.sources || {};
      $("diagBody").innerHTML = `
        <div class="grid cols-2">
          <div class="card"><h3>Application</h3><div class="kv">
            <div class="k">Name</div><div>${esc(d.app.name)}</div>
            <div class="k">Version</div><div>${esc(d.app.version)}</div>
            <div class="k">Python</div><div>${esc(d.python)}</div>
            <div class="k">Database</div><div>${esc(d.database.path)}</div>
            <div class="k">Jobs running</div><div>${d.jobs_running}</div></div></div>
          <div class="card"><h3>Source Connectivity</h3><div class="kv">
            <div class="k">Ollama</div><div>${esc(typeof src.ollama === "number" ? src.ollama + " models" : src.ollama)}</div>
            <div class="k">LM Studio</div><div>${esc(typeof src.lmstudio === "number" ? src.lmstudio + " models" : src.lmstudio)}</div>
            <div class="k">Hugging Face</div><div>${esc(src.huggingface)}</div></div></div>
        </div>
        <div class="card section-gap"><h3>Capabilities</h3><div class="pill-row">${Object.entries(d.capabilities).map(([k, v]) => `<span class="badge ${v ? "green" : ""}">${v ? "✓" : "✕"} ${esc(k)}</span>`).join("")}</div>
        <h3 style="margin-top:16px">Runtimes</h3><div class="pill-row">${(d.runtimes || []).map(r => `<span class="badge cyan">${esc(r.name)}</span>`).join("")}</div></div>
        <div class="card section-gap"><h3>Safety</h3><div class="kv">
          <div class="k">Bind</div><div>loopback by default (local-only)</div>
          <div class="k">Credentials</div><div>never required for core features</div>
          <div class="k">Code execution</div><div>sandboxed subprocess with timeout</div>
          <div class="k">Untrusted data</div><div>metadata & responses stored as text, never executed</div>
        </div><hr/><button class="btn danger" onclick="App.shutdown()">Shut down server</button></div>`;
    } catch (e) { $("diagBody").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
  }
  async function shutdown() {
    if (!confirm("Shut down the server?")) return;
    await post("/api/shutdown", {});
    $("statusText").textContent = "server stopped";
  }

  // ---------------- status ----------------
  async function initStatus() {
    try {
      const h = await api("/api/health");
      $("statusDot").classList.remove("dim");
      $("statusText").textContent = "connected · " + h.version;
      $("appVer").textContent = "v" + h.version;
    } catch (e) {
      $("statusDot").classList.add("dim");
      $("statusText").textContent = "disconnected";
    }
  }

  // ---------------- init ----------------
  function init() {
    initNav();
    initStatus();
    refreshDashboard();
    teleTimer = setInterval(() => { if (document.querySelector("#page-dashboard.active")) tickTelemetry(); }, 1500);
    loadCapCategories();
    const dlSel = $("dlSource");
    if (dlSel) dlSel.onchange = onDlSourceChange;
  }

  return {
    init, refreshHardware, discover, recommend, loadInstalled, confirmDelete,
    startDownload, startBenchmark, pauseJob, cancelJob, startCapabilities, toggleCap, createQueue, loadQueues,
    startOptimize, loadLeaderboard, loadHistory, exportData, loadDiagnostics, shutdown,
  };
})();

document.addEventListener("DOMContentLoaded", App.init);