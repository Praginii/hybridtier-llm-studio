const state = {
  hw: null,
  plan: null,
  runtimes: null,
  filter: "all",
  selectedModel: null,
};

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2600);
}

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function badgeClass(fit) {
  return "badge badge-" + (fit || "muted").toLowerCase().replace(/[^a-z0-9]+/g, "-");
}

function copyText(txt, label = "Copied command!") {
  navigator.clipboard.writeText(txt).then(() => showToast(label)).catch(() => showToast("Copy failed"));
}

async function fetchHardware(refresh = false) {
  const res = await fetch("/api/hardware" + (refresh ? "?refresh=1" : ""));
  const data = await res.json();
  state.hw = data.hardware;
  renderHardware(data.hardware, data.disk_bench);
}

function renderHardware(hw, diskBench) {
  document.getElementById("hwTierBadge").textContent = hw.hw_tier;

  // CPU
  document.getElementById("cpuName").textContent = hw.cpu.name;
  let cpuMeta = `${hw.cpu.physical_cores} cores / ${hw.cpu.logical_threads} threads · Load ${hw.cpu.current_percent}%`;
  if (hw.cpu.is_hybrid) {
    cpuMeta = `${hw.cpu.p_cores}P + ${hw.cpu.e_cores}E hybrid (${hw.cpu.logical_threads}T) · Rec -t ${hw.cpu.recommended_threads}`;
  }
  document.getElementById("cpuMeta").textContent = cpuMeta;
  const cpuChips = [];
  if (hw.cpu.avx2) cpuChips.push(`<span class="mini-chip ok">AVX2</span>`);
  if (hw.cpu.avx512) cpuChips.push(`<span class="mini-chip ok">AVX-512</span>`);
  else cpuChips.push(`<span class="mini-chip">No AVX-512</span>`);
  if (hw.cpu.is_hybrid) cpuChips.push(`<span class="mini-chip info">Hybrid P/E</span>`);
  document.getElementById("cpuChips").innerHTML = cpuChips.join("");

  // RAM
  document.getElementById("ramFree").textContent = hw.memory.available_gb;
  document.getElementById("ramTotal").textContent = hw.memory.total_gb;
  document.getElementById("ramBar").style.width = `${Math.min(100, hw.memory.percent_used)}%`;
  const bwNote = hw.memory.bandwidth_estimated ? "~est." : "calc";
  document.getElementById("ramMeta").textContent =
    `${hw.memory.type}${hw.memory.configured_mts ? " @ " + hw.memory.configured_mts + " MT/s" : ""} · ` +
    `${hw.memory.peak_bandwidth_gbs} GB/s peak (${hw.memory.effective_bandwidth_gbs} eff, ${bwNote})`;

  // GPU
  const primaryGpu = hw.gpu.devices[0];
  document.getElementById("gpuName").textContent = primaryGpu ? primaryGpu.name : "CPU Only";
  document.getElementById("gpuMeta").textContent = hw.gpu.has_discrete_gpu
    ? `Discrete VRAM: ${hw.gpu.best_vram_gb} GB · Backend: ${hw.gpu.best_backend.toUpperCase()}`
    : (hw.gpu.vulkan_available ? `Integrated (shared RAM, ~${hw.gpu.igpu_shared_budget_gb} GB budget)` : "No GPU acceleration detected");
  const gpuChips = [];
  if (hw.gpu.vulkan_available) gpuChips.push(`<span class="mini-chip ok">Vulkan Ready</span>`);
  if (hw.gpu.has_discrete_gpu) gpuChips.push(`<span class="mini-chip info">${hw.gpu.best_backend.toUpperCase()}</span>`);
  else gpuChips.push(`<span class="mini-chip">Skip SYCL/OpenVINO</span>`);
  document.getElementById("gpuChips").innerHTML = gpuChips.join("");

  // Storage
  document.getElementById("diskFree").textContent = hw.storage.free_gb;
  document.getElementById("diskTotal").textContent = hw.storage.total_gb;
  document.getElementById("diskMeta").textContent =
    `${hw.storage.drive} ${hw.storage.media_type} (${hw.storage.bus_type}) · Pagefile: ${hw.storage.pagefile_allocated_gb} GB`;
  if (diskBench && diskBench.ok) {
    document.getElementById("diskBenchVal").textContent =
      `Measured: ${diskBench.read_gbs} GB/s R · ${diskBench.write_gbs} GB/s W`;
  }
}

async function fetchPlan() {
  const res = await fetch("/api/plan");
  const plan = await res.json();
  state.plan = plan;
  renderPicks(plan);
  renderTable();
  const initial = plan.models.find((m) => m.id === plan.recommendations.best_moe_hybrid) || plan.models[0];
  if (initial) renderPipeline(initial);
}

function renderPicks(plan) {
  const defs = [
    { key: "fastest", label: "⚡ Fastest Chat" },
    { key: "smartest_no_swap", label: "🧠 Smartest 27B (No Swap)" },
    { key: "best_moe_hybrid", label: "🚀 Best NVMe MoE Hybrid" },
    { key: "best_uncensored", label: "🔓 Best Uncensored Fit" },
  ];
  const grid = document.getElementById("picksGrid");
  grid.innerHTML = defs.map((d) => {
    const m = plan.models.find((x) => x.id === plan.recommendations[d.key]);
    if (!m) return "";
    return `
      <div class="pick-card" data-id="${m.id}">
        <div class="pick-kicker">${d.label}</div>
        <div class="pick-title">${m.name}</div>
        <div class="pick-stats">${m.disk_gb} GB · ${m.recommended_backend} · <span class="${badgeClass(m.fit)}">${m.fit}</span></div>
        <div class="pick-tps">~${m.est_tps_low}–${m.est_tps_high} tok/s (est.*)</div>
      </div>
    `;
  }).join("");
  grid.querySelectorAll(".pick-card").forEach((el) => {
    el.addEventListener("click", () => {
      const m = state.plan.models.find((x) => x.id === el.dataset.id);
      if (m) renderPipeline(m);
    });
  });
}

function renderPipeline(m) {
  state.selectedModel = m;
  const p = m.placement;
  const total = Math.max(p.total_model_gb, 0.1);
  document.getElementById("selectedModelSub").textContent =
    `${m.name} — ${m.disk_gb} GB total · ${m.engine_label} · Rec: ${m.recommended_ctx} ctx, -t ${m.recommended_threads}`;
  const badge = document.getElementById("selectedFitBadge");
  badge.className = badgeClass(m.fit);
  badge.textContent = m.fit;

  const segs = [
    { label: "VRAM", gb: p.vram_gb, cls: "seg-vram" },
    { label: "iGPU Vulkan", gb: p.igpu_vulkan_gb, cls: "seg-igpu" },
    { label: "RAM Dense", gb: p.ram_dense_gb, cls: "seg-ram" },
    { label: "Expert Cache", gb: p.ram_cache_gb, cls: "seg-cache" },
    { label: "NVMe Stream", gb: p.nvme_stream_gb, cls: "seg-nvme" },
    { label: "Swap Trap", gb: p.swap_overflow_gb, cls: "seg-swap" },
  ].filter((s) => s.gb > 0.01);

  document.getElementById("pipelineBar").innerHTML = segs.map((s) => {
    const pct = Math.max((s.gb / total) * 100, 3.5);
    return `<div class="seg ${s.cls}" style="width:${pct}%" title="${s.label}: ${s.gb} GB">${s.gb >= total * 0.08 ? `${s.label} ${s.gb}G` : `${s.gb}G`}</div>`;
  }).join("");

  const boxes = [
    `<div class="detail-box"><strong>Est. Decode Ceiling*</strong>~${m.est_tps_low}–${m.est_tps_high} tok/s<br/><span class="muted">${m.speed_basis}</span></div>`,
    `<div class="detail-box"><strong>Memory Split</strong>VRAM ${p.vram_gb}G · Vulkan ${p.igpu_vulkan_gb}G · RAM ${p.ram_dense_gb}+${p.ram_cache_gb}G · NVMe ${p.nvme_stream_gb}G</div>`,
    `<div class="detail-box"><strong>Launch Command</strong><code style="font-size:11px;color:#7dd3fc;word-break:break-all">${m.command}</code></div>`,
  ];
  m.warnings.forEach((w) => boxes.push(`<div class="detail-box warn-box"><strong>Warning</strong>${w}</div>`));
  m.tips.forEach((t) => boxes.push(`<div class="detail-box tip-box"><strong>Optimization Tip</strong>${t}</div>`));
  document.getElementById("pipelineDetails").innerHTML = boxes.join("");
}

function renderTable() {
  if (!state.plan) return;
  const f = state.filter;
  const list = state.plan.models.filter((m) => {
    if (f === "all") return true;
    if (f === "optimal") return m.fit === "OPTIMAL" || m.fit === "HYBRID-GOOD";
    if (f === "moe") return m.architecture === "moe";
    if (f === "ternary") return m.architecture === "ternary";
    if (f === "uncensored") return m.uncensored;
    if (f === "anti-pattern") return m.category === "anti-pattern" || m.fit === "SWAP-TRAP";
    return true;
  });

  const body = document.getElementById("modelTableBody");
  body.innerHTML = list.map((m) => {
    const p = m.placement;
    const split = `${(p.vram_gb + p.igpu_vulkan_gb + p.ram_dense_gb + p.ram_cache_gb).toFixed(1)}G mem / ${p.nvme_stream_gb}G nvme` +
      (p.swap_overflow_gb > 0 ? ` <span style="color:#fca5a5">(+${p.swap_overflow_gb}G swap)</span>` : "");
    return `
      <tr data-id="${m.id}">
        <td><strong>${m.name}</strong><br/><span class="muted" style="font-size:11px">${m.quant_label}</span></td>
        <td>${m.architecture.toUpperCase()}</td>
        <td>${m.disk_gb} GB</td>
        <td><span class="${badgeClass(m.fit)}">${m.fit}</span></td>
        <td>${m.recommended_backend}<br/><span class="muted" style="font-size:11px">${m.engine}</span></td>
        <td><strong>${m.est_tps_low}–${m.est_tps_high}</strong> tok/s</td>
        <td>${split}</td>
        <td><button class="btn btn-sm btn-ghost copy-btn" data-cmd="${encodeURIComponent(m.command)}">Copy Cmd</button></td>
      </tr>
    `;
  }).join("");

  body.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", (e) => {
      if (e.target.classList.contains("copy-btn")) return;
      const m = state.plan.models.find((x) => x.id === tr.dataset.id);
      if (m) {
        renderPipeline(m);
        window.scrollTo({ top: 320, behavior: "smooth" });
      }
    });
  });
  body.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      copyText(decodeURIComponent(btn.dataset.cmd));
    });
  });
}

async function fetchRuntimes() {
  const res = await fetch("/api/runtimes");
  const rt = await res.json();
  state.runtimes = rt;

  // Colibri
  const col = rt.colibri;
  const colBadge = document.getElementById("colStatusBadge");
  colBadge.textContent = col.online ? "ONLINE" : (col.download_pct !== null ? `DOWNLOADING ${col.download_pct}%` : "STOPPED");
  colBadge.className = "badge " + (col.online ? "badge-optimal" : (col.download_pct !== null ? "badge-hybrid-good" : "badge-muted"));
  let colHtml = `<div>Model: <strong>${escHtml(col.model)}</strong></div><div>Engine: ${escHtml(col.engine)}</div>`;
  if (col.shards_total > 0) {
    colHtml += `<div>Shards: <strong>${col.shards_done}/${col.shards_total}</strong> (${col.shards_gb} GB)</div>`;
  }
  if (col.download_pct !== null) {
    colHtml += `<div class="meter"><div class="meter-fill meter-ram" style="width:${col.download_pct}%"></div></div><div class="muted">${escHtml(col.download_text)}</div>`;
  }
  document.getElementById("colBody").innerHTML = colHtml;

  // Ollama
  const oll = rt.ollama;
  const ollBadge = document.getElementById("ollStatusBadge");
  ollBadge.textContent = oll.online ? "ONLINE" : (oll.installed ? "INSTALLED (STOPPED)" : "NOT FOUND");
  ollBadge.className = "badge " + (oll.online ? "badge-optimal" : "badge-muted");
  const mList = oll.models.map((m) => {
    const tag = m.healthy === false ? ' <span style="color:#fca5a5">(missing blob)</span>' : "";
    return `<code>${escHtml(m.name)}</code>${m.size_gb ? ` (${m.size_gb}G)` : ""}${tag}`;
  }).join(", ");
  document.getElementById("ollBody").innerHTML = `<div>${oll.models.length} model(s) detected:</div><div style="margin-top:6px;line-height:1.7">${mList || "None"}</div>`;
  const healthyLocal = oll.models.find((m) => !m.name.includes("cloud") && m.healthy !== false);
  if (healthyLocal && document.getElementById("benchModel").value === "qwen2.5:0.5b") {
    document.getElementById("benchModel").value = healthyLocal.name;
  }

  // Populate Live Chat model dropdown
  const chatSel = document.getElementById("chatModelSelect");
  const prevVal = chatSel.value;
  const opts = [
    `<option value="hybridtier">HybridTier Native</option>`,
    `<option value="auto">Auto · all local engines</option>`,
    `<option value="fast">fast (Fastest healthy local)</option>`,
    `<option value="smart">smart (Colibri MoE)</option>`,
  ];
  if (rt.embedded && rt.embedded.online && rt.embedded.live_models.length) {
    rt.embedded.live_models.forEach((m) => opts.push(`<option value="embedded:${escHtml(m)}">built-in: ${escHtml(m)}</option>`));
  }
  if (col.online && col.live_models.length) {
    col.live_models.forEach((m) => opts.push(`<option value="colibri:${escHtml(m)}">colibri: ${escHtml(m)}</option>`));
  }
  if (oll.online) {
    oll.models.forEach((m) => {
      if (m.healthy === false) {
        opts.push(`<option value="ollama:${escHtml(m.name)}" disabled>ollama: ${escHtml(m.name)} (missing blob)</option>`);
      } else {
        const suffix = m.size_gb ? ` (${m.size_gb}G)` : (m.name.includes("cloud") ? " (cloud)" : "");
        opts.push(`<option value="ollama:${escHtml(m.name)}">ollama: ${escHtml(m.name)}${suffix}</option>`);
      }
    });
  }
  const nativeId = globalThis.studio?.active;
  if (nativeId) opts.push(`<option value="${escHtml(nativeId)}">${escHtml(nativeId)}</option>`);
  chatSel.innerHTML = opts.join("");
  // Keep an explicit selection through a temporary outage. Never silently switch to auto.
  if (prevVal) {
    if (![...chatSel.options].some(o => o.value === prevVal)) {
      const offline = new Option(prevVal + " (offline)", prevVal);
      offline.disabled = true;
      chatSel.add(offline);
    }
    chatSel.value = prevVal;
  }
}

async function fetchBenchHistory() {
  const res = await fetch("/api/benchmarks");
  const data = await res.json();
  const body = document.getElementById("benchHistoryBody");
  if (!data.benchmarks.length) {
    body.innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;padding:18px">No live benchmarks recorded yet. Start Ollama or Colibri and run one above!</td></tr>`;
    return;
  }
  body.innerHTML = data.benchmarks.map((b) => `
    <tr>
      <td>${b.timestamp}</td>
      <td>${escHtml(b.backend)}</td>
      <td><strong>${escHtml(b.model)}</strong></td>
      <td>${b.ttft_ms} ms</td>
      <td style="color:#86efac"><strong>${b.decode_tps}</strong></td>
      <td>${b.tokens}${b.exact_token_count ? "" : "~"}</td>
      <td>${b.ram_delta_gb} GB</td>
    </tr>
  `).join("");
}

async function runCustomCalc() {
  const payload = {
    total_params_b: Number(document.getElementById("inpTotalB").value),
    bits_per_weight: Number(document.getElementById("inpBits").value),
    is_moe: document.getElementById("inpIsMoe").checked,
    active_params_b: Number(document.getElementById("inpActiveB").value),
    use_naive_swap: document.getElementById("inpNaiveSwap").checked,
  };
  const res = await fetch("/api/custom-plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const m = await res.json();
  renderPipeline(m);
  const p = m.placement;
  document.getElementById("customResult").innerHTML = `
    <div class="rt-head">
      <h3>${m.name}</h3>
      <span class="${badgeClass(m.fit)}">${m.fit}</span>
    </div>
    <p class="muted" style="margin-bottom:10px">${m.engine_label} · ${m.recommended_backend}</p>
    <div class="pipeline-details">
      <div class="detail-box"><strong>Total Footprint</strong>${m.disk_gb} GB</div>
      <div class="detail-box"><strong>Est. Decode Ceiling*</strong>~${m.est_tps_low}–${m.est_tps_high} tok/s</div>
      <div class="detail-box"><strong>Tier Split</strong>RAM ${p.ram_dense_gb + p.ram_cache_gb}G · Vulkan ${p.igpu_vulkan_gb}G · NVMe ${p.nvme_stream_gb}G · Swap ${p.swap_overflow_gb}G</div>
    </div>
    ${m.warnings.map((w) => `<div class="detail-box warn-box" style="margin-top:10px">${w}</div>`).join("")}
  `;
}

// Wire events
document.getElementById("refreshAllBtn").addEventListener("click", async () => {
  await Promise.all([fetchHardware(true), fetchPlan(), fetchRuntimes(), fetchBenchHistory(), fetchHub(), fetchBootstrap(), fetchTurbo()]);
  showToast("Hardware, engines & turbo refreshed");
});

document.getElementById("benchDiskBtn").addEventListener("click", async () => {
  const btn = document.getElementById("benchDiskBtn");
  btn.disabled = true;
  btn.textContent = "Benchmarking NVMe…";
  try {
    const res = await fetch("/api/benchmark/disk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ size_mb: 128 }),
    });
    const data = await res.json();
    if (data.ok) {
      document.getElementById("diskBenchVal").textContent =
        `Measured: ${data.read_gbs} GB/s R · ${data.write_gbs} GB/s W (${data.unbuffered ? "Direct" : "Buffered"})`;
      showToast(`NVMe Read: ${data.read_gbs} GB/s!`);
      await fetchPlan();
    } else {
      showToast("Disk benchmark error: " + data.error);
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ Benchmark NVMe Read";
  }
});

document.querySelectorAll(".tab").forEach((t) => {
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    document.getElementById("tab-" + t.dataset.tab).classList.add("active");
  });
});

document.querySelectorAll(".filter-chip").forEach((c) => {
  c.addEventListener("click", () => {
    document.querySelectorAll(".filter-chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    state.filter = c.dataset.filter;
    renderTable();
  });
});

document.getElementById("inpTotalB").addEventListener("input", (e) => {
  document.getElementById("lblTotalB").textContent = `${e.target.value}B`;
});
document.getElementById("inpBits").addEventListener("input", (e) => {
  document.getElementById("lblBits").textContent = `${e.target.value} bit`;
});
document.getElementById("inpActiveB").addEventListener("input", (e) => {
  document.getElementById("lblActiveB").textContent = `${e.target.value}B`;
});
document.getElementById("inpIsMoe").addEventListener("change", (e) => {
  document.getElementById("activeGroup").style.display = e.target.checked ? "block" : "none";
});
document.querySelectorAll(".btn-chip[data-bits]").forEach((b) => {
  b.addEventListener("click", () => {
    document.getElementById("inpBits").value = b.dataset.bits;
    document.getElementById("lblBits").textContent = `${b.dataset.bits} bit`;
  });
});
document.getElementById("calcCustomBtn").addEventListener("click", runCustomCalc);

document.getElementById("ollStartBtn").addEventListener("click", async () => {
  const res = await fetch("/api/ollama/start", { method: "POST" });
  const data = await res.json();
  showToast(data.message || data.error);
  setTimeout(fetchRuntimes, 1200);
});
document.getElementById("colStartBtn").addEventListener("click", async () => {
  const res = await fetch("/api/colibri/start", { method: "POST" });
  const data = await res.json();
  showToast(data.ok ? "Colibri start requested" : (data.error || data.output));
  setTimeout(fetchRuntimes, 1500);
});
document.getElementById("colStopBtn").addEventListener("click", async () => {
  const res = await fetch("/api/colibri/stop", { method: "POST" });
  const data = await res.json();
  showToast(data.ok ? "Colibri stopped" : (data.error || data.output));
  setTimeout(fetchRuntimes, 1000);
});

document.getElementById("runBenchBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runBenchBtn");
  const out = document.getElementById("benchLiveOutput");
  btn.disabled = true;
  out.textContent = "Running real streaming benchmark…";
  try {
    const res = await fetch("/api/benchmark/llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        backend: document.getElementById("benchBackend").value,
        model: document.getElementById("benchModel").value.trim(),
        prompt: document.getElementById("benchPrompt").value.trim(),
        max_tokens: Number(document.getElementById("benchTokens").value),
      }),
    });
    const data = await res.json();
    if (data.ok) {
      out.textContent =
        `✓ ${data.decode_tps} tok/s  |  TTFT: ${data.ttft_ms} ms  |  Tokens: ${data.tokens}  |  RAM Δ: ${data.ram_delta_gb} GB\n\n${data.preview}`;
      showToast(`Measured ${data.decode_tps} tok/s!`);
      await fetchBenchHistory();
    } else {
      out.textContent = `Error: ${data.error}`;
    }
  } finally {
    btn.disabled = false;
  }
});

// Live Streaming Chat
const chatState = {
  history: [],
  controller: null,
};

function appendChatBubble(role, text, extraClass = "") {
  const empty = document.getElementById("chatEmpty");
  if (empty) empty.remove();
  const box = document.getElementById("chatMessages");
  const el = document.createElement("div");
  el.className = `msg msg-${role} ${extraClass}`.trim();

  const thinkWrap = document.createElement("details");
  thinkWrap.className = "msg-think";
  thinkWrap.style.display = "none";
  const thinkSum = document.createElement("summary");
  thinkSum.textContent = "Reasoning / Thinking";
  const thinkBody = document.createElement("div");
  thinkBody.className = "msg-think-body";
  thinkWrap.appendChild(thinkSum);
  thinkWrap.appendChild(thinkBody);
  el.appendChild(thinkWrap);

  const content = document.createElement("div");
  content.className = "msg-text";
  content.textContent = text;
  el.appendChild(content);

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  el.appendChild(meta);
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return { el, content, meta, thinkWrap, thinkSum, thinkBody };
}

async function sendChatMessage() {
  const input = document.getElementById("chatInput");
  const text = input.value.trim();
  if (!text || chatState.controller) return;
  if (document.getElementById("chatModelSelect").selectedOptions?.[0]?.disabled) {
    showToast("Selected model unavailable. Choose another model or start its engine.");
    return;
  }

  input.value = "";
  appendChatBubble("user", text);
  const userMessage = { role: "user", content: text };

  const sysPrompt = document.getElementById("chatSystemPrompt").value.trim();
  const messages = sysPrompt
    ? [{ role: "system", content: sysPrompt }, ...chatState.history]
    : [...chatState.history];
  messages.push(userMessage);

  const assistant = appendChatBubble("assistant", "…");
  const sendBtn = document.getElementById("chatSendBtn");
  const stopBtn = document.getElementById("chatStopBtn");
  const infoEl = document.getElementById("chatActiveInfo");

  const controller = new AbortController();
  chatState.controller = controller;
  sendBtn.disabled = true;
  stopBtn.style.display = "inline-flex";
  infoEl.textContent = "Generating…";

  let replyText = "";
  let thinkText = "";
  let completed = false;
  let servedBy = document.getElementById("chatModelSelect").value;
  chatState.native = servedBy === "hybridtier" || servedBy.startsWith("native:");
  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        model: document.getElementById("chatModelSelect").value,
        messages,
        max_tokens: Number(document.getElementById("chatMaxTokens").value) || 768,
        temperature: Number(document.getElementById("chatTemp").value || "0.6"),
        think: document.getElementById("chatAllowThink").checked,
      }),
    });

    if (chatState.controller !== controller) return;
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    assistant.content.textContent = "";

    while (true) {
      const { value, done } = await reader.read();
      if (chatState.controller !== controller) return;
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const evt = JSON.parse(line.slice(5).trim());
        if (evt.type === "meta") {
          chatState.native = evt.backend === "native";
          servedBy = evt.model;
          infoEl.textContent = `Served by ${evt.backend}: ${evt.model}`;
        } else if (evt.type === "thinking") {
          thinkText += evt.text;
          assistant.thinkWrap.style.display = "block";
          assistant.thinkBody.textContent = thinkText;
          assistant.thinkSum.textContent = `Thinking (${thinkText.length} chars)…`;
          const box = document.getElementById("chatMessages");
          box.scrollTop = box.scrollHeight;
        } else if (evt.type === "token") {
          replyText += evt.text;
          assistant.content.textContent = replyText;
          const box = document.getElementById("chatMessages");
          box.scrollTop = box.scrollHeight;
        } else if (evt.type === "done") {
          completed = true;
          globalThis.studio?.record(evt.decode_tps);
          if (thinkText) {
            assistant.thinkSum.textContent = `Thinking (${thinkText.length} chars)`;
          }
          if (!replyText && thinkText) {
            assistant.content.textContent = "(Hit Max Tok while thinking — increase Max Tok or switch to a non-thinking model like qwen2.5:0.5b / fast.)";
          }
          assistant.meta.innerHTML =
            `<span>${escHtml(evt.backend === "native" ? "HybridTier" : evt.backend)} / ${escHtml(evt.model.replace(/^native:/, ""))}</span>` +
            `<span>TTFT ${evt.ttft_ms} ms</span>` +
            `<strong>${evt.decode_tps} tok/s</strong>` +
            `<span>${evt.tokens}${evt.exact ? "" : "~"} tok</span>`;
          infoEl.textContent = `Last: ${evt.decode_tps} tok/s`;
        } else if (evt.type === "error") {
          throw new Error(evt.error || "Generation failed");
        }
      }
    }
    if (!completed) throw new Error("Connection closed before generation finished.");
    if (replyText) {
      chatState.history.push(userMessage, { role: "assistant", content: replyText });
      await globalThis.studio?.save(text, replyText, servedBy);
    }
  } catch (err) {
    if (chatState.controller !== controller) return;
    if (err.name === "AbortError") {
      if (!replyText) assistant.content.textContent = "";
      assistant.meta.textContent = "Generation stopped";
      infoEl.textContent = "Stopped";
      if (replyText) chatState.history.push(userMessage, { role: "assistant", content: replyText });
    } else {
      assistant.el.classList.add("msg-error");
      assistant.content.textContent = `Error: ${err.message}`;
      infoEl.textContent = "Error";
    }
  } finally {
    if (chatState.controller === controller) {
      chatState.controller = null;
      sendBtn.disabled = false;
      stopBtn.style.display = "none";
    }
  }
}

document.getElementById("chatSendBtn").addEventListener("click", sendChatMessage);
document.getElementById("chatStopBtn").addEventListener("click", () => {
  if (chatState.controller && chatState.native) globalThis.studio?.stop();
  if (chatState.controller) chatState.controller.abort();
});
document.getElementById("chatClearBtn").addEventListener("click", () => {
  if (chatState.controller && chatState.native) globalThis.studio?.stop();
  chatState.controller?.abort();
  globalThis.studio?.reset();
  chatState.controller = null;
  document.getElementById("chatSendBtn").disabled = false;
  document.getElementById("chatStopBtn").style.display = "none";
  chatState.history = [];
  document.getElementById("chatMessages").innerHTML = `
    <div class="chat-empty" id="chatEmpty">
      <strong>HybridTier Live Chat</strong>
      <p class="muted">Conversation cleared. Send a message to start chatting.</p>
    </div>`;
  document.getElementById("chatActiveInfo").textContent = "Ready";
});
document.getElementById("chatInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChatMessage();
  }
});

// Built-in Portable Engines & GGUF Downloader
let _bsRenderedSig = "";
async function fetchBootstrap(force = false) {
  const res = await fetch("/api/bootstrap/status");
  const bs = await res.json();
  const l = bs.llama_cpp;
  const c = bs.colibri_portable;
  const status = l.managed;
  document.getElementById("managed").textContent = status
    ? "Built-in engine · " + status.state + (status.model ? " · " + status.model : "") +
      (status.config?.spills ? " · Disk-backed, slower decode expected" : "") +
      (status.restarts ? " · " + status.restarts + " restart" : "") : "";

  const embBadge = document.getElementById("embServerBadge");
  embBadge.textContent = l.online ? `EMBEDDED ONLINE (${l.active_model || "ready"})` : (l.installed ? "EMBEDDED READY" : "NOT FETCHED");
  embBadge.className = "badge " + (l.online ? "badge-optimal" : (l.installed ? "badge-hybrid-good" : "badge-muted"));

  // Only re-render grid DOM when state signature actually changes so typing in URL input is never interrupted
  const sig = JSON.stringify({
    li: l.installed, lo: l.online, managed: status?.model, la: l.active_model,
    ci: c.installed,
    gg: bs.local_ggufs.map((g) => `${g.name}:${g.size_gb}`),
  });
  const grid = document.getElementById("bootstrapGrid");
  if (force || sig !== _bsRenderedSig) {
    const prevMode = document.getElementById("launchMode")?.value || "auto";
    const prevStarter = document.getElementById("bsStarterSelect")?.value;
    const prevUrl = document.getElementById("bsCustomUrl")?.value || "";
    _bsRenderedSig = sig;

    const ggufRows = bs.local_ggufs.length
      ? bs.local_ggufs.map((g) => `
        <div class="hub-item">
          <div style="min-width:0;overflow:hidden;text-overflow:ellipsis"><strong>${escHtml(g.name)}</strong> <span class="muted">${g.size_gb} GB</span></div>
          <div style="display:flex;gap:6px;flex-shrink:0">
            <button class="btn btn-sm btn-primary emb-start-btn" data-path="${encodeURIComponent(g.path)}">▶ Run Built-In</button>
            <button class="btn btn-sm btn-ghost emb-del-btn" data-name="${encodeURIComponent(g.name)}" title="Delete model">🗑</button>
          </div>
        </div>`).join("")
      : `<div class="muted" style="padding:6px 0">No GGUF models downloaded into <code>models/</code> yet. Use Model Store or download above!</div>`;

    const starterOpts = bs.starter_catalog.map((m) =>
      `<option value="${escHtml(m.id)}">${escHtml(m.name)} (${escHtml(m.size_label)}) — ${escHtml(m.tag)}</option>`
    ).join("");

    grid.innerHTML = `
      <div class="hub-card">
        <div class="rt-head"><h3>Portable Engines (Inside App)</h3></div>
        <div class="hub-item">
          <div><strong>llama.cpp (Vulkan + CPU AVX2)</strong><br/><span class="muted" style="font-size:11px">~30 MB portable server · runs any GGUF</span></div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${l.installed ? "badge-optimal" : "badge-muted"}">${l.installed ? "INTEGRATED" : "MISSING"}</span>
            ${l.installed ? "" : `<button class="btn btn-sm btn-accent bs-install-btn" data-eng="llama_cpp">⬇ Fetch</button>`}
          </div>
        </div>
        <div class="hub-item">
          <div><strong>Colibri MoE Engine (NVMe Stream)</strong><br/><span class="muted" style="font-size:11px">~22 MB portable release · Qwen3.6/DeepSeek</span></div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${c.installed ? "badge-optimal" : "badge-muted"}">${c.installed ? "INTEGRATED" : "MISSING"}</span>
            ${c.installed ? "" : `<button class="btn btn-sm btn-accent bs-install-btn" data-eng="colibri">⬇ Fetch</button>`}
          </div>
        </div>
        ${status?.model ? `<div style="margin-top:10px"><button id="embStopBtn" class="btn btn-sm btn-ghost">■ Stop Built-In Server</button></div>` : ""}
      </div>

      <div class="hub-card">
        <div class="rt-head"><h3>Built-In GGUF Model Downloader</h3></div>
        <div style="display:flex;gap:8px;margin-bottom:8px;flex-wrap:wrap">
          <select id="bsStarterSelect" style="flex:1;min-width:180px">${starterOpts}</select>
          <button id="bsDownloadStarterBtn" class="btn btn-sm btn-accent">⬇ Download</button>
        </div>
        <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap">
          <input type="text" id="bsCustomUrl" placeholder="Or paste any Hugging Face .gguf URL…" style="flex:1;min-width:180px" />
          <button id="bsDownloadCustomBtn" class="btn btn-sm btn-ghost">Fetch URL</button>
        </div>
        <label class="row">Built-in mode <select id="launchMode">
          <option value="auto">Auto fit</option><option value="cpu">CPU only</option>
          <option value="low">Low RAM · CPU + mapped file</option><option value="vulkan">Vulkan · GPU assist</option>
          <option value="moe">MoE · CPU experts</option></select></label>
        <p class="muted">Low RAM trades speed for capacity. Keep the model on a local SSD.</p>
        <div style="border-top:1px solid var(--border);padding-top:6px">${ggufRows}</div>
      </div>
    `;

    document.getElementById("launchMode").value = prevMode;
    if (prevStarter) {
      const sel = document.getElementById("bsStarterSelect");
      if (sel) sel.value = prevStarter;
    }
    const urlInp = document.getElementById("bsCustomUrl");
    if (urlInp && prevUrl) urlInp.value = prevUrl;

    // Wire buttons
    grid.querySelectorAll(".bs-install-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const r = await fetch(`/api/bootstrap/install/${b.dataset.eng}`, { method: "POST" });
        const d = await r.json();
        showToast(d.message || d.error);
        setTimeout(() => fetchBootstrap(true), 800);
      });
    });
    const dlStarter = document.getElementById("bsDownloadStarterBtn");
    if (dlStarter) dlStarter.addEventListener("click", async () => {
      const id = document.getElementById("bsStarterSelect").value;
      const r = await fetch("/api/bootstrap/download-model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: id }),
      });
      const d = await r.json();
      showToast(d.message || d.error);
      setTimeout(fetchBootstrap, 800);
    });
    const dlCustom = document.getElementById("bsDownloadCustomBtn");
    if (dlCustom) dlCustom.addEventListener("click", async () => {
      const url = document.getElementById("bsCustomUrl").value.trim();
      if (!url) return showToast("Paste a .gguf URL first");
      const r = await fetch("/api/bootstrap/download-model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      const d = await r.json();
      showToast(d.message || d.error);
      setTimeout(fetchBootstrap, 800);
    });
    grid.querySelectorAll(".emb-start-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        showToast("Starting built-in llama-server…");
        const r = await fetch("/api/embedded/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_path: decodeURIComponent(b.dataset.path), mode: document.getElementById("launchMode").value }),
        });
        const d = await r.json();
        showToast(d.message || d.error);
        fetchBootstrap(true);
        fetchRuntimes();
      });
    });
    grid.querySelectorAll(".emb-del-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const name = decodeURIComponent(b.dataset.name);
        if (!confirm(`Delete "${name}" from models/?`)) return;
        const r = await fetch("/api/models/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: name }),
        });
        const d = await r.json();
        showToast(d.message || d.error);
        fetchBootstrap(true);
        fetchHub();
      });
    });
    const stopBtn = document.getElementById("embStopBtn");
    if (stopBtn) stopBtn.addEventListener("click", async () => {
      const r = await fetch("/api/embedded/stop", { method: "POST" });
      const d = await r.json();
      showToast(d.message || d.error);
      fetchBootstrap(true);
      fetchRuntimes();
    });
  }

  // Always update live progress bars independently (never disturbs user input)
  globalThis.studio?.transfer(bs.jobs || {});
  const jobKeys = Object.keys(bs.jobs || {});
  const jobsHtml = jobKeys.length ? jobKeys.map((k) => {
    const j = bs.jobs[k];
    const pct = j.pct ?? 0;
    const controls = k.startsWith("model:") ? ({
      queued:["pause","cancel"], downloading:["pause","cancel"], paused:["resume","cancel"], error:["resume","cancel"]
    }[j.status] || []) : [];
    const meta = j.status === "downloading" && j.speed_mbs ? `${j.downloaded_mb || 0}/${j.total_mb || "?"} MB · ${j.speed_mbs} MB/s` : (j.error || j.status);
    return `
      <div class="detail-box" style="margin-bottom:6px">
        <div style="display:flex;justify-content:space-between;font-size:12px">
          <strong>${escHtml(j.label || k)}</strong><span>${escHtml(meta)}${j.verified ? " · SHA-256 verified" : ""}</span>
          <span>${controls.map(action=>`<button class="btn-chip" data-job="${escHtml(k)}" data-action="${action}">${action}</button>`).join("")}</span>
        </div>
        <div class="meter" style="margin-bottom:0"><div class="meter-fill meter-ram" style="width:${Math.min(100, pct)}%"></div></div>
      </div>`;
  }).join("") : "";
  const jobsEl = document.getElementById("bootstrapJobs");
  if (jobsEl) jobsEl.innerHTML = jobsHtml;
  const storeJobsEl = document.getElementById("storeJobs");
  if (storeJobsEl) storeJobsEl.innerHTML = jobsHtml;
}

// Unified All-Engines Hub
async function fetchHub() {
  const res = await fetch("/api/hub");
  const hub = await res.json();
  document.getElementById("hubTotalCached").textContent = `${hub.total_cached_gb} GB local cached`;

  const ollLoaded = new Set((hub.ollama.loaded_in_ram || []).map((x) => x.name));
  const ollItems = hub.ollama.models.map((m) => {
    const isBroken = m.healthy === false;
    const isLoaded = ollLoaded.has(m.name);
    const badge = isBroken
      ? `<span class="badge badge-swap-trap">MISSING BLOB</span>`
      : (isLoaded ? `<span class="badge badge-optimal">IN RAM</span>` : `<span class="badge badge-muted">DISK</span>`);
    const actions = isBroken
      ? `<button class="btn btn-sm btn-ghost hub-rm-btn" data-model="${escHtml(m.name)}">Remove</button>`
      : (isLoaded ? `<button class="btn btn-sm btn-ghost hub-unload-btn" data-model="${escHtml(m.name)}">Unload</button>` : "");
    return `<div class="hub-item"><div><strong>${escHtml(m.name)}</strong> <span class="muted">${m.size_gb ? m.size_gb + " GB" : "(cloud)"}</span></div><div style="display:flex;gap:6px;align-items:center">${badge}${actions}</div></div>`;
  }).join("") || `<div class="muted">No Ollama models found.</div>`;

  const col = hub.colibri;
  const hfItems = hub.huggingface_cache.map((h) =>
    `<div class="hub-item"><div><strong>${escHtml(h.repo)}</strong></div><span class="muted">${h.size_gb} GB</span></div>`
  ).join("") || `<div class="muted">Empty</div>`;

  const extItems = hub.external_engines.map((e) =>
    `<div class="hub-item"><span>${e.name}</span><span class="badge ${e.path ? "badge-optimal" : "badge-muted"}">${e.path ? "FOUND" : "NOT INSTALLED"}</span></div>`
  ).join("");

  const ggufItems = hub.other_ggufs.map((g) =>
    `<div class="hub-item"><span>${escHtml(g.name)} (${g.source})</span><span class="muted">${g.size_gb} GB</span></div>`
  ).join("") || `<div class="muted">No external LM Studio / Jan GGUFs detected.</div>`;

  const grid = document.getElementById("hubGrid");
  grid.innerHTML = `
    <div class="hub-card">
      <div class="rt-head"><h3>Ollama Models</h3><span class="badge ${hub.ollama.online ? "badge-optimal" : "badge-muted"}">${hub.ollama.online ? "ONLINE" : "STOPPED"}</span></div>
      ${ollItems}
    </div>
    <div class="hub-card">
      <div class="rt-head"><h3>Colibri MoE Engine</h3><span class="badge ${col.online ? "badge-optimal" : "badge-hybrid-good"}">${col.online ? "ONLINE" : (col.download_pct !== null ? col.download_pct + "%" : "READY")}</span></div>
      <div class="hub-item"><span>Model</span><strong>${escHtml(col.model)}</strong></div>
      <div class="hub-item"><span>Shards</span><span>${col.shards_done}/${col.shards_total || 40} (${col.shards_gb} GB)</span></div>
      <div class="hub-item"><span>Status</span><span class="muted">${escHtml(col.install_status)}</span></div>
    </div>
    <div class="hub-card">
      <div class="rt-head"><h3>Hugging Face Cache</h3><span class="badge badge-muted">${hub.huggingface_cache.length} repos</span></div>
      ${hfItems}
    </div>
    <div class="hub-card">
      <div class="rt-head"><h3>Other Detected Engines &amp; GGUFs</h3></div>
      ${extItems}
      <div style="margin-top:10px;border-top:1px solid var(--border);padding-top:8px">${ggufItems}</div>
    </div>
  `;

  grid.querySelectorAll(".hub-unload-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      const r = await fetch("/api/ollama/unload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: b.dataset.model }),
      });
      const d = await r.json();
      showToast(d.message || d.error);
      fetchHub();
      fetchHardware(true);
    });
  });
  grid.querySelectorAll(".hub-rm-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      if (!confirm(`Remove broken Ollama entry "${b.dataset.model}"?`)) return;
      const r = await fetch("/api/ollama/remove", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: b.dataset.model }),
      });
      const d = await r.json();
      showToast(d.message || d.error);
      fetchHub();
      fetchRuntimes();
    });
  });
}

// Safe Turbo Performance & OC Guard
async function fetchTurbo() {
  const res = await fetch("/api/turbo/status");
  const t = await res.json();
  const badge = document.getElementById("turboBadge");
  badge.textContent = t.turbo_active ? "TURBO ACTIVE" : "NORMAL";
  badge.className = "badge " + (t.turbo_active ? "badge-optimal" : "badge-muted");

  const batTxt = t.battery.has_battery
    ? (t.battery.plugged_in ? `AC Plugged (${t.battery.percent}%)` : `Battery (${t.battery.percent}%) — Plug AC!`)
    : "Desktop AC";

  document.getElementById("turboStatsGrid").innerHTML = `
    <div class="detail-box"><strong>Active Power Plan</strong>${t.power.active_name}</div>
    <div class="detail-box"><strong>Power Source</strong>${batTxt}</div>
    <div class="detail-box"><strong>Live CPU / RAM Free</strong>${t.cpu_percent}% CPU · ${t.ram_free_gb}/${t.ram_total_gb} GB free</div>
    <div class="detail-box"><strong>Hardware OC Status</strong>${t.oc_feasibility.cpu_hardware_oc}<br/><span class="muted">${t.oc_feasibility.ram_hardware_oc}</span></div>
  `;
  document.getElementById("turboNotes").innerHTML =
    `<strong>Overclocking Safety Disclosure</strong>` +
    t.oc_feasibility.notes.map((n) => `<div style="margin-top:4px">• ${n}</div>`).join("");

  document.getElementById("turboLlmBody").innerHTML = t.llm_processes.length
    ? t.llm_processes.map((p) => `<tr><td>${p.pid}</td><td><strong>${escHtml(p.name)}</strong></td><td>${p.ram_mb} MB</td><td>${p.priority ?? "—"}</td><td>${p.affinity_count ?? "all"}</td></tr>`).join("")
    : `<tr><td colspan="5" class="muted" style="text-align:center;padding:12px">No active LLM process detected right now.</td></tr>`;

  document.getElementById("turboRamHogsBody").innerHTML = t.top_ram_hogs.map((h) =>
    `<tr><td>${escHtml(h.name)}</td><td>${h.instances}</td><td><strong>${h.ram_gb} GB</strong></td></tr>`
  ).join("");
}

document.getElementById("turboEnableBtn").addEventListener("click", async () => {
  const pin = document.getElementById("chkPinPCores").checked;
  const res = await fetch("/api/turbo/enable", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pin_p_cores: pin }),
  });
  const d = await res.json();
  showToast(d.error || (d.actions || []).join(" · ") || "Turbo enabled");
  if (d.warnings && d.warnings.length) alert(d.warnings.join("\n"));
  fetchTurbo();
});

document.getElementById("turboRestoreBtn").addEventListener("click", async () => {
  const res = await fetch("/api/turbo/restore", { method: "POST" });
  const d = await res.json();
  showToast(d.error || (d.actions || []).join(" · ") || "Restored defaults");
  fetchTurbo();
});

// Open-Source Model Store (Live Hugging Face Hub Browser)
async function searchModelStore(query) {
  const resEl = document.getElementById("storeResults");
  const countEl = document.getElementById("storeCount");
  resEl.innerHTML = `<div class="muted">Searching Hugging Face Hub…</div>`;
  try {
    const r = await fetch(`/api/models/search?q=${encodeURIComponent(query)}&limit=14`);
    const d = await r.json();
    if (!d.ok) {
      resEl.innerHTML = `<div class="muted" style="color:#fca5a5">${escHtml(d.error)}</div>`;
      return;
    }
    countEl.textContent = `${d.models.length} models`;
    resEl.innerHTML = d.models.map((m) => `
      <div class="hub-item store-repo-row" style="cursor:pointer" data-repo="${escHtml(m.repo_id)}">
        <div>
          <strong>${escHtml(m.repo_id)}</strong><br/>
          <span class="muted" style="font-size:11px">↓ ${m.downloads.toLocaleString()} · ♥ ${m.likes}${m.gated ? " · Gated" : ""}</span>
        </div>
        <button class="btn btn-sm btn-ghost store-inspect-btn" data-repo="${escHtml(m.repo_id)}">Files ›</button>
      </div>
    `).join("") || `<div class="muted">No matching GGUF repos found.</div>`;

    resEl.querySelectorAll(".store-repo-row").forEach((row) => {
      row.addEventListener("click", () => inspectStoreRepo(row.dataset.repo));
    });
  } catch (err) {
    resEl.innerHTML = `<div class="muted" style="color:#fca5a5">${escHtml(err.message)}</div>`;
  }
}

async function inspectStoreRepo(repoId) {
  document.getElementById("storeRepoTitle").textContent = repoId;
  const filesEl = document.getElementById("storeFiles");
  filesEl.innerHTML = `<div class="muted">Loading GGUF files…</div>`;
  try {
    const r = await fetch(`/api/models/files?repo=${encodeURIComponent(repoId)}`);
    const d = await r.json();
    if (!d.ok) {
      filesEl.innerHTML = `<div class="muted" style="color:#fca5a5">${escHtml(d.error)}</div>`;
      return;
    }
    if (!d.files.length) {
      filesEl.innerHTML = `<div class="muted">No .gguf files found in this repo.</div>`;
      return;
    }
    filesEl.innerHTML = `<div class="muted" style="font-size:11px;margin-bottom:6px">Safe RAM budget on this PC: ~${d.safe_ram_gb} GB</div>` +
      d.files.map((f) => {
        const cls = f.fit === "OPTIMAL" ? "badge-optimal" : (f.fit === "TIGHT" ? "badge-tight" : "badge-swap-trap");
        return `
          <div class="hub-item">
            <div style="min-width:0;overflow:hidden;text-overflow:ellipsis">
              <strong style="font-size:12px">${escHtml(f.filename)}</strong><br/>
              <span class="muted" style="font-size:11px">${f.size_gb} GB</span>
            </div>
            <div style="display:flex;gap:6px;align-items:center;flex-shrink:0">
              <span class="badge ${cls}">${f.fit}</span>
              <button class="btn btn-sm btn-accent store-dl-btn" data-url="${encodeURIComponent(f.url)}" data-name="${encodeURIComponent(f.filename)}" data-sha="${escHtml(f.sha256 || "")}">⬇ Install</button>
            </div>
          </div>`;
      }).join("");

    filesEl.querySelectorAll(".store-dl-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const resp = await fetch("/api/bootstrap/download-model", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: decodeURIComponent(b.dataset.url),
            filename: decodeURIComponent(b.dataset.name),
            sha256: b.dataset.sha || null,
          }),
        });
        const res = await resp.json();
        showToast(res.message || res.error);
        setTimeout(fetchBootstrap, 600);
      });
    });
  } catch (err) {
    filesEl.innerHTML = `<div class="muted" style="color:#fca5a5">${escHtml(err.message)}</div>`;
  }
}

document.getElementById("storeSearchBtn").addEventListener("click", () => {
  searchModelStore(document.getElementById("storeSearchInput").value.trim() || "qwen2.5");
});
document.getElementById("storeSearchInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") searchModelStore(e.target.value.trim() || "qwen2.5");
});
document.querySelectorAll(".store-quick").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("storeSearchInput").value = btn.dataset.q;
    searchModelStore(btn.dataset.q);
  });
});

// Keep the chat and model controls usable during slow hardware probes.
(async function init() {
  const refresh = async () => {
    await Promise.allSettled([fetchRuntimes(), fetchBootstrap()]);
    setTimeout(refresh, 5000);
  };
  if (typeof setTimeout === "function") refresh();
  const results = await Promise.allSettled([fetchHardware(), fetchBenchHistory(), fetchHub()]);
  if (results[0].status === "fulfilled") {
    await Promise.allSettled([fetchPlan(), fetchTurbo(), runCustomCalc()]);
  } else {
    document.getElementById("hwTierBadge").textContent = "Hardware probe unavailable";
  }
})();
