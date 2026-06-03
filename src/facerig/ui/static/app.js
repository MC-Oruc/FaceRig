const state = {
  emotionNames: [],
  blendshapeNames: [],
  emotion: [],
  previous: Array(24).fill(0),
  deltaTime: 1 / 30,
  timeSinceUpdate: 0,
  inferenceFps: 12,
  renderFps: 30,
  hiddenTabMode: "pause",
  streamId: "ui-preview",
  resetNextInference: true,
  style: [0.5, 0.5],
  frame: 0,
  playing: false,
  playTimer: null,
  renderTimer: null,
  inferring: false,
  rig: null,
  previewMode: "mesh",
  meshUrl: "/mesh/ARKitMesh.glb",
  gltfLoaderClass: null,
  gltfLoaderPromise: null,
  model: { selected: "", options: [] },
  dataset: { selected: "", options: [] },
  analytics: { selected: "", options: [] },
  lossChart: null,
  metricsChart: null,
  chartScale: "logarithmic",
  telemetrySmooth: null,
  checkpoints: [],
  pendingInfer: false,
  inferSocket: null,
  inferSocketPromise: null,
  trainSocket: null,
  device: { selected: "auto", effective: "unknown", cudaAvailable: false, modes: ["auto", "cpu", "cuda"] },
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text);
  }
  return response.json();
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeClassToken(value, allowed, fallback) {
  return allowed.includes(value) ? value : fallback;
}

function websocketUrl(path) {
  const scheme = window.location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${window.location.host}${path}`;
}

function connectInferSocket() {
  if (state.inferSocket && state.inferSocket.readyState === WebSocket.OPEN) {
    return Promise.resolve(state.inferSocket);
  }
  if (state.inferSocketPromise) {
    return state.inferSocketPromise;
  }

  state.inferSocketPromise = new Promise((resolve, reject) => {
    const socket = new WebSocket(websocketUrl("/ws/infer"));
    const timeout = window.setTimeout(() => {
      socket.close();
      reject(new Error("Inference socket timeout"));
    }, 3000);

    socket.addEventListener("open", () => {
      window.clearTimeout(timeout);
      state.inferSocket = socket;
      state.inferSocketPromise = null;
      resolve(socket);
    }, { once: true });

    socket.addEventListener("close", () => {
      if (state.inferSocket === socket) {
        state.inferSocket = null;
      }
      state.inferSocketPromise = null;
    });

    socket.addEventListener("error", () => {
      window.clearTimeout(timeout);
      state.inferSocketPromise = null;
      reject(new Error("Inference socket failed"));
    }, { once: true });
  });
  return state.inferSocketPromise;
}

async function inferViaSocket(payload) {
  const socket = await connectInferSocket();
  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      reject(new Error("Inference socket response timeout"));
    }, 30000);

    const cleanup = () => {
      window.clearTimeout(timeout);
      socket.removeEventListener("message", onMessage);
      socket.removeEventListener("close", onClose);
      socket.removeEventListener("error", onError);
    };
    const onMessage = (event) => {
      cleanup();
      const data = JSON.parse(event.data);
      if (!data.ok) {
        reject(new Error(data.error || "Inference failed"));
      } else {
        delete data.ok;
        resolve(data);
      }
    };
    const onClose = () => {
      cleanup();
      reject(new Error("Inference socket closed"));
    };
    const onError = () => {
      cleanup();
      reject(new Error("Inference socket failed"));
    };

    socket.addEventListener("message", onMessage);
    socket.addEventListener("close", onClose);
    socket.addEventListener("error", onError);
    socket.send(JSON.stringify(payload));
  });
}

async function inferRequest(payload) {
  try {
    return await inferViaSocket(payload);
  } catch {
    return api("/api/infer", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }
}

function connectTrainSocket() {
  if (state.trainSocket && state.trainSocket.readyState === WebSocket.OPEN) {
    return;
  }
  const socket = new WebSocket(websocketUrl("/ws/train"));
  state.trainSocket = socket;
  socket.addEventListener("message", (event) => {
    renderTraining(JSON.parse(event.data));
  });
  socket.addEventListener("close", () => {
    if (state.trainSocket === socket) {
      state.trainSocket = null;
      window.setTimeout(connectTrainSocket, 1000);
    }
  });
}

function $(id) {
  return document.getElementById(id);
}

function on(id, eventName, handler) {
  const element = $(id);
  if (!element) return;
  element.addEventListener(eventName, handler);
}

function numberOr(value, fallback = 0) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : fallback;
}

function telemetryCell(label, value, extraClass = "") {
  return `
    <div class="telemetry-cell ${extraClass}">
      <span class="label" title="${label}">${label}</span>
      <span class="value font-mono" title="${value}">${value}</span>
    </div>
  `;
}

function fmtMs(value, digits = 2) {
  return `${numberOr(value).toFixed(digits)} ms`;
}

function fmtPct(value, digits = 1) {
  return `${numberOr(value).toFixed(digits)}%`;
}

function fmtMb(value, digits = 1) {
  return `${numberOr(value).toFixed(digits)} MB`;
}

function fmtWeight(value) {
  const mb = numberOr(value);
  return mb < 1 ? `${(mb * 1024).toFixed(1)} KB` : `${mb.toFixed(2)} MB`;
}

function clampNumber(value, min, max, fallback) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return fallback;
  return Math.max(min, Math.min(max, numeric));
}

function fmtDuration(seconds) {
  const total = Math.max(0, Math.round(numberOr(seconds, 0)));
  if (!total) return "—";
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${secs}s`;
  return `${secs}s`;
}

function setJson(id, value, compact = false) {
  $(id).textContent = JSON.stringify(value, null, compact ? 0 : 2);
}

function setDeviceState(device) {
  state.device = {
    selected: device.selected || "auto",
    effective: device.effective || "unknown",
    cudaAvailable: Boolean(device.cuda_available),
    modes: device.modes || ["auto", "cpu", "cuda"],
  };
  renderDeviceBadge();
}

function setModelState(model) {
  state.model = {
    selected: model?.selected || "",
    options: model?.options || [],
  };
  renderModelSelect();
}

function renderModelSelect() {
  const select = $("activeModel");
  if (!select) return;
  const previousValue = select.value || state.model.selected;
  if (!state.model.options.length) {
    select.innerHTML = `<option value="">.pt model bulunamadı</option>`;
    return;
  }

  select.innerHTML = state.model.options.map((entry) => {
    const groupLabels = {
      trained: "RUN",
      root: "KOK",
      legacy: "GIT",
      checkpoint: "CP",
      selected: "SECILI",
    };
    const group = groupLabels[entry.group] || "MODEL";
    const size = Number.isFinite(Number(entry.size_mb)) ? `${Number(entry.size_mb).toFixed(2)} MB` : "";
    const label = `${group} | ${entry.label} ${size ? `| ${size}` : ""}`;
    return `<option value="${escapeHtml(entry.path)}">${escapeHtml(label)}</option>`;
  }).join("");
  select.value = state.model.options.some((entry) => entry.path === previousValue)
    ? previousValue
    : state.model.selected;
}

async function loadModels() {
  try {
    setModelState(await api("/api/models"));
  } catch {
    const select = $("activeModel");
    if (select) select.innerHTML = `<option value="">Model listesi alınamadı</option>`;
  }
}

async function selectActiveModel() {
  const select = $("activeModel");
  if (!select || !select.value || select.value === state.model.selected) return;
  setModelState(await api("/api/models/select", {
    method: "POST",
    body: JSON.stringify({ path: select.value }),
  }));
  state.previous = Array(24).fill(0);
  state.frame = 0;
  state.timeSinceUpdate = 0;
  state.resetNextInference = true;
  state.streamId = `ui-preview-${Date.now()}`;
  state.telemetrySmooth = null;
  updateBars();
  updateTable();
  updateRig();
  const active = state.model.options.find((entry) => entry.path === state.model.selected);
  $("modelMessage").textContent = `Seçili model: ${active?.name || "model"}`;
}

function setAnalyticsState(payload) {
  state.analytics = {
    selected: payload?.selected || "",
    options: payload?.options || [],
  };
  renderAnalyticsSelect();
}

function renderAnalyticsSelect() {
  const select = $("analyticsModel");
  if (!select) return;
  const previousValue = select.value || state.analytics.selected;
  if (!state.analytics.options.length) {
    select.innerHTML = `<option value="">Analytics verisi yok</option>`;
    return;
  }

  select.innerHTML = state.analytics.options.map((entry) => {
    const epochs = entry.completed_epochs != null ? `${entry.completed_epochs} epoch` : "";
    const label = `${entry.model_name || entry.name}${epochs ? ` | ${epochs}` : ""}`;
    return `<option value="${escapeHtml(entry.path)}">${escapeHtml(label)}</option>`;
  }).join("");
  select.value = state.analytics.options.some((entry) => entry.path === previousValue)
    ? previousValue
    : state.analytics.selected;
}

async function loadAnalyticsOptions() {
  try {
    setAnalyticsState(await api("/api/metrics/options"));
  } catch {
    const select = $("analyticsModel");
    if (select) select.innerHTML = `<option value="">Analytics listesi alınamadı</option>`;
  }
}

async function selectAnalyticsModel() {
  const select = $("analyticsModel");
  if (!select || !select.value) return;
  state.analytics.selected = select.value;
  await loadMetrics();
}

function renderDeviceBadge() {
  const badge = $("deviceBadge");
  const selected = state.device.selected.toUpperCase();
  const effective = state.device.effective.toUpperCase();
  badge.textContent = `DEVICE: ${selected} -> ${effective}`;
  badge.classList.toggle("active", state.device.effective === "cuda");
  badge.title = "Device seç";
  document.querySelectorAll("#deviceMenu [data-device]").forEach((button) => {
    const mode = button.dataset.device;
    const disabled = mode === "cuda" && !state.device.cudaAvailable;
    button.disabled = disabled;
    button.setAttribute("aria-checked", String(mode === state.device.selected));
    button.classList.toggle("active", mode === state.device.selected);
  });
}

function toggleDeviceMenu(forceOpen = null) {
  const menu = $("deviceMenu");
  const badge = $("deviceBadge");
  const shouldOpen = forceOpen === null ? menu.hidden : forceOpen;
  menu.hidden = !shouldOpen;
  badge.setAttribute("aria-expanded", String(!menu.hidden));
}

async function chooseDevice(next) {
  if (next === "cuda" && !state.device.cudaAvailable) return;
  const device = await api("/api/device", {
    method: "POST",
    body: JSON.stringify({ device: next }),
  });
  setDeviceState(device);
  toggleDeviceMenu(false);
  state.telemetrySmooth = null;
  state.resetNextInference = true;
  if (!state.playing) {
    await inferStep();
  }
}

function compactTrainingState(data) {
  const events = data.events || [];
  const epochs = events.filter((event) => event.event === "epoch");
  const checkpoints = events.filter((event) => event.event === "checkpoint");
  const started = events.find((event) => event.event === "started");
  const finished = events.find((event) => event.event === "finished");
  const last = epochs[epochs.length - 1];
  const total = started ? started.epochs : 0;

  return {
    status: data.status,
    running: data.running,
    epoch: last ? `${last.epoch}/${total}` : `0/${total}`,
    train_loss: last ? Number(last.train_loss.toFixed(8)) : null,
    train_rollout_loss: last && Number.isFinite(Number(last.train_rollout_loss))
      ? Number(Number(last.train_rollout_loss).toFixed(8))
      : null,
    val_loss: last ? Number(last.val_loss.toFixed(8)) : null,
    best_val_loss: last ? Number(last.best_val_loss.toFixed(8)) : null,
    eta: last ? fmtDuration(last.eta_seconds) : "—",
    stopped: last ? Boolean(last.stopped) : false,
    early_stopped: finished ? Boolean(finished.early_stopped) : Boolean(last && last.early_stopped),
    stop_reason: finished ? finished.stop_reason : (last ? last.stop_reason : null),
    checkpoint: finished ? finished.checkpoint : null,
    training_checkpoint: checkpoints.length ? checkpoints[checkpoints.length - 1].path : null,
    run_id: started ? started.run_id : null,
    resume_checkpoint: started ? started.resume_checkpoint : null,
    onnx: finished ? finished.onnx : null,
    error: data.error || null,
  };
}

function renderTrainingLogs(compactData) {
  const container = $("trainJsonDetails");
  if (!container) return;

  if (!compactData) {
    container.innerHTML = `<div class="muted padding-12">Training session bekleniyor...</div>`;
    return;
  }

  let statusClass = `status-${compactData.status}`;
  let statusText = trainingStatusLabel(compactData.status);

  let errorHtml = "";
  if (compactData.error) {
    errorHtml = `
      <div class="error-panel">
        <div class="error-header font-bold text-red">Training Hatası (Traceback)</div>
        <pre class="error-body">${compactData.error}</pre>
      </div>
    `;
  }

  const cpName = compactData.checkpoint ? compactData.checkpoint.split(/[\\/]/).pop() : "—";
  const trainingCpName = compactData.training_checkpoint ? compactData.training_checkpoint.split(/[\\/]/).pop() : "—";
  const resumeCpName = compactData.resume_checkpoint ? compactData.resume_checkpoint.split(/[\\/]/).pop() : "Yeni run";
  const onnxName = compactData.onnx ? compactData.onnx.split(/[\\/]/).pop() : "—";

  container.innerHTML = `
    <div class="logs-meta-panel">
      <div class="detail-row">
        <span class="detail-label">Job Status</span>
        <span class="detail-val"><strong class="${statusClass}">${statusText}</strong></span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Current Epoch</span>
        <span class="detail-val font-mono">${compactData.epoch || "0/0"}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Kalan Süre</span>
        <span class="detail-val font-mono">${compactData.eta || "—"}</span>
      </div>
      ${compactData.train_rollout_loss != null ? `
      <div class="detail-row">
        <span class="detail-label">Train Rollout</span>
        <span class="detail-val font-mono">${Number(compactData.train_rollout_loss).toFixed(6)}</span>
      </div>
      ` : ""}
      <div class="detail-row">
        <span class="detail-label">Auto Stop</span>
        <span class="detail-val font-mono">${compactData.early_stopped ? stopReasonLabel(compactData.stop_reason) : "HAZIR"}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Run ID</span>
        <span class="detail-val font-mono">${compactData.run_id || "—"}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Resume From</span>
        <span class="detail-val font-mono text-cyan" title="${compactData.resume_checkpoint || ''}">${resumeCpName}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Training Checkpoint</span>
        <span class="detail-val font-mono text-amber" title="${compactData.training_checkpoint || ''}">${trainingCpName}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">PyTorch Checkpoint</span>
        <span class="detail-val font-mono text-amber" title="${compactData.checkpoint || ''}">${cpName}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">ONNX Export Model</span>
        <span class="detail-val font-mono text-cyan" title="${compactData.onnx || ''}">${onnxName}</span>
      </div>
      ${errorHtml}
    </div>
  `;
}

function stopReasonLabel(reason) {
  const labels = {
    target_val_loss: "Target Val Loss",
    target_train_loss: "Target Train Loss",
    divergence_loss: "Divergence Loss",
    plateau: "Plateau",
    overfit_gap: "Overfit Gap",
    aborted: "Aborted",
  };
  return labels[reason] || String(reason || "Triggered").replace(/_/g, " ");
}

function trainingStatusLabel(status) {
  const labels = {
    idle: "BEKLEMEDE",
    running: "ÇALIŞIYOR",
    paused: "DURAKLATILDI",
    stopping: "DURUYOR",
    stopped: "DURDU",
    finished: "BİTTİ",
    failed: "HATA",
  };
  return labels[status] || String(status || "—").toUpperCase();
}

function diagnosisLabel(label) {
  const labels = {
    stable: "stabil",
    near_target_miss: "target'a yakın kaçırma",
    target_not_reached: "target'a ulaşmadı",
    validation_above_target: "validation target üstünde",
    generalization_gap: "generalization gap",
    severe_generalization_gap: "ağır generalization gap",
    overfit: "overfit",
    approaching_overfit: "overfit'e yaklaşıyor",
    mild_overfit: "hafif overfit",
    underfit: "underfit",
    high_loss: "yüksek loss",
    unstable: "stabil değil",
    moderate_instability: "orta instability",
    loss_spikes: "loss sıçramaları",
    divergence: "divergence",
    approaching_divergence: "divergence'a yaklaşıyor",
    plateau: "plateau",
    converging_well: "iyi converge ediyor",
    val_target_reached: "val target'a ulaştı",
    capacity_issue: "capacity sorunu",
    incomplete_run: "eksik run",
    aborted_run: "iptal edilmiş run",
  };
  return labels[label] || String(label || "").replace(/_/g, " ");
}

function localizeDiagnosisText(text) {
  return String(text || "")
    .replace("WARNING:", "UYARI:")
    .replace("CRITICAL:", "KRİTİK:")
    .replace("Training is converging well.", "Training iyi converge ediyor.")
    .replace("Training is progressing normally.", "Training normal ilerliyor.")
    .replace("Generalization Gap", "Generalization Gap")
    .replace("Validation missed target slightly", "Validation target'ı az farkla kaçırdı")
    .replace("Validation loss is much higher than train rollout loss", "Validation loss, train rollout loss'tan çok daha yüksek")
    .replace("Validation loss is much higher than training loss", "Validation loss, training loss'tan çok daha yüksek")
    .replace("The model may not generalize well.", "Model iyi genelleme yapmayabilir.")
    .replace("Train loss:", "Train loss:")
    .replace("Train rollout loss:", "Train rollout loss:")
    .replace("Val loss:", "Val loss:")
    .replace("Gap ratio:", "Gap ratio:")
    .replace("gap:", "gap:")
    .replace("Training ended, but validation did not reach target", "Training bitti, fakat validation target'a ulaşmadı")
    .replace("Training was aborted.", "Training iptal edildi.")
    .replace("Treat this as an incomplete run, not a final model result.", "Bunu final model sonucu değil, eksik run olarak değerlendir.")
    .replace("Training ended before the planned epoch count", "Training planlanan epoch sayısından önce bitti")
    .replace("Do not read this as a completed run.", "Bunu tamamlanmış run olarak okuma.");
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      $(button.dataset.tab).classList.add("active");
      if (button.dataset.tab === "metrics") loadMetrics();
      if (button.dataset.tab === "training") {
        loadDatasets();
        loadCheckpoints();
      }
    });
  });
}

function setupPreviewMode() {
  const meshBtn = $("meshPreviewBtn");
  const rigBtn = $("rigPreviewBtn");
  if (!meshBtn || !rigBtn) return;

  const setMode = (mode) => {
    state.previewMode = mode;
    meshBtn.classList.toggle("active", mode === "mesh");
    rigBtn.classList.toggle("active", mode === "rig");
    initRig();
  };

  meshBtn.addEventListener("click", () => setMode("mesh"));
  rigBtn.addEventListener("click", () => setMode("rig"));
}

async function init() {
  setupTabs();
  const status = await api("/api/status");
  state.emotionNames = status.emotion_names;
  state.blendshapeNames = status.blendshape_names;
  state.emotion = state.emotionNames.map((name) => (name === "neutral" ? 1 : 0));
  setDeviceState(status.device);
  setModelState(status.model);
  buildEmotionControls();
  setupButtons();
  connectTrainSocket();
  setupPreviewMode();
  setupScaleToggles();
  if ($("styleA")) updateSliderFill($("styleA"));
  setupCollapsibles();
  loadDatasets();
  loadCheckpoints();
  loadModels();
  updateBars();
  updateTable();
  setTimeout(async () => {
    initRig();
    await inferStep();
  }, 100);
}

function buildEmotionControls() {
  const container = $("emotionControls");
  while (container.firstChild) container.removeChild(container.firstChild);
  state.emotionNames.forEach((name, index) => {
    const card = document.createElement("div");
    card.className = "emotion-slider";
    if (state.emotion[index] > 0.001) card.classList.add("active");
    const header = document.createElement("div");
    header.className = "slider-header";
    const label = document.createElement("span");
    label.className = "slider-name";
    label.textContent = name;
    const badge = document.createElement("span");
    badge.className = "slider-value";
    badge.id = `emo-val-${index}`;
    badge.textContent = state.emotion[index].toFixed(2);
    header.appendChild(label);
    header.appendChild(badge);
    const input = document.createElement("input");
    input.type = "range";
    input.min = "0";
    input.max = "1";
    input.step = "0.001";
    input.value = state.emotion[index];
    updateSliderFill(input);
    input.addEventListener("input", async () => {
      state.emotion[index] = Number(input.value);
      state.timeSinceUpdate = 0;
      badge.textContent = state.emotion[index].toFixed(2);
      updateSliderFill(input);
      card.classList.toggle("active", state.emotion[index] > 0.001);
      await inferStep();
    });
    card.appendChild(header);
    card.appendChild(input);
    container.appendChild(card);
  });
}

function updateSliderFill(input) {
  const pct = ((input.value - input.min) / (input.max - input.min)) * 100;
  input.style.background = `linear-gradient(to right, rgba(251,191,36,0.7) ${pct}%, rgba(51,65,85,0.4) ${pct}%)`;
}

function setupCollapsibles() {
  document.querySelectorAll(".collapsible-header").forEach((header) => {
    header.addEventListener("click", () => {
      const targetId = header.dataset.target;
      const body = $(`${targetId}Body`);
      if (!body) return;
      const isOpen = body.classList.contains("open");
      body.classList.toggle("open", !isOpen);
      header.classList.toggle("open", !isOpen);
    });
  });
}

function setupButtons() {
  on("deviceBadge", "click", () => toggleDeviceMenu());
  on("deviceBadge", "keydown", (event) => {
    if (event.key === "Enter" || event.key === " " || event.key === "ArrowDown") {
      event.preventDefault();
      toggleDeviceMenu(true);
      const active = document.querySelector("#deviceMenu button.active:not(:disabled)");
      const first = document.querySelector("#deviceMenu button:not(:disabled)");
      (active || first)?.focus();
    }
  });
  document.querySelectorAll("#deviceMenu [data-device]").forEach((button) => {
    button.addEventListener("click", () => chooseDevice(button.dataset.device));
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".device-picker")) {
      toggleDeviceMenu(false);
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      toggleDeviceMenu(false);
      $("deviceBadge").focus();
    }
  });
  on("styleA", "input", () => {
    const value = Number($("styleA").value);
    state.style = [value, 1 - value];
    $("styleAVal").textContent = value.toFixed(2);
    updateSliderFill($("styleA"));
  });
  on("deltaTime", "change", () => {
    state.deltaTime = clampNumber($("deltaTime").value, 0.001, 0.2, 1 / state.inferenceFps);
    $("deltaTime").value = state.deltaTime.toFixed(3);
  });
  on("inferenceFps", "change", () => {
    state.inferenceFps = clampNumber($("inferenceFps").value, 1, 60, 12);
    $("inferenceFps").value = String(Math.round(state.inferenceFps));
  });
  on("trainingDataset", "change", async () => {
    state.dataset.selected = $("trainingDataset").value;
    await loadData(state.dataset.selected);
  });
  on("renderFps", "change", () => {
    state.renderFps = clampNumber($("renderFps").value, 1, 60, 30);
    $("renderFps").value = String(Math.round(state.renderFps));
    if (state.rig) state.rig.minFrameMs = 1000 / state.renderFps;
  });
  on("hiddenTabMode", "change", () => {
    state.hiddenTabMode = $("hiddenTabMode").value;
  });
  on("stepBtn", "click", inferStep);
  on("resetBtn", "click", async () => {
    state.previous = Array(24).fill(0);
    state.frame = 0;
    state.timeSinceUpdate = 0;
    state.telemetrySmooth = null;
    state.resetNextInference = true;
    await inferStep();
  });
  on("playBtn", "click", () => {
    state.playing = !state.playing;
    $("playBtn").textContent = state.playing ? "Duraklat" : "Başlat";
    if (state.playing) {
      schedulePlayStep();
      scheduleRenderStep();
    } else {
      clearTimeout(state.playTimer);
      clearTimeout(state.renderTimer);
      state.playTimer = null;
      state.renderTimer = null;
    }
  });
  on("benchmarkBtn", "click", runBenchmark);
  on("activeModel", "change", selectActiveModel);
  on("analyticsModel", "change", selectAnalyticsModel);
  on("startTrainBtn", "click", trainingAction);
  on("abortTrainBtn", "click", async () => {
    await api("/api/train/abort", { method: "POST" });
  });
  on("clearTrainBtn", "click", async () => {
    await api("/api/train/clear", { method: "POST" });
  });
  on("refreshCheckpointsBtn", "click", async () => {
    await loadCheckpoints();
    await loadModels();
  });
  on("exportBtn", "click", exportOnnx);
  document.addEventListener("visibilitychange", () => {
    if (!state.playing) return;
    clearTimeout(state.playTimer);
    state.playTimer = null;
    schedulePlayStep();
  });
}

function setupScaleToggles() {
  document.querySelectorAll(".scale-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scale = btn.dataset.scale;
      state.chartScale = scale;
      
      // Update UI active states for all scale toggle button groups
      document.querySelectorAll(".scale-btn").forEach((other) => {
        other.classList.toggle("active", other.dataset.scale === scale);
      });

      // Update scale on existing charts and redraw
      if (state.lossChart) {
        state.lossChart.options.scales.y.type = scale;
        state.lossChart.update();
      }
      if (state.metricsChart) {
        state.metricsChart.options.scales.y.type = scale;
        state.metricsChart.update();
      }
    });
  });
}

function schedulePlayStep() {
  if (!state.playing) return;
  if (document.visibilityState === "hidden" && state.hiddenTabMode === "pause") {
    state.playTimer = setTimeout(schedulePlayStep, 1000);
    return;
  }
  const intervalMs = document.visibilityState === "hidden" && state.hiddenTabMode === "slow"
    ? 1000
    : 1000 / Math.max(1, state.inferenceFps);
  state.playTimer = setTimeout(async () => {
    await inferStep();
    schedulePlayStep();
  }, Math.max(16, intervalMs));
}

function scheduleRenderStep() {
  if (!state.playing) return;
  state.renderTimer = setTimeout(() => {
    updateRig();
    scheduleRenderStep();
  }, Math.max(16, 1000 / Math.max(1, state.renderFps)));
}

async function inferStep() {
  if (state.inferring) {
    state.pendingInfer = true;
    return;
  }
  state.inferring = true;
  state.pendingInfer = false;
  const start = performance.now();
  try {
    const result = await inferRequest({
      stream_id: state.streamId,
      emotion_values: state.emotion,
      previous_blendshape: state.previous,
      delta_time: state.deltaTime,
      time_since_last_emotion_update: state.timeSinceUpdate,
      style_values: state.style,
      reset_state: state.resetNextInference,
    });
    state.resetNextInference = false;
    const rtt = performance.now() - start;
    state.previous = result.blendshape_values;
    state.frame += 1;
    state.timeSinceUpdate = Math.min(state.timeSinceUpdate + state.deltaTime, 5.0);
    $("modelMessage").textContent = result.model_message || "";
    const fpsVal = state.inferenceFps;
    const modelLatency = result.latency_ms || 0;
    
    // EMA Smooth helper to prevent flickering
    const smooth = (key, newVal, alpha = 0.12) => {
      newVal = numberOr(newVal, state.telemetrySmooth ? state.telemetrySmooth[key] : 0);
      if (!state.telemetrySmooth) {
        state.telemetrySmooth = {};
      }
      if (state.telemetrySmooth[key] === undefined || state.frame <= 1) {
        state.telemetrySmooth[key] = newVal;
      } else {
        state.telemetrySmooth[key] = state.telemetrySmooth[key] * (1 - alpha) + newVal * alpha;
      }
      return state.telemetrySmooth[key];
    };

    const modelLatencySmooth = smooth("modelLatency", modelLatency);
    const rttSmooth = smooth("rtt", rtt);
    const fpsSmooth = smooth("fps", fpsVal);

    // Construct rich telemetry grid cells
    let cells = [];

    cells.push(telemetryCell("Frame", state.frame));
    cells.push(telemetryCell("Model", fmtMs(modelLatencySmooth)));
    cells.push(telemetryCell("Stream", fmtMs(rttSmooth, 1)));
    cells.push(telemetryCell("FPS", fpsSmooth.toFixed(0)));

    if (result.telemetry) {
      const tel = result.telemetry;
      const apiProcess = tel.api_process || {};
      const modelProcess = tel.model_process || {};

      const sysCpuSmooth = smooth("sysCpu", tel.system_cpu_pct);
      const apiCpuSmooth = smooth("apiCpu", apiProcess.cpu_pct);
      const apiRamSmooth = smooth("apiRam", apiProcess.ram_mb);
      const modelCpuSmooth = smooth("modelCpu", modelProcess.cpu_pct);
      const modelRamSmooth = smooth("modelRam", modelProcess.ram_mb);
      const modelMemSmooth = smooth("modelMem", modelProcess.model_weights_mb ?? modelProcess.model_mem_mb);

      const deviceValue = (tel.device || "cpu").toUpperCase();
      cells.push(telemetryCell("Device", deviceValue, tel.device === "cuda" ? "hot" : ""));
      cells.push(telemetryCell("Infer", fmtMs(smooth("inferMs", tel.infer_ms))));
      cells.push(telemetryCell("Sys CPU", fmtPct(sysCpuSmooth)));
      cells.push(telemetryCell("API CPU", fmtPct(apiCpuSmooth)));
      cells.push(telemetryCell("Mdl CPU", fmtPct(modelCpuSmooth)));
      cells.push(telemetryCell("API RAM", fmtMb(apiRamSmooth)));
      cells.push(telemetryCell("Worker", fmtMb(modelRamSmooth)));
      cells.push(telemetryCell("Weights", fmtWeight(modelMemSmooth)));

      if (tel.gpu) {
        let modelVramSmooth = smooth("modelVram", tel.gpu.model_allocated_mb);
        let gpuVramSmooth = smooth("gpuVram", tel.gpu.system_pct);

        cells.push(telemetryCell("Mdl VRAM", fmtMb(modelVramSmooth, 2), "gpu"));
        cells.push(telemetryCell("GPU VRAM", fmtPct(gpuVramSmooth), "gpu"));
      }
    } else {
      cells.push(telemetryCell("Device", "CPU"));
    }

    const telemetryHtml = `
      <div class="telemetry-grid">
        ${cells.join("")}
      </div>
    `;

    $("frameInfo").innerHTML = telemetryHtml;
    updateBars();
    updateTable();
    if (!state.playing) {
      updateRig();
    }
  } catch (error) {
    $("frameInfo").innerHTML = `
      <div class="telemetry-grid" style="border-color: rgba(239, 68, 68, 0.3); grid-template-columns: 1fr;">
        <div class="telemetry-cell" style="border: none; padding-bottom: 0;">
          <span class="label" style="color: var(--accent-red) !important">HATA</span>
          <span class="value font-mono" style="color: var(--accent-red) !important; text-align: left; min-width: auto;">${error.message}</span>
        </div>
      </div>
    `;
  } finally {
    state.inferring = false;
    if (state.pendingInfer) {
      void inferStep();
    }
  }
}

async function runBenchmark() {
  const button = $("benchmarkBtn");
  const oldText = button ? button.textContent : "";
  if (button) {
    button.disabled = true;
    button.textContent = "BENCH...";
  }
  try {
    const result = await api("/api/benchmark", {
      method: "POST",
      body: JSON.stringify({ iterations: 1000, warmup: 50 }),
    });
    const device = String(result.device || "cpu").toUpperCase();
    $("frameInfo").innerHTML = `
      <div class="telemetry-grid">
        ${telemetryCell("Bench Device", device)}
        ${telemetryCell("Avg Wall", fmtMs(result.avg_wall_ms, 4))}
        ${telemetryCell("Avg CPU", fmtMs(result.avg_cpu_ms, 4))}
        ${telemetryCell("Throughput", `${numberOr(result.throughput_fps).toFixed(0)} FPS`)}
        ${telemetryCell("Iterations", result.iterations)}
        ${telemetryCell("Torch Threads", result.torch_threads ?? "N/A")}
      </div>
    `;
  } catch (error) {
    $("frameInfo").innerHTML = `<div class="muted">Benchmark başarısız: ${escapeHtml(error.message)}</div>`;
  } finally {
    if (button) {
      button.disabled = false;
      button.textContent = oldText;
    }
  }
}

function updateTable() {
  const tbody = $("blendshapeTable").querySelector("tbody") || $("blendshapeTable").createTBody();
  while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
  state.blendshapeNames.forEach((name, index) => {
    const value = state.previous[index] || 0;
    const tr = document.createElement("tr");
    const tdName = document.createElement("td");
    tdName.textContent = name;
    const tdValue = document.createElement("td");
    tdValue.textContent = value.toFixed(4);
    tr.appendChild(tdName);
    tr.appendChild(tdValue);
    tbody.appendChild(tr);
  });
}

function updateBars() {
  const container = $("blendshapeBars");
  if (!container) return;
  
  if (container.children.length === 0) {
    state.blendshapeNames.forEach((name, index) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      const label = document.createElement("div");
      label.className = "bar-label";
      label.textContent = name;
      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.id = `bar-fill-${index}`;
      track.appendChild(fill);
      const val = document.createElement("div");
      val.className = "bar-value";
      val.id = `bar-val-${index}`;
      val.textContent = "0.000";
      row.appendChild(label);
      row.appendChild(track);
      row.appendChild(val);
      container.appendChild(row);
    });
  }

  state.blendshapeNames.forEach((_, index) => {
    const value = state.previous[index] || 0;
    $(`bar-fill-${index}`).style.width = `${value * 100}%`;
    $(`bar-val-${index}`).textContent = value.toFixed(3);
  });
}

async function loadDatasets() {
  const select = $("trainingDataset");
  try {
    const datasets = await api("/api/datasets");
    state.dataset = datasets;
    renderDatasetSelect();
    await loadData(state.dataset.selected);
  } catch (error) {
    if (select) {
      select.innerHTML = `<option value="">Dataset listesi alınamadı</option>`;
    }
    renderDatasetDetails({ data_exists: false, error: error.message });
  }
}

function renderDatasetSelect() {
  const select = $("trainingDataset");
  if (!select) return;
  const options = state.dataset.options || [];
  if (!options.length) {
    select.innerHTML = `<option value="">Dataset yok</option>`;
    return;
  }
  select.innerHTML = options.map((item) => {
    const frames = Number(item.frames);
    const frameText = Number.isFinite(frames) ? `${frames.toLocaleString()} frame` : "frame ?";
    const sizeText = Number.isFinite(Number(item.size_mb)) ? `${Number(item.size_mb).toFixed(1)} MB` : "size ?";
    const label = `${item.kind} | ${item.name} | ${frameText} | ${sizeText}`;
    return `<option value="${escapeHtml(item.path)}">${escapeHtml(label)}</option>`;
  }).join("");
  const selected = state.dataset.selected || options.find((item) => item.selected)?.path || options[0].path;
  if (options.some((item) => item.path === selected)) {
    select.value = selected;
    state.dataset.selected = selected;
  }
}

async function loadData(path = state.dataset.selected) {
  const query = path ? `?path=${encodeURIComponent(path)}` : "";
  const data = await api(`/api/data${query}`);
  renderDatasetDetails(data);
}

function renderDatasetDetails(data) {
  const container = $("datasetDetails");
  if (!container) return;
  
  if (!data || !data.data_exists) {
    const errorText = data?.error ? `<div class="muted padding-12">${escapeHtml(data.error)}</div>` : "";
    container.innerHTML = `<div class="muted padding-12">Dataset dosyası bulunamadı. Önce synthetic veya BEAT processed data üret.</div>${errorText}`;
    return;
  }

  const pathParts = data.data_path.split(/[\\/]/);
  const fileName = pathParts[pathParts.length - 1];
  
  const xShapeText = data.x_shape ? `${data.x_shape[0].toLocaleString()} sample × ${data.x_shape[1]} input` : "—";
  const yShapeText = data.y_shape ? `${data.y_shape[0].toLocaleString()} sample × ${data.y_shape[1]} target` : "—";
  const xType = data.x_dtype ? data.x_dtype : "—";
  const yType = data.y_dtype ? data.y_dtype : "—";

  let metaHtml = "";
  if (data.metadata) {
    const m = data.metadata;
    const cfg = m.config || {};
    metaHtml = `
      <div class="detail-row">
        <span class="detail-label">Source</span>
        <span class="detail-val font-mono">${escapeHtml(m.source ?? "N/A")}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Clips</span>
        <span class="detail-val font-mono">${m.clip_count ?? "N/A"}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Duration</span>
        <span class="detail-val font-mono">${m.duration_seconds_from_frames ? Number(m.duration_seconds_from_frames).toFixed(1) + "s" : "N/A"}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Seed / Temp</span>
        <span class="detail-val font-mono">${cfg.seed ?? "N/A"} / ${cfg.temperature ?? "N/A"}</span>
      </div>
    `;
  }

  container.innerHTML = `
    <div class="dataset-meta-panel">
      <div class="detail-row">
        <span class="detail-label">Dosya Adı</span>
        <span class="detail-val font-mono text-cyan" title="${data.data_path}">${fileName}</span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Features (X)</span>
        <span class="detail-val"><strong>${xShapeText}</strong> <span class="muted font-mono">(${xType})</span></span>
      </div>
      <div class="detail-row">
        <span class="detail-label">Targets (y)</span>
        <span class="detail-val"><strong>${yShapeText}</strong> <span class="muted font-mono">(${yType})</span></span>
      </div>
      ${metaHtml}
    </div>
  `;
}

async function loadCheckpoints() {
  const select = $("resumeCheckpoint");
  if (!select) return;
  const previousValue = select.value;
  try {
    const data = await api("/api/train/checkpoints");
    state.checkpoints = data.entries || [];
    const options = [`<option value="">Yeni run</option>`].concat(
      state.checkpoints.map((entry) => {
        const epoch = Number(entry.epoch || 0);
        const val = Number(entry.val_loss);
        const best = Number(entry.best_val_loss);
        const runId = String(entry.run_id || "run");
        const signature = String(entry.run_signature || "").slice(0, 10);
        const valText = Number.isFinite(val) ? val.toExponential(3) : "-";
        const bestText = Number.isFinite(best) ? best.toExponential(3) : "-";
        const label = `${runId} | E${epoch} | val ${valText} | best ${bestText} | ${signature}`;
        return `<option value="${escapeHtml(entry.path)}">${escapeHtml(label)}</option>`;
      }),
    );
    select.innerHTML = options.join("");
    if (previousValue && state.checkpoints.some((entry) => entry.path === previousValue)) {
      select.value = previousValue;
    }
  } catch {
    select.innerHTML = `<option value="">Checkpoint listesi alınamadı</option>`;
  }
}

async function startTraining() {
  const payload = {
    epochs: Number($("trainEpochs").value),
    batch_size: Number($("trainBatch").value),
    learning_rate: Number($("trainLr").value),
    checkpoint_interval: Number($("checkpointInterval").value),
    metric_eval_interval: Number($("metricEvalInterval").value),
    data_path: $("trainingDataset")?.value || state.dataset.selected || null,
    resume_checkpoint: $("resumeCheckpoint").value || null,
    final_teacher_forcing_ratio: Number($("teacherFinalRatio").value),
    teacher_decay_start_epoch: Number($("teacherDecayStartEpoch").value),
    teacher_decay_epochs: Number($("teacherDecayEpochs").value),
    target_val_loss: Number($("targetValLoss").value),
    target_train_loss: Number($("targetTrainLoss").value),
    early_stopping_min_epochs: Number($("earlyMinEpochs").value),
    early_stopping_patience: Number($("earlyPatience").value),
    early_stopping_min_delta: Number($("earlyMinDelta").value),
    divergence_loss: Number($("divergenceLoss").value),
    overfit_gap_ratio: Number($("overfitGapRatio").value),
    stop_on_target_val_loss: $("stopOnTargetVal").checked,
    stop_on_target_train_loss: $("stopOnTargetTrain").checked,
    stop_on_divergence_loss: $("stopOnDivergence").checked,
    stop_on_plateau: $("stopOnPlateau").checked,
    stop_on_overfit_gap: $("stopOnOverfit").checked,
  };
  await api("/api/train/start", { method: "POST", body: JSON.stringify(payload) });
}

async function trainingAction() {
  const status = $("trainStatus").dataset.status || $("trainStatus").textContent.toLowerCase();
  if (status === "running") {
    await api("/api/train/stop", { method: "POST" });
  } else if (status === "paused") {
    await api("/api/train/resume", { method: "POST" });
  } else if (status !== "stopping") {
    await startTraining();
  }
}

function updateTrainingActionButton(data) {
  const button = $("startTrainBtn");
  const status = data.status || "idle";
  button.disabled = status === "stopping";
  button.classList.toggle("danger", status === "running");
  button.classList.toggle("ghost", status === "paused" || status === "stopping");
  if (status === "running") {
    button.textContent = "DURDUR";
  } else if (status === "paused") {
    button.textContent = "DEVAM";
  } else if (status === "stopping") {
    button.textContent = "DURUYOR";
  } else {
    button.textContent = "BAŞLAT";
  }
}

function renderTraining(data) {
  const statusEl = $("trainStatus");
  statusEl.dataset.status = data.status;
  statusEl.textContent = trainingStatusLabel(data.status);
  statusEl.className = `status-${data.status}`;
  const epochs = data.events.filter((event) => event.event === "epoch");
  const started = data.events.find((event) => event.event === "started");
  const total = started ? started.epochs : 0;
  const last = epochs[epochs.length - 1];
  $("trainEpochMetric").textContent = last ? `${last.epoch}/${total}` : `0/${total}`;
  $("trainLossMetric").textContent = last ? last.train_loss.toFixed(6) : "-";
  $("valLossMetric").textContent = last ? last.val_loss.toFixed(6) : "-";
  $("trainEtaMetric").textContent = last ? fmtDuration(last.eta_seconds) : "—";
  $("trainProgress").value = last && total ? last.epoch / total : 0;
  updateTrainingActionButton(data);
  drawLoss(epochs);
  renderTrainingLogs(compactTrainingState(data));
  renderDiagnosis(data.diagnosis);
}

function diagSeverityIcon(severity) {
  const safeSeverity = safeClassToken(severity, ["critical", "warning", "info"], "info");
  const map = { critical: "!", warning: "\u26A0", info: "i" };
  return `<span class="diag-sev-icon ${safeSeverity}">${map[safeSeverity]}</span>`;
}

function renderDiagnosis(diag) {
  const container = $("diagnosisContent");
  if (!container) return;

  if (!diag || !diag.diagnoses || diag.diagnoses.length === 0) {
    container.innerHTML = `<div class="muted">Training verisi bekleniyor...</div>`;
    return;
  }

  const status = safeClassToken(
    diag.overall_status || "no_data",
    ["healthy", "warning", "critical", "no_data", "insufficient_data"],
    "no_data",
  );
  const badgeLabel = { healthy: "SAĞLIKLI", warning: "UYARI", critical: "KRİTİK", no_data: "VERİ YOK", insufficient_data: "YETERSİZ VERİ" };
  const badgeClass = ["healthy", "warning", "critical"].includes(status) ? status : "no-data";

  const itemsHtml = diag.diagnoses.map((d) => {
    const severity = safeClassToken(d.severity, ["critical", "warning", "info"], "info");
    const confidence = Number.isFinite(Number(d.confidence)) ? Number(d.confidence) : 0;
    return `
    <div class="diagnosis-item severity-${severity}">
      ${diagSeverityIcon(d.severity)}
      <div class="diag-body">
        <div class="diag-label">${escapeHtml(diagnosisLabel(d.label))}</div>
        <div class="diag-message">${escapeHtml(localizeDiagnosisText(d.message))}</div>
        <div class="diag-conf">güven: ${(confidence * 100).toFixed(0)}%</div>
      </div>
    </div>
  `;
  }).join("");

  let metricsHtml = "";
  if (diag.metrics && Object.keys(diag.metrics).length > 0) {
    const m = diag.metrics;
    const cells = [];
    const gapBasisLabel = m.gap_basis === "train_rollout_loss" ? "Rollout" : "Train";
    if (m.loss_gap_ratio != null) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Gap Ratio (${gapBasisLabel})</span><span class="dm-value">${Number(m.loss_gap_ratio).toFixed(2)}x</span></div>`);
    if (m.current_train_rollout_loss != null) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Train Rollout</span><span class="dm-value">${Number(m.current_train_rollout_loss).toExponential(3)}</span></div>`);
    if (m.current_val_to_target != null) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Val / Target</span><span class="dm-value">${Number(m.current_val_to_target).toFixed(2)}x</span></div>`);
    if (m.best_val_to_target != null) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Best / Target</span><span class="dm-value">${Number(m.best_val_to_target).toFixed(2)}x</span></div>`);
    if (m.loss_gap != null) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Loss Gap</span><span class="dm-value">${Number(m.loss_gap).toFixed(6)}</span></div>`);
    if (m.train_loss_trend) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Train Trend</span><span class="dm-value">${escapeHtml(m.train_loss_trend)}</span></div>`);
    if (m.val_loss_trend) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Val Trend</span><span class="dm-value">${escapeHtml(m.val_loss_trend)}</span></div>`);
    if (m.best_val_loss != null) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Best Val</span><span class="dm-value">${Number(m.best_val_loss).toExponential(3)}</span></div>`);
    if (m.completed_epochs != null && m.total_epochs != null) {
      cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Epochs</span><span class="dm-value">${m.completed_epochs}/${m.total_epochs}</span></div>`);
    } else if (m.epoch_count != null) {
      cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Epochs</span><span class="dm-value">${m.epoch_count}</span></div>`);
    }
    if (m.stop_reason) cells.push(`<div class="diagnosis-metric-cell"><span class="dm-label">Stop</span><span class="dm-value">${escapeHtml(stopReasonLabel(m.stop_reason))}</span></div>`);

    if (cells.length > 0) {
      metricsHtml = `<div class="diagnosis-metrics-grid">${cells.join("")}</div>`;
    }
  }

  container.innerHTML = `
    <div class="diagnosis-status-bar">
      <span class="diagnosis-badge ${badgeClass}"><span class="diagnosis-dot"></span>${badgeLabel[status] || status.toUpperCase()}</span>
    </div>
    <div class="diagnosis-summary">${escapeHtml(localizeDiagnosisText(diag.summary))}</div>
    <div class="diagnosis-items">${itemsHtml}</div>
    ${metricsHtml}
  `;
}

async function exportOnnx() {
  const exportSection = document.getElementById("exportSection");
  if (exportSection) exportSection.style.display = "block";
  document.getElementById("exportInfo").textContent = "Exporting...";
  setJson("exportInfo", await api("/api/export", { method: "POST", body: JSON.stringify({}) }));
}

async function loadMetrics() {
  if (!state.analytics.options.length) await loadAnalyticsOptions();
  const selected = $("analyticsModel")?.value || state.analytics.selected;
  const query = selected ? `?path=${encodeURIComponent(selected)}` : "";
  const data = await api(`/api/metrics${query}`);
  const diagnosis = await api(`/api/diagnosis${query}`);
  renderMetricsDetails(data, diagnosis);
  renderDiagnosis(diagnosis);
  drawMetrics(data.history || []);
}

function infoDot(text) {
  return `<span class="info-dot" tabindex="0" data-info="${escapeHtml(text)}">i</span>`;
}

function formatExp(value, digits = 5) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toExponential(digits) : "—";
}

function formatFixed(value, digits = 2) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toFixed(digits) : "—";
}

function pathName(value) {
  if (!value) return "—";
  return String(value).split(/[\\/]/).pop() || String(value);
}

function statusFromMetrics(data) {
  if (data.stopped && data.stop_reason === "aborted") {
    return { text: "İptal edildi", className: "stopped", note: "Run kullanıcı tarafından durduruldu." };
  }
  if (data.early_stopped) {
    return {
      text: "Early Stopped",
      className: "early",
      note: `${stopReasonLabel(data.stop_reason)} nedeniyle otomatik durdu.`,
    };
  }
  if (data.stopped) {
    return { text: "Durdu", className: "stopped", note: "Run tamamlanmadan durdu." };
  }
  return { text: "Bitti", className: "finished", note: "Planlanan eğitim tamamlandı." };
}

function metricCard(label, value, info, extraClass = "") {
  return `
    <div class="metric-card analytics-card ${extraClass}">
      <span>${label} ${infoDot(info)}</span>
      <strong>${value}</strong>
    </div>
  `;
}

function detailRow(label, value, info = "", title = "") {
  const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
  return `
    <div class="detail-row">
      <span class="detail-label">${label}${info ? ` ${infoDot(info)}` : ""}</span>
      <span class="detail-val font-mono"${titleAttr}>${value}</span>
    </div>
  `;
}

function buildAnalyticsReport(data, diagnosis) {
  const diagMetrics = diagnosis && diagnosis.metrics ? diagnosis.metrics : {};
  const bestVal = Number(data.best_val_loss);
  const finalTrain = Number(data.final_train_loss);
  const finalTrainRollout = Number(data.final_train_rollout_loss);
  const finalVal = Number(data.final_val_loss);
  const hasRollout = Number.isFinite(finalTrainRollout);
  const gapTrain = hasRollout ? finalTrainRollout : finalTrain;
  const targetVal = Number(data.training_config?.target_val_loss ?? diagMetrics.target_val_loss);
  const gapRatio = Number.isFinite(diagMetrics.loss_gap_ratio)
    ? Number(diagMetrics.loss_gap_ratio)
    : finalVal / Math.max(gapTrain, 1e-10);
  const bestToTarget = Number.isFinite(diagMetrics.best_val_to_target)
    ? Number(diagMetrics.best_val_to_target)
    : bestVal / Math.max(targetVal, 1e-10);
  const status = diagnosis?.overall_status || "no_data";
  const stopReason = data.stop_reason ? stopReasonLabel(data.stop_reason) : "—";
  const trend = diagMetrics.val_loss_trend || "—";

  const verdictMap = {
    healthy: "Kabul edilebilir",
    warning: "Dikkat gerekli",
    critical: "Kabul edilemez",
    no_data: "Veri yok",
    insufficient_data: "Yetersiz veri",
  };
  const verdictClass = safeClassToken(status, ["healthy", "warning", "critical"], "warning");
  const suggestions = [];
  if (data.early_stopped && data.stop_reason === "overfit_gap") {
    suggestions.push("Overfit Gap var. Daha fazla/çeşitli veri, daha güçlü regularization veya daha erken checkpoint denenmeli.");
  }
  if (Number.isFinite(bestToTarget) && bestToTarget > 1) {
    suggestions.push("Best Val Loss hedefi geçememiş. Learning rate, dataset kalitesi ve model kapasitesi tekrar denenmeli.");
  }
  if (Number.isFinite(gapRatio) && gapRatio >= Number(data.training_config?.overfit_gap_ratio || 4)) {
    suggestions.push(hasRollout
      ? "Rollout/Val Gap yüksek. Model train dağılımında inference modunda daha iyi, validation tarafında zorlanıyor."
      : "Train/Val Gap yüksek. Model train verisini iyi ezberliyor, validation tarafına iyi genellemiyor.");
  }
  if (suggestions.length === 0) {
    suggestions.push("Mevcut run sağlıklı görünüyor. Yine de yeni data ile validation kontrolü yap.");
  }

  const rows = [
    {
      label: "Best Val Loss",
      value: formatExp(bestVal, 5),
      text: Number.isFinite(bestToTarget)
        ? `Target'a göre ${bestToTarget.toFixed(2)}x. 1.00x altına inerse hedef geçilmiş olur.`
        : "Validation için en iyi kayıtlı loss.",
    },
    {
      label: hasRollout ? "Final Train / Rollout / Val Loss" : "Final Train / Val Loss",
      value: hasRollout
        ? `${formatExp(finalTrain, 5)} / ${formatExp(finalTrainRollout, 5)} / ${formatExp(finalVal, 5)}`
        : `${formatExp(finalTrain, 5)} / ${formatExp(finalVal, 5)}`,
      text: hasRollout
        ? "Rollout, train setini inference gibi ölçer; Val ile asıl kıyas budur."
        : "Train düşük, Val yüksek kalırsa model genelleme yapmakta zorlanır.",
    },
    {
      label: "Gap Ratio",
      value: `${formatFixed(gapRatio, 2)}x`,
      text: Number.isFinite(gapRatio)
        ? `${gapRatio.toFixed(2)}x fark var. Bu değer büyüdükçe overfit riski artar.`
        : "Val Loss / Train Rollout oranı.",
    },
    {
      label: "Stop Reason",
      value: stopReason,
      text: data.early_stopped ? "Run otomatik durduruldu; bu bilgi nihai yorumu etkiler." : "Otomatik durma yok.",
    },
    {
      label: "Val Trend",
      value: escapeHtml(trend),
      text: "Validation loss son epochlarda artıyor, düşüyor veya stabil mi onu gösterir.",
    },
  ];

  return `
    <div class="analytics-report">
      <div class="history-header">
        <h2>Otomatik Model Raporu</h2>
        <span class="diagnosis-badge ${verdictClass}"><span class="diagnosis-dot"></span>${verdictMap[status] || status}</span>
      </div>
      <div class="report-summary">${escapeHtml(localizeDiagnosisText(diagnosis?.summary || "Analiz için yeterli diagnosis verisi yok."))}</div>
      <div class="report-lines">
        ${rows.map((row) => `
          <div class="report-line">
            <strong>${row.label}: <span class="font-mono">${row.value}</span></strong>
            <span>${escapeHtml(row.text)}</span>
          </div>
        `).join("")}
      </div>
      <div class="report-final"><strong>Nihai değerlendirme:</strong> ${verdictMap[status] || "Belirsiz"}.</div>
      <div class="report-final"><strong>Öneriler:</strong> ${suggestions.map(escapeHtml).join(" ")}</div>
      <div class="report-footnote muted">Not: F1 Score, Precision ve Recall sınıflandırma metrikleridir. Bu model float blendshape regresyonu yaptığı için burada ana karar metrikleri Loss, Gap, Trend ve Target durumudur.</div>
    </div>
  `;
}

function renderLossComponentGrid(data) {
  const train = data.final_train_components || {};
  const trainRollout = data.final_train_rollout_components || {};
  const val = data.final_val_components || {};
  const names = ["pose_loss", "delta_loss", "velocity_loss", "jerk_loss", "range_loss"];
  const labels = {
    pose_loss: "Pose",
    delta_loss: "Delta",
    velocity_loss: "Velocity",
    jerk_loss: "Jerk",
    range_loss: "Range",
  };
  const hasRollout = names.some((name) => trainRollout[name] != null);
  const hasComponents = names.some((name) => train[name] != null || trainRollout[name] != null || val[name] != null);
  if (!hasComponents) return "";

  const cards = names.map((name) => {
    const trainValue = train[name] != null ? Number(train[name]).toExponential(3) : "—";
    const rolloutValue = trainRollout[name] != null ? Number(trainRollout[name]).toExponential(3) : "—";
    const valValue = val[name] != null ? Number(val[name]).toExponential(3) : "—";
    return metricCard(
      labels[name],
      hasRollout ? `${trainValue} / ${rolloutValue} / ${valValue}` : `${trainValue} / ${valValue}`,
      hasRollout
        ? `${labels[name]} component loss. Sıra: train, train rollout, validation.`
        : `${labels[name]} component loss. İlk değer train, ikinci değer validation sonucudur.`,
    );
  }).join("");

  return `
    <div class="divider"></div>
    <div class="history-header">
      <h2>Final Loss Components</h2>
      <span class="muted font-mono">${hasRollout ? "train / rollout / val" : "train / val"}</span>
    </div>
    <div class="metrics-summary-grid">${cards}</div>
  `;
}

function renderMetricsDetails(data, diagnosis) {
  const container = $("metricsDetails");
  if (!container) return;
  
  if (!data || !data.exists) {
    container.innerHTML = `<div class="muted">Geçmiş training verisi yok. Metrics üretmek için Pipeline tabından training başlat.</div>`;
    return;
  }

  const bestValLoss = formatExp(data.best_val_loss, 5);
  const finalTrainLoss = formatExp(data.final_train_loss, 5);
  const finalTrainRolloutLoss = formatExp(data.final_train_rollout_loss, 5);
  const hasRolloutLoss = Number.isFinite(Number(data.final_train_rollout_loss));
  const finalValLoss = formatExp(data.final_val_loss, 5);
  const trainSize = data.train_size != null ? Number(data.train_size).toLocaleString() : "—";
  const valSize = data.validation_size != null ? Number(data.validation_size).toLocaleString() : "—";
  const cfg = data.training_config || {};
  const diagMetrics = diagnosis?.metrics || {};
  const statusInfo = statusFromMetrics(data);
  const gapRatio = diagMetrics.loss_gap_ratio != null ? `${Number(diagMetrics.loss_gap_ratio).toFixed(2)}x` : "—";
  const targetProgress = diagMetrics.best_val_to_target != null ? `${Number(diagMetrics.best_val_to_target).toFixed(2)}x` : "—";
  const runId = data.run_id ? escapeHtml(data.run_id) : "—";
  const lastCheckpoint = pathName(data.last_training_checkpoint);

  const summaryHtml = `
    <div class="metrics-summary-grid analytics-priority-grid">
      ${metricCard("Status", `<span class="status-pill ${statusInfo.className}">${statusInfo.text}</span>`, `Run durumu. ${statusInfo.note}`)}
      ${metricCard("Epochs", `${data.completed_epochs || 0} / ${data.epochs || 0}`, "Tamamlanan epoch / planlanan epoch. Erken durduysa toplamdan küçük olur.")}
      ${metricCard("Best Val Loss", bestValLoss, "Validation setinde görülen en iyi loss. Düşük olması iyi.", "highlight")}
      ${metricCard(
        hasRolloutLoss ? "Final Train / Rollout / Val Loss" : "Final Train / Val Loss",
        hasRolloutLoss ? `${finalTrainLoss} / ${finalTrainRolloutLoss} / ${finalValLoss}` : `${finalTrainLoss} / ${finalValLoss}`,
        hasRolloutLoss ? "Rollout loss, train setinde teacher forcing olmadan inference gibi ölçülür." : "Son epoch train ve validation loss değeri. Aradaki fark genelleme kalitesini gösterir."
      )}
      ${metricCard("Gap Ratio", gapRatio, "Val Loss / Train Rollout varsa ona bölünür; yoksa Train Loss kullanılır. Büyük değer overfit riskini gösterir.")}
      ${metricCard("Target Progress", targetProgress, "Best Val Loss / Target Val Loss. 1.00x altına inerse hedef geçilmiş olur.")}
      ${metricCard("Device / Dataset", `${data.device ? data.device.toUpperCase() : "N/A"} (${trainSize} / ${valSize})`, "Training device ve train/validation örnek sayısı.")}
      ${metricCard("Checkpoint", escapeHtml(lastCheckpoint), "Son training checkpoint. Resume için kullanılabilir.")}
    </div>
  `;

  const detailHtml = `
    <details class="analytics-details">
      <summary>Diğer Run Detayları</summary>
      <div class="analytics-detail-grid">
        <div class="dataset-meta-panel">
          ${detailRow("Run ID", runId, "Bu training run için okunabilir kimlik.")}
          ${detailRow("Run Signature", escapeHtml(String(data.run_signature || "—").slice(0, 18)), "Config/dataset imzası. Checkpoint uyumluluğu için kullanılır.", data.run_signature || "")}
          ${detailRow("Stop Reason", escapeHtml(stopReasonLabel(data.stop_reason)), "Early stop veya manual stop nedeni.")}
          ${detailRow("Resume Checkpoint", escapeHtml(pathName(data.resume_checkpoint)), "Bu run hangi checkpoint üzerinden devam etti.", data.resume_checkpoint || "")}
          ${detailRow("Metrics Path", escapeHtml(pathName(data.path)), "Analytics verisinin okunduğu JSON dosyası.", data.path || "")}
        </div>
        <div class="dataset-meta-panel">
          ${detailRow("Batch Size", escapeHtml(cfg.batch_size ?? "—"), "Her optimizer step için kullanılan batch sayısı.")}
          ${detailRow("Learning Rate", escapeHtml(cfg.learning_rate ?? "—"), "Optimizer adım büyüklüğü. Çok yüksekse instability yapabilir.")}
          ${detailRow("Weight Decay", escapeHtml(cfg.weight_decay ?? "—"), "Regularization. Overfit'i azaltmaya yardım eder.")}
          ${detailRow("Sequence Window", escapeHtml(cfg.sequence_window ?? "—"), "Modelin tek seferde gördüğü frame penceresi.")}
          ${detailRow("Teacher Forcing Final", escapeHtml(cfg.final_teacher_forcing_ratio ?? "—"), "Training sonunda ground-truth önceki frame kullanım oranı.")}
        </div>
        <div class="dataset-meta-panel">
          ${detailRow("Hidden Size", escapeHtml(cfg.hidden_size ?? "—"), "GRU iç kapasitesi. Düşükse underfit, yüksekse overfit olabilir.")}
          ${detailRow("Input / Output", `${escapeHtml(cfg.input_size ?? "—")} / ${escapeHtml(cfg.output_size ?? "—")}`, "Input feature sayısı / output blendshape sayısı.")}
          ${detailRow("Seed", escapeHtml(cfg.seed ?? "—"), "Split ve training tekrar edilebilirliği için random seed.")}
          ${detailRow("Target Val Loss", escapeHtml(cfg.target_val_loss ?? "—"), "Validation için hedef loss.")}
          ${detailRow("Overfit Gap Limit", escapeHtml(cfg.overfit_gap_ratio ?? "—"), "Gap Ratio bu sınırı aşarsa overfit kabul edilir.")}
        </div>
      </div>
    </details>
  `;

  const history = data.history || [];
  let tableRowsHtml = "";
  
  if (history.length === 0) {
    tableRowsHtml = `<tr><td colspan="8" class="text-center muted">Epoch history kaydı yok.</td></tr>`;
  } else {
    // Show epochs in reverse order (newest/last epoch first) to let the user see the final results immediately
    const reversedHistory = [...history].reverse();
    tableRowsHtml = reversedHistory.map((row) => {
      const trainL = Number.isFinite(Number(row.train_loss)) ? Number(row.train_loss).toExponential(6) : "—";
      const rolloutL = Number.isFinite(Number(row.train_rollout_loss)) ? Number(row.train_rollout_loss).toExponential(6) : "—";
      const valL = Number.isFinite(Number(row.val_loss)) ? Number(row.val_loss).toExponential(6) : "—";
      const bestValL = Number.isFinite(Number(row.best_val_loss)) ? Number(row.best_val_loss).toExponential(6) : "—";
      const teacherForcing = row.teacher_forcing_ratio != null ? Number(row.teacher_forcing_ratio).toFixed(3) : "—";
      const elapsed = row.elapsed_seconds != null ? fmtDuration(row.elapsed_seconds) : "—";
      
      let rowStatusClass = "finished";
      let rowStatusText = "Normal";
      if (row.early_stopped) {
        rowStatusClass = "early";
        rowStatusText = stopReasonLabel(row.stop_reason);
      } else if (row.stopped) {
        rowStatusClass = "stopped";
        rowStatusText = "Durdu";
      }
      
      return `
        <tr>
          <td><strong>Epoch ${row.epoch}</strong></td>
          <td class="font-mono text-cyan">${trainL}</td>
          <td class="font-mono text-cyan">${rolloutL}</td>
          <td class="font-mono text-cyan">${valL}</td>
          <td class="font-mono text-amber">${bestValL}</td>
          <td class="font-mono">${teacherForcing}</td>
          <td class="font-mono">${elapsed}</td>
          <td><span class="status-pill ${rowStatusClass}">${rowStatusText}</span></td>
        </tr>
      `;
    }).join("");
  }

  const historyHtml = `
    <div class="divider"></div>
    <div class="history-section">
      <div class="history-header">
        <h2>Epoch History Log</h2>
        <span class="muted font-mono">${history.length} epoch kaydedildi</span>
      </div>
      <div class="table-wrap metrics-table-wrap">
        <table>
          <thead>
            <tr>
              <th>Epoch</th>
              <th>Train Loss</th>
              <th>Train Rollout</th>
              <th>Val Loss</th>
              <th>Best Val Loss</th>
              <th>Teacher Forcing</th>
              <th>Elapsed</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            ${tableRowsHtml}
          </tbody>
        </table>
      </div>
    </div>
  `;

  container.innerHTML = summaryHtml + buildAnalyticsReport(data, diagnosis) + detailHtml + renderLossComponentGrid(data) + historyHtml;
}

function drawLoss(rows) {
  state.lossChart = updateLossChart(state.lossChart, $("lossCanvas"), rows, "Live Loss");
}

function drawMetrics(rows) {
  state.metricsChart = updateLossChart(state.metricsChart, $("metricsCanvas"), rows, "Training Metrics");
}

function updateLossChart(chart, canvas, rows, title) {
  if (!window.Chart) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px sans-serif";
    ctx.fillText("Chart.js not loaded", 16, 28);
    return chart;
  }

  const labels = rows.map((row, index) => `E${row.epoch || index + 1}`);
  
  // Safe filtering: logarithmic scale expects strictly positive values (> 0)
  const trainLoss = rows.map((row) => {
    const val = Number(row.train_loss);
    return Number.isFinite(val) && val > 0 ? val : null;
  });
  const trainRolloutLoss = rows.map((row, index) => {
    const val = Number(row.train_rollout_loss);
    return Number.isFinite(val) && val > 0 ? { x: `E${row.epoch || index + 1}`, y: val } : null;
  }).filter(Boolean);
  const valLoss = rows.map((row) => {
    const val = Number(row.val_loss);
    return Number.isFinite(val) && val > 0 ? val : null;
  });
  const hasTrainRollout = trainRolloutLoss.length > 0;

  const data = {
    labels,
    datasets: [
      {
        label: "Train Loss",
        data: trainLoss,
        borderColor: "#fbbf24",
        backgroundColor: "rgba(251, 191, 36, 0.16)",
        pointBackgroundColor: "#fbbf24",
        pointRadius: rows.length <= 60 ? 3 : 0,
        borderWidth: 2,
        tension: 0.35,
        fill: false,
      },
      ...(hasTrainRollout ? [{
        label: "Train Rollout",
        data: trainRolloutLoss,
        borderColor: "#22c55e",
        backgroundColor: "rgba(34, 197, 94, 0.14)",
        pointBackgroundColor: "#22c55e",
        pointRadius: rows.length <= 60 ? 3 : 0,
        borderWidth: 2,
        tension: 0.35,
        spanGaps: true,
        fill: false,
      }] : []),
      {
        label: "Val Loss",
        data: valLoss,
        borderColor: "#06b6d4",
        backgroundColor: "rgba(6, 182, 212, 0.14)",
        pointBackgroundColor: "#06b6d4",
        pointRadius: rows.length <= 60 ? 3 : 0,
        borderWidth: 2,
        tension: 0.35,
        fill: false,
      },
    ],
  };

  if (chart) {
    chart.options.scales.y.type = state.chartScale;
    chart.data = data;
    chart.update("none");
    return chart;
  }

  return new Chart(canvas, {
    type: "line",
    data,
    options: {
      animation: { duration: 180 },
      maintainAspectRatio: false,
      responsive: true,
      interaction: { mode: "index", intersect: false },
      plugins: {
        title: {
          display: false, // Disabled redundant canvas-drawn title to use clean HTML card headers instead
        },
        legend: {
          labels: {
            color: "#cbd5e1",
            usePointStyle: true,
            boxWidth: 8,
          },
        },
        tooltip: {
          backgroundColor: "rgba(2, 6, 23, 0.95)",
          borderColor: "rgba(148, 163, 184, 0.35)",
          borderWidth: 1,
          titleColor: "#f8fafc",
          bodyColor: "#cbd5e1",
          callbacks: {
            label: (context) => {
              const raw = Number(context.parsed?.y ?? context.raw);
              return Number.isFinite(raw)
                ? `${context.dataset.label}: ${raw.toExponential(4)}`
                : `${context.dataset.label}: —`;
            },
          },
        },
      },
      scales: {
        x: {
          ticks: { color: "#94a3b8", maxTicksLimit: 10 },
          grid: { color: "rgba(51, 65, 85, 0.35)" },
          border: { color: "rgba(148, 163, 184, 0.25)" },
        },
        y: {
          type: state.chartScale,
          ticks: {
            color: "#94a3b8",
            callback: function(value) {
              if (state.chartScale === "linear") {
                return value < 0.01 && value > 0 ? value.toExponential(2) : value.toLocaleString();
              } else {
                // Clean logarithmic scale ticks: only show powers of 10 and clean minor steps (1, 2, 5) to prevent vertical overlaps
                const log10 = Math.log10(value);
                if (Math.abs(log10 - Math.round(log10)) < 1e-9) {
                  return value.toExponential(0); // e.g. 1e-3
                }
                const remain = value / Math.pow(10, Math.floor(log10));
                if (Math.abs(remain - 2) < 1e-9 || Math.abs(remain - 5) < 1e-9) {
                  return value.toExponential(0); // e.g. 2e-3, 5e-3
                }
                return null; // Skip Drawing overlapping intermediate minor tick labels
              }
            }
          },
          grid: { color: "rgba(51, 65, 85, 0.35)" },
          border: { color: "rgba(148, 163, 184, 0.25)" },
        },
      },
    },
  });
}

function initRig() {
  const container = $("rigContainer");
  if (!container || container.clientWidth === 0) return;

  const scene = new THREE.Scene();
  const aspect = container.clientWidth / container.clientHeight || 1;
  const cameraDefaults = previewCameraDefaults();
  const camera = new THREE.PerspectiveCamera(cameraDefaults.fov, aspect, 0.1, 100);
  camera.position.set(0, cameraDefaults.targetY, cameraDefaults.distance);
  
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.6));
  renderer.setSize(container.clientWidth, container.clientHeight, false);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = state.previewMode === "mesh" ? 0.9 : 1;
  renderer.shadowMap.enabled = state.previewMode === "mesh";
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  
  // Remove only previous canvas, preserve hint overlay
  const existingCanvas = container.querySelector("canvas");
  if (existingCanvas) container.removeChild(existingCanvas);
  container.appendChild(renderer.domElement);
  const root = new THREE.Group();
  scene.add(root);

  if (state.previewMode === "mesh") {
    addMeshStudioLighting(scene);
  } else {
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
    scene.add(ambientLight);
    const keyLight = new THREE.DirectionalLight(0xffffff, 0.8);
    keyLight.position.set(2.5, 3.5, 4);
    scene.add(keyLight);
  }

  const gridHelper = new THREE.GridHelper(12, 24, 0x06b6d4, 0x334155);
  gridHelper.position.y = -1.2;
  gridHelper.position.z = -0.2;
  gridHelper.material.opacity = 0.22;
  gridHelper.material.transparent = true;
  scene.add(gridHelper);

  if (state.previewMode === "rig") {
    addBlueprintRig(scene);
  }

  let mode = null;
  let lastX = 0;
  let lastY = 0;
  const panOffset = { x: 0, y: 0 };
  const cameraTarget = { x: 0, y: cameraDefaults.targetY, z: 0 };
  const camDist = { current: cameraDefaults.distance };
  const spherical = { theta: 0, phi: cameraDefaults.phi };

  function applyCamera() {
    const x = camDist.current * Math.sin(spherical.theta) * Math.cos(spherical.phi);
    const y = camDist.current * Math.sin(spherical.phi);
    const z = camDist.current * Math.cos(spherical.theta) * Math.cos(spherical.phi);
    camera.position.set(x + cameraTarget.x + panOffset.x, y + cameraTarget.y + panOffset.y, z + cameraTarget.z);
    camera.lookAt(cameraTarget.x + panOffset.x, cameraTarget.y + panOffset.y, cameraTarget.z);
  }

  renderer.domElement.addEventListener("pointerdown", (event) => {
    if (event.button === 1 || event.button === 2) {
      event.preventDefault();
    }
    mode = event.shiftKey ? "pan" : "orbit";
    lastX = event.clientX;
    lastY = event.clientY;
    renderer.domElement.setPointerCapture(event.pointerId);
    const hint = $("rigHint");
    if (hint && !hint.classList.contains("hidden")) {
      hint.classList.add("hidden");
    }
  });

  renderer.domElement.addEventListener("pointermove", (event) => {
    if (!mode) return;
    const dx = event.clientX - lastX;
    const dy = event.clientY - lastY;
    lastX = event.clientX;
    lastY = event.clientY;

    if (mode === "orbit") {
      spherical.theta -= dx * 0.008;
      spherical.phi += dy * 0.006;
      spherical.phi = Math.max(-Math.PI / 2.2, Math.min(Math.PI / 2.2, spherical.phi));
    } else if (mode === "pan") {
      const scale = camDist.current * 0.0012;
      panOffset.x -= dx * scale;
      panOffset.y += dy * scale;
    }
    applyCamera();
    renderRig();
  });

  renderer.domElement.addEventListener("pointerup", () => { mode = null; });

  renderer.domElement.addEventListener("wheel", (event) => {
    event.preventDefault();
    camDist.current += event.deltaY * 0.005;
    camDist.current = Math.max(cameraDefaults.minDistance, Math.min(cameraDefaults.maxDistance, camDist.current));
    applyCamera();
    renderRig();
  }, { passive: false });

  renderer.domElement.addEventListener("contextmenu", (event) => event.preventDefault());

  window.addEventListener("resize", () => {
    renderer.setSize(container.clientWidth, container.clientHeight, false);
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    applyCamera();
    renderRig();
  });
  
  // Custom observer to respond to flexbox/grid layout changes
  const resizeObserver = new ResizeObserver((entries) => {
    for (let entry of entries) {
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) {
        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        applyCamera();
        renderRig();
      }
    }
  });
  resizeObserver.observe(container);

  applyCamera();
  state.rig = {
    scene,
    camera,
    renderer,
    root,
    materials: createRigMaterials(),
    pointGeometry: new THREE.SphereGeometry(0.026, 8, 6),
    dynamicSegments: null,
    meshRoot: null,
    morphMeshes: [],
    meshLoading: false,
    renderPending: false,
    lastRenderAt: 0,
    minFrameMs: 1000 / 30,
  };
  updateRig();
}

function previewCameraDefaults() {
  if (state.previewMode === "mesh") {
    return { fov: 30, distance: 3.75, minDistance: 2.2, maxDistance: 8, targetY: 0.34, phi: -0.02 };
  }
  return { fov: 36, distance: 5.25, minDistance: 1.5, maxDistance: 15, targetY: 0, phi: -0.05 };
}

function addBlueprintRig(scene) {
  const headMat = new THREE.LineBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: 0.12 });
  const headPoints = [
    new THREE.Vector3(0, -0.78, -0.2),
    new THREE.Vector3(-0.25, -0.76, -0.2),
    new THREE.Vector3(-0.82, -0.50, -0.2),
    new THREE.Vector3(-1.08, -0.05, -0.2),
    new THREE.Vector3(-1.06, 0.48, -0.2),
    new THREE.Vector3(-0.85, 0.96, -0.2),
    new THREE.Vector3(-0.42, 1.26, -0.2),
    new THREE.Vector3(0, 1.32, -0.2),
    new THREE.Vector3(0.42, 1.26, -0.2),
    new THREE.Vector3(0.85, 0.96, -0.2),
    new THREE.Vector3(1.06, 0.48, -0.2),
    new THREE.Vector3(1.08, -0.05, -0.2),
    new THREE.Vector3(0.82, -0.50, -0.2),
    new THREE.Vector3(0.25, -0.76, -0.2),
    new THREE.Vector3(0, -0.78, -0.2),
  ];
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(headPoints), headMat));

  const shoulderPoints = [
    new THREE.Vector3(-1.7, -1.35, -0.2),
    new THREE.Vector3(-0.8, -0.95, -0.2),
    new THREE.Vector3(-0.44, -0.95, -0.2),
    new THREE.Vector3(-0.44, -0.58, -0.2),
    new THREE.Vector3(0.44, -0.58, -0.2),
    new THREE.Vector3(0.44, -0.95, -0.2),
    new THREE.Vector3(0.8, -0.95, -0.2),
    new THREE.Vector3(1.7, -1.35, -0.2),
  ];
  scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(shoulderPoints), headMat));
}

function addMeshStudioLighting(scene) {
  const hemi = new THREE.HemisphereLight(0xe8f2ff, 0x111827, 0.18);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xffffff, 1.5);
  key.position.set(-3.8, 2.35, 3.35);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.near = 0.5;
  key.shadow.camera.far = 10;
  key.shadow.camera.left = -2.2;
  key.shadow.camera.right = 2.2;
  key.shadow.camera.top = 2.2;
  key.shadow.camera.bottom = -2.2;
  key.shadow.bias = -0.00018;
  key.shadow.normalBias = 0.015;
  key.shadow.radius = 0.45;
  scene.add(key);

  const fill = new THREE.DirectionalLight(0xc9e7ff, 0.24);
  fill.position.set(3.0, 1.35, 2.6);
  scene.add(fill);
}

function updateRig() {
  const rig = state.rig;
  if (!rig) return;
  if (state.previewMode === "mesh") {
    updateMeshPreview(rig);
    return;
  }

  const segments = [];
  drawRigLines(rig.materials, (points, material, pointMaterial) => {
    segments.push({ points, material, pointMaterial });
  });

  if (!rig.dynamicSegments || rig.dynamicSegments.length !== segments.length) {
    clearDynamicRig(rig);
    rig.dynamicSegments = segments.map((segment) => createRigSegment(rig, segment));
  }

  segments.forEach((segment, index) => {
    syncRigSegment(rig.dynamicSegments[index], segment);
  });
  renderRig();
}

function loadGltfLoaderClass() {
  if (state.gltfLoaderClass) return Promise.resolve(state.gltfLoaderClass);
  if (!state.gltfLoaderPromise) {
    state.gltfLoaderPromise = import("https://unpkg.com/three@0.160.0/examples/jsm/loaders/GLTFLoader.js")
      .then((module) => {
        state.gltfLoaderClass = module.GLTFLoader;
        return state.gltfLoaderClass;
      });
  }
  return state.gltfLoaderPromise;
}

function updateMeshPreview(rig) {
  if (!rig.meshRoot) {
    if (!rig.meshLoading) {
      loadMeshPreview(rig);
    }
    renderRig();
    return;
  }
  applyMeshBlendshapes(rig);
  renderRig();
}

async function loadMeshPreview(rig) {
  rig.meshLoading = true;
  try {
    const Loader = await loadGltfLoaderClass();
    const loader = new Loader();
    const gltf = await loader.loadAsync(state.meshUrl);
    if (state.rig !== rig || state.previewMode !== "mesh") return;

    rig.meshRoot = gltf.scene;
    rig.root.add(rig.meshRoot);
    normalizeMeshPreview(rig.meshRoot);
    prepareMeshPreviewSurface(rig.meshRoot);
    rig.morphMeshes = collectMorphMeshes(rig.meshRoot);
    applyMeshBlendshapes(rig);
    renderRig();
  } catch (error) {
    const info = $("frameInfo");
    if (info) info.innerHTML = `<div class="muted">Mesh yüklenemedi: ${escapeHtml(error.message)}</div>`;
  } finally {
    rig.meshLoading = false;
  }
}

function normalizeMeshPreview(meshRoot) {
  const box = new THREE.Box3().setFromObject(meshRoot);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);
  const maxAxis = Math.max(size.x, size.y, size.z) || 1;
  const scale = 2.35 / maxAxis;
  meshRoot.scale.setScalar(scale);
  meshRoot.position.set(-center.x * scale, -center.y * scale - 0.02, -center.z * scale);
}

function collectMorphMeshes(meshRoot) {
  const meshes = [];
  meshRoot.traverse((object) => {
    if (object.isMesh && object.morphTargetDictionary && object.morphTargetInfluences) {
      meshes.push(object);
    }
  });
  return meshes;
}

function prepareMeshPreviewSurface(meshRoot) {
  meshRoot.traverse((object) => {
    if (!object.isMesh) return;
    const material = new THREE.MeshStandardMaterial({
      color: 0xc6cbc7,
      roughness: 0.76,
      metalness: 0.0,
      envMapIntensity: 0.04,
    });
    object.material = material;
    object.castShadow = true;
    object.receiveShadow = true;
    object.geometry.computeVertexNormals();
  });
}

function applyMeshBlendshapes(rig) {
  rig.morphMeshes.forEach((mesh) => {
    Object.entries(mesh.morphTargetDictionary).forEach(([name, index]) => {
      const value = blendshapeValueForMorph(name);
      if (value !== null) {
        mesh.morphTargetInfluences[index] = value;
      }
    });
  });
}

function blendshapeValueForMorph(name) {
  if (name === "mouthUpperUpLeft" || name === "mouthUpperUpRight") {
    return v("mouthUpperUp");
  }
  if (state.blendshapeNames.includes(name)) {
    return v(name);
  }
  return null;
}

function createRigMaterials() {
  return {
    brow: new THREE.LineBasicMaterial({ color: 0xfbbf24, linewidth: 2 }),
    eye: new THREE.LineBasicMaterial({ color: 0x06b6d4, linewidth: 2 }),
    cheek: new THREE.LineBasicMaterial({ color: 0xec4899, linewidth: 2 }),
    nose: new THREE.LineBasicMaterial({ color: 0x8b5cf6, linewidth: 2 }),
    mouth: new THREE.LineBasicMaterial({ color: 0xf87171, linewidth: 2 }),
    browPoint: new THREE.MeshBasicMaterial({ color: 0xfbbf24 }),
    eyePoint: new THREE.MeshBasicMaterial({ color: 0x06b6d4 }),
    cheekPoint: new THREE.MeshBasicMaterial({ color: 0xec4899 }),
    nosePoint: new THREE.MeshBasicMaterial({ color: 0x8b5cf6 }),
    mouthPoint: new THREE.MeshBasicMaterial({ color: 0xf87171 }),
  };
}

function clearDynamicRig(rig) {
  if (!rig.dynamicSegments) return;
  rig.dynamicSegments.forEach((segment) => {
    segment.line.geometry.dispose();
    rig.root.remove(segment.line);
    segment.markers.forEach((marker) => rig.root.remove(marker));
  });
  rig.dynamicSegments = null;
}

function createRigSegment(rig, segment) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(segment.points.length * 3), 3));
  const lineObject = new THREE.Line(geometry, segment.material);
  rig.root.add(lineObject);
  const markers = segment.points.map(() => {
    const marker = new THREE.Mesh(rig.pointGeometry, segment.pointMaterial);
    rig.root.add(marker);
    return marker;
  });
  return { line: lineObject, markers };
}

function syncRigSegment(rendered, segment) {
  const position = rendered.line.geometry.attributes.position;
  if (rendered.markers.length !== segment.points.length) return;

  segment.points.forEach((point, index) => {
    position.setXYZ(index, point[0], point[1], point[2]);
    rendered.markers[index].position.set(point[0], point[1], point[2]);
  });
  position.needsUpdate = true;
  rendered.line.geometry.computeBoundingSphere();
}

function v(name) {
  const index = state.blendshapeNames.indexOf(name);
  return Math.max(0, Math.min(1, state.previous[index] || 0));
}

function line(points, material) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
  state.rig.root.add(new THREE.Line(geometry, material));
}

function drawRigLines(m, draw) {
  draw([[-0.85, 0.58 + v("browOuterUpLeft") * 0.34, 0], [-0.45, 0.58 + v("browInnerUp") * 0.3 - v("browDownLeft") * 0.3, 0.13], [-0.18, 0.54 + v("browInnerUp") * 0.34 - v("browDownLeft") * 0.24, 0.05]], m.brow, m.browPoint);
  draw([[0.18, 0.54 + v("browInnerUp") * 0.34 - v("browDownRight") * 0.24, 0.05], [0.45, 0.58 + v("browInnerUp") * 0.3 - v("browDownRight") * 0.3, 0.13], [0.85, 0.58 + v("browOuterUpRight") * 0.34, 0]], m.brow, m.browPoint);
  [[-0.5, "Left"], [0.5, "Right"]].forEach(([cx, side]) => {
    const h = 0.07 + v(`eyeWide${side}`) * 0.25 - v(`eyeSquint${side}`) * 0.12;
    const z = 0.12 + v(`eyeWide${side}`) * 0.18;
    draw([[cx - 0.24, 0.22, z], [cx, 0.22 + h, z + 0.05], [cx + 0.24, 0.22, z], [cx, 0.22 - h * 0.55, z + 0.02], [cx - 0.24, 0.22, z]], m.eye, m.eyePoint);
  });
  draw([[-0.76, -0.08, v("cheekSquintLeft") * 0.42], [-0.42, -0.05 + v("cheekSquintLeft") * 0.16, v("cheekSquintLeft") * 0.46]], m.cheek, m.cheekPoint);
  draw([[0.42, -0.05 + v("cheekSquintRight") * 0.16, v("cheekSquintRight") * 0.46], [0.76, -0.08, v("cheekSquintRight") * 0.42]], m.cheek, m.cheekPoint);
  const sneer = (v("noseSneerLeft") + v("noseSneerRight")) * 0.5;
  draw([[0, 0.2, 0.18], [-0.08 - v("noseSneerLeft") * 0.12, -0.02 + sneer * 0.08, 0.33 + sneer * 0.18], [0.08 + v("noseSneerRight") * 0.12, -0.02 + sneer * 0.08, 0.33 + sneer * 0.18], [0, 0.2, 0.18]], m.nose, m.nosePoint);
  const leftX = -0.34 - v("mouthStretchLeft") * 0.3 - v("mouthDimpleLeft") * 0.1;
  const rightX = 0.34 + v("mouthStretchRight") * 0.3 + v("mouthDimpleRight") * 0.1;
  const centerY = -0.48 + v("mouthUpperUp") * 0.16 - ((v("mouthPressLeft") + v("mouthPressRight")) * 0.5) * 0.08;
  const leftY = -0.48 + v("mouthSmileLeft") * 0.28 - v("mouthFrownLeft") * 0.28;
  const rightY = -0.48 + v("mouthSmileRight") * 0.28 - v("mouthFrownRight") * 0.28;
  draw([[leftX, leftY, 0.25], [-0.18, centerY + v("mouthUpperUp") * 0.1, 0.32], [0, centerY, 0.34], [0.18, centerY + v("mouthUpperUp") * 0.1, 0.32], [rightX, rightY, 0.25]], m.mouth, m.mouthPoint);
}

function renderRig() {
  const rig = state.rig;
  if (!rig || rig.renderPending) return;

  const delay = Math.max(0, rig.minFrameMs - (performance.now() - rig.lastRenderAt));
  rig.renderPending = true;
  window.setTimeout(() => {
    requestAnimationFrame((now) => {
      rig.renderPending = false;
      rig.lastRenderAt = now;
      rig.renderer.render(rig.scene, rig.camera);
    });
  }, delay);
}

init().catch((error) => {
  document.body.innerHTML = `<pre>${error.stack || error.message}</pre>`;
});
