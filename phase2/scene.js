/**
 * NEUROPILOT — Application Controller, Real BCI Integration, EEG Viewer & HUD
 *
 * Strictly consumes the existing backend endpoints served by src/robot_demo.py:
 *   GET /trial/<A08|A09>/<0-287>
 * Never fabricates model predictions, confidence probabilities, or extra EEG channels.
 */
import { createWorld } from "./warehouse.js";

// ============================================================================
// 1. CONSTANTS & VERIFIED HISTORICAL BENCHMARK METRICS (from metrics.json)
// ============================================================================

const MODELS = [
  { key: "csp_lda", label: "CSP + LDA", short: "CSP+LDA", color: "#66c2ff" },
  { key: "eegnet", label: "EEGNet", short: "EEGNet", color: "#5ef0c6" },
  { key: "cnn_lstm", label: "CNN + LSTM", short: "CNN+LSTM", color: "#bfa2ff" },
];

// Exact held-out test counts out of 288 trials per participant (verified from metrics.json)
const HISTORICAL_CORRECT = {
  A08: { csp_lda: 116, eegnet: 175, cnn_lstm: 115 },
  A09: { csp_lda: 119, eegnet: 148, cnn_lstm: 93 },
};

// Exact class encoding from handoff/contract.json
const CLASS_NAMES = ["Left hand", "Right hand", "Both feet", "Tongue"];
const ROVER_ACTIONS = ["Steer Left", "Steer Right", "Move Forward", "Stop / Interact"];
const SHORT_ACTIONS = ["LEFT", "RIGHT", "FWD", "STOP"];
const CHANNEL_NAMES = ["C3", "Cz", "C4"];
const CHANNEL_COLORS = ["#66c2ff", "#5ef0c6", "#bfa2ff"];

const $ = (id) => document.getElementById(id);

// ============================================================================
// 2. APPLICATION STATE
// ============================================================================

const app = {
  driverModel: "eegnet",
  subject: "A08",
  speed: 1,
  queue: [],
  lastIndex: null,
  lastData: null,
  prefetchedTrial: null, // Reuses the initial A08/0 connectivity probe once (zero duplicate fetch)
  busy: false,
  paused: false,
  autoPlay: false,
  autoTimer: null,
  connected: null, // null | true | false
  signals: null, // [raw, filtered, window, normalized]
  waveProgress: 0,
  waveHoverX: null,
  cueRevealed: false,
  history: [],
  sessionStats: {
    A08: { total: 0, csp_lda: 0, eegnet: 0, cnn_lstm: 0 },
    A09: { total: 0, csp_lda: 0, eegnet: 0, cnn_lstm: 0 },
  },
  pauseResolvers: [],
  dockCollapsed: false,
};

// ============================================================================
// 3. THREE.JS WORLD INITIALIZATION & RENDER LOOP
// ============================================================================

let world = null;
let rafId = null;
let lastFrameTime = performance.now();
let fpsFrames = 0;
let fpsClock = performance.now();

function handleCheckpointEvent(type, cp) {
  if (type === "scanning") {
    setStatus("SCANNING", `Checkpoint ${cp.code} — ${cp.title} in progress…`);
  } else if (type === "complete") {
    setStatus("OBJECTIVE", `Checkpoint ${cp.code} complete · ${cp.surveyLog}`);
  }
}

function handleMissionComplete() {
  const st = app.sessionStats[app.subject];
  const driverHits = st[app.driverModel];
  const tel = world.getTelemetry();
  $("mod-trials").textContent = String(st.total);
  $("mod-dist").textContent = `${tel.totalDistance.toFixed(1)} m`;
  $("mod-acc").textContent = st.total > 0 ? `${((100 * driverHits) / st.total).toFixed(1)}%` : "--";
  $("mission-modal").classList.add("show");
  setStatus("COMPLETE", "All 3 checkpoints reached · Exploration Protocol 01 finished");
  stopAuto();
}

function syncCameraButtons(mode) {
  document.querySelectorAll("#cam-grid button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.cam === mode);
  });
}

try {
  world = createWorld($("world"), {
    onCheckpointEvent: handleCheckpointEvent,
    onMissionComplete: handleMissionComplete,
    onCameraModeChange: syncCameraButtons,
  });
  setStatus("READY", "Planetary environment online · Select Next Trial to run real EEG replay");
} catch (err) {
  console.error("Failed to initialize WebGL scene:", err);
  setStatus("ERROR", "WebGL initialization failed · Check browser GPU/WebGL 2 support");
}

let lastHudUpdate = 0;
function frameLoop(now) {
  const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameTime) / 1000));
  lastFrameTime = now;

  if (world) {
    world.update(dt);
    if (now - lastHudUpdate >= 100) {
      updateRoverHUD(world.getTelemetry());
      lastHudUpdate = now;
    }
  }

  fpsFrames++;
  if (now - fpsClock >= 500) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsClock));
    const pill = $("fps-pill");
    pill.textContent = `${fps} FPS`;
    pill.className = "pill " + (fps >= 45 ? "live" : fps >= 25 ? "warn" : "err");
    fpsFrames = 0;
    fpsClock = now;
  }

  rafId = requestAnimationFrame(frameLoop);
}
if (world) rafId = requestAnimationFrame(frameLoop);

// ============================================================================
// 4. BACKEND CONNECTIVITY CHECK (uses genuine /trial endpoint on A08 index 0)
// ============================================================================

async function checkConnection() {
  const pill = $("conn-pill");
  try {
    const res = await fetch("/trial/A08/0", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!data || !data.predictions || typeof data.predictions.eegnet !== "number") {
      throw new Error("Unexpected payload");
    }
    app.prefetchedTrial = { subject: "A08", index: 0, data, used: false };
    app.connected = true;
    pill.textContent = "LIVE REPLAY · CONNECTED";
    pill.className = "pill live";
    setStatus("READY", "Connected to frozen EEG decoders (CSP+LDA, EEGNet, CNN+LSTM)");
  } catch (err) {
    app.connected = false;
    pill.textContent = "DISCONNECTED · PREVIEW";
    pill.className = "pill warn";
    setStatus("OFFLINE", "Backend unreachable · Visual environment preview only (no fake predictions)");
    console.warn("Backend probe failed:", err);
  }
}

// ============================================================================
// 5. UI HELPERS: STATUS, STEPPER, MODEL CARDS, ROVER HUD, HISTORY
// ============================================================================

function setStatus(phase, text) {
  $("status-phase").textContent = phase;
  $("status-text").textContent = text;
}

function setStep(activeIdx) {
  const chips = $("stepper").children;
  for (let i = 0; i < chips.length; i++) {
    chips[i].classList.toggle("active", i === activeIdx);
    chips[i].classList.toggle("done", i < activeIdx);
  }
}

function renderModelCards(predictions = null, revealedCue = null) {
  const container = $("model-grid");
  const hist = HISTORICAL_CORRECT[app.subject];
  const sess = app.sessionStats[app.subject];

  container.innerHTML = MODELS.map((m) => {
    const isDriver = m.key === app.driverModel;
    const p = predictions ? predictions[m.key] : null;
    const predText = p === null || p === undefined ? "Waiting" : `${SHORT_ACTIONS[p]} · ${CLASS_NAMES[p]}`;
    let tagText = `${((hist[m.key] / 288) * 100).toFixed(1)}% ref`;
    let tagCls = "model-tag";
    if (revealedCue !== null && p !== null) {
      const hit = p === revealedCue;
      tagText = hit ? "CORRECT" : "WRONG";
      tagCls = "model-tag " + (hit ? "hit" : "miss");
    }
    return `
      <div class="model-row ${isDriver ? "driver" : ""}" style="--accent:${m.color}">
        <span class="model-name"><span class="model-dot"></span>${m.short}</span>
        <span class="model-pred">${predText}</span>
        <span class="${tagCls}">${tagText}</span>
      </div>`;
  }).join("");

  const driver = MODELS.find((m) => m.key === app.driverModel);
  const hits = sess[app.driverModel];
  $("session-label").textContent = `Live Session · ${driver ? driver.short : app.driverModel}`;
  $("session-acc").textContent = sess.total > 0 ? `${hits}/${sess.total} (${Math.round((100 * hits) / sess.total)}%)` : "0 / 0";
}

let lastCpSignature = "";
function updateRoverHUD(t) {
  $("rov-state").textContent = t.movementLabel;
  $("tel-pos").textContent = `${t.x.toFixed(1)}, ${t.z.toFixed(1)}`;
  const hdg = Math.round(t.headingDeg) % 360;
  $("tel-hdg").textContent = `${String(hdg).padStart(3, "0")}°`;
  $("tel-spd").textContent = `${Math.abs(t.speed).toFixed(1)} m/s`;
  $("tel-dist").textContent = `${t.totalDistance.toFixed(1)} m`;
  $("mission-prog").textContent = `${t.completedCount} / ${t.totalCheckpoints} DONE`;
  $("tel-next").textContent = t.nextCheckpoint
    ? `${t.nextCheckpoint.code} · ${t.nextCheckpoint.distance.toFixed(1)} m`
    : "ALL REACHED";

  const warnBox = $("warn-box");
  if (t.collisionWarning) {
    warnBox.textContent = `⚠ ${t.collisionWarning}`;
    warnBox.classList.add("show");
  } else {
    warnBox.classList.remove("show");
  }

  // Only rebuild checkpoint DOM when status or integer scan percentage changes
  const sig = t.checkpoints.map((c) => `${c.status}:${Math.round(c.scanProgress * 100)}`).join("|");
  if (sig !== lastCpSignature) {
    lastCpSignature = sig;
    const list = $("cp-list");
    list.innerHTML = t.checkpoints.map((c) => {
      const pct = Math.round(c.scanProgress * 100);
      const label = c.status === "complete" ? "DONE" : c.status === "scanning" ? `SCAN ${pct}%` : c.status === "active" ? "NEXT" : "QUEUED";
      return `
        <div class="cp-item ${c.status}">
          <div class="cp-top"><span>CP ${c.code} · ${c.title}</span><span class="micro">${label}</span></div>
          <div class="cp-bar"><div class="cp-fill" style="width:${c.status === "complete" ? 100 : pct}%"></div></div>
        </div>`;
    }).join("");
  }
}

function renderHistory() {
  const list = $("history-list");
  $("hist-count").textContent = `${app.history.length} EVENT${app.history.length === 1 ? "" : "S"}`;
  if (!app.history.length) {
    list.innerHTML = `<div class="hist-empty">Run a trial to record real model predictions and rover actions.</div>`;
    return;
  }
  list.innerHTML = app.history.slice(0, 24).map((ev) => {
    const status = ev.cue === null ? `<span style="color:var(--dim)">—</span>` : ev.hit ? `<span class="ok">HIT</span>` : `<span class="bad">MISS</span>`;
    return `
      <div class="hist-row">
        <span style="color:var(--muted)">${ev.subject}#${ev.trial + 1}</span>
        <span>${CLASS_NAMES[ev.pred]}</span>
        <span style="color:var(--mint)">${SHORT_ACTIONS[ev.pred]}</span>
        <span style="color:var(--dim)">${ev.cue === null ? "cue hidden" : "cue: " + CLASS_NAMES[ev.cue]}</span>
        ${status}
      </div>`;
  }).join("");
}

// ============================================================================
// 6. ENHANCED EEG WAVEFORM VIEWER (C3, Cz, C4 · Crisp Resize · Hover Readout)
// ============================================================================

function drawWaveform() {
  const canvas = $("wave");
  const wrap = $("wave-wrap");
  if (!canvas || !wrap) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = wrap.clientWidth;
  const ch = wrap.clientHeight;
  if (cw < 20 || ch < 20) return;

  const targetW = Math.floor(cw * dpr);
  const targetH = Math.floor(ch * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  const padL = 48;
  const padR = 10;
  const padT = 8;
  const padB = 18;
  const spanW = cw - padL - padR;
  const spanH = ch - padT - padB;

  // Plot background
  ctx.fillStyle = "rgba(7, 14, 24, 0.72)";
  ctx.fillRect(padL, padT, spanW, spanH);

  // Shaded 0.5–3.5 s classification window
  const winX = padL + spanW * (125 / 1000);
  const winW = spanW * (750 / 1000);
  ctx.fillStyle = "rgba(94, 240, 198, 0.08)";
  ctx.fillRect(winX, padT, winW, spanH);
  ctx.strokeStyle = "rgba(94, 240, 198, 0.25)";
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(winX, padT);
  ctx.lineTo(winX, padT + spanH);
  ctx.moveTo(winX + winW, padT);
  ctx.lineTo(winX + winW, padT + spanH);
  ctx.stroke();
  ctx.setLineDash([]);

  // Vertical time ticks (0 s – 4 s)
  ctx.font = "10px ui-monospace, Consolas, monospace";
  ctx.textAlign = "center";
  for (let sec = 0; sec <= 4; sec++) {
    const x = padL + (sec / 4) * spanW;
    ctx.strokeStyle = "rgba(142, 176, 208, 0.12)";
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + spanH);
    ctx.stroke();
    ctx.fillStyle = "#6e88a1";
    ctx.fillText(`${sec}s`, x, ch - 4);
  }

  const stageIdx = Number($("trace").value) || 0;
  const data = app.signals ? app.signals[stageIdx] : null;
  let scale = 1;
  if (data) {
    let maxAbs = 0;
    for (let r = 0; r < data.length; r++) {
      for (let j = 0; j < data[r].length; j++) {
        const av = Math.abs(data[r][j]);
        if (av > maxAbs) maxAbs = av;
      }
    }
    scale = Math.max(1, Math.ceil(maxAbs));
  }

  const bandH = spanH / 3;
  CHANNEL_NAMES.forEach((name, i) => {
    const cy = padT + bandH * (i + 0.5);
    ctx.strokeStyle = "rgba(142, 176, 208, 0.18)";
    ctx.beginPath();
    ctx.moveTo(padL, cy);
    ctx.lineTo(padL + spanW, cy);
    ctx.stroke();

    ctx.fillStyle = CHANNEL_COLORS[i];
    ctx.font = "700 11px ui-monospace, Consolas, monospace";
    ctx.textAlign = "left";
    ctx.fillText(name, 4, cy + 3);
    if (data) {
      ctx.fillStyle = "#6e88a1";
      ctx.font = "9px ui-monospace, Consolas, monospace";
      ctx.fillText(`±${scale}`, 4, cy + 13);
    }

    if (data && data[i]) {
      const row = data[i];
      const offset = row.length === 750 ? 125 : 0;
      const maxJ = Math.floor(row.length * app.waveProgress);
      ctx.strokeStyle = CHANNEL_COLORS[i];
      ctx.lineWidth = 1.45;
      ctx.beginPath();
      for (let j = 0; j < maxJ; j++) {
        const x = padL + ((j + offset) / 1000) * spanW;
        const y = cy - (row[j] / scale) * (bandH * 0.42);
        if (j === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  });

  // Replay cursor line
  if (app.signals && app.waveProgress > 0 && app.waveProgress < 1) {
    const cx = padL + spanW * app.waveProgress;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + spanH);
    ctx.stroke();
  }

  // Hover crosshair line
  if (app.waveHoverX !== null && app.waveHoverX >= padL && app.waveHoverX <= padL + spanW) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(app.waveHoverX, padT);
    ctx.lineTo(app.waveHoverX, padT + spanH);
    ctx.stroke();
  }

  if (!data) {
    ctx.fillStyle = "rgba(147, 172, 196, 0.55)";
    ctx.font = "11px ui-monospace, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Waiting for recorded EEG trial data…", padL + spanW / 2, padT + spanH / 2 + 4);
  }
}

function setupWaveHover() {
  const canvas = $("wave");
  const tip = $("wave-tip");
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    app.waveHoverX = mx;
    const padL = 48;
    const spanW = rect.width - padL - 10;
    const stageIdx = Number($("trace").value) || 0;
    const data = app.signals ? app.signals[stageIdx] : null;
    if (data && mx >= padL && mx <= padL + spanW) {
      const sampleGlobal = Math.max(0, Math.min(999, Math.round(((mx - padL) / spanW) * 1000)));
      const sec = (sampleGlobal / 250).toFixed(2);
      const offset = data[0].length === 750 ? 125 : 0;
      const idx = sampleGlobal - offset;
      const unit = stageIdx === 3 ? "z" : "µV";
      let txt = `t=${sec}s (s#${sampleGlobal})`;
      if (idx >= 0 && idx < data[0].length) {
        txt += `<br>C3: ${data[0][idx].toFixed(2)} ${unit} · Cz: ${data[1][idx].toFixed(2)} · C4: ${data[2][idx].toFixed(2)}`;
      } else {
        txt += "<br>Outside 0.5–3.5 s crop";
      }
      tip.innerHTML = txt;
      tip.style.left = `${e.clientX + 12}px`;
      tip.style.top = `${e.clientY - 48}px`;
      tip.style.display = "block";
    } else {
      tip.style.display = "none";
    }
    drawWaveform();
  });
  canvas.addEventListener("mouseleave", () => {
    app.waveHoverX = null;
    tip.style.display = "none";
    drawWaveform();
  });
}

// ============================================================================
// 7. REAL BCI TRIAL REPLAY PIPELINE (NO MOCKS, GROUND TRUTH KEPT SEPARATE)
// ============================================================================

async function waitPausable(ms) {
  let remaining = ms;
  const stepMs = 40;
  while (remaining > 0) {
    if (app.paused) {
      await new Promise((resolve) => app.pauseResolvers.push(resolve));
    }
    const chunk = Math.min(stepMs, remaining);
    await new Promise((resolve) => setTimeout(resolve, chunk));
    remaining -= chunk;
  }
}

async function animatePausable(durationMs, onTick) {
  let elapsed = 0;
  let last = performance.now();
  while (elapsed < durationMs) {
    if (app.paused) {
      await new Promise((resolve) => app.pauseResolvers.push(resolve));
      last = performance.now();
    }
    await new Promise((resolve) => requestAnimationFrame(resolve));
    const now = performance.now();
    elapsed += Math.min(80, now - last);
    last = now;
    onTick(Math.min(1, elapsed / durationMs));
  }
  onTick(1);
}

function setControlsBusy(busy) {
  app.busy = busy;
  $("btn-run").disabled = busy;
  $("btn-go").disabled = busy;
  $("person").disabled = busy;
  $("btn-replay").disabled = busy || app.lastIndex === null;
  $("btn-pause").disabled = !busy;
}

function pickNextTrialIndex() {
  if (!app.queue.length) {
    app.queue = Array.from({ length: 288 }, (_, i) => i);
  }
  const pos = Math.floor(Math.random() * app.queue.length);
  return app.queue.splice(pos, 1)[0];
}

async function runTrial(options = {}) {
  if (app.busy) return;
  clearTimeout(app.autoTimer);

  const subject = app.subject;
  let index;
  if (options.repeat && app.lastIndex !== null) {
    index = app.lastIndex;
  } else if (typeof options.index === "number" && options.index >= 0 && options.index < 288) {
    index = options.index;
  } else {
    index = pickNextTrialIndex();
  }
  app.lastIndex = index;

  setControlsBusy(true);
  app.paused = false;
  $("btn-pause").textContent = "Pause";
  app.cueRevealed = false;

  const spd = app.speed;
  const trialTitle = `${subject} · Trial ${index + 1}`;
  $("trial-badge").textContent = trialTitle;
  $("cue-val").textContent = "Hidden";
  $("cue-val").style.color = "var(--muted)";
  $("pred-class").textContent = "Decoding…";
  $("pred-cmd").textContent = "Fetching real model output";
  renderModelCards(null, null);
  setStep(0);

  let data;
  try {
    if (
      !options.repeat &&
      app.prefetchedTrial &&
      !app.prefetchedTrial.used &&
      app.prefetchedTrial.subject === subject &&
      app.prefetchedTrial.index === index
    ) {
      // Reuse the real startup probe response once to avoid a duplicate /trial/A08/0 request
      data = app.prefetchedTrial.data;
      app.prefetchedTrial.used = true;
      setStatus("FETCHED", `${trialTitle} · Using verified live response from startup probe`);
    } else {
      setStatus("FETCHING", `${trialTitle} · Calling frozen backend decoders…`);
      const res = await fetch(`/trial/${subject}/${index}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
      if (!data || !data.predictions || typeof data.cue !== "number") {
        throw new Error("Invalid response schema");
      }
    }
  } catch (err) {
    console.error("Backend fetch error:", err);
    app.connected = false;
    $("conn-pill").textContent = "DISCONNECTED · PREVIEW";
    $("conn-pill").className = "pill warn";
    setStatus("ERROR", `Inference request failed (${err.message}) · Ensure python -m src.robot_demo is running`);
    stopAuto();
    setControlsBusy(false);
    return;
  }

  try {
    // Update connection indicator on live success
    if (app.connected !== true) {
      app.connected = true;
      $("conn-pill").textContent = "LIVE REPLAY · CONNECTED";
      $("conn-pill").className = "pill live";
    }

    app.lastData = data;
    app.signals = [
      data.microvolts,
      data.filtered,
      data.filtered.map((row) => row.slice(125, 875)),
      data.normalized,
    ];
    $("infer-ms").textContent = `${data.ms} ms`;

    // Stage 0: Record replay waveform animation (ground truth NOT read yet!)
    $("pred-class").textContent = "Processing…";
    $("pred-cmd").textContent = "Replaying signal before reveal";
    $("trace").value = "0";
    setStatus("RECORD", `${trialTitle} · Replaying recorded 4 s epoch (C3/Cz/C4)`);
    await animatePausable(spd >= 4 ? 180 : 1800 / spd, (t) => {
      app.waveProgress = t;
      drawWaveform();
    });

    // Stages 1–4: Filtering -> Cropping -> Normalization -> Decode
    const stageLabels = [
      ["FILTER", "8–30 Hz 4th-order Butterworth band-pass", "Filtering signal (8–30 Hz)"],
      ["CROP", "Retaining central 0.5–3.5 s window (750 samples)", "Cropping 0.5–3.5 s window"],
      ["NORMALIZE", "Applying frozen A01–A07 training statistics", "Applying training statistics"],
      ["DECODE", "All 3 frozen decoders produced predictions", "Revealing model outputs"],
    ];
    for (let i = 0; i < stageLabels.length; i++) {
      setStep(i + 1);
      $("trace").value = String(Math.min(3, i + 1));
      app.waveProgress = 1;
      drawWaveform();
      $("pred-cmd").textContent = stageLabels[i][2];
      setStatus(stageLabels[i][0], `${trialTitle} · ${stageLabels[i][1]}`);
      await waitPausable(spd >= 4 ? 60 : 320 / spd);
    }

    // Extract ONLY predicted classes (ground truth stays hidden until Step 6!)
    const preds = data.predictions;
    const driverPred = preds[app.driverModel];
    $("pred-class").textContent = CLASS_NAMES[driverPred];
    $("pred-cmd").textContent = `→ ${ROVER_ACTIONS[driverPred]} (${app.driverModel})`;
    $("pred-meta").textContent = `Confidence: Unavailable (argmax class ID only)`;
    $("pred-box").style.borderLeftColor = MODELS.find((m) => m.key === app.driverModel).color;
    renderModelCards(preds, null);

    // Log pending entry before ground truth reveal
    const histEntry = {
      subject,
      trial: index,
      pred: driverPred,
      cue: null,
      hit: false,
      model: app.driverModel,
    };
    app.history.unshift(histEntry);
    renderHistory();

    // Stage 5: Move Rover using genuine prediction from selected driver model.
    // Await exact command completion Promise so ground truth reveals ONLY after full stop (0.0 m/s).
    setStep(5);
    setStatus("EXECUTE", `${trialTitle} · ${ROVER_ACTIONS[driverPred]} (${CLASS_NAMES[driverPred]})`);
    if (world) {
      await world.issueCommand(driverPred, spd);
      updateRoverHUD(world.getTelemetry());
    }

    // Stage 6: Reveal recorded ground truth ONLY AFTER movement completes and rover stops
    setStep(6);
    app.cueRevealed = true;
    const cue = data.cue;
    const hit = driverPred === cue;
    $("cue-val").textContent = CLASS_NAMES[cue];
    $("cue-val").style.color = hit ? "var(--mint)" : "var(--red)";
    renderModelCards(preds, cue);

    // Update session stats (kept separate from historical 288-trial benchmark)
    const st = app.sessionStats[subject];
    st.total += 1;
    MODELS.forEach((m) => {
      if (preds[m.key] === cue) st[m.key] += 1;
    });
    renderModelCards(preds, cue);

    histEntry.cue = cue;
    histEntry.hit = hit;
    renderHistory();

    setStatus(
      hit ? "MATCH" : "MISMATCH",
      `${trialTitle} · Cue: ${CLASS_NAMES[cue]} · Driver (${app.driverModel}): ${CLASS_NAMES[driverPred]}`
    );
  } catch (err) {
    console.error("Replay runtime error:", err);
    setStatus("ERROR", `Playback error after decode: ${err.message}`);
    stopAuto();
  } finally {
    setControlsBusy(false);
    if (app.autoPlay && !(world && world.getTelemetry().missionComplete)) {
      app.autoTimer = setTimeout(() => runTrial(), Math.max(500, 1800 / app.speed));
    }
  }
}

function stopAuto() {
  app.autoPlay = false;
  clearTimeout(app.autoTimer);
  $("btn-auto").textContent = "Auto Play";
  $("btn-auto").classList.remove("active");
}

function togglePause() {
  if (!app.busy) return;
  app.paused = !app.paused;
  world?.setCommandPaused(app.paused);
  $("btn-pause").textContent = app.paused ? "Resume" : "Pause";
  if (!app.paused) {
    const resolvers = app.pauseResolvers.splice(0);
    resolvers.forEach((r) => r());
  }
}

function resetTrialDisplay() {
  app.lastData = null;
  app.signals = null;
  app.waveProgress = 0;
  app.cueRevealed = false;
  $("trial-badge").textContent = "TRIAL —";
  $("pred-class").textContent = "Awaiting Trial";
  $("pred-cmd").textContent = "No active command";
  $("pred-meta").textContent = "Confidence: Unavailable (argmax class ID only)";
  $("pred-box").style.borderLeftColor = "var(--mint)";
  $("infer-ms").textContent = "-- ms";
  $("cue-val").textContent = "Hidden";
  $("cue-val").style.color = "var(--muted)";
  $("trace").value = "0";
  setStep(-1);
  // Preserves legitimate sessionStats and command history across mission resets
  renderModelCards(null, null);
  drawWaveform();
}

function toggleDock() {
  app.dockCollapsed = !app.dockCollapsed;
  $("bottom-dock").classList.toggle("collapsed", app.dockCollapsed);
  $("btn-dock-show").style.display = app.dockCollapsed ? "inline-flex" : "none";
  if (!app.dockCollapsed) requestAnimationFrame(drawWaveform);
}

// ============================================================================
// 8. EVENT WIRING & KEYBOARD SHORTCUTS
// ============================================================================

$("person").onchange = (e) => {
  stopAuto();
  app.subject = e.target.value;
  app.queue = [];
  app.lastIndex = null;
  app.lastData = null;
  app.signals = null;
  $("btn-replay").disabled = true;
  $("trial-badge").textContent = `${app.subject} · —`;
  $("cue-val").textContent = "Hidden";
  renderModelCards(null, null);
  drawWaveform();
};

$("driver-model").onchange = (e) => {
  app.driverModel = e.target.value;
  renderModelCards(app.lastData ? app.lastData.predictions : null, app.cueRevealed ? app.lastData?.cue : null);
};

$("speed-sel").onchange = (e) => {
  app.speed = Number(e.target.value) || 1;
};

$("quality-sel").onchange = (e) => {
  world?.setQuality(e.target.value);
};

$("trace").onchange = drawWaveform;
$("btn-run").onclick = () => runTrial();
$("btn-replay").onclick = () => runTrial({ repeat: true });
$("btn-pause").onclick = togglePause;
$("btn-go").onclick = () => {
  const v = Number($("trial-input").value);
  if (Number.isInteger(v) && v >= 1 && v <= 288) {
    runTrial({ index: v - 1 });
  }
};
$("btn-auto").onclick = () => {
  if (app.autoPlay) return stopAuto();
  app.autoPlay = true;
  $("btn-auto").textContent = "Stop Auto";
  $("btn-auto").classList.add("active");
  if (!app.busy) runTrial();
};

document.querySelectorAll("#cam-grid button").forEach((btn) => {
  btn.onclick = () => world?.setCameraMode(btn.dataset.cam);
});
$("btn-cam-reset").onclick = () => world?.resetCamera();
$("btn-mission-reset").onclick = () => {
  stopAuto();
  world?.resetMission();
  resetTrialDisplay();
  $("mission-modal").classList.remove("show");
  setStatus("RESET", "Rover returned to Landing Site · Ready for Protocol 01");
};

$("btn-dock-hide").onclick = toggleDock;
$("btn-dock-show").onclick = toggleDock;
$("btn-modal-close").onclick = () => $("mission-modal").classList.remove("show");
$("btn-modal-replay").onclick = () => {
  stopAuto();
  $("mission-modal").classList.remove("show");
  world?.resetMission();
  resetTrialDisplay();
  setStatus("READY", "Mission reset · Ready to replay Exploration Protocol 01");
};

// Keyboard shortcuts (ignored when typing inside inputs)
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); if (!app.busy) runTrial(); }
  else if (e.key === "p" || e.key === "P") togglePause();
  else if (e.key === "r" || e.key === "R") world?.resetCamera();
  else if (e.key === "h" || e.key === "H") toggleDock();
  else if (e.key === "a" || e.key === "A") $("btn-auto").click();
  else if (e.key === "1") world?.setCameraMode("follow");
  else if (e.key === "2") world?.setCameraMode("cinematic");
  else if (e.key === "3") world?.setCameraMode("top");
  else if (e.key === "4") world?.setCameraMode("free");
});

window.addEventListener("resize", () => {
  world?.resize();
  drawWaveform();
});

// Clean up animation loop & GPU resources on unload
window.addEventListener("beforeunload", () => {
  if (rafId !== null) cancelAnimationFrame(rafId);
  clearTimeout(app.autoTimer);
  world?.dispose();
});

// Initial render
setupWaveHover();
renderModelCards(null, null);
renderHistory();
drawWaveform();
checkConnection();
