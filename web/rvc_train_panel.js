// RVC Training Panel: DOM widget inside the "RVC Training Panel" node.
// Shows the live training log and the buttons New training / Resume / Stop.
// It exists only in workflows that contain this node (the training workflow).
import { app } from "../../scripts/app.js";

const CSS = `
.rvct-root{display:flex;flex-direction:column;gap:6px;width:100%;box-sizing:border-box;padding:4px 2px;color:#dbe4ff;font:12px/1.3 sans-serif;}
.rvct-row{display:flex;gap:6px;}
.rvct-row button{flex:1;cursor:pointer;border:1px solid #3a4a6b;border-radius:5px;padding:7px 6px;font:12px sans-serif;color:#fff;background:#2a3448;}
.rvct-row button:hover{filter:brightness(1.2);}
.rvct-row button:disabled{opacity:.45;cursor:default;}
.rvct-row button.new{background:#1f6b3a;}
.rvct-row button.resume{background:#215a9c;}
.rvct-row button.stop{background:#8f2b2b;}
.rvct-msg{color:#ffd479;min-height:14px;white-space:pre-wrap;font-size:11px;}
.rvct-state{flex:none;background:#0d1119;border:1px solid #26304a;border-radius:4px;padding:4px 6px;font:11px/1.35 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;}
.rvct-log{flex:none;height:320px;max-height:320px;overflow-y:scroll;overflow-x:hidden;background:#05070c;border:1px solid #26304a;border-radius:4px;padding:6px 8px;color:#c8e6c9;font:11px/1.35 Consolas,"Courier New",monospace;white-space:pre-wrap;word-break:break-word;overflow-wrap:anywhere;user-select:text;}
.rvct-log::-webkit-scrollbar{width:12px;}
.rvct-log::-webkit-scrollbar-track{background:#0d1119;}
.rvct-log::-webkit-scrollbar-thumb{background:#4a5a7a;border-radius:6px;border:2px solid #0d1119;}
.rvct-chart{display:block;width:100%;height:128px;min-height:128px;border:1px solid #26304a;border-radius:4px;background:#05070c;}
`;

let cssAdded = false;

function injectCss() {
  if (cssAdded) return;
  cssAdded = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
}

function swallow(node) {
  for (const type of ["pointerdown", "mousedown", "pointerup", "mouseup", "click", "dblclick", "contextmenu", "wheel"]) {
    node.addEventListener(type, (e) => e.stopPropagation());
  }
}

const hide = new Set(["clean_previous"]);

function readParams() {
  const g = app.graph || (app.canvas && app.canvas.graph);
  if (!g || !g._nodes) return null;
  const node = g._nodes.find((n) => n.type === "RVCTrain");
  if (!node || !node.widgets) return null;
  const p = {};
  for (const w of node.widgets) {
    if (w && w.name && w.value !== undefined && !hide.has(w.name)) p[w.name] = w.value;
  }
  return Object.keys(p).length ? p : null;
}

async function refresh(ui) {
  try {
    const r = await fetch("/api/rvc_train/status", { cache: "no-store" });
    if (r.ok) paint(ui, await r.json());
  } catch (e) { /* server busy */ }
}

async function post(ui, url, body) {
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    let data = {};
    try { data = await r.json(); } catch (e) { /* empty */ }
    ui.msg.textContent = (!r.ok || data.ok === false)
      ? ("Error: " + (data.error || ("HTTP " + r.status))) : "";
    await refresh(ui);
  } catch (e) {
    ui.msg.textContent = "Network error: " + e;
  }
}

function paint(ui, st) {
  const running = !!st.running;
  ui.btnNew.disabled = running;
  ui.btnResume.disabled = running;
  ui.btnStop.disabled = !running;
  const ep = st.total_epoch ? " | epoch " + (st.epoch || 0) + "/" + st.total_epoch : "";
  ui.state.textContent =
    "Model: " + (st.model || "-") + " | mode: " + (st.mode || "-") +
    " | status: " + (st.status || "-") + " | phase: " + (st.phase || "-") + ep +
    (st.updated ? " | updated " + st.updated : "") +
    "\n" + (st.message || "");
  drawChart(ui, st);
  const text = (st.log || []).join("\n");
  if (text !== ui.lastLog) {
    const log = ui.log;
    ui.lastLog = text;
    log.textContent = text || "(empty log)";
    log.scrollTop = log.scrollHeight;
  }
}

function parseTraining(st, ui) {
  const pts = ui.points;
  if (Array.isArray(st.history)) {
    for (const h of st.history) {
      if (h && h.epoch !== undefined && isFinite(h.value)) pts[h.epoch] = Number(h.value);
    }
  }
  let curEpoch = st.epoch || 0, batch = 0, batches = 0, rate = st.rate || "";
  for (const line of (st.log || [])) {
    let m = line.match(/epoch=(\d+) \| step=(\d+) \|.*lowest_value=([0-9.]+)/);
    if (m) {
      const e = Number(m[1]), v = Number(m[3]);
      if (isFinite(v)) pts[e] = v;
      if (e > curEpoch) curEpoch = e;
      continue;
    }
    m = line.match(/epoch=(\d+) \| step=(\d+) \|.*batch=(\d+)\/(\d+)/);
    if (m) {
      const e = Number(m[1]);
      if (e > curEpoch) curEpoch = e;
      if (e === curEpoch) { batch = Number(m[3]); batches = Number(m[4]); }
      const r = line.match(/([0-9.]+)\s*(it\/s|s\/it)/);
      if (r) rate = r[1] + " " + r[2];
    }
  }
  if (!batch && st.epoch_batch && st.epoch_batches) { batch = st.epoch_batch; batches = st.epoch_batches; }
  return { pts, curEpoch, batch, batches, rate };
}

function drawChart(ui, st) {
  const cv = ui.chart;
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(280, Math.round(cv.clientWidth || 620));
  const H = 128;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  }
  const ctx = cv.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#05070c"; ctx.fillRect(0, 0, W, H);
  const info = parseTraining(st, ui);
  const x0 = 42, x1 = W - 12, y0 = 24, y1 = H - 20;
  ctx.font = "11px Consolas, monospace";
  let head = "Training activity";
  if (st.total_epoch) head += "  |  epoch " + info.curEpoch + "/" + st.total_epoch;
  if (info.batches) head += "  |  batch " + info.batch + "/" + info.batches + " (" + Math.round(100 * info.batch / info.batches) + "%)";
  if (info.rate) head += "  |  " + info.rate;
  ctx.fillStyle = "#9fb0d0"; ctx.fillText(head, 8, 15);
  ctx.strokeStyle = "#1d2638"; ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = y0 + (y1 - y0) * i / 3;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
  }
  const total = Math.max(1, Number(st.total_epoch) || 1);
  let frac = 0;
  if (st.status === "done") frac = 1;
  else if (info.batches) frac = Math.min(1, info.batch / info.batches);
  else if (typeof st.epoch_progress === "number") frac = Math.min(1, st.epoch_progress);
  ctx.fillStyle = "#16202f"; ctx.fillRect(x0, y1 + 6, x1 - x0, 6);
  ctx.fillStyle = st.running ? "#2f8f5b" : "#4a5a7a"; ctx.fillRect(x0, y1 + 6, (x1 - x0) * frac, 6);
  const entries = Object.keys(info.pts).map(Number).filter((e) => isFinite(info.pts[e])).sort((a, b) => a - b);
  if (!entries.length) {
    ctx.fillStyle = "#6f7f9f";
    ctx.fillText(st.running ? "First epoch in progress..." : "No epoch finished yet.", x0 + 8, (y0 + y1) / 2);
    return;
  }
  const vals = entries.map((e) => info.pts[e]);
  let vmin = Math.min(...vals), vmax = Math.max(...vals);
  if (vmax - vmin < 1e-6) { const d = Math.max(1, Math.abs(vmin) * 0.05); vmin -= d; vmax += d; }
  const pad = (vmax - vmin) * 0.15; vmin -= pad; vmax += pad;
  const xAt = (e) => x0 + (x1 - x0) * (total <= 1 ? 0.5 : (e - 1) / Math.max(1, total - 1));
  const yAt = (v) => y1 - (y1 - y0) * ((v - vmin) / (vmax - vmin));
  ctx.beginPath();
  entries.forEach((e, i) => { const x = xAt(e), y = yAt(info.pts[e]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.strokeStyle = "#6fe39b"; ctx.lineWidth = 2; ctx.stroke();
  ctx.lineTo(xAt(entries[entries.length - 1]), y1); ctx.lineTo(xAt(entries[0]), y1); ctx.closePath();
  const grad = ctx.createLinearGradient(0, y0, 0, y1);
  grad.addColorStop(0, "rgba(90,200,140,0.30)"); grad.addColorStop(1, "rgba(90,200,140,0.02)");
  ctx.fillStyle = grad; ctx.fill();
  const lastE = entries[entries.length - 1], lx = xAt(lastE), ly = yAt(info.pts[lastE]);
  ctx.beginPath(); ctx.arc(lx, ly, 3.5, 0, Math.PI * 2); ctx.fillStyle = "#d9ffe8"; ctx.fill();
  ctx.fillStyle = "#9fb0d0"; ctx.font = "10px Consolas, monospace";
  const label = "lowest loss " + info.pts[lastE].toFixed(2) + " (epoch " + lastE + ")";
  ctx.fillText(label, Math.max(x0 + 4, Math.min(lx + 6, x1 - 175)), Math.max(y0 + 10, ly - 6));
  ctx.fillStyle = "rgba(159,176,208,0.7)";
  ctx.fillText(vmin.toFixed(1), 4, y1); ctx.fillText(vmax.toFixed(1), 4, y0 + 4);
  ctx.fillText(entries.length + " epoch(s)", x0 + 4, y0 + 10);
}

function setupMonitor(node) {
  injectCss();
  const root = el("div", "rvct-root");
  const row = el("div", "rvct-row");
  const btnNew = el("button", "new", "New training");
  const btnResume = el("button", "resume", "Resume");
  const btnStop = el("button", "stop", "Stop");
  btnNew.title = "Start over from scratch with the settings of the RVC Train node (the old model logs folder is saved as a backup).";
  btnResume.title = "Continue from the last saved checkpoint up to total_epoch (must be higher).";
  btnStop.title = "Stop the training process. Checkpoints already saved stay usable.";
  row.append(btnNew, btnResume, btnStop);
  const msg = el("div", "rvct-msg", "");
  const state = el("div", "rvct-state", "Loading state...");
  const chart = el("canvas", "rvct-chart");
  const log = el("div", "rvct-log", "");
  root.append(row, msg, state, chart, log);
  swallow(root);
  node.addDOMWidget("rvc_training_panel", "RVC_TRAINING_PANEL", root, { serialize: false, hideOnZoom: false });
  const ui = { msg, state, chart, log, btnNew, btnResume, btnStop, lastLog: null, points: {} };
  btnNew.onclick = () => post(ui, "/api/rvc_train/start", { mode: "new", params: readParams() });
  btnResume.onclick = () => post(ui, "/api/rvc_train/start", { mode: "resume", params: readParams() });
  btnStop.onclick = () => post(ui, "/api/rvc_train/stop", {});
  node.setSize([660, 690]);
  const timer = setInterval(() => refresh(ui), 1000);
  const oldRemoved = node.onRemoved;
  node.onRemoved = function () {
    clearInterval(timer);
    return oldRemoved ? oldRemoved.apply(this, arguments) : undefined;
  };
  refresh(ui);
}

app.registerExtension({
  name: "AceMusicFlashRVC.RvcTrainingPanel",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "RVCTrainMonitor") return;
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated ? onCreated.apply(this, arguments) : undefined;
      setupMonitor(this);
      return r;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
      if (this.size && (this.size[0] < 660 || this.size[1] < 690)) {
        this.setSize([Math.max(this.size[0], 660), Math.max(this.size[1], 690)]);
      }
      return r;
    };
  },
});
