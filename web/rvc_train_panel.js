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
  const text = (st.log || []).join("\n");
  if (text !== ui.lastLog) {
    const log = ui.log;
    ui.lastLog = text;
    log.textContent = text || "(empty log)";
    log.scrollTop = log.scrollHeight;
  }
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
  const log = el("div", "rvct-log", "");
  root.append(row, msg, state, log);
  swallow(root);
  node.addDOMWidget("rvc_training_panel", "RVC_TRAINING_PANEL", root, { serialize: false, hideOnZoom: false });
  const ui = { msg, state, log, btnNew, btnResume, btnStop, lastLog: null };
  btnNew.onclick = () => post(ui, "/api/rvc_train/start", { mode: "new", params: readParams() });
  btnResume.onclick = () => post(ui, "/api/rvc_train/start", { mode: "resume", params: readParams() });
  btnStop.onclick = () => post(ui, "/api/rvc_train/stop", {});
  node.setSize([660, 540]);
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
  },
});
