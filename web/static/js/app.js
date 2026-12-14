"use strict";
/* ==========================================================================
   Video Game Sales Predictor: front-end
   No external libraries: charts are hand-made SVG.
   ========================================================================== */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const REGION_COLOR = { NA: "var(--r-na)", EU: "var(--r-eu)", JP: "var(--r-jp)", Other: "var(--r-other)" };
const REGION_NAME = { NA: "North America", EU: "Europe", JP: "Japan", Other: "Other" };

const state = {
  meta: null,
  regions: [],
  modelKeys: [],     // main models (Global = Σ regions)
  refKey: null,      // reference model (direct Global)
  gameId: null,
  game: null,
  last: null,        // last /api/predict response
  formulaModel: "lr_multi",
  metric: "r2_log",
  sort: { key: "r2_log", asc: false },
  charts: [],
  viewerIndex: 0,
  batchLoaded: false,
};
const renderers = {}; // element id -> render function (re-run on resize / tab change)

/* ------------------------------------------------------------------ utils */
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtNum = (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
function fmtM(v, unit = true) {
  if (v == null || Number.isNaN(v)) return "—";
  const s = Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(3);
  return unit ? `${s} M` : s;
}
const fmtSigned = (v) => (v >= 0 ? "+" : "−") + fmtM(Math.abs(v));
const fmtCopies = (v) => `${Math.round(v * 1e6).toLocaleString("en-US")} copies`;
const fmtExp = (v) => (v === 0 ? "0" : Number(v).toExponential(1).replace("e", "×10^").replace(/\^([+-]?\d+)/, (_, p) => `<sup>${p.replace("+", "")}</sup>`));
const label = (k) => (k === state.refKey ? state.meta.reference : state.meta.models[k]);
/* metric value; the reference model's log-space MSE/R² are on a different target (Global, not 4 regions) */
const REGION_AVG_METRICS = ["mse_log", "r2_log"];
function mv(k, c) {
  if (k === state.refKey && REGION_AVG_METRICS.includes(c)) return null;
  return state.meta.metrics.models[k][c];
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), 3200);
}
function niceStep(range, count) {
  const raw = range / Math.max(count, 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const n = raw / mag;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * mag;
}
function niceDomain(lo, hi, count = 5) {
  if (hi === lo) hi = lo + 1;
  const step = niceStep(hi - lo, count);
  const a = Math.floor(lo / step + 1e-9) * step;
  const b = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let v = a; v <= b + step / 2; v += step) ticks.push(+v.toFixed(10));
  return { lo: a, hi: b, ticks };
}
const tickFmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : +v.toFixed(3) + "");

/* rounded data-end bar (4px radius on the data end, square at the baseline) */
function barPath(x0, x1, y, h, r = 4) {
  const w = Math.abs(x1 - x0);
  r = Math.min(r, w / 2, h / 2);
  if (x1 >= x0) {
    return `M${x0},${y}H${x1 - r}Q${x1},${y} ${x1},${y + r}V${y + h - r}Q${x1},${y + h} ${x1 - r},${y + h}H${x0}Z`;
  }
  return `M${x0},${y}H${x1 + r}Q${x1},${y} ${x1},${y + r}V${y + h - r}Q${x1},${y + h} ${x1 + r},${y + h}H${x0}Z`;
}

/* ------------------------------------------------------------------ tooltip */
const tip = $("#tooltip");
function showTip(html, ev) {
  tip.innerHTML = html;
  tip.classList.remove("hidden");
  moveTip(ev);
}
function moveTip(ev) {
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
  if (y + h > innerHeight - 8) y = ev.clientY - h - pad;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
const hideTip = () => tip.classList.add("hidden");
function bindTips(el, getHtml) {
  $$("[data-tt]", el).forEach((node) => {
    node.addEventListener("mouseenter", (e) => showTip(getHtml(node.dataset.tt), e));
    node.addEventListener("mousemove", moveTip);
    node.addEventListener("mouseleave", hideTip);
  });
}
const ttRow = (k, v, color) =>
  `<div class="tt-row"><span>${color ? `<i class="sw" style="background:${color}"></i>` : ""}${k}</span><b>${v}</b></div>`;

/* ------------------------------------------------------------------ charts */
/**
 * Horizontal stacked bars: one row per model, one segment per region.
 * rows: [{key, label, segments:[{region, value}] | null, total, strong, muted}]
 */
function renderStack(el, rows, { refValue = null, refLabel = "", tooltip } = {}) {
  const W = Math.max(el.clientWidth, 320);
  const labelW = Math.min(178, W * 0.3), valueW = 84;
  const padT = refValue != null ? 26 : 6, rowH = 38, barH = 22, axisH = 24;
  const plotW = W - labelW - valueW;
  const maxV = Math.max(...rows.map((r) => r.total), refValue ?? 0, 0.01);
  const dom = niceDomain(0, maxV * 1.02, W < 600 ? 3 : 5);
  const x = (v) => labelW + (v / dom.hi) * plotW;
  const plotH = rows.length * rowH;
  const H = padT + plotH + axisH;

  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted regional sales by model">`;
  dom.ticks.forEach((t) => {
    s += `<line class="gridline" x1="${x(t)}" x2="${x(t)}" y1="${padT}" y2="${padT + plotH}"/>`;
    s += `<text class="tick" x="${x(t)}" y="${padT + plotH + 16}" text-anchor="middle">${tickFmt(t)}</text>`;
  });
  rows.forEach((r, i) => {
    const y = padT + i * rowH, by = y + (rowH - barH) / 2;
    s += `<g class="row" data-tt="${i}">`;
    s += `<rect class="row-hover" x="0" y="${y + 1}" width="${W}" height="${rowH - 2}" rx="6"/>`;
    s += `<text class="${r.strong ? "lbl-strong" : "lbl"}" x="8" y="${y + rowH / 2 + 4.5}">${esc(r.label)}</text>`;
    if (r.segments) {
      const nz = r.segments.filter((sg) => x(sg.value) - x(0) >= 0.5);
      let acc = 0;
      nz.forEach((sg, j) => {
        const x0 = x(acc), x1 = x(acc + sg.value);
        acc += sg.value;
        const last = j === nz.length - 1;
        const xe = last ? x1 : Math.max(x0 + 0.5, x1 - 2); // 2px surface gap between segments
        s += last
          ? `<path class="seg" d="${barPath(x0, xe, by, barH)}" style="fill:${REGION_COLOR[sg.region]}"/>`
          : `<rect class="seg" x="${x0}" y="${by}" width="${xe - x0}" height="${barH}" style="fill:${REGION_COLOR[sg.region]}"/>`;
      });
    } else if (r.total > 0) {
      s += `<path class="seg" d="${barPath(x(0), x(r.total), by, barH)}" style="fill:var(--ref)"/>`;
    }
    s += `<text class="val" x="${x(r.total) + 7}" y="${y + rowH / 2 + 4.5}">${fmtM(r.total, false)}</text>`;
    s += `<rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/></g>`;
  });
  s += `<line class="baseline" x1="${x(0)}" x2="${x(0)}" y1="${padT}" y2="${padT + plotH}"/>`;
  if (refValue != null) {
    const rx = x(refValue);
    s += `<line class="refline" x1="${rx}" x2="${rx}" y1="${padT - 4}" y2="${padT + plotH}"/>`;
    const anchor = rx > W - 140 ? "end" : rx < labelW + 60 ? "start" : "middle";
    s += `<text class="reflabel" x="${rx}" y="${padT - 10}" text-anchor="${anchor}">${esc(refLabel)}</text>`;
  }
  s += `<text class="tick" x="${W - 4}" y="${padT + plotH + 16}" text-anchor="end">M copies</text>`;
  s += "</svg>";
  el.innerHTML = s;
  if (tooltip) bindTips(el, (i) => tooltip(rows[+i]));
}

/**
 * Single-series horizontal bar chart. items: [{label, value, muted, accent, tt}]
 */
function renderBars(el, items, { fmt = (v) => fmtNum(v, 4), labelW: lw, tooltip, unit = "" } = {}) {
  const W = Math.max(el.clientWidth, 320);
  const labelW = lw ?? Math.min(190, W * 0.34), valueW = 70;
  const rowH = 32, barH = 18, padT = 4, axisH = 24;
  const vals = items.map((d) => d.value);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  const dom = niceDomain(lo, hi === lo ? lo + 1 : hi, W < 600 ? 3 : 5);
  const extraLeft = lo < 0 ? valueW * 0.8 : 0;
  const plotW = W - labelW - valueW - extraLeft;
  const x = (v) => labelW + extraLeft + ((v - dom.lo) / (dom.hi - dom.lo)) * plotW;
  const plotH = items.length * rowH, H = padT + plotH + axisH;

  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  dom.ticks.forEach((t) => {
    s += `<line class="gridline" x1="${x(t)}" x2="${x(t)}" y1="${padT}" y2="${padT + plotH}"/>`;
    s += `<text class="tick" x="${x(t)}" y="${padT + plotH + 16}" text-anchor="middle">${tickFmt(t)}</text>`;
  });
  items.forEach((d, i) => {
    const y = padT + i * rowH, by = y + (rowH - barH) / 2;
    const fill = d.accent ? "var(--r-jp)" : d.muted ? "var(--ref)" : "var(--bar)";
    s += `<g class="row" data-tt="${i}"><rect class="row-hover" x="0" y="${y + 1}" width="${W}" height="${rowH - 2}" rx="6"/>`;
    s += `<text class="lbl" x="8" y="${y + rowH / 2 + 4.5}">${esc(d.label)}</text>`;
    if (Math.abs(x(d.value) - x(0)) > 0.5) s += `<path d="${barPath(x(0), x(d.value), by, barH)}" style="fill:${fill}"/>`;
    const neg = d.value < 0;
    s += `<text class="val" x="${x(d.value) + (neg ? -6 : 6)}" y="${y + rowH / 2 + 4.5}" text-anchor="${neg ? "end" : "start"}">${fmt(d.value)}</text>`;
    s += `<rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/></g>`;
  });
  s += `<line class="baseline" x1="${x(0)}" x2="${x(0)}" y1="${padT}" y2="${padT + plotH}"/>`;
  if (unit) s += `<text class="tick" x="${W - 4}" y="${padT + plotH + 16}" text-anchor="end">${unit}</text>`;
  s += "</svg>";
  el.innerHTML = s;
  bindTips(el, (i) => (tooltip ? tooltip(items[+i]) : `<div class="tt-title">${esc(items[+i].label)}</div>${ttRow("Value", fmt(items[+i].value))}`));
}

function register(id, fn) {
  renderers[id] = fn;
  const el = document.getElementById(id);
  if (el && el.offsetParent !== null) fn();
}
function rerenderVisible() {
  Object.entries(renderers).forEach(([id, fn]) => {
    const el = document.getElementById(id);
    if (el && el.offsetParent !== null) fn();
  });
}
let resizeT;
addEventListener("resize", () => { clearTimeout(resizeT); resizeT = setTimeout(rerenderVisible, 120); });

/* ------------------------------------------------------------------ views */
function showView(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  history.replaceState(null, "", `#${name}`);
  scrollTo({ top: 0 });
  rerenderVisible();
  if (name === "batch" && !state.batchLoaded) runBatch();
}
$$(".tab").forEach((t) => t.addEventListener("click", () => showView(t.dataset.view)));
document.addEventListener("click", (e) => {
  const g = e.target.closest("[data-goto]");
  if (g) showView(g.dataset.goto);
});
document.addEventListener("keydown", (e) => {
  if (!$("#viewer").classList.contains("hidden")) {
    if (e.key === "Escape") closeViewer();
    if (e.key === "ArrowRight") stepViewer(1);
    if (e.key === "ArrowLeft") stepViewer(-1);
    return;
  }
  if (e.target.matches("input, select, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
  const views = ["overview", "predict", "lr", "models", "batch", "charts"];
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= views.length) showView(views[n - 1]);
});
$("#themeToggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
});

/* ------------------------------------------------------------------ overview */
function renderOverview() {
  const m = state.meta.metrics, d = m.dataset, R = m.models;
  const best = (metric, higher) =>
    state.modelKeys.reduce((a, k) => ((higher ? R[k][metric] > R[a][metric] : R[k][metric] < R[a][metric]) ? k : a));
  const bg = best("global_r2_log", true);
  $("#statGrid").innerHTML = [
    ["Games", d.n_games.toLocaleString("en-US"), `${d.n_train.toLocaleString("en-US")} train · ${d.n_test.toLocaleString("en-US")} test`],
    ["Features", d.n_features, `${d.n_platforms} platforms · ${d.n_genres} genres · top-15 publishers`],
    ["Models", state.modelKeys.length, "+ 1 reference (direct Global LR)"],
    ["Best Global R² (log)", fmtNum(R[bg].global_r2_log, 3), label(bg).short],
  ].map(([l, v, n]) => `<div class="stat"><div class="stat-label">${l}</div><div class="stat-value">${v}</div><div class="stat-note">${esc(n)}</div></div>`).join("");

  const rows = [
    ["R² in log space (4 regions)", "r2_log", true, (v) => fmtNum(v, 4)],
    ["Global R² in log space (Σ regions)", "global_r2_log", true, (v) => fmtNum(v, 4)],
    ["Global MAE (Σ regions)", "global_mae", false, (v) => fmtM(v)],
    ["Global RMSE (Σ regions)", "global_rmse", false, (v) => fmtM(v)],
  ];
  $("#overviewBest").innerHTML = `<div class="best-list">${rows.map(([t, k, hi, f]) => {
    const b = best(k, hi);
    return `<div class="best-row"><div><div class="metric">${t}</div><div class="who">${esc(label(b).label)}</div></div><div class="val">${f(R[b][k])}</div></div>`;
  }).join("")}</div>`;
  $$(".n-test").forEach((e) => (e.textContent = d.n_test.toLocaleString("en-US")));
}

/* ------------------------------------------------------------------ predict: inputs */
function initInputs() {
  const m = state.meta;
  const yr = $("#yearRange"), yi = $("#yearInput");
  yr.min = m.year_min; yr.max = m.year_max; yr.value = 2008;
  yi.min = 1970; yi.max = 2035; yi.value = 2008;
  $("#platform").innerHTML = m.platforms.map((p) => `<option>${esc(p)}</option>`).join("");
  $("#genre").innerHTML = m.genres.map((g) => `<option>${esc(g)}</option>`).join("");
  $("#publisherList").innerHTML = m.all_publishers.map((p) => `<option value="${esc(p)}"></option>`).join("");
  $("#regionLegend").innerHTML =
    state.regions.map((r) => `<span class="key"><i class="sw" style="background:${REGION_COLOR[r]}"></i>${REGION_NAME[r]}</span>`).join("") +
    `<span class="key"><i class="sw" style="background:var(--ref)"></i>Direct Global (ref.)</span>`;

  const onUserChange = () => { updateYearLabel(); updatePublisherHint(); schedulePredict(); };
  yr.addEventListener("input", () => { yi.value = yr.value; onUserChange(); });
  yi.addEventListener("input", () => { if (yi.value) yr.value = yi.value; onUserChange(); });
  ["platform", "genre"].forEach((id) => $(`#${id}`).addEventListener("change", onUserChange));
  $("#publisher").addEventListener("input", onUserChange);
}
function updateYearLabel() {
  const y = +$("#yearInput").value;
  const out = y < state.meta.year_min || y > state.meta.year_max;
  $("#yearValue").textContent = out ? `${y} (outside the training range)` : y;
}
function updatePublisherHint() {
  const p = $("#publisher").value.trim();
  const top = state.meta.top_publishers.includes(p);
  $("#publisherHint").innerHTML = !p
    ? "Empty → the model uses <b>Other</b>"
    : top ? `Top-15 publisher → the model uses <b>${esc(p)}</b>`
      : `Not in the top 15 → the model uses <b>Other</b>`;
}
function setInputs(g) {
  $("#yearInput").value = g.year;
  $("#yearRange").value = g.year;
  $("#platform").value = g.platform;
  $("#genre").value = g.genre;
  $("#publisher").value = g.publisher;
  updateYearLabel();
  updatePublisherHint();
}
function readInput() {
  return {
    year: +$("#yearInput").value,
    platform: $("#platform").value,
    genre: $("#genre").value,
    publisher: $("#publisher").value.trim() || "Other",
    game_id: state.gameId,
  };
}

let predictT, reqSeq = 0;
function schedulePredict() { clearTimeout(predictT); predictT = setTimeout(runPredict, 120); }
async function runPredict() {
  const seq = ++reqSeq;
  try {
    const res = await api("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(readInput()),
    });
    if (seq !== reqSeq) return;
    if (state.gameId != null && !res.game) { state.gameId = null; }
    state.game = res.game;
    state.last = res;
    renderGameCard();
    renderPrediction();
    renderLrLive();
  } catch (e) { toast(e.message); }
}
function loadGame(g) {
  state.gameId = g.id;
  state.game = g;
  setInputs(g);
  renderGameCard();
  runPredict();
}
async function loadRandom(split) {
  try { loadGame(await api(`/api/random?split=${split}`)); } catch (e) { toast(e.message); }
}

function renderGameCard() {
  const el = $("#gameCard"), g = state.game;
  if (!g) { el.classList.add("hidden"); return; }
  el.classList.remove("hidden");
  const isTest = g.split === "test";
  el.innerHTML = `
    <button class="clear" id="clearGame" title="Forget this game">✕ clear</button>
    <div class="gname">${esc(g.name)}</div>
    <div class="gmeta">${esc(g.platform)} · ${g.year} · ${esc(g.genre)} · ${esc(g.publisher)} &nbsp;<span class="badge ${g.split}">${isTest ? "TEST SET" : "TRAIN SET"}</span></div>
    <div class="actuals">
      ${state.regions.map((r) => `<div class="act"><div class="k"><i class="sw" style="background:${REGION_COLOR[r]}"></i>${r}</div><div class="v">${fmtNum(g.actual.regions[r], 2)}</div></div>`).join("")}
      <div class="act total"><div class="k">Global</div><div class="v">${fmtNum(g.actual.global, 2)}</div></div>
    </div>
    <div class="gnote">Actual sales in millions · ${isTest ? "the models <b>never saw</b> this game during training" : "the models <b>were trained</b> on this game"} · sales rank #${g.rank.toLocaleString("en-US")}</div>`;
  $("#clearGame").addEventListener("click", () => { state.gameId = null; state.game = null; renderGameCard(); runPredict(); });
}

/* search */
function initSearch() {
  const input = $("#gameSearch"), box = $("#searchResults");
  let t, items = [], active = -1;
  const close = () => { box.classList.remove("open"); active = -1; };
  const paint = () => {
    box.innerHTML = items.length
      ? items.map((g, i) => `<div class="search-item ${i === active ? "active" : ""}" data-i="${i}">
          <div class="nm">${esc(g.name)}</div>
          <div class="sub">${esc(g.platform)} · ${g.year} · ${esc(g.genre)} · ${fmtNum(g.actual.global, 2)} M &nbsp;<span class="badge ${g.split}">${g.split}</span></div></div>`).join("")
      : `<div class="search-item"><div class="sub">No game found</div></div>`;
    box.classList.add("open");
  };
  const pick = (i) => { if (items[i]) { loadGame(items[i]); input.value = ""; close(); } };
  input.addEventListener("input", () => {
    clearTimeout(t);
    const q = input.value.trim();
    if (q.length < 2) { close(); return; }
    t = setTimeout(async () => { items = await api(`/api/search?q=${encodeURIComponent(q)}`); active = -1; paint(); }, 160);
  });
  input.addEventListener("keydown", (e) => {
    if (!box.classList.contains("open")) return;
    if (e.key === "ArrowDown") { active = Math.min(active + 1, items.length - 1); paint(); e.preventDefault(); }
    if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); paint(); e.preventDefault(); }
    if (e.key === "Enter") pick(active < 0 ? 0 : active);
    if (e.key === "Escape") close();
  });
  box.addEventListener("mousedown", (e) => { const it = e.target.closest("[data-i]"); if (it) pick(+it.dataset.i); });
  input.addEventListener("blur", () => setTimeout(close, 150));
  $("#randomTest").addEventListener("click", () => loadRandom("test"));
  $("#randomTrain").addEventListener("click", () => loadRandom("train"));
  $("#heroRandom").addEventListener("click", () => { showView("predict"); loadRandom("test"); });
}

/* ------------------------------------------------------------------ predict: results */
function predictionRows() {
  const P = state.last.predictions, g = state.game;
  const keys = [...state.modelKeys, state.refKey];
  const rows = keys.map((k) => ({
    key: k,
    label: k === state.refKey ? "LR direct Global (ref.)" : label(k).short,
    segments: P[k].regions ? state.regions.map((r) => ({ region: r, value: P[k].regions[r] })) : null,
    total: P[k].global,
  }));
  if (g) rows.unshift({ key: "actual", label: "Actual", strong: true, total: g.actual.global,
    segments: state.regions.map((r) => ({ region: r, value: g.actual.regions[r] })) });
  return rows;
}
/* all models whose error is the smallest (identical models tie) */
function closestKeys(pred, actual) {
  const err = (k) => Math.abs(pred[k].global - actual);
  const best = Math.min(...state.modelKeys.map(err));
  return state.modelKeys.filter((k) => err(k) - best < 1e-9);
}
function closestModel() {
  if (!state.game) return [];
  return closestKeys(state.last.predictions, state.game.actual.global);
}
function stackTooltip(r) {
  const P = state.last.predictions, g = state.game;
  let h = `<div class="tt-title">${esc(r.key === "actual" ? `Actual · ${g.name}` : label(r.key).label)}</div>`;
  if (r.segments) r.segments.forEach((s) => (h += ttRow(s.region, fmtM(s.value), REGION_COLOR[s.region])));
  h += ttRow(r.segments ? "Global (Σ)" : "Global (direct)", fmtM(r.total));
  if (g && r.key !== "actual") h += ttRow("Error vs actual", fmtSigned(r.total - g.actual.global));
  if (r.key !== "actual" && P[r.key]) h += `<div class="muted small" style="margin-top:4px">Click the row in the table for the step-by-step formula</div>`;
  return h;
}
function renderPrediction() {
  if (!state.last) return;
  const P = state.last.predictions, g = state.game, inp = state.last.input;
  const keys = state.modelKeys;
  const globals = keys.map((k) => P[k].global);
  const lo = Math.min(...globals), hi = Math.max(...globals);
  const mean = globals.reduce((a, b) => a + b, 0) / globals.length;
  const best = closestModel();

  $("#resultSubtitle").innerHTML = `${inp.year} · ${esc(inp.platform)} · ${esc(inp.genre)} · ${esc(inp.publisher)}${inp.publisher_group !== inp.publisher ? ` (as ${esc(inp.publisher_group)})` : ""} · millions of copies · bar length = Global (Σ regions)`;

  const hl = g
    ? [["Actual Global sales", fmtM(g.actual.global), fmtCopies(g.actual.global)],
       ["Closest model" + (best.length > 1 ? "s" : ""), best.map((k) => label(k).short).join(" = "), `${fmtM(P[best[0]].global)} · error ${fmtSigned(P[best[0]].global - g.actual.global)}`],
       [`Prediction range (${keys.length} models)`, `${fmtM(lo, false)} – ${fmtM(hi)}`, `mean ${fmtM(mean)}`]]
    : [[`Mean of the ${keys.length} models`, fmtM(mean), fmtCopies(mean)],
       ["Prediction range", `${fmtM(lo, false)} – ${fmtM(hi)}`, `${label(keys[globals.indexOf(lo)]).short} → ${label(keys[globals.indexOf(hi)]).short}`],
       ["Direct Global LR (ref.)", fmtM(P[state.refKey].global), "single model trained on log(1+Global)"]];
  $("#headline").innerHTML = hl.map(([k, v, n]) => `<div class="hl"><div class="k">${k}</div><div class="v">${esc(v)}</div><div class="n">${esc(n)}</div></div>`).join("");

  const rows = predictionRows();
  register("stackChart", () => renderStack($("#stackChart"), rows, {
    refValue: g ? g.actual.global : null, refLabel: g ? `Actual ${fmtM(g.actual.global)}` : "", tooltip: stackTooltip,
  }));
  renderPredTable(best);
  renderFormula();
}
function renderPredTable(best) {
  const P = state.last.predictions, g = state.game, R = state.regions;
  const head = `<thead><tr><th>Model</th>${R.map((r) => `<th><span class="th-key"><i class="sw" style="background:${REGION_COLOR[r]}"></i>${r}</span></th>`).join("")}<th>Global (Σ)</th>${g ? "<th>Error</th><th>Error %</th>" : ""}</tr></thead>`;
  let body = "";
  if (g) body += `<tr class="actual-row"><td>Actual</td>${R.map((r) => `<td>${fmtNum(g.actual.regions[r])}</td>`).join("")}<td>${fmtNum(g.actual.global)}</td><td></td><td></td></tr>`;
  [...state.modelKeys, state.refKey].forEach((k) => {
    const p = P[k], isRef = k === state.refKey;
    const err = g ? p.global - g.actual.global : null;
    const pct = g && g.actual.global > 0 ? (err / g.actual.global) * 100 : null;
    body += `<tr class="clickable ${isRef ? "ref-row" : ""} ${k === state.formulaModel ? "selected" : ""}" data-k="${k}">
      <td>${esc(label(k).label)}${best.includes(k) ? '<span class="tag">closest</span>' : ""}${isRef ? '<span class="tag ref">reference</span>' : ""}</td>
      ${R.map((r) => `<td>${p.regions ? fmtNum(p.regions[r]) : "—"}</td>`).join("")}
      <td><b>${fmtNum(p.global)}</b></td>
      ${g ? `<td>${err >= 0 ? "+" : "−"}${fmtNum(Math.abs(err))}<span class="err-arrow">${err >= 0 ? "over" : "under"}</span></td><td>${pct == null ? "—" : (pct >= 0 ? "+" : "−") + Math.abs(pct).toFixed(1) + "%"}</td>` : ""}
    </tr>`;
  });
  const t = $("#predTable");
  t.innerHTML = head + `<tbody>${body}</tbody>`;
  $$("tr[data-k]", t).forEach((tr) => tr.addEventListener("click", () => {
    state.formulaModel = tr.dataset.k;
    renderPredTable(best);
    renderFormula();
  }));
}
function renderFormula() {
  const keys = [...state.modelKeys, state.refKey];
  $("#formulaPills").innerHTML = keys.map((k) =>
    `<button class="pill ${k === state.formulaModel ? "active" : ""}" data-k="${k}">${esc(k === state.refKey ? "Direct Global (ref.)" : label(k).short)}</button>`).join("");
  $$("#formulaPills .pill").forEach((b) => b.addEventListener("click", () => {
    state.formulaModel = b.dataset.k;
    renderFormula();
    renderPredTable(closestModel());
  }));

  const k = state.formulaModel, p = state.last.predictions[k], g = state.game;
  const step = (name, color, yl, y) => {
    const raw = Math.expm1(yl);
    const clipped = raw < 0;
    return `<div class="f-row">
      <div class="reg">${color ? `<i class="sw" style="background:${color}"></i>` : ""}${name}</div>
      <div class="eq">ŷ<sub>log</sub> = <span class="n">${yl.toFixed(4)}</span> &nbsp;→&nbsp; e<sup><span class="n">${yl.toFixed(4)}</span></sup> − 1 = <span class="n">${raw.toFixed(4)}</span>${clipped ? ' &nbsp;<span class="muted">(negative → clipped to 0)</span>' : ""}</div>
      <div class="res">${fmtM(y)}</div></div>`;
  };
  let h = '<div class="formula-grid">';
  if (p.regions) {
    state.regions.forEach((r) => (h += step(REGION_NAME[r], REGION_COLOR[r], p.log[r], p.regions[r])));
    h += `<div class="f-row sum"><div class="reg">Global</div>
      <div class="eq">${state.regions.map((r) => `<span class="n">${p.regions[r].toFixed(3)}</span>`).join(" + ")}</div>
      <div class="res">${fmtM(p.global)}</div></div>`;
  } else {
    h += step("Global", "var(--ref)", p.log.Global, p.global);
  }
  if (g) {
    const err = p.global - g.actual.global;
    h += `<div class="f-row cmp"><div class="reg">Actual</div>
      <div class="eq"><span class="n">${fmtM(g.actual.global)}</span> &nbsp;→&nbsp; error <span class="n">${fmtSigned(err)}</span>${g.actual.global > 0 ? ` (<span class="n">${(err >= 0 ? "+" : "−") + Math.abs((err / g.actual.global) * 100).toFixed(1)}%</span>)` : ""}</div>
      <div class="res"></div></div>`;
  }
  h += "</div>";
  const notes = {
    lr_multi: "One model gives all four log-space outputs at once: ŷ_log = X·B + b, with one coefficient column per region.",
    lr_single: "Each region comes from its own LinearRegression. The numbers match the multivariate model (see tab 3).",
    dt: "Each leaf predicts the mean log1p(sales) of the training games that fall into it.",
    dt_tuned: "Same as the default tree, but its depth and leaf size were chosen with 5-fold cross-validation, so it does not memorize the training games.",
    rf: "Average of 100 trees in log space, then transformed back with e^ŷ − 1.",
    rf_tuned: "Average of 100 trees whose depth, leaf size and features per split were chosen with 5-fold cross-validation.",
    nn_baseline: "The 60 inputs are first standardized with the training-set mean and std, x′ = (x − μ)/σ, then go through 60→128→64→4.",
    nn_tuned: `Inputs standardized x′ = (x − μ)/σ; architecture chosen by grid search: ${JSON.stringify(state.meta.nn_config.nn_tuned.hidden_layers)}, dropout ${state.meta.nn_config.nn_tuned.dropout}, lr ${state.meta.nn_config.nn_tuned.lr}.`,
    [state.refKey]: "Reference only: this model predicts log(1 + Global) directly, so there is no regional breakdown and no sum.",
  };
  h += `<div class="f-note">${esc(notes[k] || "")} · e<sup>x</sup> − 1 is the inverse of log1p(x) = ln(1 + x), the transformation applied to the targets in the notebook (section 7.1).</div>`;
  $("#formulaPanel").innerHTML = h;
}

/* ------------------------------------------------------------------ LR comparison */
function bestMarks(keys, cols) {
  const R = state.meta.metrics.models, marks = {};
  cols.forEach(([c, , higher]) => {
    const vals = keys.map((k) => mv(k, c)).filter((v) => v != null);
    marks[c] = higher ? Math.max(...vals) : Math.min(...vals);
  });
  return marks;
}
function metricCell(v, best, f) {
  if (v == null) return "<td>—</td>";
  return `<td class="${Math.abs(v - best) < 1e-12 ? "cell-best" : ""}">${f(v)}</td>`;
}
function renderLrStatic() {
  const c = state.meta.metrics.lr_comparison;
  $("#lrTiles").innerHTML = [
    ["Max |difference| of predictions (log space)", fmtExp(c.max_abs_diff_log), `over all ${state.meta.metrics.dataset.n_test.toLocaleString("en-US")} test games × 4 regions`],
    ["Max |difference| of Global sales", fmtExp(c.max_abs_diff_global) + " M", "multivariate Σ vs per-region Σ"],
    ["Max |difference| of coefficients", fmtExp(c.max_abs_diff_coef), "floating-point rounding only, so the models are identical"],
  ].map(([l, v, n]) => `<div class="stat"><div class="stat-label">${l}</div><div class="stat-value">${v}</div><div class="stat-note">${n}</div></div>`).join("");

  const keys = ["lr_multi", "lr_single", state.refKey];
  const cols = [
    ["mse_log", "MSE (log)", false, (v) => fmtNum(v, 4)],
    ["r2_log", "R² (log)", true, (v) => fmtNum(v, 4)],
    ["global_mae", "Global MAE (M)", false, (v) => fmtNum(v, 4)],
    ["global_rmse", "Global RMSE (M)", false, (v) => fmtNum(v, 4)],
    ["global_r2", "Global R²", true, (v) => fmtNum(v, 4)],
    ["global_r2_log", "Global R² (log)", true, (v) => fmtNum(v, 4)],
  ];
  const marks = bestMarks(keys, cols), R = state.meta.metrics.models;
  $("#lrTable").innerHTML = `<thead><tr><th>Model</th>${cols.map((c) => `<th>${c[1]}</th>`).join("")}</tr></thead><tbody>${keys.map((k) =>
    `<tr class="${k === state.refKey ? "ref-row" : ""}"><td>${esc(label(k).label)}</td>${cols.map(([c, , , f]) => metricCell(mv(k, c), marks[c], f)).join("")}</tr>`).join("")}</tbody>`;
}
function renderLrLive() {
  if (!state.last) return;
  const P = state.last.predictions, inp = state.last.input, R = state.regions, g = state.game;
  $("#lrLiveInput").innerHTML = `${inp.year} · ${esc(inp.platform)} · ${esc(inp.genre)} · ${esc(inp.publisher_group)}${g ? ` · <b>${esc(g.name)}</b>` : ""} · millions of copies`;
  const row = (name, k, cls = "") => `<tr class="${cls}"><td>${name}</td>${R.map((r) => `<td>${P[k].regions ? fmtNum(P[k].regions[r], 4) : "—"}</td>`).join("")}<td><b>${fmtNum(P[k].global, 4)}</b></td></tr>`;
  const diff = (r) => Math.abs(P.lr_multi.regions[r] - P.lr_single.regions[r]);
  let body = "";
  if (g) body += `<tr class="actual-row"><td>Actual</td>${R.map((r) => `<td>${fmtNum(g.actual.regions[r], 4)}</td>`).join("")}<td>${fmtNum(g.actual.global, 4)}</td></tr>`;
  body += row("Multivariate LR (Σ regions)", "lr_multi");
  body += row("Per-region LR ×4 (Σ regions)", "lr_single");
  body += `<tr><td class="muted">|difference|</td>${R.map((r) => `<td class="muted">${fmtExp(diff(r))}</td>`).join("")}<td class="muted">${fmtExp(Math.abs(P.lr_multi.global - P.lr_single.global))}</td></tr>`;
  body += row("Direct Global LR (reference)", state.refKey, "ref-row");
  $("#lrLiveTable").innerHTML = `<thead><tr><th>Model</th>${R.map((r) => `<th><span class="th-key"><i class="sw" style="background:${REGION_COLOR[r]}"></i>${r}</span></th>`).join("")}<th>Global</th></tr></thead><tbody>${body}</tbody>`;
}

/* ------------------------------------------------------------------ models */
const LB_COLS = [
  ["mse_log", "MSE (log)", false, (v) => fmtNum(v, 4)],
  ["r2_log", "R² (log)", true, (v) => fmtNum(v, 4)],
  ["r2_NA", "R² NA", true, (v) => fmtNum(v, 3)],
  ["r2_EU", "R² EU", true, (v) => fmtNum(v, 3)],
  ["r2_JP", "R² JP", true, (v) => fmtNum(v, 3)],
  ["r2_Other", "R² Other", true, (v) => fmtNum(v, 3)],
  ["global_mae", "Global MAE (M)", false, (v) => fmtNum(v, 4)],
  ["global_rmse", "Global RMSE (M)", false, (v) => fmtNum(v, 4)],
  ["global_r2", "Global R²", true, (v) => fmtNum(v, 4)],
  ["global_r2_log", "Global R² (log)", true, (v) => fmtNum(v, 4)],
];
function flatMetrics(k) {
  const m = state.meta.metrics.models[k], o = { ...m };
  REGION_AVG_METRICS.forEach((c) => (o[c] = mv(k, c)));
  state.regions.forEach((r) => (o[`r2_${r}`] = m.region_r2_log ? m.region_r2_log[r] : null));
  return o;
}
function renderLeaderboard() {
  const keys = [...state.modelKeys, state.refKey];
  const data = Object.fromEntries(keys.map((k) => [k, flatMetrics(k)]));
  const marks = {};
  LB_COLS.forEach(([c, , hi]) => {
    const vals = keys.map((k) => data[k][c]).filter((v) => v != null);
    marks[c] = hi ? Math.max(...vals) : Math.min(...vals);
  });
  const { key, asc } = state.sort;
  const sorted = [...keys].sort((a, b) => {
    const va = data[a][key], vb = data[b][key];
    if (va == null) return 1;
    if (vb == null) return -1;
    return asc ? va - vb : vb - va;
  });
  const t = $("#leaderboard");
  t.innerHTML = `<thead><tr><th>Model</th>${LB_COLS.map(([c, n, hi]) =>
    `<th data-c="${c}" class="${key === c ? "sorted" + (asc ? " asc" : "") : ""}" title="${hi ? "higher is better" : "lower is better"}">${n}</th>`).join("")}</tr></thead>
    <tbody>${sorted.map((k) => `<tr class="${k === state.refKey ? "ref-row" : ""}"><td>${esc(label(k).label)}</td>${LB_COLS.map(([c, , , f]) => metricCell(data[k][c], marks[c], f)).join("")}</tr>`).join("")}</tbody>`;
  $$("th[data-c]", t).forEach((th) => th.addEventListener("click", () => {
    const c = th.dataset.c, hi = LB_COLS.find((x) => x[0] === c)[2];
    state.sort = state.sort.key === c ? { key: c, asc: !state.sort.asc } : { key: c, asc: !hi };
    renderLeaderboard();
  }));
}
const METRIC_OPTS = {
  r2_log: ["R² (log space, 4 regions)", true, (v) => fmtNum(v, 4)],
  global_r2_log: ["Global R² (log space, Σ regions)", true, (v) => fmtNum(v, 4)],
  global_mae: ["Global MAE, millions (Σ regions)", false, (v) => fmtNum(v, 4)],
  global_rmse: ["Global RMSE, millions (Σ regions)", false, (v) => fmtNum(v, 4)],
  mse_log: ["MSE (log space, 4 regions)", false, (v) => fmtNum(v, 4)],
};
function renderMetricChart() {
  $("#metricPills").innerHTML = Object.keys(METRIC_OPTS).map((k) =>
    `<button class="pill ${k === state.metric ? "active" : ""}" data-m="${k}">${{ r2_log: "R²", global_r2_log: "Global R²", global_mae: "Global MAE", global_rmse: "Global RMSE", mse_log: "MSE" }[k]}</button>`).join("");
  $$("#metricPills .pill").forEach((b) => b.addEventListener("click", () => { state.metric = b.dataset.m; renderMetricChart(); }));
  const [title, higher, f] = METRIC_OPTS[state.metric], R = state.meta.metrics.models;
  $("#metricChartTitle").innerHTML = `${title} <span class="muted small">${higher ? "higher is better" : "lower is better"}</span>`;
  const items = [...state.modelKeys, state.refKey].map((k) => ({
    key: k, label: k === state.refKey ? "LR direct Global (ref.)" : label(k).short, value: mv(k, state.metric), muted: k === state.refKey,
  })).filter((d) => d.value != null).sort((a, b) => (higher ? b.value - a.value : a.value - b.value));
  register("metricChart", () => renderBars($("#metricChart"), items, {
    fmt: f, tooltip: (d) => `<div class="tt-title">${esc(label(d.key).label)}</div>${ttRow(title, f(d.value))}`,
  }));
}
function renderModelCards() {
  const cfg = state.meta.nn_config;
  const extra = {
    nn_tuned: `Best: hidden ${JSON.stringify(cfg.nn_tuned.hidden_layers)}, dropout ${cfg.nn_tuned.dropout}, lr ${cfg.nn_tuned.lr}, weight decay ${cfg.nn_tuned.weight_decay}, validation R² ${fmtNum(cfg.nn_tuned.best_val_r2, 4)}.`,
  };
  $("#modelCards").innerHTML = [...state.modelKeys, state.refKey].map((k) => `<div class="model-card">
    <div class="mt-title">${esc(label(k).label)}</div>
    <div class="mt-desc">${esc(label(k).desc)} ${esc(extra[k] || "")}</div></div>`).join("");
}
function renderGridChart() {
  const gs = [...state.meta.metrics.grid_search].sort((a, b) => b.val_r2 - a.val_r2);
  const cfgT = state.meta.nn_config.nn_tuned;
  $("#gridSubtitle").innerHTML = `${gs.length} combinations · ${cfgT.epochs} epochs each · chosen by validation R² (15% of the training set) · results from the <b>${esc(state.meta.metrics.grid_search_source || "this run")}</b>`;
  const bestV = gs[0].val_r2;
  const items = gs.map((g) => ({
    label: `lr ${g.lr} · ${JSON.stringify(g.hidden_layers)} · drop ${g.dropout} · wd ${g.weight_decay}`,
    value: g.val_r2, accent: g.val_r2 === bestV, g,
  }));
  register("gridChart", () => renderBars($("#gridChart"), items, {
    labelW: Math.min(300, $("#gridChart").clientWidth * 0.45),
    tooltip: (d) => `<div class="tt-title">${d.accent ? "Best combination" : "Combination"}</div>${ttRow("Learning rate", d.g.lr)}${ttRow("Hidden layers", JSON.stringify(d.g.hidden_layers))}${ttRow("Dropout", d.g.dropout)}${ttRow("Weight decay", d.g.weight_decay)}${ttRow("Validation R²", fmtNum(d.value, 4))}`,
  }));
}

function renderCv() {
  const cv = state.meta.metrics.cv;
  if (!cv) { $("#cvCard").classList.add("hidden"); return; }
  const stat = (k, m) => {
    const v = cv[k].map((r) => r[m]);
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    const std = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length);
    return { mean, std };
  };
  const keys = Object.keys(cv).sort((a, b) => stat(b, "r2_log").mean - stat(a, "r2_log").mean);
  const best = { r2_log: stat(keys[0], "r2_log").mean,
    global_r2_log: Math.max(...keys.map((k) => stat(k, "global_r2_log").mean)),
    global_mae: Math.min(...keys.map((k) => stat(k, "global_mae").mean)) };
  const cell = (k, m, d = 4) => {
    const { mean, std } = stat(k, m);
    return `<td class="${Math.abs(mean - best[m]) < 1e-12 ? "cell-best" : ""}">${fmtNum(mean, d)} <span class="muted">± ${fmtNum(std, d)}</span></td>`;
  };
  const name = (k) => (k === "lr_multi" ? "Linear Regression (multivariate = per-region)" : label(k).label);
  $("#cvTable").innerHTML = `<thead><tr><th>Model</th><th>CV R² (log)</th><th>CV Global R² (log)</th><th>CV Global MAE (M)</th><th>Test R² (log)</th></tr></thead>
    <tbody>${keys.map((k) => `<tr><td>${esc(name(k))}</td>${cell(k, "r2_log")}${cell(k, "global_r2_log")}${cell(k, "global_mae", 3)}<td>${fmtNum(state.meta.metrics.models[k].r2_log, 4)}</td></tr>`).join("")}</tbody>`;
  $("#cvSubtitle").textContent = `${cv[keys[0]].length} folds on the training set · mean ± standard deviation over the folds · sorted by CV R²`;
}

/* ------------------------------------------------------------------ batch */
async function runBatch() {
  state.batchLoaded = true;
  const btn = $("#batchRun");
  btn.disabled = true;
  btn.textContent = "Running…";
  try {
    const n = $("#batchN").value, split = $("#batchSplit").value;
    const res = await api(`/api/batch?n=${n}&split=${split}`);
    renderBatch(res);
  } catch (e) { toast(e.message); }
  btn.disabled = false;
  btn.textContent = "Run batch";
}
function renderBatch(res) {
  const keys = [...state.modelKeys, state.refKey], S = res.summary;
  const maeItems = keys.map((k) => ({ key: k, label: k === state.refKey ? "LR direct Global (ref.)" : label(k).short, value: S[k].mae, muted: k === state.refKey }))
    .sort((a, b) => a.value - b.value);
  register("batchChart", () => renderBars($("#batchChart"), maeItems, {
    fmt: (v) => fmtNum(v, 3), unit: "M copies",
    tooltip: (d) => `<div class="tt-title">${esc(label(d.key).label)}</div>${ttRow("Mean abs. error", fmtM(S[d.key].mae))}${ttRow("Median abs. error", fmtM(S[d.key].median_ae))}${ttRow("Mean error (bias)", fmtSigned(S[d.key].bias))}`,
  }));
  const winItems = state.modelKeys.map((k) => ({ key: k, label: label(k).short, value: S[k].wins })).sort((a, b) => b.value - a.value);
  register("batchWins", () => renderBars($("#batchWins"), winItems, {
    fmt: (v) => String(v), unit: "games",
    tooltip: (d) => `<div class="tt-title">${esc(label(d.key).label)}</div>${ttRow("Closest on", `${d.value} of ${res.games.length} games`)}<div class="muted small" style="margin-top:4px">Ties count for every tied model (both LR variants always tie)</div>`,
  }));

  const head = `<thead><tr><th>Game</th><th>Actual</th>${keys.map((k) => `<th title="${esc(label(k).label)}">${esc(k === state.refKey ? "Direct (ref.)" : label(k).short)}</th>`).join("")}</tr></thead>`;
  const body = res.games.map((g, i) => {
    const p = res.predictions[i], a = g.actual.global;
    const win = closestKeys(p, a);
    return `<tr class="clickable" data-i="${i}"><td class="name"><b>${esc(g.name)}</b><div class="muted small">${esc(g.platform)} · ${g.year} · ${esc(g.genre)}</div></td>
      <td><b>${fmtNum(a, 2)}</b></td>
      ${keys.map((k) => `<td class="${win.includes(k) ? "win" : ""} ${k === state.refKey ? "muted" : ""}">${fmtNum(p[k].global, 3)}</td>`).join("")}</tr>`;
  }).join("");
  const foot = `<tfoot><tr><td><b>Mean absolute error</b></td><td></td>${keys.map((k) => `<td><b>${fmtNum(S[k].mae, 3)}</b></td>`).join("")}</tr></tfoot>`;
  const t = $("#batchTable");
  t.innerHTML = head + `<tbody>${body}</tbody>` + foot;
  $$("tr[data-i]", t).forEach((tr) => tr.addEventListener("click", () => { loadGame(res.games[+tr.dataset.i]); showView("predict"); }));
}

/* ------------------------------------------------------------------ chart gallery */
function renderGallery() {
  const charts = state.meta.metrics.charts;
  state.charts = charts;
  const sections = [...new Set(charts.map((c) => c.section))];
  $("#chartSections").innerHTML = sections.map((sec) => `<div class="chart-section"><h3>${esc(sec)}</h3><div class="chart-buttons">
    ${charts.map((c, i) => (c.section !== sec ? "" : `<button class="chart-btn" data-i="${i}">
      <div class="thumb" style="background-image:url('/static/plots/${c.name}.png')"></div>
      <div class="cap"><span class="no">${String(i + 1).padStart(2, "0")}</span>${esc(c.title)}</div></button>`)).join("")}
  </div></div>`).join("");
  $$(".chart-btn").forEach((b) => b.addEventListener("click", () => openViewer(+b.dataset.i)));
  $("#openAllCharts").addEventListener("click", () => openViewer(0));
  $("#viewerClose").addEventListener("click", closeViewer);
  $("#viewerPrev").addEventListener("click", () => stepViewer(-1));
  $("#viewerNext").addEventListener("click", () => stepViewer(1));
  $("#viewer").addEventListener("click", (e) => { if (e.target.id === "viewer") closeViewer(); });
}
function openViewer(i) {
  const n = state.charts.length;
  state.viewerIndex = (i + n) % n;
  const c = state.charts[state.viewerIndex];
  $("#viewerImg").src = `/static/plots/${c.name}.png`;
  $("#viewerImg").alt = c.title;
  $("#viewerTitle").textContent = c.title;
  $("#viewerSection").textContent = c.section;
  $("#viewerCount").textContent = `${state.viewerIndex + 1} / ${n}`;
  $("#viewer").classList.remove("hidden");
  [1, -1].forEach((d) => { new Image().src = `/static/plots/${state.charts[(state.viewerIndex + d + n) % n].name}.png`; });
}
const stepViewer = (d) => openViewer(state.viewerIndex + d);
const closeViewer = () => $("#viewer").classList.add("hidden");

/* ------------------------------------------------------------------ boot */
async function boot() {
  try {
    state.meta = await api("/api/meta");
  } catch (e) {
    document.querySelector("main").innerHTML = `<div class="card"><h3>Could not load the models</h3><p>${esc(e.message)}</p></div>`;
    return;
  }
  state.regions = state.meta.regions;
  state.modelKeys = Object.keys(state.meta.models);
  state.refKey = state.meta.reference.key;

  $("#nModels").textContent = state.modelKeys.length;
  renderOverview();
  initInputs();
  initSearch();
  updateYearLabel();
  updatePublisherHint();
  renderLrStatic();
  renderLeaderboard();
  renderMetricChart();
  renderModelCards();
  renderGridChart();
  renderCv();
  renderGallery();
  $("#batchRun").addEventListener("click", runBatch);

  const start = location.hash.slice(1);
  if (["overview", "predict", "lr", "models", "batch", "charts"].includes(start)) showView(start);
  loadRandom("test"); // start with a real, unseen game so every view has data
}
boot();
