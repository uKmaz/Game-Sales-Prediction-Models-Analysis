"use strict";
/* ==========================================================================
   Game Sales Forecaster: product page
   ========================================================================== */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const REGION_COLOR = { NA: "var(--r-na)", EU: "var(--r-eu)", JP: "var(--r-jp)", Other: "var(--r-other)" };
const REGION_NAME = { NA: "North America", EU: "Europe", JP: "Japan", Other: "Other regions" };
const PLATFORM_GROUPS = {
  PlayStation: { PS: "PlayStation", PS2: "PlayStation 2", PS3: "PlayStation 3", PS4: "PlayStation 4", PSP: "PSP", PSV: "PS Vita" },
  Nintendo: { NES: "NES", SNES: "SNES", N64: "Nintendo 64", GC: "GameCube", Wii: "Wii", WiiU: "Wii U", GB: "Game Boy", GBA: "Game Boy Advance", DS: "Nintendo DS", "3DS": "Nintendo 3DS" },
  Xbox: { XB: "Xbox", X360: "Xbox 360", XOne: "Xbox One" },
  Sega: { GEN: "Sega Genesis", SCD: "Sega CD", SAT: "Sega Saturn", DC: "Dreamcast", GG: "Game Gear" },
  "PC & other": { PC: "PC", "2600": "Atari 2600", "3DO": "3DO", NG: "Neo Geo", PCFX: "PC-FX", TG16: "TurboGrafx-16", WS: "WonderSwan" },
};
const PLATFORM_NAME = Object.assign({}, ...Object.values(PLATFORM_GROUPS));
const EXAMPLES = [
  { year: 2008, platform: "Wii", genre: "Sports", publisher: "Nintendo" },
  { year: 2015, platform: "PS4", genre: "Shooter", publisher: "Activision" },
  { year: 2011, platform: "X360", genre: "Role-Playing", publisher: "Electronic Arts" },
  { year: 2005, platform: "DS", genre: "Puzzle", publisher: "Some Indie Studio" },
];
const MODEL_NAMES = {
  nn_tuned: "Neural Network (tuned)", nn_baseline: "Neural Network (baseline)",
  lr_multi: "Linear Regression (multivariate)", lr_single: "Linear Regression (per-region ×4)",
  rf: "Random Forest (default)", rf_tuned: "Random Forest (tuned)",
  dt: "Decision Tree (default)", dt_tuned: "Decision Tree (tuned)",
};
const MODEL_SHORT = {
  nn_tuned: "NN (tuned)", nn_baseline: "NN (baseline)", lr_multi: "LR (multivariate)",
  lr_single: "LR (per-region)", rf: "RF (default)", rf_tuned: "RF (tuned)",
  dt: "DT (default)", dt_tuned: "DT (tuned)",
};

const state = { meta: null, ranked: [], last: null };

/* ------------------------------------------------------------------ format */
function fmtShort(v) {               // millions -> "1.24M" / "652K" / "8K"
  if (v >= 1) return { num: v.toFixed(v >= 10 ? 1 : 2), unit: "M" };
  return { num: String(Math.round(v * 1000)), unit: "K" };
}
const fmtShortStr = (v) => { const f = fmtShort(v); return f.num + f.unit; };
const fmtCopies = (v) => `≈ ${Math.round(v * 1e6).toLocaleString("en-US")} copies`;
const fmtM = (v) => `${v.toFixed(v >= 10 ? 2 : 3)} M`;

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), 3500);
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

/* ------------------------------------------------------------------ tooltip */
const tip = $("#tooltip");
function moveTip(ev) {
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
  if (y + h > innerHeight - 8) y = ev.clientY - h - pad;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
const ttRow = (k, v, color) =>
  `<div class="tt-row"><span>${color ? `<i class="sw" style="background:${color}"></i>` : ""}${k}</span><b>${v}</b></div>`;

/* ------------------------------------------------------------------ chart */
function niceDomain(hi, count) {
  const raw = hi / count, mag = 10 ** Math.floor(Math.log10(raw)), n = raw / mag;
  const step = (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * mag;
  const top = Math.ceil(hi / step - 1e-9) * step, ticks = [];
  for (let v = 0; v <= top + step / 2; v += step) ticks.push(+v.toFixed(10));
  return { hi: top, ticks };
}
function barPath(x0, x1, y, h, r = 4) {
  r = Math.min(r, (x1 - x0) / 2, h / 2);
  return `M${x0},${y}H${x1 - r}Q${x1},${y} ${x1},${y + r}V${y + h - r}Q${x1},${y + h} ${x1 - r},${y + h}H${x0}Z`;
}

function renderModelChart() {
  const el = $("#modelChart"), P = state.last.predictions, R = state.meta.metrics.models;
  const W = Math.max(el.clientWidth, 320);
  const narrow = W < 560;
  const labelW = narrow ? 150 : 255, valueW = 64, rowH = 54, barH = 22, axisH = 24, padT = 4;
  const rows = state.ranked.map((k, i) => ({ k, rank: i + 1, v: P[k].global }));
  const dom = niceDomain(Math.max(...rows.map((r) => r.v), 0.01) * 1.02, narrow ? 3 : 5);
  const plotW = W - labelW - valueW;
  const x = (v) => labelW + (v / dom.hi) * plotW;
  const plotH = rows.length * rowH, H = padT + plotH + axisH;

  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Worldwide forecast of every model, most accurate first">`;
  dom.ticks.forEach((t) => {
    s += `<line class="gridline" x1="${x(t)}" x2="${x(t)}" y1="${padT}" y2="${padT + plotH}"/>`;
    s += `<text class="tick" x="${x(t)}" y="${padT + plotH + 16}" text-anchor="middle">${t === 0 ? "0" : fmtShortStr(t)}</text>`;
  });
  rows.forEach((r, i) => {
    const y = padT + i * rowH, cy = y + rowH / 2, first = i === 0;
    s += `<g class="row" data-i="${i}">`;
    s += `<rect class="row-hover" x="0" y="${y + 2}" width="${W}" height="${rowH - 4}" rx="8"/>`;
    s += `<circle class="rank-badge ${first ? "first" : ""}" cx="20" cy="${cy}" r="12"/>`;
    s += `<text class="rank-text ${first ? "first" : ""}" x="20" y="${cy + 4}" text-anchor="middle">${r.rank}</text>`;
    s += `<text class="${first ? "lbl-strong" : "lbl"}" x="42" y="${cy - 3}">${esc(narrow ? MODEL_SHORT[r.k] : MODEL_NAMES[r.k])}</text>`;
    s += `<text class="sub" x="42" y="${cy + 13}">${narrow ? "R²" : "test accuracy R²"} ${R[r.k].global_r2_log.toFixed(3)}${first && !narrow ? " · most accurate" : ""}</text>`;
    if (x(r.v) - x(0) > 0.5) {
      s += `<path class="bar-grow" style="fill:${first ? "var(--accent)" : "var(--bar-muted)"};animation-delay:${i * 60}ms" d="${barPath(x(0), x(r.v), cy - barH / 2, barH)}"/>`;
    }
    s += `<text class="val" x="${x(r.v) + 7}" y="${cy + 4.5}">${fmtShortStr(r.v)}</text>`;
    s += `<rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/></g>`;
  });
  s += `<line class="baseline" x1="${x(0)}" x2="${x(0)}" y1="${padT}" y2="${padT + plotH}"/>`;
  s += `</svg>`;
  el.innerHTML = s;

  $$("g.row", el).forEach((g) => {
    const r = rows[+g.dataset.i], p = P[r.k];
    g.addEventListener("mouseenter", (e) => {
      tip.innerHTML = `<div class="tt-title">#${r.rank} · ${esc(MODEL_NAMES[r.k])}</div>` +
        state.meta.regions.map((rg) => ttRow(REGION_NAME[rg], fmtM(p.regions[rg]), REGION_COLOR[rg])).join("") +
        ttRow("Worldwide (sum)", fmtM(p.global)) + ttRow("Test R² (log)", R[r.k].global_r2_log.toFixed(4));
      tip.classList.remove("hidden");
      moveTip(e);
    });
    g.addEventListener("mousemove", moveTip);
    g.addEventListener("mouseleave", () => tip.classList.add("hidden"));
  });
}

/* ------------------------------------------------------------------ results */
function renderResults() {
  const res = state.last, P = res.predictions, inp = res.input;
  const best = state.ranked[0], p = P[best], R = state.meta.metrics.models;
  const regions = state.meta.regions;

  const f = fmtShort(p.global);
  $("#bigValue").innerHTML = `${f.num}${f.unit}<small>copies</small>`;
  $("#bigCopies").textContent = `${fmtCopies(p.global)} worldwide`;
  $("#bigBy").innerHTML = `Forecast of our most accurate model, the <b>${esc(MODEL_NAMES[best])}</b> (test R² ${R[best].global_r2_log.toFixed(3)}).`;

  const total = regions.reduce((a, r) => a + p.regions[r], 0) || 1;
  $("#segbar").innerHTML = regions.map((r) => {
    const share = p.regions[r] / total;
    if (share <= 0) return "";
    return `<div class="part ${r === "Other" ? "other" : ""}" style="flex-grow:${share};background:${REGION_COLOR[r]}" title="${REGION_NAME[r]}: ${fmtM(p.regions[r])} (${Math.round(share * 100)}%)">${share >= 0.12 ? Math.round(share * 100) + "%" : ""}</div>`;
  }).join("");
  $("#segbar").setAttribute("aria-label", regions.map((r) => `${REGION_NAME[r]} ${fmtM(p.regions[r])}`).join(", "));
  $("#segLegend").innerHTML = regions.map((r) =>
    `<div class="it"><i class="sw" style="background:${REGION_COLOR[r]}"></i>${REGION_NAME[r]}<b>${fmtShortStr(p.regions[r])}</b></div>`).join("");

  const pubNote = inp.publisher_group !== inp.publisher ? ` (as "Other")` : "";
  $("#inputSummary").innerHTML = [
    `${inp.year}`, PLATFORM_NAME[inp.platform] || inp.platform, inp.genre, `${inp.publisher}${pubNote}`,
  ].map((t) => `<span class="tagx">${esc(t)}</span>`).join("");

  const vals = state.ranked.map((k) => P[k].global);
  $("#rangeNote").innerHTML = `All models: <b>${fmtShortStr(Math.min(...vals))} – ${fmtShortStr(Math.max(...vals))}</b>`;
  $("#footNote").innerHTML = `Ranking = R² of the worldwide forecast on ${state.meta.metrics.dataset.n_test.toLocaleString("en-US")} held-out games (log scale). The models explain about a quarter of the variation in sales, so treat the numbers as estimates: marketing, reviews and franchise strength are not in the data.`;

  $("#results").classList.remove("hidden");
  renderModelChart();
}

/* ------------------------------------------------------------------ form */
function updatePublisherHint() {
  const p = $("#publisher").value.trim();
  $("#publisherHint").innerHTML = !p
    ? "Leave empty if unknown. The model then treats it as a smaller publisher."
    : state.meta.top_publishers.includes(p)
      ? `<b>${esc(p)}</b> is one of the 15 largest publishers. The models know it individually.`
      : `<b>${esc(p)}</b> is not in the top 15, so the models treat it as a smaller publisher ("Other").`;
}
function fill(ex) {
  $("#year").value = ex.year;
  $("#platform").value = ex.platform;
  $("#genre").value = ex.genre;
  $("#publisher").value = ex.publisher;
  updatePublisherHint();
}
async function submit(e) {
  if (e) e.preventDefault();
  const btn = $("#submit");
  const year = parseInt($("#year").value, 10);
  if (Number.isNaN(year)) { toast("Please enter a release year."); return; }
  btn.classList.add("loading");
  btn.disabled = true;
  try {
    state.last = await api("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ year, platform: $("#platform").value, genre: $("#genre").value,
        publisher: $("#publisher").value.trim() || "Other" }),
    });
    renderResults();
    if (innerWidth < 1000) $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) { toast(err.message); }
  btn.classList.remove("loading");
  btn.disabled = false;
}

async function boot() {
  try { state.meta = await api("/api/meta"); } catch (e) { toast(`Could not load the models: ${e.message}`); return; }
  const m = state.meta, R = m.metrics.models;
  // our models, most accurate first (test-set R² of the worldwide forecast, log scale)
  state.ranked = Object.keys(m.models).sort((a, b) => R[b].global_r2_log - R[a].global_r2_log);
  $$(".n-models").forEach((e) => (e.textContent = state.ranked.length));

  const yr = $("#year");
  yr.min = 1970; yr.max = 2035;
  yr.title = `The training data covers ${m.year_min}–${m.year_max}`;
  const known = new Set(m.platforms);
  $("#platform").innerHTML = Object.entries(PLATFORM_GROUPS).map(([grp, items]) =>
    `<optgroup label="${grp}">${Object.entries(items).filter(([code]) => known.has(code))
      .map(([code, name]) => `<option value="${code}">${esc(name)}</option>`).join("")}</optgroup>`).join("");
  $("#genre").innerHTML = m.genres.map((g) => `<option>${esc(g)}</option>`).join("");
  $("#publisherList").innerHTML = m.all_publishers.filter((p) => p !== "Unknown")
    .map((p) => `<option value="${esc(p)}"></option>`).join("");
  $("#examples").innerHTML = EXAMPLES.map((ex, i) =>
    `<button type="button" class="chip" data-i="${i}">${esc(PLATFORM_NAME[ex.platform])} · ${esc(ex.genre)} · ${ex.year}</button>`).join("");
  $$(".chip").forEach((c) => c.addEventListener("click", () => { fill(EXAMPLES[+c.dataset.i]); submit(); }));

  $("#publisher").addEventListener("input", updatePublisherHint);
  $("#form").addEventListener("submit", submit);
  fill({ year: 2015, platform: "PS4", genre: "Action", publisher: "Ubisoft" });
  if (location.hash === "#demo") submit(); // /product#demo opens with a forecast already shown
}

$("#themeToggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
});
let rt;
addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => state.last && renderModelChart(), 120); });
boot();
