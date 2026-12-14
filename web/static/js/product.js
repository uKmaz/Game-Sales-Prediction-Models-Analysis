"use strict";
/* ==========================================================================
   Game Sales Forecaster 2000: retro product page
   - Forecast-O-Matic: enter a game, every model forecasts it
   - Game Library: real games, generated box art, real sales vs forecasts
   ========================================================================== */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const REGION_COLOR = { NA: "#3399ff", EU: "#ff6633", JP: "#00cc99", Other: "#ffcc00" };
const REGION_NAME = { NA: "North America", EU: "Europe", JP: "Japan", Other: "Other regions" };
const PLATFORM_GROUPS = {
  PlayStation: { PS: "PlayStation", PS2: "PlayStation 2", PS3: "PlayStation 3", PS4: "PlayStation 4", PSP: "PSP", PSV: "PS Vita" },
  Nintendo: { NES: "NES", SNES: "SNES", N64: "Nintendo 64", GC: "GameCube", Wii: "Wii", WiiU: "Wii U", GB: "Game Boy", GBA: "Game Boy Advance", DS: "Nintendo DS", "3DS": "Nintendo 3DS" },
  Xbox: { XB: "Xbox", X360: "Xbox 360", XOne: "Xbox One" },
  Sega: { GEN: "Sega Genesis", SCD: "Sega CD", SAT: "Sega Saturn", DC: "Dreamcast", GG: "Game Gear" },
  "PC & other": { PC: "PC", "2600": "Atari 2600", "3DO": "3DO", NG: "Neo Geo", PCFX: "PC-FX", TG16: "TurboGrafx-16", WS: "WonderSwan" },
};
const PLATFORM_NAME = Object.assign({}, ...Object.values(PLATFORM_GROUPS));
// Real TEST-set games (never seen in training): clicking one shows its real sales next to the forecast.
// id = row Id in data/vgsales_processed.csv; the server only attaches the real result if the inputs match.
const EXAMPLES = [
  { id: 0, label: "Wii Sports", note: "the #1 best seller: a hit the models cannot see coming",
    title: "Wii Sports", year: 2006, platform: "Wii", genre: "Sports", publisher: "Nintendo" },
  { id: 487, label: "inFAMOUS", note: "a 2.9M seller from a big publisher",
    title: "inFAMOUS", year: 2009, platform: "PS3", genre: "Action", publisher: "Sony Computer Entertainment" },
  { id: 2616, label: "Dead Island: Riptide", note: "a smaller publisher, counted as \"Other\"",
    title: "Dead Island: Riptide", year: 2013, platform: "X360", genre: "Action", publisher: "Deep Silver" },
  { id: 6532, label: "Indiana Jones (PSP)", note: "a typical small seller",
    title: "Indiana Jones and the Staff of Kings", year: 2009, platform: "PSP", genre: "Action", publisher: "Activision" },
];
const MODEL_NAMES = {
  nn_tuned: "Neural Network (tuned)", nn_baseline: "Neural Network (baseline)",
  lr_multi: "Linear Regression (multivariate)", lr_single: "Linear Regression (per-region ×4)",
  rf: "Random Forest (default)", rf_tuned: "Random Forest (tuned)",
  dt: "Decision Tree (default)", dt_tuned: "Decision Tree (tuned)",
};
const MODEL_SHORT = {
  nn_tuned: "MLP tuned", nn_baseline: "MLP baseline", lr_multi: "LR multivariate", lr_single: "LR per-region",
  rf: "RF default", rf_tuned: "RF tuned", dt: "DT default", dt_tuned: "DT tuned",
};

const state = { meta: null, ranked: [], last: null, lib: new Map(), loadedId: null, facts: [], factI: 0 };

/* ------------------------------------------------------------------ format */
const fmtM = (v) => (v >= 1 ? `${v.toFixed(v >= 10 ? 1 : 2)}M` : `${Math.round(v * 1000)}K`);
const fmtCopies = (v) => `${Math.round(v * 1e6).toLocaleString("en-US")} copies`;
const fmtSigned = (v) => (v >= 0 ? "+" : "−") + fmtM(Math.abs(v));
const fmtInt = (n) => n.toLocaleString("en-US");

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
const setStatus = (s) => ($("#status").textContent = s);

/* ==================================================================
   Generated box art (no real covers: drawn from genre + platform)
   ================================================================== */
function hashStr(s) {                       // FNV-1a
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function rng(seed) {                        // mulberry32
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// 12x12 pixel icons: '#' outline, 'o' main, '+' light, '*' accent
const ICONS = {
  burst: ["#....##....#", ".#..#oo#..#.", "..##oooo##..", "..#oo**oo#..", ".#oo****oo#.", "#oo******oo#",
          "#oo******oo#", ".#oo****oo#.", "..#oo**oo#..", "..##oooo##..", ".#..#oo#..#.", "#....##....#"],
  mountain: ["......#.....", "......#**...", "......#***..", "......#.....", ".....#o#....", "....#ooo#...",
             "...#oo+oo#..", "..#oo+++oo#.", ".#oooo+oooo#", "#oooooooooo#", "#oooooooooo#", "############"],
  fist: ["............", "...##.##.##.", "..#oo#oo#oo#", ".##oo#oo#oo#", "#oo#oo#oo#o#", "#oo#oo#oo#o#",
         "#oooooooooo#", "#oo####oooo#", "#ooooooooo#.", ".#oooooooo#.", "..#oooooo#..", "...######..."],
  star: [".....##.....", "....#oo#....", "....#oo#....", "#####oo#####", "#oo+oooooooo", ".#oooooooo#.",
         "..#oooooo#..", "..#oooooo#..", ".#ooo##ooo#.", ".#oo#..#oo#.", "#oo#....#oo#", "###......###"],
  heart: ["............", ".###....###.", "#ooo#..#ooo#", "#o+oo##oooo#", "#o+oooooooo#", "#oooooooooo#",
          ".#oooooooo#.", "..#oooooo#..", "...#oooo#...", "....#oo#....", ".....##.....", "............"],
  blocks: ["###.###.###.", "#o#.#o#.#o#.", "###.###.###.", "....###.....", "....#o#.....", "....###.....",
           "###.........", "#*#.........", "###.###.###.", "#*#.#+#.#+#.", "###.###.###.", "............"],
  flag: ["#...........", "#++##++##++.", "#++##++##++.", "###++##++##.", "###++##++##.", "#++##++##++.",
         "#++##++##++.", "#...........", "#...........", "#...........", "#...........", "###........."],
  sword: ["..........##", ".........#+#", "........#+#.", ".......#+#..", "......#+#...", "..#..#+#....",
          "...##+#.....", "...#*#......", "..#*##......", ".#o#..#.....", "#o#.........", "##.........."],
  crosshair: [".....**.....", "...******...", "..*..**..*..", ".*...**...*.", ".*........*.", "****....****",
              "****....****", ".*........*.", ".*...**...*.", "..*..**..*..", "...******...", ".....**....."],
  house: [".....##.....", "....#**#....", "...#****#...", "..#******#..", ".#********#.", "############",
          ".#++++++++#.", ".#+##+##++#.", ".#+##+##++#.", ".#++++##++#.", ".#++++##++#.", ".##########."],
  ball: ["....####....", "..##++oo##..", ".#++oooooo#.", ".#+oo##ooo#.", "#oo######oo#", "#oo##oo##oo#",
         "#oo##oo##oo#", "#oo######oo#", ".#ooo##ooo#.", ".#oooooooo#.", "..##oooo##..", "....####...."],
  rook: [".##..##..##.", ".#o##oo##o#.", ".#oooooooo#.", "..#oooooo#..", "..#o+oooo#..", "..#o+oooo#..",
         "..#o+oooo#..", "..#o+oooo#..", ".#oooooooo#.", "#oooooooooo#", "############", "............"],
};

const GENRE_STYLE = {
  Action:         { bg: ["#ff6a1f", "#6e0505"], main: "#ffdd00", acc: "#ff2200", pat: "burst", icon: "burst" },
  Adventure:      { bg: ["#57c785", "#0b3d2c"], main: "#9ad18b", acc: "#ff3333", pat: "hills", icon: "mountain" },
  Fighting:       { bg: ["#e63946", "#2a020a"], main: "#f4c095", acc: "#ffcc00", pat: "burst", icon: "fist" },
  Misc:           { bg: ["#c04cfd", "#2a0d5e"], main: "#ffe14d", acc: "#ffffff", pat: "stars", icon: "star" },
  Platform:       { bg: ["#5ad1ff", "#1d3fa8"], main: "#ff4d6d", acc: "#ffffff", pat: "hills", icon: "heart" },
  Puzzle:         { bg: ["#ffd23f", "#d96a00"], main: "#3a86ff", acc: "#ff006e", pat: "checker", icon: "blocks" },
  Racing:         { bg: ["#c8c8c8", "#2a2a2a"], main: "#ffffff", acc: "#ff0000", pat: "stripes", icon: "flag" },
  "Role-Playing": { bg: ["#7a1f5c", "#12041d"], main: "#c0c0c0", acc: "#ffcc33", pat: "stars", icon: "sword" },
  Shooter:        { bg: ["#2d6a4f", "#020a05"], main: "#33ff66", acc: "#ff3333", pat: "rings", icon: "crosshair" },
  Simulation:     { bg: ["#8ecae6", "#1b6f8f"], main: "#ffb703", acc: "#fb5607", pat: "grid", icon: "house" },
  Sports:         { bg: ["#4cc400", "#004b23"], main: "#ffffff", acc: "#111111", pat: "field", icon: "ball" },
  Strategy:       { bg: ["#8a6f5c", "#21170f"], main: "#d4a373", acc: "#e63946", pat: "checker", icon: "rook" },
};
const FAMILY_STYLE = {
  PlayStation: { bg: "#101010", fg: "#ffffff", dots: ["#00a3e0", "#e4002b", "#f3b700", "#2fb34a"] },
  Nintendo: { bg: "#e60012", fg: "#ffffff", dots: ["#ffffff", "#ffffff"] },
  Xbox: { bg: "#107c10", fg: "#ffffff", dots: ["#9bf00b"] },
  Sega: { bg: "#1748c8", fg: "#ffffff", dots: ["#ffffff", "#7fb2ff"] },
  "PC & other": { bg: "#dcdcdc", fg: "#111111", dots: ["#555555"] },
};
const TITLE_COLORS = ["#ffffff", "#fff35c", "#7df9ff", "#ffb3f0", "#ffd37a"];
const platformFamily = (code) => Object.keys(PLATFORM_GROUPS).find((f) => code in PLATFORM_GROUPS[f]) || "PC & other";

function drawIcon(name, style, x0, y0, px) {
  const colors = { "#": "#111111", o: style.main, "+": "#ffffff", "*": style.acc };
  let s = "";
  ICONS[name].forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (colors[ch]) s += `<rect x="${x0 + x * px}" y="${y0 + y * px}" width="${px}" height="${px}" fill="${colors[ch]}"/>`;
    });
  });
  return s;
}

function drawPattern(kind, r) {
  const T = 16, B = 144;                    // art area: y 16..144
  let s = "";
  if (kind === "burst") {
    const n = 12 + Math.floor(r() * 6), cx = 60, cy = 108, R = 170, off = r() * Math.PI;
    for (let i = 0; i < n; i++) {
      const a0 = off + (i * 2 * Math.PI) / n, a1 = a0 + Math.PI / n;
      s += `<polygon points="${cx},${cy} ${cx + R * Math.cos(a0)},${cy + R * Math.sin(a0)} ${cx + R * Math.cos(a1)},${cy + R * Math.sin(a1)}" fill="#fff" opacity=".15"/>`;
    }
  } else if (kind === "hills") {
    s += `<circle cx="${20 + r() * 80}" cy="${48 + r() * 14}" r="13" fill="#fff" opacity=".28"/>`;
    const h1 = 92 + r() * 14, h2 = 108 + r() * 10;
    s += `<path d="M0,118 Q30,${h1} 60,112 T120,104 V${B} H0Z" fill="#000" opacity=".2"/>`;
    s += `<path d="M0,132 Q40,${h2} 80,128 T120,122 V${B} H0Z" fill="#000" opacity=".32"/>`;
  } else if (kind === "stars") {
    for (let i = 0; i < 34; i++) {
      const z = r() < 0.2 ? 2 : 1;
      s += `<rect x="${(r() * 120).toFixed(1)}" y="${(T + r() * 128).toFixed(1)}" width="${z}" height="${z}" fill="#fff" opacity="${(0.35 + r() * 0.65).toFixed(2)}"/>`;
    }
    s += `<circle cx="${18 + r() * 84}" cy="${30 + r() * 20}" r="9" fill="#fff" opacity=".22"/>`;
  } else if (kind === "checker") {
    const z = 12, ox = -Math.floor(r() * z), oy = T - Math.floor(r() * z);
    for (let y = oy, j = 0; y < B; y += z, j++) {
      for (let x = ox, i = 0; x < 120; x += z, i++) {
        if ((i + j) % 2) s += `<rect x="${x}" y="${y}" width="${z}" height="${z}" fill="#000" opacity=".14"/>`;
      }
    }
  } else if (kind === "stripes") {
    for (let i = 0; i < 16; i++) {
      s += `<rect x="${(r() * 100 - 40).toFixed(1)}" y="${(T + r() * 120).toFixed(1)}" width="${(30 + r() * 90).toFixed(1)}" height="${1 + Math.floor(r() * 3)}" fill="#fff" opacity=".3"/>`;
    }
    for (let x = 0, i = 0; x < 120; x += 4, i++) {
      s += `<rect x="${x}" y="${B - 8}" width="4" height="4" fill="${i % 2 ? "#000" : "#fff"}"/><rect x="${x}" y="${B - 4}" width="4" height="4" fill="${i % 2 ? "#fff" : "#000"}"/>`;
    }
  } else if (kind === "rings") {
    for (let k = 1; k <= 6; k++) s += `<circle cx="60" cy="108" r="${k * 12}" fill="none" stroke="#9f9" stroke-width="1" opacity=".22"/>`;
    s += `<line x1="0" y1="108" x2="120" y2="108" stroke="#9f9" opacity=".22"/><line x1="60" y1="${T}" x2="60" y2="${B}" stroke="#9f9" opacity=".22"/>`;
    for (let i = 0; i < 5; i++) s += `<rect x="${(r() * 116).toFixed(1)}" y="${(T + 4 + r() * 60).toFixed(1)}" width="2" height="2" fill="#f55" opacity=".8"/>`;
  } else if (kind === "grid") {
    for (let x = 5; x < 120; x += 10) s += `<line x1="${x}" y1="${T}" x2="${x}" y2="${B}" stroke="#fff" stroke-width=".6" opacity=".25"/>`;
    for (let y = T + 5; y < B; y += 10) s += `<line x1="0" y1="${y}" x2="120" y2="${y}" stroke="#fff" stroke-width=".6" opacity=".25"/>`;
  } else if (kind === "field") {
    for (let y = T, j = 0; y < B; y += 14, j++) if (j % 2) s += `<rect x="0" y="${y}" width="120" height="14" fill="#fff" opacity=".08"/>`;
    s += `<line x1="0" y1="106" x2="120" y2="106" stroke="#fff" stroke-width="1.2" opacity=".4"/>`;
    s += `<circle cx="60" cy="106" r="20" fill="none" stroke="#fff" stroke-width="1.2" opacity=".4"/>`;
  }
  return s;
}

function wrapTitle(name) {
  const layouts = [[15, 4], [12, 4], [9.5, 5]];          // [font size, max lines]
  for (const [size, maxLines] of layouts) {
    const maxChars = Math.floor(108 / (size * 0.66));
    const lines = [];
    let cur = "";
    for (let w of name.split(/\s+/)) {
      while (w.length > maxChars) {                        // very long word: hard break
        if (cur) { lines.push(cur); cur = ""; }
        lines.push(w.slice(0, maxChars - 1) + "-");
        w = w.slice(maxChars - 1);
      }
      if (!cur) cur = w;
      else if ((cur + " " + w).length <= maxChars) cur += " " + w;
      else { lines.push(cur); cur = w; }
    }
    if (cur) lines.push(cur);
    if (lines.length <= maxLines || size === 9.5) {
      const out = lines.slice(0, maxLines);
      if (lines.length > maxLines) out[maxLines - 1] = out[maxLines - 1].replace(/.?.?$/, "…");
      return { size, lines: out, maxChars };
    }
  }
  return null;
}

function starburst(cx, cy, ro, ri, n) {
  const pts = [];
  for (let i = 0; i < n * 2; i++) {
    const a = (i * Math.PI) / n - Math.PI / 2, rad = i % 2 ? ri : ro;
    pts.push(`${(cx + rad * Math.cos(a)).toFixed(1)},${(cy + rad * Math.sin(a)).toFixed(1)}`);
  }
  return pts.join(" ");
}

let posterUid = 0;
/** g: {name, platform, genre, publisher, year, sticker:[lines]} -> SVG string (viewBox 120x168) */
function poster(g) {
  const uid = `p${++posterUid}`;
  const style = GENRE_STYLE[g.genre] || GENRE_STYLE.Misc;
  const fam = FAMILY_STYLE[platformFamily(g.platform)];
  const h = hashStr(`${g.name}|${g.platform}`), r = rng(h);
  const hue = ((h % 9) - 4) * 9;                            // small per-game colour shift
  const titleColor = TITLE_COLORS[h % TITLE_COLORS.length];
  const t = wrapTitle(g.name || "Untitled Game");

  let s = `<svg class="poster" viewBox="0 0 120 168" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Box art: ${esc(g.name)}">`;
  s += `<defs><linearGradient id="${uid}g" x1="0" y1="0" x2="0.3" y2="1"><stop offset="0" stop-color="${style.bg[0]}"/><stop offset="1" stop-color="${style.bg[1]}"/></linearGradient>`;
  s += `<clipPath id="${uid}c"><rect x="0" y="16" width="120" height="128"/></clipPath></defs>`;
  s += `<rect width="120" height="168" fill="#000"/>`;
  s += `<g clip-path="url(#${uid}c)" style="filter:hue-rotate(${hue}deg)"><rect x="0" y="16" width="120" height="128" fill="url(#${uid}g)"/>${drawPattern(style.pat, r)}</g>`;
  s += `<g shape-rendering="crispEdges">${drawIcon(style.icon, style, 36, 82, 4)}</g>`;

  // title
  const lh = t.size * 1.12, y0 = 22 + t.size;
  s += `<g font-family="Impact, 'Arial Black', sans-serif" font-weight="900" font-size="${t.size}" fill="${titleColor}" stroke="#000" stroke-width="${t.size > 10 ? 3 : 2.4}" stroke-linejoin="round" paint-order="stroke" text-anchor="middle">`;
  t.lines.forEach((line, i) => {
    const est = line.length * t.size * 0.62;
    const fit = est > 108 ? ` textLength="108" lengthAdjust="spacingAndGlyphs"` : "";
    s += `<text x="60" y="${(y0 + i * lh).toFixed(1)}"${fit}>${esc(line.toUpperCase())}</text>`;
  });
  s += `</g>`;

  // platform band (top)
  s += `<rect width="120" height="16" fill="${fam.bg}"/><rect y="15" width="120" height="1" fill="#000" opacity=".5"/>`;
  s += `<text x="5" y="11.5" font-family="Verdana, sans-serif" font-weight="bold" font-size="7.5" fill="${fam.fg}" letter-spacing=".4">${esc((PLATFORM_NAME[g.platform] || g.platform).toUpperCase())}</text>`;
  fam.dots.forEach((c, i) => (s += `<rect x="${110 - i * 6}" y="5" width="4" height="4" fill="${c}"/>`));

  // bottom band: publisher + year
  const pub = (g.publisher || "").length > 18 ? g.publisher.slice(0, 17) + "…" : g.publisher || "";
  s += `<rect y="144" width="120" height="24" fill="#111"/><rect y="144" width="120" height="2" fill="${style.acc}"/>`;
  s += `<text x="5" y="159" font-family="Verdana, sans-serif" font-size="6.5" fill="#ddd">${esc(pub.toUpperCase())}</text>`;
  s += `<text x="115" y="159" font-family="'Courier New', monospace" font-weight="bold" font-size="8" fill="#ffcc00" text-anchor="end">${esc(g.year)}</text>`;

  // sticker
  if (g.sticker) {
    s += `<g transform="rotate(-12 101 126)"><polygon points="${starburst(101, 126, 17, 13, 14)}" fill="#ffee00" stroke="#c00" stroke-width="1"/>`;
    const ls = g.sticker, fs = ls.length > 1 ? 5.6 : 7.5;
    ls.forEach((l, i) => (s += `<text x="101" y="${(126 + fs / 2.8 + (i - (ls.length - 1) / 2) * (fs + 0.8)).toFixed(1)}" font-family="'Arial Black', Impact, sans-serif" font-weight="900" font-size="${fs}" fill="#d00000" text-anchor="middle">${esc(l)}</text>`));
    s += `</g>`;
  }
  // spine shadow + gloss + frame
  s += `<rect x="0" y="16" width="3" height="128" fill="#000" opacity=".25"/>`;
  s += `<polygon points="0,16 70,16 0,96" fill="#fff" opacity=".09"/>`;
  s += `<rect x=".5" y=".5" width="119" height="167" fill="none" stroke="#000"/></svg>`;
  return s;
}

function gameSticker(g) {
  if (g.rank <= 10) return ["TOP", "10!"];
  if (g.actual.global >= 1) return ["MILLION", "SELLER"];
  return null;
}
function coverHtml(g) {
  if (g.poster) return `<img class="cover" src="${esc(g.poster)}" alt="Cover of ${esc(g.name)}" loading="lazy">`;
  return poster({ name: g.name, platform: g.platform, genre: g.genre, publisher: g.publisher, year: g.year, sticker: gameSticker(g) });
}

/* ==================================================================
   Model bars (shared by the forecaster and the game data sheet)
   ================================================================== */
function renderBars(el, preds, actual) {
  const R = state.meta.metrics.models;
  const vals = state.ranked.map((k) => preds[k].global);
  const top = Math.max(...vals, 0.001) * 1.12;
  const offChart = actual != null && actual > top;
  const dom = actual != null && !offChart ? Math.max(top, actual * 1.05) : top;
  const pct = (v) => `${Math.min(100, (v / dom) * 100).toFixed(2)}%`;
  const marker = actual != null && !offChart ? `<span class="marker" style="left:${pct(actual)}" title="Real: ${fmtM(actual)}"></span>` : "";

  let s = "";
  if (actual != null) {
    s += `<tr class="actual"><td class="rk">&#9733;</td><td class="nm">REAL SALES<small>what really happened</small></td>`
      + `<td><div class="track"><div class="bar${offChart ? " over" : ""}" style="width:${offChart ? "100%" : pct(actual)}"></div></div></td>`
      + `<td class="val">${fmtM(actual)}${offChart ? " &raquo;" : ""}</td></tr>`;
  }
  state.ranked.forEach((k, i) => {
    const p = preds[k];
    const tip = state.meta.regions.map((rg) => `${rg} ${fmtM(p.regions[rg])}`).join(" | ");
    s += `<tr class="${i === 0 ? "first" : ""}" title="${esc(MODEL_NAMES[k])}: ${tip}">`
      + `<td class="rk">#${i + 1}</td><td class="nm">${esc(MODEL_NAMES[k])}<small>test R² ${R[k].global_r2_log.toFixed(3)}</small></td>`
      + `<td><div class="track"><div class="bar" style="width:${pct(p.global)};animation-delay:${i * 70}ms"></div>${marker}</div></td>`
      + `<td class="val">${fmtM(p.global)}</td></tr>`;
  });
  el.innerHTML = s;
  return offChart;
}

/* ==================================================================
   Forecast-O-Matic
   ================================================================== */
function renderResults() {
  const res = state.last, P = res.predictions, inp = res.input, game = res.game;
  const regions = state.meta.regions, best = state.ranked[0], p = P[best];
  const R = state.meta.metrics.models;

  const title = $("#title").value.trim() || (game ? game.name : "Untitled Game");
  $("#myPoster").innerHTML = game && game.poster
    ? coverHtml(game)
    : poster({ name: title, platform: inp.platform, genre: inp.genre, publisher: inp.publisher, year: inp.year,
      sticker: game ? gameSticker(game) : ["NEW!"] });

  $("#lcd").textContent = fmtM(p.global);
  $("#lcdSub").textContent = `= ${fmtCopies(p.global)} · by ${MODEL_SHORT[best]}`;

  const rb = $("#realBox");
  if (game) {
    const ratio = p.global > 0 ? game.actual.global / p.global : Infinity;
    const how = ratio >= 1.25 ? `sold <b>${ratio.toFixed(1)}×</b> more than forecast`
      : ratio <= 0.8 ? `sold only <b>${(ratio * 100).toFixed(0)}%</b> of the forecast` : "was forecast almost exactly";
    rb.innerHTML = `REAL RESULT for <i>${esc(game.name)}</i>: <b>${fmtM(game.actual.global)}</b> (${fmtCopies(game.actual.global)}). The real game ${how}.`;
    rb.classList.remove("hidden");
  } else rb.classList.add("hidden");

  const total = regions.reduce((a, r) => a + p.regions[r], 0) || 1;
  $("#regionTable").innerHTML =
    `<tr><th>Region</th><th class="num">Forecast</th><th>Share</th>${game ? `<th class="num">Real</th>` : ""}</tr>` +
    regions.map((r) => {
      const sh = p.regions[r] / total;
      return `<tr><td><span class="sq" style="background:${REGION_COLOR[r]}"></span>${REGION_NAME[r]}</td>`
        + `<td class="num">${fmtM(p.regions[r])}</td>`
        + `<td><span class="share" style="width:${Math.max(sh * 120, 1).toFixed(0)}px;background:${REGION_COLOR[r]}"></span> ${Math.round(sh * 100)}%</td>`
        + (game ? `<td class="num">${fmtM(game.actual.regions[r])}</td>` : "") + `</tr>`;
    }).join("");

  const pubNote = inp.publisher_group !== inp.publisher ? ` (counted as "Other": not a top-15 publisher)` : "";
  $("#byLine").innerHTML = `Input: ${inp.year} · ${esc(PLATFORM_NAME[inp.platform] || inp.platform)} · ${esc(inp.genre)} · ${esc(inp.publisher)}${esc(pubNote)}.<br>`
    + `Big number = our most accurate model, <b>${esc(MODEL_NAMES[best])}</b> (test R² ${R[best].global_r2_log.toFixed(3)}).`;

  const off = renderBars($("#modelBars"), P, game ? game.actual.global : null);
  const vals = state.ranked.map((k) => P[k].global);
  $("#barsNote").innerHTML = `All models together: <b>${fmtM(Math.min(...vals))} – ${fmtM(Math.max(...vals))}</b>. Hover a row for the regions.`
    + (off ? ` The real sales are <b>off the chart</b>: a hit like this is far above what four facts can explain.` : "")
    + ` Forecasts are estimates: marketing, reviews and franchise fame are not in the data.`;
  $("#results").classList.remove("hidden");
}

function updatePublisherHint() {
  const p = $("#publisher").value.trim();
  $("#publisherHint").innerHTML = !p
    ? "Leave empty if unknown: the models then treat it as a smaller publisher."
    : state.meta.top_publishers.includes(p)
      ? `<b>${esc(p)}</b> is one of the 15 biggest publishers. The models know it by name.`
      : `<b>${esc(p)}</b> is not in the top 15, so the models treat it as a smaller publisher ("Other").`;
}
function fill(ex, loadedId = null) {
  $("#title").value = ex.title || "";
  $("#year").value = ex.year;
  $("#platform").value = ex.platform;
  $("#genre").value = ex.genre;
  $("#publisher").value = ex.publisher;
  state.loadedId = loadedId;
  updatePublisherHint();
}
async function submit(e) {
  if (e) e.preventDefault();
  const btn = $("#submit");
  const year = parseInt($("#year").value, 10);
  if (Number.isNaN(year)) { toast("Please enter a release year."); return; }
  btn.disabled = true;
  setStatus("Predicting… please wait");
  const t0 = performance.now();
  try {
    const body = { year, platform: $("#platform").value, genre: $("#genre").value, publisher: $("#publisher").value.trim() || "Other" };
    if (state.loadedId != null) body.game_id = state.loadedId;   // server only attaches it if the inputs still match
    state.last = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (state.last.game && state.lib.has(state.last.game.id)) state.last.game.poster = state.lib.get(state.last.game.id).poster;
    renderResults();
    setStatus(`Done. ${state.ranked.length} models answered in ${Math.round(performance.now() - t0)} ms.`);
  } catch (err) { toast(err.message); setStatus("Error."); }
  btn.disabled = false;
}

/* ==================================================================
   Game Library
   ================================================================== */
async function loadLibrary(mode, q = "") {
  const shelf = $("#shelf");
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  shelf.innerHTML = `<div class="empty">Loading… <span class="blink">&#9608;</span></div>`;
  let data;
  try {
    const qs = mode === "search" ? `mode=search&n=24&q=${encodeURIComponent(q)}` : `mode=${mode}&n=24`;
    data = await api(`/api/library?${qs}`);
  } catch (e) { shelf.innerHTML = `<div class="empty">Error: ${esc(e.message)}</div>`; return []; }
  const games = data.games;
  games.forEach((g) => state.lib.set(g.id, g));
  const nTest = games.filter((g) => g.split === "test").length;
  const note = {
    top: `The <b>${games.length}</b> best-selling games in the dataset. <b>${nTest}</b> of them are TEST games the models never saw; the rest were used for training.`,
    random: `<b>${games.length}</b> random games from the <b>test set</b>: the models never saw them, so this is a fair check. Press the button again for new ones.`,
    search: `<b>${games.length}</b> result${games.length === 1 ? "" : "s"} for "<b>${esc(q)}</b>" (best sellers first, max 24).`,
  }[mode];
  $("#libNote").innerHTML = note;

  if (!games.length) { shelf.innerHTML = `<div class="empty">No games found. Try another name!</div>`; return games; }
  const best = state.ranked[0];
  shelf.innerHTML = games.map((g) => `
    <button type="button" class="game" data-id="${g.id}" title="Open the data sheet of ${esc(g.name)}">
      ${coverHtml(g)}
      <span class="stamp ${g.split}">${g.split.toUpperCase()}</span>
      <div class="g-title">${esc(g.name)}</div>
      <div class="g-sub">${esc(g.platform)} · ${g.year} · Rank #${fmtInt(g.rank)}</div>
      <table class="g-nums">
        <tr class="real"><td>REAL</td><td>${fmtM(g.actual.global)}</td></tr>
        <tr class="pred"><td>FORECAST</td><td>${fmtM(g.predictions[best].global)}</td></tr>
      </table>
    </button>`).join("");
  $$(".game", shelf).forEach((b) => b.addEventListener("click", () => openDetail(+b.dataset.id)));
  return games;
}

function openDetail(id) {
  const g = state.lib.get(id), P = g.predictions, regions = state.meta.regions, R = state.meta.metrics.models;
  const dlg = $("#detail");
  $("#dlgTitle").textContent = `${g.name} - Properties`;

  const errs = state.ranked.map((k) => [k, Math.abs(P[k].global - g.actual.global)]);
  const minErr = Math.min(...errs.map((e) => e[1]));
  const closest = errs.filter((e) => e[1] - minErr < 1e-9).map((e) => e[0]);
  const bestPerRegion = Object.fromEntries(regions.map((r) => {
    const m = Math.min(...state.ranked.map((k) => Math.abs(P[k].regions[r] - g.actual.regions[r])));
    return [r, m];
  }));
  const pubNote = g.publisher_group !== g.publisher ? ` <span class="opt">(counted as "Other")</span>` : "";
  const splitTxt = g.split === "test" ? "hidden during training: a fair check" : "used for training: the models have seen it";

  const rows = state.ranked.map((k) => {
    const p = P[k], d = p.global - g.actual.global;
    return `<tr><td>${esc(MODEL_NAMES[k])}${closest.includes(k) ? " &#9733;" : ""}</td>`
      + regions.map((r) => `<td class="num ${Math.abs(p.regions[r] - g.actual.regions[r]) - bestPerRegion[r] < 1e-9 ? "best" : ""}">${fmtM(p.regions[r])}</td>`).join("")
      + `<td class="num ${closest.includes(k) ? "best" : ""}">${fmtM(p.global)}</td>`
      + `<td class="num ${d < 0 ? "neg" : "pos"}">${fmtSigned(d)}</td></tr>`;
  }).join("");

  $("#dlgBody").innerHTML = `
    <div class="d-top">
      <div>${coverHtml(g)}</div>
      <div>
        <table class="tbl95 d-sheet">
          <tr><th>Name</th><td><b>${esc(g.name)}</b></td></tr>
          <tr><th>Sales rank</th><td>#${fmtInt(g.rank)} of ${fmtInt(state.meta.metrics.dataset.n_games)}</td></tr>
          <tr><th>Platform</th><td>${esc(PLATFORM_NAME[g.platform] || g.platform)} (${esc(g.platform)})</td></tr>
          <tr><th>Year</th><td>${g.year}</td></tr>
          <tr><th>Genre</th><td>${esc(g.genre)}</td></tr>
          <tr><th>Publisher</th><td>${esc(g.publisher)}${pubNote}</td></tr>
          <tr><th>Data set</th><td><span class="stamp-inline ${g.split}">${g.split.toUpperCase()}</span> ${splitTxt}</td></tr>
          <tr><th>Real sales</th><td><b>${fmtM(g.actual.global)}</b> = ${fmtCopies(g.actual.global)}</td></tr>
        </table>
        <div class="d-verdict">&#9733; Closest model: <b>${closest.map((k) => esc(MODEL_NAMES[k])).join(" = ")}</b>
          with ${fmtM(P[closest[0]].global)} (real: ${fmtM(g.actual.global)}).</div>
      </div>
    </div>
    <fieldset class="group" style="margin-top:12px">
      <legend>Worldwide: real sales vs every model</legend>
      <table class="bars" id="dlgBars"></table>
      <p class="small" id="dlgBarsNote"></p>
    </fieldset>
    <table class="tbl95 d-table">
      <caption>Sales by region (millions of copies) &middot; yellow = closest to the real value</caption>
      <tr><th>Model</th>${regions.map((r) => `<th class="num"><span class="sq" style="background:${REGION_COLOR[r]}"></span>${r}</th>`).join("")}<th class="num">World</th><th class="num">Off by</th></tr>
      <tr class="actual"><td>REAL SALES</td>${regions.map((r) => `<td class="num">${fmtM(g.actual.regions[r])}</td>`).join("")}<td class="num">${fmtM(g.actual.global)}</td><td class="num">&ndash;</td></tr>
      ${rows}
    </table>
    <div class="d-actions">
      <button type="button" class="btn95" id="dlgLoad">&#9654; Load into Forecast-O-Matic</button>
      <button type="button" class="btn95" id="dlgOk">Close</button>
    </div>`;
  const off = renderBars($("#dlgBars"), P, g.actual.global);
  $("#dlgBarsNote").innerHTML = off
    ? `The real sales (${fmtM(g.actual.global)}) are <b>off the chart</b>: the bars are scaled to the forecasts. Four facts cannot explain a hit this big.`
    : `The red dashed line marks the real sales. Models are ranked by their overall test accuracy (R²), not by this one game.`;
  $("#dlgOk").addEventListener("click", () => dlg.close());
  $("#dlgLoad").addEventListener("click", () => {
    dlg.close();
    fill({ title: g.name, year: g.year, platform: g.platform, genre: g.genre, publisher: g.publisher }, g.id);
    $("#forecast").scrollIntoView({ behavior: "smooth" });
    submit();
  });
  if (!dlg.open) dlg.showModal();
  dlg.scrollTop = 0;
}

/* ==================================================================
   Sidebar: counter, model ranking, facts
   ================================================================== */
function runOdometer(n) {
  const el = $("#odometer"), digits = 6, t0 = performance.now(), dur = 1400;
  const draw = (v) => (el.innerHTML = String(Math.round(v)).padStart(digits, "0").split("").map((d) => `<span>${d}</span>`).join(""));
  const step = (t) => {
    const k = Math.min(1, (t - t0) / dur);
    draw(n * (1 - (1 - k) ** 3));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function buildFacts(topGames) {
  const m = state.meta, d = m.metrics.dataset, R = m.metrics.models, best = state.ranked[0];
  const bestRegion = Object.entries(R[best].region_r2_log).sort((a, b) => b[1] - a[1])[0];
  const facts = [
    `The data has <b>${fmtInt(d.n_games)}</b> games on <b>${d.n_platforms}</b> platforms in <b>${d.n_genres}</b> genres from <b>${d.n_publishers}</b> publishers.`,
    `Our most accurate model is the <b>${esc(MODEL_NAMES[best])}</b>. It explains about <b>${Math.round(R[best].global_r2_log * 100)}%</b> of the variation in worldwide sales (log scale).`,
    `The region the ${esc(MODEL_SHORT[best])} predicts best is <b>${REGION_NAME[bestRegion[0]]}</b> (R² ${bestRegion[1].toFixed(2)}).`,
    `One multivariate Linear Regression and four per-region Linear Regressions give <b>exactly the same</b> forecasts.`,
  ];
  if (topGames.length) {
    const g = topGames[0];
    facts.unshift(`The best-selling game in the database is <b>${esc(g.name)}</b> (${esc(PLATFORM_NAME[g.platform] || g.platform)}, ${g.year}) with <b>${fmtM(g.actual.global)}</b> copies.`);
    facts.push(`For <b>${esc(g.name)}</b> our best model forecasts only <b>${fmtM(g.predictions[best].global)}</b>. Hits are made by things that are not in the data!`);
  }
  state.facts = facts;
  state.factI = 0;
  $("#fact").innerHTML = facts[0];
}

async function boot() {
  try { state.meta = await api("/api/meta"); } catch (e) { toast(`Could not load the models: ${e.message}`); setStatus("Error: models not loaded."); return; }
  const m = state.meta, R = m.metrics.models, d = m.metrics.dataset;
  state.ranked = Object.keys(m.models).sort((a, b) => R[b].global_r2_log - R[a].global_r2_log);
  $$(".n-models").forEach((e) => (e.textContent = state.ranked.length));
  $("#nTrain").textContent = fmtInt(d.n_train);
  $("#nTest").textContent = fmtInt(d.n_test);
  $("#faqR2").innerHTML = `R² &asymp; ${R[state.ranked[0]].global_r2_log.toFixed(2)}`;
  runOdometer(d.n_games);
  $("#topModels").innerHTML = state.ranked.map((k) =>
    `<li><b>${esc(MODEL_SHORT[k])}</b> <span class="r2">${R[k].global_r2_log.toFixed(3)}</span></li>`).join("");

  const yr = $("#year");
  yr.min = 1970; yr.max = 2035;
  yr.title = `The training data covers ${m.year_min}–${m.year_max}`;
  const known = new Set(m.platforms);
  $("#platform").innerHTML = Object.entries(PLATFORM_GROUPS).map(([grp, items]) =>
    `<optgroup label="${grp}">${Object.entries(items).filter(([code]) => known.has(code))
      .map(([code, name]) => `<option value="${code}">${esc(name)}</option>`).join("")}</optgroup>`).join("");
  $("#genre").innerHTML = m.genres.map((g) => `<option>${esc(g)}</option>`).join("");
  $("#publisherList").innerHTML = m.all_publishers.filter((p) => p !== "Unknown").map((p) => `<option value="${esc(p)}"></option>`).join("");
  $("#examples").innerHTML = EXAMPLES.map((ex, i) =>
    `<button type="button" class="btn95 chip95" data-i="${i}" title="${esc(`${ex.title} (${ex.platform}, ${ex.year}): ${ex.note}`)}">${esc(ex.label)}</button>`).join(" ");
  $$("#examples .btn95").forEach((c) => c.addEventListener("click", () => {
    const ex = EXAMPLES[+c.dataset.i];
    fill(ex, ex.id);
    submit();
  }));

  $("#publisher").addEventListener("input", updatePublisherHint);
  $("#form").addEventListener("submit", submit);
  fill({ title: "", year: 2015, platform: "PS4", genre: "Action", publisher: "Ubisoft" });

  $$(".tab").forEach((b) => b.addEventListener("click", () => loadLibrary(b.dataset.mode)));
  $("#libSearch").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("#libQuery").value.trim();
    if (q) loadLibrary("search", q); else toast("Type a game name first.");
  });
  $("#nextFact").addEventListener("click", () => {
    state.factI = (state.factI + 1) % state.facts.length;
    $("#fact").innerHTML = state.facts[state.factI];
  });
  const dlg = $("#detail");
  $("#dlgClose").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });   // click on the backdrop

  if (location.hash === "#demo") submit();          // /product#demo opens with a forecast already shown
  const top = await loadLibrary("top");
  buildFacts(top);
  if (location.hash === "#detail" && top.length) openDetail(top[0].id);
}

boot();
