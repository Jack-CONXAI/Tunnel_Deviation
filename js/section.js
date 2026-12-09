// 2D cross-section and longitudinal profile charts (canvas).
import { divColor, css } from './tunnel.js';

const INK = '#37474f', MUTED = '#90a4ae', LINE = '#e0e0e0';
const median = (a) => { if (!a.length) return NaN; const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };

function setup(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = '11px Roboto, Arial, sans-serif';
  return { g, w, h };
}

/** Deviation statistics of a section from its points (block faces only for measured). */
export function sectionStats(geom, pts) {
  const face = pts.filter((p) => p.cls === 1);
  const lining = pts.filter((p) => p.cls > 0);
  const pick = (arr, s0, hw, key) => median(arr.filter((p) => Math.abs(p.s - s0) < hw).map((p) => p[key]));
  const st = {};
  for (const key of ['d', 'synth']) {
    const arr = key === 'd' ? face : lining;
    const k = key === 'd' ? '' : 'T';
    st[`crown${k}`] = pick(arr, geom.sCrown, 0.1, key);
    st[`springL${k}`] = pick(arr, geom.sA0 + 0.08, 0.08, key);
    st[`springR${k}`] = pick(arr, geom.sA1 - 0.08, 0.08, key);
    st[`wallL${k}`] = pick(arr, 1.0, 0.12, key);
    st[`wallR${k}`] = pick(arr, geom.S - 1.0, 0.12, key);
    st[`span${k}`] = st[`springL${k}`] + st[`springR${k}`];
  }
  const ds = face.map((p) => p.d);
  st.maxOut = ds.length ? Math.max(...ds) : NaN;
  st.maxIn = ds.length ? Math.min(...ds) : NaN;
  st.n = pts.length; st.nLining = lining.length;
  return st;
}

/** Binned deviation around the perimeter: [{s, d}] (median of face points per bin). */
function binned(geom, pts, key, bin = 0.06) {
  const nb = Math.ceil(geom.S / bin), buckets = Array.from({ length: nb }, () => []);
  for (const p of pts) {
    if (key === 'd' ? p.cls !== 1 : p.cls === 0) continue;
    buckets[Math.min(nb - 1, Math.floor(p.s / bin))].push(p[key]);
  }
  const out = [];
  buckets.forEach((b, i) => { if (b.length) out.push({ s: (i + 0.5) * bin, d: median(b) }); });
  return out;
}

/**
 * Cross-section at one chainage.
 * opts: {ch, exag, colorBy: 'dev'|'synth', scale, highlight, showTruth, showPoints}
 */
export function drawSection(canvas, geom, pts, opts) {
  const { g, w, h } = setup(canvas);
  const { exag = 20, scale = 50, colorBy = 'dev', highlight = true, showTruth = true, showPoints = true } = opts;
  const pad = 26;
  const X0 = -geom.hw - 1.5, X1 = geom.hw + 1.5, Z0 = -0.35, Z1 = geom.H + geom.R + 0.55;
  const k = Math.min((w - 2 * pad) / (X1 - X0), (h - 2 * pad) / (Z1 - Z0));
  const ox = w / 2, oz = h - pad - (-Z0) * k - Math.max(0, (h - 2 * pad - (Z1 - Z0) * k) / 2);
  const P = (x, z) => [ox + x * k, oz - z * k];
  const exPt = (s, dmm) => { const p = geom.profile(s, (dmm / 1000) * exag); return P(p.x, p.z); };

  // grid
  g.strokeStyle = '#f1f3f4'; g.lineWidth = 1;
  for (let x = Math.ceil(X0); x <= X1; x++) { const [a] = P(x, 0); g.beginPath(); g.moveTo(a, pad / 2); g.lineTo(a, h - pad / 2); g.stroke(); }
  for (let z = 0; z <= Z1; z++) { const [, b] = P(0, z); g.beginPath(); g.moveTo(pad / 2, b); g.lineTo(w - pad / 2, b); g.stroke(); }
  g.fillStyle = MUTED;
  for (let z = 0; z <= Z1; z++) { const [, b] = P(0, z); g.fillText(`${z} m`, 4, b - 3); }

  // ideal profile + road
  g.strokeStyle = INK; g.lineWidth = 1.6; g.setLineDash([]);
  g.beginPath();
  for (let i = 0; i <= 200; i++) { const p = geom.profile((i / 200) * geom.S); const [a, b] = P(p.x, p.z); i ? g.lineTo(a, b) : g.moveTo(a, b); }
  g.stroke();
  g.strokeStyle = MUTED; g.lineWidth = 1;
  { const [a, b] = P(-geom.hw, 0), [c] = P(geom.hw, 0); g.beginPath(); g.moveTo(a, b); g.lineTo(c, b); g.stroke(); }

  const meas = binned(geom, pts, 'd');
  const truth = binned(geom, pts, 'synth');
  // highlight: fill between ideal and exaggerated measured shape
  if (highlight && meas.length > 2) {
    for (let i = 0; i < meas.length - 1; i++) {
      const a = meas[i], b = meas[i + 1];
      if (b.s - a.s > 0.2) continue;
      const dm = (a.d + b.d) / 2;
      if (Math.abs(dm) < 2) continue;
      const c = divColor(dm, scale);
      g.fillStyle = css(c).replace('rgb', 'rgba').replace(')', ',0.55)');
      g.beginPath();
      const p1 = geom.profile(a.s), p2 = geom.profile(b.s);
      g.moveTo(...P(p1.x, p1.z)); g.lineTo(...P(p2.x, p2.z)); g.lineTo(...exPt(b.s, b.d)); g.lineTo(...exPt(a.s, a.d));
      g.closePath(); g.fill();
    }
  }
  // points
  if (showPoints) {
    for (const p of pts) {
      if (p.cls === 0) { g.fillStyle = '#b0bec5'; const [a, b] = P(p.xl, p.z); g.fillRect(a - 1, b - 1, 2, 2); continue; }
      const v = colorBy === 'synth' ? p.synth : p.dev;
      g.fillStyle = p.cls === 2 && colorBy === 'dev' ? '#cfd8dc' : css(divColor(v, scale));
      const [a, b] = exag === 1 ? P(p.xl, p.z) : exPt(p.s, p.d);
      g.fillRect(a - 1.4, b - 1.4, 2.8, 2.8);
    }
  }
  const line = (arr, color, dash, width) => {
    g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash);
    g.beginPath();
    let prev = null;
    for (const q of arr) { const [a, b] = exPt(q.s, q.d); if (prev && q.s - prev.s < 0.2) g.lineTo(a, b); else g.moveTo(a, b); prev = q; }
    g.stroke(); g.setLineDash([]);
  };
  if (highlight && meas.length) line(meas, '#5c4bd6', [], 2);
  if (showTruth && truth.length && truth.some((q) => Math.abs(q.d) > 1)) line(truth, '#263238', [5, 4], 1.3);

  // annotations
  const st = sectionStats(geom, pts);
  const ann = (s, v, label, dx, dy, align = 'left') => {
    if (Number.isNaN(v)) return;
    const [a, b] = exPt(s, v);
    g.fillStyle = '#5c4bd6'; g.beginPath(); g.arc(a, b, 3.2, 0, Math.PI * 2); g.fill();
    g.strokeStyle = '#90a4ae'; g.lineWidth = 1; g.beginPath(); g.moveTo(a, b); g.lineTo(a + dx, b + dy); g.stroke();
    g.font = '500 11.5px Roboto, Arial, sans-serif'; g.textAlign = align;
    const txt = `${label} ${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(0)} mm`;
    const tw = g.measureText(txt).width;
    let bx = align === 'left' ? a + dx : align === 'right' ? a + dx - tw : a + dx - tw / 2;
    bx = Math.min(Math.max(bx, 4), w - tw - 6);
    g.fillStyle = 'rgba(255,255,255,.92)'; g.fillRect(bx - 4, b + dy - 12, tw + 8, 16);
    g.textAlign = 'left'; g.fillStyle = INK; g.fillText(txt, bx, b + dy);
    g.textAlign = 'left'; g.font = '11px Roboto, Arial, sans-serif';
  };
  ann(geom.sCrown, st.crown, 'Crown', 0, -16, 'center');
  ann(geom.sA0 + 0.08, st.springL, 'Springing L', -14, -18, 'right');
  ann(geom.sA1 - 0.08, st.springR, 'Springing R', 14, -18, 'left');
  // legend
  g.fillStyle = INK; g.font = '500 12px Roboto, Arial, sans-serif';
  g.fillText(`Ch ${geom.chainage(opts.ch)}`, w - 150, 18);
  g.font = '11px Roboto, Arial, sans-serif'; g.fillStyle = MUTED;
  g.fillText(exag === 1 ? 'true scale' : `deviation exaggerated ×${exag}`, w - 150, 33);
  const items = [[INK, [], 'Ideal profile']];
  if (highlight) items.push(['#5c4bd6', [], 'As-scanned (median)']);
  if (showTruth) items.push(['#263238', [5, 4], 'Synthetic (truth)']);
  items.forEach(([c, d, t], i) => {
    const y = 50 + i * 15;
    g.strokeStyle = c; g.setLineDash(d); g.lineWidth = 1.6; g.beginPath(); g.moveTo(w - 150, y - 4); g.lineTo(w - 128, y - 4); g.stroke(); g.setLineDash([]);
    g.fillStyle = INK; g.fillText(t, w - 122, y);
  });
  // scale bar
  { const [a, b] = P(X0 + 0.1, Z0 + 0.1); g.strokeStyle = INK; g.lineWidth = 1.5; g.beginPath(); g.moveTo(a, b); g.lineTo(a + k, b); g.stroke(); g.fillStyle = INK; g.fillText('1 m', a + k / 2 - 8, b - 4); }
  return { st, toLocal: (px, py) => ({ xl: (px - ox) / k, z: (oz - py) / k }) };
}

/**
 * Longitudinal profile: crown / springing deviation along the tunnel.
 * opts: {ch, squeeze:{ch0,ch1}, detail:{ch0,ch1}, sections:[ch...], series}
 */
export function drawLongSection(canvas, ls, opts) {
  const { g, w, h } = setup(canvas);
  const L = 100, padL = 44, padR = 12, padT = 16, padB = 24;
  const vals = [];
  for (const k of ['crown_m', 'spring_l_m', 'spring_r_m']) for (const v of ls[k]) if (v != null) vals.push(v);
  const lo = Math.min(-20, Math.floor(Math.min(...vals) / 25) * 25), hi = Math.max(20, Math.ceil(Math.max(...vals) / 25) * 25);
  const X = (c) => padL + (c / L) * (w - padL - padR), Y = (v) => padT + ((hi - v) / (hi - lo)) * (h - padT - padB);
  // zones
  const zone = (a, b, col, label) => { g.fillStyle = col; g.fillRect(X(a), padT, X(b) - X(a), h - padT - padB); g.fillStyle = MUTED; g.fillText(label, X(a) + 4, padT + 11); };
  zone(opts.squeeze.ch0, opts.squeeze.ch1, 'rgba(229,57,53,.07)', 'Squeezed zone');
  zone(opts.detail.ch0, opts.detail.ch1, 'rgba(33,150,243,.08)', '2 cm detail scan');
  // grid
  g.strokeStyle = LINE; g.lineWidth = 1; g.fillStyle = MUTED; g.textAlign = 'right';
  for (let v = lo; v <= hi; v += 25) { g.beginPath(); g.moveTo(padL, Y(v)); g.lineTo(w - padR, Y(v)); g.stroke(); g.fillText(`${v}`, padL - 5, Y(v) + 4); }
  g.textAlign = 'center';
  for (let c = 0; c <= L; c += 5) {
    g.strokeStyle = c % 10 ? '#f5f5f5' : LINE; g.beginPath(); g.moveTo(X(c), padT); g.lineTo(X(c), h - padB); g.stroke();
    if (c % 10 === 0) g.fillText(`${c}`, X(c), h - 8);
  }
  g.textAlign = 'left';
  g.save(); g.translate(11, (h - padB + padT) / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText('mm', 0, 0); g.restore();
  g.strokeStyle = '#90a4ae'; g.beginPath(); g.moveTo(padL, Y(0)); g.lineTo(w - padR, Y(0)); g.stroke();
  const series = [['crown_m', '#e53935', 'Crown'], ['spring_l_m', '#1e88e5', 'Springing L'], ['spring_r_m', '#43a047', 'Springing R']];
  for (const [key, col] of series) {
    g.strokeStyle = col; g.lineWidth = 1.5; g.beginPath();
    let on = false;
    ls[key].forEach((v, i) => { if (v == null) { on = false; return; } const x = X(ls.ch[i]), y = Y(v); on ? g.lineTo(x, y) : g.moveTo(x, y); on = true; });
    g.stroke();
  }
  g.strokeStyle = '#263238'; g.setLineDash([4, 3]); g.lineWidth = 1; g.beginPath();
  ls.crown_t.forEach((v, i) => { const x = X(ls.ch[i]), y = Y(v ?? 0); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke(); g.setLineDash([]);
  // 5 m section marks
  for (const c of opts.sections) { g.fillStyle = Math.abs(c - opts.ch) < 1e-6 ? '#2196f3' : '#cfd8dc'; g.beginPath(); g.arc(X(c), h - padB, 3.5, 0, Math.PI * 2); g.fill(); }
  // current chainage
  g.strokeStyle = '#2196f3'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(opts.ch), padT); g.lineTo(X(opts.ch), h - padB); g.stroke();
  // legend
  let lx = padL + 8;
  for (const [, col, label] of [...series, [null, '#263238', 'Crown (synthetic truth)']]) {
    g.strokeStyle = col; g.setLineDash(label.includes('truth') ? [4, 3] : []); g.lineWidth = 1.6;
    g.beginPath(); g.moveTo(lx, h - padB - 10); g.lineTo(lx + 16, h - padB - 10); g.stroke(); g.setLineDash([]);
    g.fillStyle = INK; g.fillText(label, lx + 20, h - padB - 6); lx += g.measureText(label).width + 40;
  }
  return { chAt: (px) => Math.min(L, Math.max(0, ((px - padL) / (w - padL - padR)) * L)) };
}
