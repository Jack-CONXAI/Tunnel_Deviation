// Tunnel Deviation dashboard: 3D point cloud vs ideal surface, measurements, cross-sections,
// longitudinal profile and the unrolled block map. Built on the Aldar scan viewer's octree
// renderer (js/pointcloud.js) and the Conxai dashboard theme (css/conxai.css).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { PointCloudOctree } from './pointcloud.js';
import { TunnelGeometry, SurfaceGrid, IdealSurface, clipUniforms, profileLine, sectionPoints, divColor, css } from './tunnel.js';
import { Measurements } from './measure.js';
import { drawSection, drawLongSection, sectionStats } from './section.js';

const DATA = 'data/tunnel';
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 1, unit = ' mm') => (v == null || Number.isNaN(v)) ? '–' : `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}${unit}`;
const fmtN = (n) => n.toLocaleString('en-GB');
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const state = {
  route: 'viewer', colorMode: 4, show: 'both', idealOn: true, scale: 50, dirty: true,
  sel: null, sec: { ch: 60, exag: 5, color: 'dev', hi: true, truth: true, pts: true },
  map: { ch: 1, extent: 'detail' },
};
let meta, octree, geom, blocks, defects, longsec, grid, gridDetail;
let renderer, labelRenderer, scene, camera, controls, ideal, meas, labelsGroup, ringsGroup, profileRing;
let cameraAnim = null, fullLoaded = null;
const secCache = new Map();

// ====================================================================== boot
async function init() {
  try {
    octree = await PointCloudOctree.load(DATA);
    meta = octree.metadata;
    [blocks, defects, longsec] = await Promise.all(['blocks', 'defects', 'longsection'].map((f) => fetch(`${DATA}/${f}.json`).then((r) => r.json())));
    [grid, gridDetail] = await Promise.all([SurfaceGrid.load(`${DATA}/${meta.surface.file}`, meta.surface), SurfaceGrid.load(`${DATA}/${meta.surfaceDetail.file}`, meta.surfaceDetail)]);
  } catch (err) {
    $('loading').innerHTML = `<b>Could not load the data.</b><span>${esc(err.message)}. Serve the folder over HTTP (python3 -m http.server).</span>`;
    throw err;
  }
  geom = new TunnelGeometry(meta.geometry, meta.alignment);
  setup3D();
  setupPanel();
  setupSections();
  setupMap();
  renderData();
  inspOverview();
  window.addEventListener('hashchange', route);
  route();
  requestAnimationFrame(loop);
  window.tunnel = { THREE, octree, geom, camera, controls, state, ideal, meas, blocks, defects };
}

// ====================================================================== 3D stage
function setup3D() {
  const host = $('view3d');
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 0);
  host.appendChild(renderer.domElement);
  labelRenderer = new CSS2DRenderer();
  labelRenderer.domElement.style.cssText = 'position:absolute;inset:0;pointer-events:none';
  host.appendChild(labelRenderer.domElement);

  scene = new THREE.Scene();
  scene.add(new THREE.AmbientLight(0xffffff, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(-3, -4, 8); scene.add(sun);
  camera = new THREE.PerspectiveCamera(55, 1, 0.05, 2000);
  camera.up.set(0, 0, 1);

  octree.pointBudget = 3_000_000;
  octree.maxLoadedPoints = 3_000_000;
  octree.minNodePixels = 40;
  const u = octree.uniforms;
  u.uCX.value = meta.centreX.values.slice(0, 202);
  u.uClipUp.value.set(0, 1, 0); u.uClipK.value = 0;
  u.uSizeScale.value = 1.3; u.uDevScale.value = state.scale; u.uColorMode.value = state.colorMode;
  u.uMinSize.value = 1.6;
  scene.add(octree);

  ideal = new IdealSurface(geom, grid);
  ideal.devScale = state.scale; ideal.repaint();
  scene.add(ideal);

  labelsGroup = new THREE.Group(); scene.add(labelsGroup);
  ringsGroup = new THREE.Group(); ringsGroup.visible = false; scene.add(ringsGroup);
  buildLabels();
  buildRings();

  meas = new Measurements({
    scene, geom,
    onChange: () => { renderMeasList(); updateToolChip(); state.dirty = true; },
    onProfile: (item) => inspProfile(item),
  });

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.12;
  controls.screenSpacePanning = true; controls.zoomToCursor = true;
  controls.minDistance = 0.2; controls.maxDistance = 400;
  controls.addEventListener('change', () => { state.dirty = true; });
  controls.addEventListener('start', () => { cameraAnim = null; $('help').classList.add('faded'); });
  setView('squeeze', 0);
  octree.onNodeLoaded = () => { state.dirty = true; };
  new ResizeObserver(resize3D).observe(host);
  resize3D();
  bindPointer();
}

function resize3D() {
  const r = $('view3d').getBoundingClientRect();
  if (!r.width || !r.height) return;
  renderer.setSize(r.width, r.height, false);
  renderer.domElement.style.width = `${r.width}px`; renderer.domElement.style.height = `${r.height}px`;
  labelRenderer.setSize(r.width, r.height);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
  state.dirty = true;
}

function buildLabels() {
  const add = (text, cls, pos, onClick) => {
    const el = document.createElement('div');
    el.className = `d-label ${cls}`; el.textContent = text;
    el.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
    const o = new CSS2DObject(el); o.position.copy(pos); labelsGroup.add(o);
    return el;
  };
  const sq = defects.squeeze;
  add('Squeeze', 'sq', geom.surfacePoint(geom.sCrown, (sq.ch0 + sq.ch1) / 2, -0.25), () => selectDefect({ kind: 'squeeze' }, true));
  for (const d of defects.deformations) add(`D${d.id}`, '', geom.surfacePoint(d.s, d.y, -0.06), () => selectDefect({ kind: 'def', d }, true));
  for (const s of defects.spalls) add(`S${s.spall_id}`, 'spall', geom.surfacePoint(s.centre_s, s.centre_y, -0.05), () => selectDefect({ kind: 'spall', d: s }, true));
}

function buildRings() {
  for (let ch = 0; ch <= geom.L + 1e-6; ch += 5) {
    ringsGroup.add(profileLine(geom, ch, 0xff8f00, 0.8));
    const el = document.createElement('div');
    el.className = 'r-label'; el.textContent = `Ch ${ch}`;
    el.title = 'Open this cross-section';
    el.addEventListener('click', (e) => { e.stopPropagation(); openSection(ch); });
    const o = new CSS2DObject(el); o.position.copy(geom.surfacePoint(geom.sCrown, ch, -0.15)); ringsGroup.add(o);
  }
}

// ---------------------------------------------------------------------- views & camera
function setView(name, duration = 900) {
  const L = (xl, ch, z) => geom.localToWorld(xl, ch, z);
  const v = {
    overview: [L(-42, -18, 34), L(-1, 50, 0)],
    portal: [L(0, -0.5, 1.7), L(0, 14, 2.4)],
    detail: [L(1.3, 9.6, 1.5), L(-0.6, 15, 2.7)],
    squeeze: [L(0.6, 48, 1.9), L(-0.2, 70, 3.0)],
  }[name];
  flyCam(v[0], v[1], duration);
}
function flyCam(pos, target, duration = 900) {
  if (!duration) { camera.position.copy(pos); controls.target.copy(target); controls.update(); state.dirty = true; return; }
  cameraAnim = { start: performance.now(), duration, fromPos: camera.position.clone(), fromTarget: controls.target.clone(), toPos: pos.clone(), toTarget: target.clone() };
}
function flyTo(target, distance = 2.5, dir = null) {
  let d = dir ? dir.clone().normalize() : camera.position.clone().sub(controls.target).normalize();
  if (d.lengthSq() < 1e-6) d = new THREE.Vector3(0, -1, 0.3).normalize();
  flyCam(target.clone().add(d.multiplyScalar(distance)), target);
}
/** Look at a lining point from inside the tunnel, along the surface normal. */
function flyToLining(s, ch, dist = 2.2) {
  const p = geom.surfacePoint(s, ch), q = geom.surfacePoint(s, ch, -1);
  const n = q.clone().sub(p).normalize();
  const c = geom.centre(ch);
  n.add(new THREE.Vector3(-Math.sin(c.a), Math.cos(c.a), 0).multiplyScalar(-0.35)).normalize();
  flyTo(p, dist, n);
}
function stepAnim(now) {
  if (!cameraAnim) return false;
  const t = Math.min(1, (now - cameraAnim.start) / cameraAnim.duration);
  const k = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  camera.position.lerpVectors(cameraAnim.fromPos, cameraAnim.toPos, k);
  controls.target.lerpVectors(cameraAnim.fromTarget, cameraAnim.toTarget, k);
  if (t >= 1) cameraAnim = null;
  return true;
}

// ---------------------------------------------------------------------- picking
function bindPointer() {
  const canvas = renderer.domElement;
  const ray = new THREE.Raycaster();
  let down = null, hoverReq = 0, lastHover = 0;
  const pickAt = (e) => {
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
    return octree.pick(ray, THREE.MathUtils.degToRad(camera.fov) / r.height);
  };
  canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, b: e.button }; });
  canvas.addEventListener('pointerup', (e) => {
    if (!down) return;
    const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y), b = down.b;
    down = null;
    if (moved > 5 || b !== 0) return;
    const hit = pickAt(e);
    if (meas.tool) { meas.click(hit); state.dirty = true; return; }
    if (!hit) { select(null); return; }
    if (hit.block !== 65535) selectBlock(hit.block, false);
    else inspPoint(hit);
  });
  canvas.addEventListener('dblclick', (e) => {
    if (meas.tool) return;
    const hit = pickAt(e);
    if (hit) flyTo(hit.point, Math.max(1.2, Math.min(camera.position.distanceTo(hit.point) * 0.6, 20)));
  });
  canvas.addEventListener('pointermove', (e) => {
    if (down) return;
    cancelAnimationFrame(hoverReq);
    hoverReq = requestAnimationFrame((now) => {
      if (now - lastHover < 60) return;
      lastHover = now;
      const hit = pickAt(e);
      if (meas.tool) { meas.hoverAt(hit); hideTip(); state.dirty = true; return; }
      if (!hit) { hideTip(); return; }
      const dsc = geom.describe(hit.point);
      const b = hit.block !== 65535 ? blocks[hit.block] : null;
      showTip(e, `<b>${b ? `Block ${b.label}` : hit.cls ? ['Road', 'Block face', 'Mortar joint'][hit.cls] : 'Road'}</b>
        <div class="r"><span class="m">Chainage</span><span>${geom.chainage(dsc.ch)}</span></div>
        ${hit.cls ? `<div class="r"><span class="m">Deviation</span><span>${fmt(hit.dev / 10)}</span></div>
        <div class="r"><span class="m">Synthetic</span><span>${fmt(hit.synth / 10)}</span></div>
        <div class="r"><span class="m">Position</span><span>${geom.zone(dsc.s)}</span></div>` : ''}`);
    });
  });
  canvas.addEventListener('pointerleave', () => { hideTip(); meas.hoverAt(null); state.dirty = true; });
}
function showTip(e, html) {
  const tip = $('tip'); tip.innerHTML = html; tip.style.opacity = 1;
  tip.style.transform = `translate(${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px, ${Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8)}px)`;
}
function hideTip() { $('tip').style.opacity = 0; }

// ====================================================================== left panel
function segInit(id, onPick, attr = 'v') {
  const el = $(id);
  el.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b || b.disabled) return;
    for (const x of el.querySelectorAll('button')) x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
    onPick(b.dataset[attr], b);
  });
}
function setPressed(id, val, attr = 'v') { for (const x of $(id).querySelectorAll('button')) x.setAttribute('aria-pressed', String(x.dataset[attr] === String(val))); }

function setupPanel() {
  segInit('showSeg', (v) => { state.show = v; applyVisibility(); });
  const pickColor = (c) => {
    state.colorMode = Number(c); octree.uniforms.uColorMode.value = state.colorMode;
    setPressed('colorSeg', c, 'c'); setPressed('colorSeg2', c, 'c');
    renderLegend(); state.dirty = true;
  };
  segInit('colorSeg', pickColor, 'c'); segInit('colorSeg2', pickColor, 'c');
  $('jointGrey').addEventListener('change', (e) => { octree.uniforms.uJointGrey.value = e.target.checked ? 1 : 0; state.dirty = true; });
  $('psize').addEventListener('input', (e) => { octree.uniforms.uSizeScale.value = Number(e.target.value); state.dirty = true; });
  $('idealOn').addEventListener('change', (e) => { state.idealOn = e.target.checked; if (state.idealOn && state.show === 'cloud') { state.show = 'both'; setPressed('showSeg', 'both'); } applyVisibility(); });
  segInit('idealStyle', (v) => { ideal.setStyle(v); renderLegend(); state.dirty = true; });
  segInit('idealSource', (v) => { ideal.channel = Number(v); ideal.repaint(); renderLegend(); state.dirty = true; });
  $('idealOpacity').addEventListener('input', (e) => { ideal.setOpacity(Number(e.target.value)); state.dirty = true; });
  const ch0 = $('ch0'), ch1 = $('ch1');
  const clip = () => {
    let a = Number(ch0.value), b = Number(ch1.value);
    if (a > b - 0.5) { if (document.activeElement === ch0) a = b - 0.5; else b = a + 0.5; ch0.value = a; ch1.value = b; }
    octree.uniforms.uClipZMin.value = a <= 0 ? -1e9 : a; octree.uniforms.uClipZ.value = b >= 100 ? 1e9 : b;
    clipUniforms.uCh0.value = a <= 0 ? -1e9 : a; clipUniforms.uCh1.value = b >= 100 ? 1e9 : b;
    $('chOut').textContent = `${a.toFixed(1)} – ${b.toFixed(1)} m`;
    const fill = $('chDual').querySelector('.fill'); fill.style.left = `${a}%`; fill.style.right = `${100 - b}%`;
    state.dirty = true;
  };
  ch0.addEventListener('input', clip); ch1.addEventListener('input', clip); clip();
  $('cutRight').addEventListener('change', (e) => { const v = e.target.checked ? 0 : 1e9; octree.uniforms.uCutX.value = v; clipUniforms.uCut.value = v; state.dirty = true; });
  $('ringsOn').addEventListener('change', (e) => { ringsGroup.visible = e.target.checked; state.dirty = true; });
  $('labelsOn').addEventListener('change', (e) => { labelsGroup.visible = e.target.checked; state.dirty = true; });
  $('views').addEventListener('click', (e) => { const b = e.target.closest('[data-view]'); if (b) setView(b.dataset.view); });
  $('tools').addEventListener('click', (e) => { const b = e.target.closest('[data-tool]'); if (b) setTool(b.dataset.tool); });
  $('measClear').addEventListener('click', () => { meas.clear(); clearProfileRing(); });
  document.addEventListener('keydown', onKey);
  renderDefectList();
  renderLegend();
  applyVisibility();
}

function applyVisibility() {
  octree.visible = state.show !== 'ideal';
  ideal.visible = state.idealOn && state.show !== 'cloud';
  if (state.show === 'ideal' && !state.idealOn) { state.idealOn = true; $('idealOn').checked = true; ideal.visible = true; }
  renderLegend(); state.dirty = true;
}

function setTool(tool) {
  meas.setTool(tool);
  for (const b of $('tools').querySelectorAll('[data-tool]')) b.setAttribute('aria-pressed', String(b.dataset.tool === meas.tool));
  renderer.domElement.style.cursor = meas.tool ? 'crosshair' : '';
  $('view3d').classList.toggle('tool-on', !!meas.tool);
}
function updateToolChip() {
  const chip = $('toolChip');
  chip.hidden = !meas.tool;
  if (meas.tool) chip.innerHTML = `<b>${meas.info.label}</b> · ${meas.info.hint} · Esc to stop`;
}
function onKey(e) {
  if (e.target.matches('input, select, textarea')) return;
  if (state.route === 'sections') {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); stepSection(e.key === 'ArrowRight' ? 1 : -1); }
    return;
  }
  if (state.route !== 'viewer') return;
  const k = e.key.toLowerCase();
  if (e.key === 'Escape') { if (meas.pending.length) meas.cancelPending(); else if (meas.tool) setTool(meas.tool); else select(null); state.dirty = true; }
  else if (k === 'd') setTool('distance'); else if (k === 'h') setTool('height');
  else if (k === 'p') setTool('point'); else if (k === 'x') setTool('profile');
}

function renderMeasList() {
  const el = $('measList');
  if (!meas.items.length) { el.innerHTML = '<div class="empty">Choose a tool, then click points in the cloud. Points snap to the nearest scan point.</div>'; return; }
  el.innerHTML = meas.items.map((m, i) => `<div class="li" data-id="${m.id}"><span class="ic">${i + 1}</span>
    <div><div class="t">${esc(m.name)}</div><div class="s" title="${esc(m.detail)}">${esc(m.detail)}</div></div>
    <span class="v">${esc(m.value)}</span><button class="x" title="Remove" data-x="${m.id}">×</button></div>`).join('');
  el.onclick = (e) => {
    const x = e.target.closest('[data-x]');
    if (x) { const m = meas.items.find((q) => q.id === x.dataset.x); if (m?.tool === 'profile') clearProfileRing(); meas.remove(x.dataset.x); return; }
    const li = e.target.closest('.li'); if (!li) return;
    const m = meas.items.find((q) => q.id === li.dataset.id);
    if (m.tool === 'profile') { inspProfile(m); flyToLining(geom.sCrown, m.y, 6); return; }
    const c = m.pts.reduce((a, p) => a.add(p), new THREE.Vector3()).multiplyScalar(1 / m.pts.length);
    flyTo(c, Math.max(1.5, (m.pts.length > 1 ? m.pts[0].distanceTo(m.pts[1]) : 1) * 1.6));
    if (m.tool === 'point') inspPoint(m.hit);
  };
}

function renderDefectList() {
  const sq = defects.squeeze;
  const rows = [`<div class="li" data-k="squeeze"><span class="ic sq">Q</span><div><div class="t">Squeezed zone Ch ${sq.ch0}–${sq.ch1}</div><div class="s">crown −${sq.crown_drop_mm} mm · walls +${sq.side_out_mm} mm</div></div><span></span></div>`];
  for (const d of defects.deformations) rows.push(`<div class="li" data-k="def" data-i="${d.id}"><span class="ic def">D${d.id}</span><div><div class="t">Local deformation · ${esc(geom.zone(d.s))}</div><div class="s">Ch ${d.y.toFixed(2)} · Ø 50 cm · 50 mm</div></div><span></span></div>`);
  for (const s of defects.spalls) rows.push(`<div class="li" data-k="spall" data-i="${s.spall_id}"><span class="ic spall">S${s.spall_id}</span><div><div class="t">Spall · block ${esc(s.block_label)}</div><div class="s">Ch ${s.centre_y.toFixed(2)} · ${s.type} · max ${s.max_depth_mm_realised} mm</div></div><span></span></div>`);
  const el = $('defectList');
  el.innerHTML = rows.join('');
  el.onclick = (e) => {
    const li = e.target.closest('.li'); if (!li) return;
    const k = li.dataset.k;
    if (k === 'squeeze') selectDefect({ kind: 'squeeze' }, true);
    else if (k === 'def') selectDefect({ kind: 'def', d: defects.deformations[Number(li.dataset.i)] }, true);
    else selectDefect({ kind: 'spall', d: defects.spalls[Number(li.dataset.i)] }, true);
  };
}

function renderLegend() {
  const el = $('legend');
  if (state.route === 'sections') { el.hidden = true; return; }
  el.hidden = false;
  const S = state.scale;
  const scaleSeg = `<div class="seg">${[10, 25, 50, 100, 150].map((v) => `<button data-s="${v}" aria-pressed="${v === S}">${v}</button>`).join('')}</div>`;
  const divRamp = (title) => `<div class="legend-group"><div class="lg-h"><b>${title}</b></div><div class="ramp div"></div>
    <div class="row"><span>−${S}</span><span>0</span><span>+${S} mm</span></div><div class="cap2"><span>inward (into tunnel)</span><span>outward / behind</span></div></div>`;
  const parts = [];
  const cloudOn = state.show !== 'ideal';
  if (state.route === 'blocks') {
    if (state.map.ch === 2) parts.push(`<div class="legend-group"><b>Per-block analysis</b>${[['#d32f2f', 'Spall detected'], ['#ffa726', 'Loss next to deformation (review)'], ['#5b8def', 'Deformed block'], ['#e3e7ea', 'No finding']].map(([c, t]) => `<div><span class="sw" style="background:${c}"></span>${t}</div>`).join('')}<div class="cap2"><span>× true spall · ○ true deformation</span></div></div>`);
    else parts.push(divRamp(state.map.ch === 1 ? 'Measured deviation' : 'Synthetic deviation'));
  } else {
    if (cloudOn && (state.colorMode === 4 || state.colorMode === 5)) parts.push(divRamp(state.colorMode === 4 ? 'Point cloud: measured deviation' : 'Point cloud: synthetic deviation'));
    else if (cloudOn && state.colorMode === 6) parts.push(`<div class="legend-group"><b>Class</b>${[['#2196f3', 'Block face'], ['#ffa726', 'Mortar joint'], ['#737880', 'Road']].map(([c, t]) => `<div><span class="sw" style="background:${c}"></span>${t}</div>`).join('')}</div>`);
    else if (cloudOn && state.colorMode === 7) parts.push('<div class="legend-group"><b>Blocks</b><div class="cap2"><span>one colour per masonry block (detail scan Ch 10–20)</span></div></div>');
    if (ideal.visible && ideal.style === 'heat' && !(cloudOn && (state.colorMode === 4 || state.colorMode === 5))) parts.push(divRamp(`Ideal surface: ${ideal.channel ? 'measured' : 'synthetic'} deviation`));
    else if (ideal.visible && ideal.style === 'heat') parts.push(`<div class="legend-group"><div class="cap2"><span>Ideal surface heat map: ${ideal.channel ? 'measured' : 'synthetic'} deviation, same scale</span></div></div>`);
  }
  el.innerHTML = `<div class="lg-h"><span>Scale ± mm</span>${scaleSeg}</div>${parts.join('')}`;
  el.querySelector('.seg').onclick = (e) => {
    const b = e.target.closest('[data-s]'); if (!b) return;
    state.scale = Number(b.dataset.s);
    octree.uniforms.uDevScale.value = state.scale;
    ideal.devScale = state.scale; ideal.repaint();
    renderLegend(); if (state.route === 'blocks') drawMap(); state.dirty = true;
  };
}

// ====================================================================== selection & inspector
const insp = () => (state.route === 'sections' ? $('secInsp') : $('insp'));
function inspHead(title, sub) {
  return `<div class="ih"><div class="sp"><div class="t">${title}</div><div class="s">${sub}</div></div>
    <button class="icon-btn" data-close title="Close (Esc)"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div>`;
}
function bindClose(el) { el.querySelector('[data-close]')?.addEventListener('click', () => select(null)); }
function select(sel) {
  state.sel = sel;
  octree.uniforms.uSelBlock.value = sel?.type === 'block' ? sel.id : -1;
  for (const e of document.querySelectorAll('.d-label.on')) e.classList.remove('on');
  for (const li of $('defectList').querySelectorAll('.li')) li.classList.remove('on');
  if (!sel) inspOverview();
  state.dirty = true;
  if (state.route === 'blocks') drawMap();
}

function inspOverview() {
  const el = $('insp');
  const flagged = blocks.filter((b) => b.a);
  const sp = flagged.filter((b) => b.a.status === 'spall'), rv = flagged.filter((b) => b.a.status === 'review_near_deformation'), df = flagged.filter((b) => b.a.deformed);
  const sq = defects.squeeze;
  const chips = (arr) => `<div class="chiprow">${arr.map((b) => `<button data-b="${b.id}">${esc(b.label)}</button>`).join('')}</div>`;
  el.innerHTML = `${inspHead('Tunnel overview', 'Mock masonry-lined single-lane road tunnel · synthetic scan')}
  <div class="body">
    <div class="minikpi">
      <div><div class="k">Length</div><div class="v">100 m</div><div class="s">straights + R 250 / R 300 m curves</div></div>
      <div><div class="k">Scan points</div><div class="v">${(meta.points / 1e6).toFixed(2)} M</div><div class="s">5 cm, 2 cm at Ch 10–20</div></div>
      <div><div class="k">Squeezed zone</div><div class="v bad">−${sq.crown_drop_mm} mm</div><div class="s">crown, Ch ${sq.ch0}–${sq.ch1}</div></div>
      <div><div class="k">Wall movement</div><div class="v">+${sq.side_out_mm} mm</div><div class="s">outward at springing</div></div>
      <div><div class="k">Masonry blocks</div><div class="v">${fmtN(blocks.length)}</div><div class="s">mapped in the detail scan</div></div>
      <div><div class="k">Local defects</div><div class="v">${defects.deformations.length} + ${defects.spalls.length}</div><div class="s">deformations + spalls</div></div>
    </div>
    <div><div class="sub-h">Per-block analysis (detail scan)</div>
      <dl class="kv"><dt><span class="status-pill spall">Spall</span></dt><dd>${sp.length} blocks</dd>
      <dt><span class="status-pill review">Review</span></dt><dd>${rv.length} blocks (loss next to a deformation)</dd>
      <dt><span class="status-pill deformed">Deformed</span></dt><dd>${df.length} blocks</dd></dl></div>
    <div><div class="sub-h">Spalled blocks</div>${chips(sp)}</div>
    <div><div class="sub-h">For review</div>${chips(rv)}</div>
    <div><div class="sub-h">Deformed blocks</div>${chips(df)}</div>
    <p class="cap">Click a block in the cloud to see its own face points analysed, or a label (D, S, Squeeze) for the ground truth. Use Measure → Profile, or the Cross-sections page, for sections.</p>
  </div>`;
  el.querySelector('[data-close]').remove();
  el.onclick = (e) => { const b = e.target.closest('[data-b]'); if (b) selectBlock(Number(b.dataset.b), true); };
}

function blockMiniMap(b, ch) {
  const g = gridDetail, i0 = Math.floor(b.s[0] / g.ds), i1 = Math.ceil(b.s[1] / g.ds), j0 = Math.floor((b.y[0] - g.ch0) / g.ds), j1 = Math.ceil((b.y[1] - g.ch0) / g.ds);
  const c = document.createElement('canvas'); c.width = j1 - j0; c.height = i1 - i0;
  const x = c.getContext('2d'), img = x.createImageData(c.width, c.height);
  for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) {
    const v = g.get(ch, i, j);
    const col = Number.isNaN(v) ? [0.8, 0.82, 0.84] : (ch === 0 && Math.abs(v) < 0.5) ? [0.9, 0.92, 0.93] : divColor(v, state.scale);
    const k = ((i1 - 1 - i) * c.width + (j - j0)) * 4;
    img.data[k] = col[0] * 255; img.data[k + 1] = col[1] * 255; img.data[k + 2] = col[2] * 255; img.data[k + 3] = 255;
  }
  x.putImageData(img, 0, 0);
  return c;
}

function selectBlock(id, fly) {
  const b = blocks[id]; if (!b) return;
  select({ type: 'block', id });
  if (state.route === 'sections') location.hash = '#/viewer';
  if (fly) flyToLining((b.s[0] + b.s[1]) / 2, (b.y[0] + b.y[1]) / 2, 1.8);
  const a = b.a;
  const st = !a ? '' : a.status === 'spall' ? '<span class="status-pill spall">Spall detected</span>' : a.status ? '<span class="status-pill review">Review: loss next to deformation</span>' : a.deformed ? '<span class="status-pill deformed">Deformed</span>' : '<span class="status-pill ok">No finding</span>';
  const sp = b.gt_spall >= 0 ? defects.spalls[b.gt_spall] : null;
  const el = $('insp');
  el.innerHTML = `${inspHead(`Block ${esc(b.label)}`, `#${b.id} · course ${b.course} · ${esc(b.zone.replace('_', ' '))} · Ch ${b.y[0].toFixed(2)}–${b.y[1].toFixed(2)}`)}
  <div class="body">
    <div>${st}</div>
    <div><div class="sub-h">Deviation of this block's face <span class="sp"></span><span class="mono" style="text-transform:none">${(b.y[1] - b.y[0]).toFixed(2)} × ${(b.s[1] - b.s[0]).toFixed(2)} m</span></div>
      <div class="g2" style="gap:8px"><div><div class="cap" style="margin:0 0 3px">Measured</div><div id="mm1"></div></div><div><div class="cap" style="margin:0 0 3px">Synthetic (truth)</div><div id="mm0"></div></div></div></div>
    <div><div class="sub-h">Robust surface fit (face points only)</div><dl class="kv">
      <dt>Face points</dt><dd>${fmtN(b.pts)}</dd>
      ${a ? `<dt>Mean deviation</dt><dd>${fmt(a.mean, 2)}</dd><dt>Fitted face, max behind design</dt><dd>${fmt(a.fmax, 1)}</dd>
      <dt>Fit RMS (intact face)</dt><dd>${a.rms.toFixed(2)} mm</dd><dt>Tilt (perimeter / chainage)</dt><dd>${(a.ts * 100).toFixed(2)} % / ${(a.ty * 100).toFixed(2)} %</dd>
      <dt>Material loss</dt><dd>${a.loss_area ? `${(a.loss_area * 1e4).toFixed(0)} cm² · max ${a.loss_max} mm · ${a.loss_vol} l` : 'none'}</dd>` : '<dt>Analysis</dt><dd>too few points (cut by the section end)</dd>'}
    </dl></div>
    <div><div class="sub-h">Ground truth</div><dl class="kv">
      <dt>Spall</dt><dd>${sp ? `S${sp.spall_id} · ${sp.type} · ${(sp.area_m2 * 1e4).toFixed(0)} cm² · max ${sp.max_depth_mm_realised} mm` : 'none'}</dd>
      <dt>Deformation</dt><dd>${b.gt_def.length ? b.gt_def.map((d) => `D${d}`).join(', ') : 'none'}</dd>
      <dt>As-built set</dt><dd>${fmt(b.gt_offset, 1)}</dd></dl></div>
    <div><div class="sub-h">Neighbouring blocks</div><div class="chiprow">${b.nb.map((n) => `<button data-b="${n}">${esc(blocks[n].label)}</button>`).join('')}</div></div>
    <div style="display:flex;gap:8px"><button class="btn primary" data-fly>Fly to block</button><button class="btn" data-sec>Cross-section here</button></div>
  </div>`;
  const put = (ch, host) => { const c = blockMiniMap(b, ch); c.style.imageRendering = 'pixelated'; $(host).appendChild(c); };
  put(1, 'mm1'); put(0, 'mm0');
  bindClose(el);
  el.onclick = (e) => {
    const n = e.target.closest('[data-b]'); if (n) selectBlock(Number(n.dataset.b), true);
    if (e.target.closest('[data-fly]')) flyToLining((b.s[0] + b.s[1]) / 2, (b.y[0] + b.y[1]) / 2, 1.8);
    if (e.target.closest('[data-sec]')) openSection((b.y[0] + b.y[1]) / 2);
  };
}

function selectDefect(x, fly) {
  select({ type: 'defect', ...x });
  const el = $('insp');
  if (x.kind === 'squeeze') {
    const sq = defects.squeeze;
    if (fly) setView('squeeze');
    el.innerHTML = `${inspHead('Squeezed zone', `Ch ${sq.ch0}–${sq.ch1} · ${sq.ch1 - sq.ch0} m · straight and curved`)}
    <div class="body">
      <p class="cap" style="margin:0">${esc(sq.description)}. Full movement over Ch ${sq.ch0 + sq.taper}–${sq.ch1 - sq.taper}, with ${sq.taper} m cosine tapers at each end.</p>
      <dl class="kv"><dt>Crown</dt><dd>−${sq.crown_drop_mm} mm (inward)</dd><dt>Springings</dt><dd>+${sq.side_out_mm} mm each (outward)</dd>
      <dt>Span change at springing</dt><dd>+${2 * sq.side_out_mm} mm</dd><dt>Wall foot</dt><dd>0 (fixed)</dd></dl>
      <div><div class="sub-h">Profile of the movement (truth)</div><canvas id="sqProf" style="height:150px"></canvas></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn primary" data-sec="70">Cross-section Ch 70</button><button class="btn" data-sec="57.5">Ch 57.5 (taper)</button></div>
    </div>`;
    requestAnimationFrame(() => {
      const c = $('sqProf'); if (!c) return;
      const ch = 70, pts = [];
      for (let i = 0; i <= 120; i++) {
        const s = (i / 120) * geom.S;
        const v = grid.at(0, s, ch);
        const p = geom.profile(s, 0);
        pts.push({ xl: p.x, z: p.z, s, d: v, dev: v, synth: v, cls: 1 });
      }
      drawSection(c, geom, pts, { ch, exag: 10, scale: state.scale, colorBy: 'synth', highlight: true, showTruth: false, showPoints: false });
    });
  } else if (x.kind === 'def') {
    const d = x.d;
    if (fly) flyToLining(d.s, d.y, 2.2);
    el.innerHTML = `${inspHead(`Local deformation D${d.id}`, `${esc(geom.zone(d.s))} · Ch ${d.y.toFixed(2)} · synthetic`)}
    <div class="body"><dl class="kv"><dt>Diameter</dt><dd>${d.diameter_m * 100} cm</dd><dt>Depth</dt><dd>${d.depth_mm} mm (into the lining)</dd>
      <dt>Profile</dt><dd class="l">${esc(d.profile)}</dd><dt>Perimeter s</dt><dd>${d.s.toFixed(3)} m</dd>
      <dt>Blocks affected</dt><dd>${d.blocks_affected.length}</dd></dl>
      <div class="chiprow">${d.blocks_affected.map((n) => `<button data-b="${n}">${esc(blocks[n].label)}</button>`).join('')}</div>
      <button class="btn" data-sec="${d.y}">Cross-section through D${d.id}</button></div>`;
  } else {
    const s = x.d;
    if (fly) flyToLining(s.centre_s, s.centre_y, 1.4);
    el.innerHTML = `${inspHead(`Spall S${s.spall_id}`, `block ${esc(s.block_label)} · ${s.type} spall · Ch ${s.centre_y.toFixed(2)}`)}
    <div class="body"><dl class="kv"><dt>Area</dt><dd>${(s.area_m2 * 1e4).toFixed(0)} cm²</dd><dt>Max depth</dt><dd>${s.max_depth_mm_realised} mm</dd>
      <dt>Volume</dt><dd>${s.volume_litre} l</dd><dt>Points</dt><dd>${s.n_points}</dd></dl>
      <button class="btn primary" data-b="${s.block_id}">Open block ${esc(s.block_label)}</button></div>`;
  }
  bindClose(el);
  el.onclick = (e) => {
    const n = e.target.closest('[data-b]'); if (n) selectBlock(Number(n.dataset.b), true);
    const sc = e.target.closest('[data-sec]'); if (sc) openSection(Number(sc.dataset.sec));
  };
}

function inspPoint(hit) {
  if (!hit) return;
  select({ type: 'point' });
  const dsc = geom.describe(hit.point);
  const el = $('insp');
  el.innerHTML = `${inspHead(['Road surface', 'Block face', 'Mortar joint'][hit.cls], `Ch ${geom.chainage(dsc.ch)}`)}
  <div class="body"><dl class="kv">
    <dt>x, y, z</dt><dd>${hit.point.x.toFixed(3)}, ${hit.point.y.toFixed(3)}, ${hit.point.z.toFixed(3)} m</dd>
    <dt>Offset from centreline</dt><dd>${dsc.xl.toFixed(3)} m</dd>
    ${hit.cls ? `<dt>Perimeter s</dt><dd>${dsc.s.toFixed(3)} m · ${geom.zone(dsc.s)}</dd><dt>Deviation</dt><dd>${fmt(hit.dev / 10)}</dd><dt>Synthetic</dt><dd>${fmt(hit.synth / 10)}</dd>` : ''}
  </dl><button class="btn" data-sec>Cross-section here</button></div>`;
  bindClose(el);
  el.onclick = (e) => { if (e.target.closest('[data-sec]')) openSection(dsc.ch); };
}

function clearProfileRing() { if (profileRing) { scene.remove(profileRing); profileRing = null; state.dirty = true; } }

async function inspProfile(item) {
  select({ type: 'profile' });
  const el = $('insp');
  el.innerHTML = `${inspHead(`Profile at Ch ${geom.chainage(item.y)}`, 'cross-section ±2.5 cm · deviation ×20')}
    <div class="body"><canvas id="pc" style="height:300px"></canvas><dl class="kv" id="pkv"><dt>Loading…</dt><dd></dd></dl>
    <button class="btn primary" data-sec>Open in Cross-sections</button></div>`;
  bindClose(el);
  el.onclick = (e) => { if (e.target.closest('[data-sec]')) openSection(item.y); };
  await ensureFull();
  const pts = getSection(item.y);
  if (!$('pc')) return;
  const { st } = drawSection($('pc'), geom, pts, { ch: item.y, exag: 20, scale: state.scale, colorBy: 'dev', highlight: true, showTruth: true });
  $('pkv').innerHTML = statsKV(st);
}

function statsKV(st) {
  return `<dt>Crown</dt><dd>${fmt(st.crown)} <span class="st-muted">(truth ${fmt(st.crownT)})</span></dd>
    <dt>Springing L / R</dt><dd>${fmt(st.springL)} / ${fmt(st.springR)}</dd>
    <dt>Span change at springing</dt><dd>${fmt(st.span)} <span class="st-muted">(truth ${fmt(st.spanT)})</span></dd>
    <dt>Wall mid-height L / R</dt><dd>${fmt(st.wallL)} / ${fmt(st.wallR)}</dd>
    <dt>Max inward / outward</dt><dd>${fmt(st.maxIn)} / ${fmt(st.maxOut)}</dd>
    <dt>Points in section</dt><dd>${fmtN(st.n)}</dd>`;
}

// ====================================================================== cross-sections page
async function ensureFull() {
  if (!fullLoaded) fullLoaded = octree.loadAll().then(() => { state.dirty = true; });
  return fullLoaded;
}
function getSection(ch) {
  const key = ch.toFixed(3);
  if (!secCache.has(key)) {
    const tol = ch >= meta.detail.ch0 && ch <= meta.detail.ch1 ? 0.012 : 0.025;
    secCache.set(key, sectionPoints(octree, geom, ch, tol));
  }
  return secCache.get(key);
}
const SECTIONS = Array.from({ length: 21 }, (_, i) => i * 5);
let longMap = null;

function setupSections() {
  segInit('exagSeg', (v) => { state.sec.exag = Number(v); drawSec(); });
  segInit('secColor', (v) => { state.sec.color = v; drawSec(); });
  for (const [id, k] of [['secHi', 'hi'], ['secTruth', 'truth'], ['secPts', 'pts']]) $(id).addEventListener('change', (e) => { state.sec[k] = e.target.checked; drawSec(); });
  $('secSlider').addEventListener('input', (e) => { state.sec.ch = Number(e.target.value); drawSec(); });
  $('secPrev').addEventListener('click', () => stepSection(-1));
  $('secNext').addEventListener('click', () => stepSection(1));
  $('longCanvas').addEventListener('click', (e) => {
    if (!longMap) return;
    const r = e.target.getBoundingClientRect();
    let ch = longMap.chAt(e.clientX - r.left);
    const near = Math.round(ch / 5) * 5;
    ch = Math.abs(ch - near) < 0.8 ? near : Math.round(ch * 2) / 2;
    setSection(ch);
  });
  new ResizeObserver(() => { if (state.route === 'sections') drawSec(); }).observe($('secCanvas'));
}
function stepSection(dir) {
  const c = state.sec.ch;
  const next = dir > 0 ? Math.floor(c / 5 + 1e-6) * 5 + 5 : Math.ceil(c / 5 - 1e-6) * 5 - 5;
  setSection(Math.min(100, Math.max(0, next)));
}
function setSection(ch) { state.sec.ch = ch; $('secSlider').value = ch; drawSec(); history.replaceState(null, '', `#/sections/${ch}`); }
function openSection(ch) { state.sec.ch = Math.min(100, Math.max(0, Math.round(ch * 100) / 100)); location.hash = `#/sections/${state.sec.ch}`; }

function zoneOf(ch) {
  const sq = defects.squeeze, z = [];
  const seg = geom._seg(ch);
  z.push(seg.k ? `${seg.k > 0 ? 'left' : 'right'}-hand curve R ${Math.abs(1 / seg.k).toFixed(0)} m` : 'straight');
  if (ch >= sq.ch0 && ch <= sq.ch1) z.push('squeezed zone');
  if (ch >= meta.detail.ch0 && ch <= meta.detail.ch1) z.push('2 cm detail scan');
  return z.join(' · ');
}

let secTableDone = false;
async function drawSec() {
  if (state.route !== 'sections') return;
  const ch = state.sec.ch;
  $('secCh').textContent = geom.chainage(ch);
  $('secZone').textContent = zoneOf(ch);
  longMap = drawLongSection($('longCanvas'), longsec, { ch, squeeze: defects.squeeze, detail: meta.detail, sections: SECTIONS });
  await ensureFull();
  $('secLoading').classList.add('done');
  const pts = getSection(ch);
  const { st } = drawSection($('secCanvas'), geom, pts, { ch, exag: state.sec.exag, scale: state.scale, colorBy: state.sec.color, highlight: state.sec.hi, showTruth: state.sec.truth, showPoints: state.sec.pts });
  if (!secTableDone) { secTableDone = true; renderSecTable(); }
  for (const tr of $('secTable').querySelectorAll('tr[data-ch]')) tr.classList.toggle('on', Math.abs(Number(tr.dataset.ch) - ch) < 1e-6);
  const el = $('secInsp');
  el.innerHTML = `${inspHead(`Section Ch ${geom.chainage(ch)}`, esc(zoneOf(ch)))}
    <div class="body">
      <div class="qa-verdict">
        <div style="border-top-color:${Math.abs(st.crown) > 25 ? 'var(--red)' : 'var(--ok)'}"><div class="k">Crown movement</div><div class="v">${fmt(st.crown, 0)}</div><div class="s">${st.crown < -25 ? 'crown has dropped' : st.crown > 25 ? 'crown behind design' : 'within ±25 mm'}</div></div>
        <div style="border-top-color:${Math.abs(st.span) > 25 ? 'var(--orange)' : 'var(--ok)'}"><div class="k">Span change (springing)</div><div class="v">${fmt(st.span, 0)}</div><div class="s">${st.span > 25 ? 'walls pushed outward' : st.span < -25 ? 'walls moved inward' : 'within ±25 mm'}</div></div>
      </div>
      <div><div class="sub-h">Measured vs synthetic truth</div><dl class="kv">${statsKV(st)}</dl></div>
      <p class="cap" style="margin:0">Measured values are medians of block-face points (mortar joints excluded) within ±${ch >= meta.detail.ch0 && ch <= meta.detail.ch1 ? '1.2' : '2.5'} cm of the section. The shaded band joins the ideal profile to the as-scanned shape, exaggerated ×${state.sec.exag}: red = outward, blue = inward.</p>
      <button class="btn primary" data-3d>Show in 3D</button>
    </div>`;
  el.querySelector('[data-close]').remove();
  el.onclick = (e) => {
    if (!e.target.closest('[data-3d]')) return;
    location.hash = '#/viewer';
    clearProfileRing();
    profileRing = profileLine(geom, ch); scene.add(profileRing);
    flyToLining(geom.sCrown, ch, 5.5);
    state.dirty = true;
  };
}

function renderSecTable() {
  const sq = defects.squeeze;
  $('secTable').querySelector('tbody').innerHTML = SECTIONS.map((c) => {
    const st = sectionStats(geom, getSection(c));
    const cls = [c >= sq.ch0 && c <= sq.ch1 ? 'sq' : '', c >= meta.detail.ch0 && c <= meta.detail.ch1 ? 'dt' : ''].join(' ');
    const col = (v) => (Math.abs(v) > 25 ? 'st-bad' : '');
    return `<tr data-ch="${c}" class="${cls}"><td class="mono">${c}</td><td class="n ${col(st.crown)}">${fmt(st.crown, 0, '')}</td><td class="n ${col(st.span)}">${fmt(st.span, 0, '')}</td></tr>`;
  }).join('');
  $('secTable').onclick = (e) => { const tr = e.target.closest('tr[data-ch]'); if (tr) setSection(Number(tr.dataset.ch)); };
}

// ====================================================================== unrolled block map
let mapView = null;
function setupMap() {
  segInit('mapSeg', (v) => { state.map.ch = Number(v); renderLegend(); drawMap(); });
  const bar = $('mapSeg').parentElement;
  const ext = document.createElement('div');
  ext.className = 'seg'; ext.id = 'mapExt'; ext.hidden = true;
  ext.innerHTML = '<button data-v="detail" aria-pressed="true">Detail Ch 10–20</button><button data-v="full">Full 100 m</button>';
  bar.appendChild(ext);
  segInit('mapExt', (v) => {
    state.map.extent = v;
    const an = $('mapSeg').querySelector('[data-v="2"]'); an.disabled = v === 'full';
    if (v === 'full' && state.map.ch === 2) { state.map.ch = 1; setPressed('mapSeg', 1); renderLegend(); }
    drawMap();
  });
  const c = $('mapCanvas');
  new ResizeObserver(() => { if (state.route === 'blocks') drawMap(); }).observe(c);
  c.addEventListener('mousemove', (e) => {
    const h = mapHit(e); if (!h) { hideTip(); return; }
    const b = h.block;
    const vm = (state.map.extent === 'full' ? grid : gridDetail).at(1, h.s, h.ch), vs = (state.map.extent === 'full' ? grid : gridDetail).at(0, h.s, h.ch);
    showTip(e, `<b>${b ? `Block ${esc(b.label)}` : geom.chainage(h.ch)}</b><div class="r"><span class="m">Chainage</span><span>${h.ch.toFixed(2)} m</span></div>
      <div class="r"><span class="m">Perimeter s</span><span>${h.s.toFixed(2)} m · ${geom.zone(h.s)}</span></div>
      <div class="r"><span class="m">Measured</span><span>${fmt(vm)}</span></div><div class="r"><span class="m">Synthetic</span><span>${fmt(vs)}</span></div>
      ${b?.a?.status ? `<div class="r"><span class="m">Analysis</span><span>${b.a.status === 'spall' ? 'spall' : 'review'}</span></div>` : ''}`);
  });
  c.addEventListener('mouseleave', hideTip);
  c.addEventListener('click', (e) => {
    const h = mapHit(e); if (!h) return;
    if (h.block) { location.hash = '#/viewer'; selectBlock(h.block.id, true); }
    else { location.hash = '#/viewer'; flyToLining(h.s, h.ch, 3); }
  });
}
function mapHit(e) {
  if (!mapView) return null;
  const r = e.target.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  const ch = mapView.c0 + (px - mapView.x0) / mapView.k, s = (mapView.y0 - py) / mapView.ky;
  if (ch < mapView.c0 || ch > mapView.c1 || s < 0 || s > geom.S) return null;
  const block = state.map.extent === 'detail' ? blocks.find((b) => ch >= b.y[0] && ch < b.y[1] && s >= b.s[0] && s < b.s[1]) : null;
  return { ch, s, block };
}
function drawMap() {
  const c = $('mapCanvas'), dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (!w || !h) return;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  g.font = '11px Roboto, Arial, sans-serif';
  const full = state.map.extent === 'full', src = full ? grid : gridDetail;
  const c0 = src.ch0, c1 = src.ch0 + src.ny * src.ds;
  const padL = 60, padR = 70, padT = 56, padB = 40;
  let k = Math.min((w - padL - padR) / (c1 - c0), (h - padT - padB) / geom.S), ky = k;
  if (full) { k = (w - padL - padR) / (c1 - c0); ky = Math.min((h - padT - padB) / geom.S, k * 6); }
  const x0 = padL, y0 = padT + geom.S * ky;
  mapView = { x0, y0, k, ky, c0, c1 };
  const X = (ch) => x0 + (ch - c0) * k, Y = (s) => y0 - s * ky;
  if (state.map.ch !== 2) {
    const off = document.createElement('canvas'); off.width = src.ny; off.height = src.ns;
    const ox = off.getContext('2d'), img = ox.createImageData(src.ny, src.ns), rgba = new Uint8Array(src.ns * src.ny * 4);
    src.paint(rgba, state.map.ch, state.scale);
    for (let i = 0; i < src.ns; i++) img.data.set(rgba.subarray(i * src.ny * 4, (i + 1) * src.ny * 4), (src.ns - 1 - i) * src.ny * 4);
    ox.putImageData(img, 0, 0);
    g.imageSmoothingEnabled = full;
    g.drawImage(off, X(c0), Y(src.ns * src.ds), src.ny * src.ds * k, src.ns * src.ds * ky);
  }
  if (!full) {
    const selId = state.sel?.type === 'block' ? state.sel.id : -1;
    for (const b of blocks) {
      const rx = X(b.y[0]), ry = Y(b.s[1]), rw = (b.y[1] - b.y[0]) * k, rh = (b.s[1] - b.s[0]) * ky;
      if (state.map.ch === 2) {
        const a = b.a;
        g.fillStyle = !a ? '#f5f7f8' : a.status === 'spall' ? '#d32f2f' : a.status ? '#ffa726' : a.deformed ? '#5b8def' : '#e3e7ea';
        g.fillRect(rx, ry, rw, rh);
      }
      g.strokeStyle = state.map.ch === 2 ? '#fff' : 'rgba(255,255,255,.7)'; g.lineWidth = 0.8; g.strokeRect(rx, ry, rw, rh);
      if (b.id === selId) { g.strokeStyle = '#2196f3'; g.lineWidth = 2.5; g.strokeRect(rx, ry, rw, rh); }
    }
    for (const d of defects.deformations) { g.strokeStyle = '#311b92'; g.setLineDash([4, 3]); g.lineWidth = 1.4; g.beginPath(); g.arc(X(d.y), Y(d.s), 0.25 * k, 0, Math.PI * 2); g.stroke(); g.setLineDash([]); g.fillStyle = '#311b92'; g.fillText(`D${d.id}`, X(d.y) + 0.27 * k, Y(d.s) - 0.2 * k); }
    for (const s of defects.spalls) { g.strokeStyle = '#000'; g.lineWidth = 1.3; const x = X(s.centre_y), y = Y(s.centre_s); g.beginPath(); g.moveTo(x - 4, y - 4); g.lineTo(x + 4, y + 4); g.moveTo(x + 4, y - 4); g.lineTo(x - 4, y + 4); g.stroke(); }
  } else {
    const sq = defects.squeeze;
    g.strokeStyle = '#263238'; g.setLineDash([5, 4]); g.strokeRect(X(sq.ch0), Y(geom.S), (sq.ch1 - sq.ch0) * k, geom.S * ky); g.setLineDash([]);
    g.fillStyle = '#263238'; g.fillText('squeezed zone', X(sq.ch0) + 4, Y(geom.S) - 6);
    g.strokeStyle = '#1565c0'; g.strokeRect(X(meta.detail.ch0), Y(geom.S), (meta.detail.ch1 - meta.detail.ch0) * k, geom.S * ky);
    g.fillStyle = '#1565c0'; g.fillText('detail scan', X(meta.detail.ch0) + 4, Y(geom.S) - 6);
  }
  // axes
  g.fillStyle = '#546e7a'; g.strokeStyle = '#90a4ae'; g.lineWidth = 1;
  for (const [sv, lab] of [[0, 'left wall foot'], [geom.sA0, 'springing'], [geom.sCrown, 'crown'], [geom.sA1, 'springing'], [geom.S, 'right wall foot']]) {
    g.setLineDash([2, 3]); g.beginPath(); g.moveTo(X(c0), Y(sv)); g.lineTo(X(c1), Y(sv)); g.stroke(); g.setLineDash([]);
    g.fillText(lab, X(c1) + 6, Y(sv) + 4);
    g.textAlign = 'right'; g.fillText(`${sv.toFixed(1)}`, X(c0) - 6, Y(sv) + 4); g.textAlign = 'left';
  }
  g.textAlign = 'center';
  const step = full ? 10 : 1;
  for (let ch = Math.ceil(c0); ch <= c1 + 1e-6; ch += step) g.fillText(`${ch}`, X(ch), Y(0) + 16);
  g.fillText('chainage (m)', (X(c0) + X(c1)) / 2, Y(0) + 32);
  g.save(); g.translate(16, (Y(0) + Y(geom.S)) / 2); g.rotate(-Math.PI / 2); g.fillText('perimeter s (m) from left wall foot', 0, 0); g.restore();
  g.textAlign = 'left';
}

// ====================================================================== data page
function renderData() {
  const sq = meta.squeeze;
  $('datasheet').innerHTML = `<div class="g2">
  <div class="card"><div class="ch"><h3>About this data</h3></div><div class="in top">
    <p>A <b>synthetic</b> laser scan of a 100 m single-lane road tunnel with a masonry lining: 2.0 m vertical walls and a semicircular arch of 2.5 m radius, 5.0 m span. The alignment runs straight for 30 m, then a 25 m left-hand curve (R 250 m), a 15 m straight and a 30 m right-hand curve (R 300 m).</p>
    <ul>
      <li><b>Point spacing</b>: 5 cm along the whole tunnel. Ch 10–20 is a 2 cm detail scan with 890 mapped masonry blocks, 5 local deformations (50 cm Ø, 50 mm deep) and 14 spalls.</li>
      <li><b>Squeezed zone</b>, Ch ${sq.ch0}–${sq.ch1}: the crown drops ${sq.crown_drop_mm} mm and the walls move outward by up to ${sq.side_out_mm} mm at the springings, fading to zero at the wall foot. The ends taper over ${sq.taper} m.</li>
      <li><b>Deviation</b> is measured along the normal of the ideal surface: + is outward (behind the design surface), − is inward (into the tunnel space).</li>
      <li>Every point carries its <b>measured deviation</b>, the <b>synthetic deviation</b> (the ground truth that was applied), its class (block face, mortar joint, road) and, in the detail scan, its masonry block id.</li>
    </ul>
    <p>Generated by <code>tools/generate_tunnel.py</code> and <code>tools/generate_long_tunnel.py</code>, then converted for the web by <code>tools/build_web_data.py</code>. The viewer streams the cloud as an LOD octree (${meta.maxLevel + 1} levels, ${fmtN(meta.points)} points).</p>
  </div></div>
  <div class="stack">
    <div class="card"><div class="ch"><h3>Downloads</h3></div><div class="in top"><div class="dl">
      <a href="downloads/tunnel_100m_pointcloud.ply" download>tunnel_100m_pointcloud.ply <span>whole tunnel · binary PLY · 31 MB</span></a>
      <a href="downloads/tunnel_pointcloud.ply" download>tunnel_pointcloud.ply <span>2 cm detail scan, local coordinates · 16 MB</span></a>
      <a href="downloads/block_map.csv" download>block_map.csv <span>890 blocks: bounds, 3D corners, normal, neighbours</span></a>
      <a href="downloads/block_analysis.csv" download>block_analysis.csv <span>per-block fit, loss and status</span></a>
      <a href="downloads/defects_ground_truth.json" download>defects_ground_truth.json <span>deformations and spalls</span></a>
    </div></div></div>
    <div class="card"><div class="ch"><h3>Using the viewer</h3></div><div class="in top"><ul>
      <li><b>3D</b>: switch the point cloud colour between RGB and the deviation heat maps. Show the ideal surface as a heat map, plain or wireframe. Crop by chainage, or cut away the right half.</li>
      <li><b>Measure</b>: distance (D), height (H), deviation at a point (P) and profile (X). Points snap to the nearest scan point.</li>
      <li><b>Cross-sections</b>: step through the sections at 5 m spacing with ← →, exaggerate the deviation and compare the scan with the synthetic truth. The longitudinal profile plots the crown and springing movement along the tunnel.</li>
      <li><b>Block map</b>: the unrolled lining. Click a block to inspect its face points on their own.</li>
    </ul></div></div>
  </div></div>`;
}

// ====================================================================== routing & loop
function route() {
  const parts = location.hash.replace(/^#\/?/, '').split('/');
  const r = ['viewer', 'sections', 'blocks', 'data'].includes(parts[0]) ? parts[0] : 'viewer';
  state.route = r;
  document.querySelector('.app').dataset.route = r;
  for (const a of document.querySelectorAll('.rail a')) a.classList.toggle('on', a.dataset.route === r);
  for (const b of $('tabs').querySelectorAll('button')) b.setAttribute('aria-selected', String(b.dataset.route === r));
  $('ws').hidden = !(r === 'viewer' || r === 'blocks');
  $('wsSections').hidden = r !== 'sections';
  $('datasheet').hidden = r !== 'data';
  $('ws').classList.toggle('no-panel', r === 'blocks');
  $('view3d').hidden = r !== 'viewer';
  $('unrolled').hidden = r !== 'blocks';
  $('mapSeg').hidden = r !== 'blocks';
  $('mapExt').hidden = r !== 'blocks';
  $('help').hidden = r !== 'viewer';
  $('status').hidden = r !== 'viewer';
  $('loading').hidden = r !== 'viewer';
  $('chip').innerHTML = r === 'blocks' ? '<b>Unrolled lining</b> · left wall foot at the bottom, crown in the middle' : '<b>Lining deviation</b> · point cloud vs ideal surface';
  if (r === 'sections') {
    if (parts[1] && !Number.isNaN(Number(parts[1]))) { state.sec.ch = Math.min(100, Math.max(0, Number(parts[1]))); }
    $('secSlider').value = state.sec.ch;
    requestAnimationFrame(drawSec);
  }
  if (r === 'blocks') requestAnimationFrame(drawMap);
  if (r === 'viewer') requestAnimationFrame(resize3D);
  renderLegend();
  state.dirty = true;
}
$('tabs').addEventListener('click', (e) => { const b = e.target.closest('[data-route]'); if (b) location.hash = `#/${b.dataset.route}`; });

let lastStatus = 0;
function loop(now) {
  requestAnimationFrame(loop);
  if (state.route !== 'viewer') return;
  const anim = stepAnim(now);
  const moving = controls.update() || anim;
  if (!(state.dirty || moving)) return;
  state.dirty = false;
  octree.update(camera, renderer.domElement.height);
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
  if (octree.loadingCount > 0) state.dirty = true;
  if (octree.visiblePoints > 0) $('loading').classList.add('done');
  if (now - lastStatus > 300) {
    lastStatus = now;
    const d = geom.describe(controls.target);
    $('status').innerHTML = `<span>Drawing <b>${fmtN(octree.visiblePoints)}</b> pts</span><span>${octree.loadingCount ? `<b>${octree.loadingCount}</b> loading` : `${(octree.bytesLoaded / 1e6).toFixed(1)} MB loaded`}</span><span>Target Ch <b>${d.ch.toFixed(1)}</b> m</span>`;
  }
}

init();
