// Tunnel design geometry (profile + curved alignment), colour ramps and the 'ideal' surface model.
//
// Local profile coordinates: xl across (0 = centreline, + right), z up (0 = wall foot).
// ch = chainage along the alignment. s = developed perimeter from the left wall foot over the
// crown to the right wall foot. d = deviation along the outward normal (+ = behind the ideal
// surface, into the lining). World = centre(ch) + xl * right(ch), z unchanged.
import * as THREE from 'three';

export class TunnelGeometry {
  constructor({ halfWidth, wallHeight, radius, length }, alignment = null) {
    this.hw = halfWidth; this.H = wallHeight; this.R = radius; this.L = length;
    this.sA0 = this.H; this.sA1 = this.H + Math.PI * this.R; this.S = 2 * this.H + Math.PI * this.R;
    this.sCrown = this.S / 2;
    this.segs = alignment || [{ type: 'straight', ch0: 0, length, x0: 0, y0: 0, a0: 0, k: 0 }];
  }
  // ------------------------------------------------ alignment
  _seg(ch) {
    let s = this.segs[0];
    for (const g of this.segs) if (ch >= g.ch0) s = g;
    return s;
  }
  centre(ch) {
    const g = this._seg(ch), d = ch - g.ch0;
    if (!g.k) return { x: g.x0 - Math.sin(g.a0) * d, y: g.y0 + Math.cos(g.a0) * d, a: g.a0 };
    const a = g.a0 + g.k * d;
    return { x: g.x0 + (Math.cos(a) - Math.cos(g.a0)) / g.k, y: g.y0 + (Math.sin(a) - Math.sin(g.a0)) / g.k, a };
  }
  /** World point from local (xl, ch, z). */
  localToWorld(xl, ch, z) {
    const c = this.centre(ch);
    return new THREE.Vector3(c.x + xl * Math.cos(c.a), c.y + xl * Math.sin(c.a), z);
  }
  /** World → {ch, xl, z}: station and offset on the alignment. */
  worldToLocal(x, y, z) {
    let best = null;
    for (const g of this.segs) {
      let ch;
      if (!g.k) {
        ch = g.ch0 + (x - g.x0) * -Math.sin(g.a0) + (y - g.y0) * Math.cos(g.a0);
      } else {
        const ox = g.x0 - Math.cos(g.a0) / g.k, oy = g.y0 - Math.sin(g.a0) / g.k;
        const a = Math.atan2(g.k * (y - oy), g.k * (x - ox));
        let da = a - g.a0; da = Math.atan2(Math.sin(da), Math.cos(da));
        ch = g.ch0 + da / g.k;
      }
      const inside = ch >= g.ch0 - 1e-6 && ch <= g.ch0 + g.length + 1e-6;
      const c = this.centre(Math.min(Math.max(ch, g.ch0), g.ch0 + g.length));
      const xl = (x - c.x) * Math.cos(c.a) + (y - c.y) * Math.sin(c.a);
      const along = (x - c.x) * -Math.sin(c.a) + (y - c.y) * Math.cos(c.a);
      const err = Math.abs(along) + (inside ? 0 : 1);
      if (!best || err < best.err) best = { ch: inside ? ch : Math.min(Math.max(ch, g.ch0), g.ch0 + g.length) + along, xl, z, err };
    }
    return best;
  }
  // ------------------------------------------------ profile
  /** Local (xl, z) on the ideal profile at s, offset d along the outward normal (nx, nz). */
  profile(s, d = 0) {
    let x, z, nx, nz;
    if (s <= this.sA0) { x = -this.hw; z = s; nx = -1; nz = 0; }
    else if (s >= this.sA1) { x = this.hw; z = this.S - s; nx = 1; nz = 0; }
    else {
      const th = Math.PI - (s - this.sA0) / this.R;
      nx = Math.cos(th); nz = Math.sin(th); x = this.R * nx; z = this.H + this.R * nz;
    }
    return { x: x + d * nx, z: z + d * nz, nx, nz };
  }
  /** Local (xl, z) → {s, d}. */
  unroll(xl, z) {
    if (z <= this.H) return xl < 0 ? { s: z, d: -xl - this.hw } : { s: this.S - z, d: xl - this.hw };
    const th = Math.atan2(z - this.H, xl);
    return { s: this.sA0 + (Math.PI - th) * this.R, d: Math.hypot(xl, z - this.H) - this.R };
  }
  /** World point on the ideal surface. */
  surfacePoint(s, ch, d = 0) { const p = this.profile(s, d); return this.localToWorld(p.x, ch, p.z); }
  /** World → full description {ch, xl, z, s, d}. */
  describe(v) { const l = this.worldToLocal(v.x, v.y, v.z); return { ...l, ...this.unroll(l.xl, l.z) }; }
  zone(s) { return s < this.sA0 ? 'Left wall' : s > this.sA1 ? 'Right wall' : (Math.abs(s - this.sCrown) < 0.6 ? 'Crown' : s < this.sCrown ? 'Left arch' : 'Right arch'); }
  chainage(ch) { return `0+${ch.toFixed(3).padStart(7, '0')}`; }
}

// ------------------------------------------------------------------ colour ramps (match the shader)
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const DIV = [[0.17, 0.33, 0.70], [0.45, 0.68, 0.82], [0.94, 0.94, 0.92], [0.96, 0.43, 0.26], [0.65, 0.0, 0.15]];
function ramp(stops, t) {
  t = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t));
  return mix(stops[i], stops[i + 1], t - i);
}
/** mm deviation → rgb 0..1 (blue = in front of / inside the ideal surface, red = behind it). */
export const divColor = (mm, scale) => ramp(DIV, (mm / scale + 1) / 2);
export const css = (c) => `rgb(${c.map((v) => Math.round(v * 255)).join(',')})`;

// ------------------------------------------------------------------ deviation grid on the unrolled lining
export class SurfaceGrid {
  static async load(url, meta) {
    const buf = await fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.arrayBuffer(); });
    return new SurfaceGrid(new Int16Array(buf), meta);
  }
  constructor(data, { ns, ny, ds, ch0 = 0 }) { this.data = data; this.ns = ns; this.ny = ny; this.ds = ds; this.ch0 = ch0; }
  /** channel 0 synthetic, 1 measured; mm or NaN. i = perimeter cell, j = chainage cell. */
  get(ch, i, j) { const v = this.data[ch * this.ns * this.ny + i * this.ny + j]; return v === -32768 ? NaN : v / 10; }
  at(ch, s, chain) {
    const i = Math.floor(s / this.ds), j = Math.floor((chain - this.ch0) / this.ds);
    if (i < 0 || j < 0 || i >= this.ns || j >= this.ny) return NaN;
    return this.get(ch, i, j);
  }
  paint(rgba, ch, scale, { neutral = [0.88, 0.9, 0.92], nodata = [0.78, 0.81, 0.84] } = {}) {
    const { ns, ny } = this;
    for (let i = 0; i < ns; i++) for (let j = 0; j < ny; j++) {
      const v = this.get(ch, i, j);
      const c = Number.isNaN(v) ? nodata : (ch === 0 && Math.abs(v) < 0.5) ? neutral : divColor(v, scale);
      const k = (i * ny + j) * 4;
      rgba[k] = c[0] * 255; rgba[k + 1] = c[1] * 255; rgba[k + 2] = c[2] * 255; rgba[k + 3] = 255;
    }
  }
}

// ------------------------------------------------------------------ chainage / cut-away clipping for meshes
export const clipUniforms = { uCh0: { value: 0 }, uCh1: { value: 1e9 }, uCut: { value: 1e9 } };
function clipPatch(mat) {
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, clipUniforms);
    sh.vertexShader = 'attribute vec2 clip;\nvarying vec2 vClip;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvClip = clip;');
    sh.fragmentShader = 'uniform float uCh0;\nuniform float uCh1;\nuniform float uCut;\nvarying vec2 vClip;\n'
      + sh.fragmentShader.replace('void main() {', 'void main() {\n  if (vClip.x < uCh0 || vClip.x > uCh1 || vClip.y > uCut) discard;');
  };
  return mat;
}

// ------------------------------------------------------------------ ideal surface model
export class IdealSurface extends THREE.Group {
  constructor(geom, grid) {
    super();
    this.geom = geom; this.grid = grid;
    const segS = 240, segY = Math.round(geom.L / 0.5);
    const pos = [], uv = [], clip = [], idx = [];
    for (let i = 0; i <= segS; i++) {
      const s = (i / segS) * geom.S;
      const p = geom.profile(s);
      for (let j = 0; j <= segY; j++) {
        const ch = (j / segY) * geom.L;
        const w = geom.localToWorld(p.x, ch, p.z);
        pos.push(w.x, w.y, w.z); uv.push((ch - grid.ch0) / (grid.ny * grid.ds), s / (grid.ns * grid.ds)); clip.push(ch, p.x);
      }
    }
    for (let i = 0; i < segS; i++) for (let j = 0; j < segY; j++) {
      const a = i * (segY + 1) + j, b = a + segY + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setAttribute('clip', new THREE.Float32BufferAttribute(clip, 2));
    g.setIndex(idx);
    g.computeVertexNormals();

    this.rgba = new Uint8Array(grid.ns * grid.ny * 4);
    this.texture = new THREE.DataTexture(this.rgba, grid.ny, grid.ns, THREE.RGBAFormat);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;

    this.heatMat = clipPatch(new THREE.MeshBasicMaterial({ map: this.texture, side: THREE.DoubleSide, transparent: true, opacity: 0.9 }));
    this.plainMat = clipPatch(new THREE.MeshLambertMaterial({ color: 0xbfd3e3, side: THREE.DoubleSide, transparent: true, opacity: 0.9, emissive: 0x2a3b48 }));
    this.mesh = new THREE.Mesh(g, this.heatMat);
    this.mesh.renderOrder = 1;
    this.add(this.mesh);

    // wireframe: rings every 1 m and longitudinal lines every ~0.5 m of perimeter
    const lp = [], lc = [];
    const push = (s, ch) => { const p = geom.profile(s), w = geom.localToWorld(p.x, ch, p.z); lp.push(w.x, w.y, w.z); lc.push(ch, p.x); };
    for (let ch = 0; ch <= geom.L + 1e-6; ch += 1) for (let i = 0; i < 96; i++) { push((i / 96) * geom.S, ch); push(((i + 1) / 96) * geom.S, ch); }
    const nLong = Math.round(geom.S / 0.5);
    for (let k = 0; k <= nLong; k++) for (let j = 0; j < segY; j++) { push((k / nLong) * geom.S, (j / segY) * geom.L); push((k / nLong) * geom.S, ((j + 1) / segY) * geom.L); }
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.Float32BufferAttribute(lp, 3));
    lg.setAttribute('clip', new THREE.Float32BufferAttribute(lc, 2));
    this.wire = new THREE.LineSegments(lg, clipPatch(new THREE.LineBasicMaterial({ color: 0x1e88e5, transparent: true, opacity: 0.5 })));
    this.wire.visible = false;
    this.add(this.wire);

    // road strip (design level) for context
    const rp = [], rc = [], ri = [];
    for (let j = 0; j <= segY; j++) {
      const ch = (j / segY) * geom.L;
      for (const xl of [-geom.hw, geom.hw]) { const w = geom.localToWorld(xl, ch, 0); rp.push(w.x, w.y, w.z); rc.push(ch, xl); }
      if (j < segY) ri.push(2 * j, 2 * j + 1, 2 * j + 2, 2 * j + 1, 2 * j + 3, 2 * j + 2);
    }
    const rg = new THREE.BufferGeometry();
    rg.setAttribute('position', new THREE.Float32BufferAttribute(rp, 3));
    rg.setAttribute('clip', new THREE.Float32BufferAttribute(rc, 2));
    rg.setIndex(ri);
    this.road = new THREE.Mesh(rg, clipPatch(new THREE.MeshBasicMaterial({ color: 0x9aa5ad, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false })));
    this.add(this.road);

    this.style = 'heat'; this.channel = 0; this.devScale = 50;
    this.repaint();
  }
  repaint() { this.grid.paint(this.rgba, this.channel, this.devScale); this.texture.needsUpdate = true; }
  setStyle(style) {
    this.style = style;
    this.mesh.visible = style !== 'wire';
    this.wire.visible = style === 'wire';
    this.mesh.material = style === 'plain' ? this.plainMat : this.heatMat;
  }
  setOpacity(o) {
    for (const m of [this.heatMat, this.plainMat]) { m.opacity = o; m.depthWrite = o > 0.97; m.transparent = o <= 0.97; m.needsUpdate = true; }
  }
}

/** Ideal profile ring at chainage ch (world coordinates). */
export function profileLine(geom, ch, color = 0xff8f00, opacity = 1) {
  const pts = [];
  for (let i = 0; i <= 160; i++) pts.push(geom.surfacePoint((i / 160) * geom.S, ch));
  pts.push(geom.localToWorld(-geom.hw, ch, 0));
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity }));
  line.renderOrder = 30;
  return line;
}

/** Points of the cloud within ±tol of chainage ch: [{xl, z, s, d, dev, synth, cls}] (needs loaded nodes). */
export function sectionPoints(octree, geom, ch, tol = 0.025) {
  const c = geom.centre(ch);
  const box = new THREE.Box3(new THREE.Vector3(c.x - 3.5, c.y - 3.5, -1), new THREE.Vector3(c.x + 3.5, c.y + 3.5, 6));
  const ca = Math.cos(c.a), sa = Math.sin(c.a);
  const out = [];
  octree.forEachLoaded((x, y, z, dev, synth, cls) => {
    const along = (x - c.x) * -sa + (y - c.y) * ca;
    if (Math.abs(along) > tol) return;
    const xl = (x - c.x) * ca + (y - c.y) * sa;
    const u = cls > 0 ? geom.unroll(xl, z) : { s: NaN, d: NaN };
    out.push({ xl, z, s: u.s, d: u.d * 1000, dev: dev / 10, synth: synth / 10, cls });
  }, box);
  return out;
}
