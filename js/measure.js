// Measurement tools: distance, height (vertical / horizontal offset), point deviation and
// cross-section profile. Picks snap to the nearest scan point (PointCloudOctree.pick).
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { profileLine } from './tunnel.js';

const TOOLS = {
  distance: { clicks: 2, label: 'Distance', hint: 'click two points' },
  height: { clicks: 2, label: 'Height', hint: 'click two points: vertical and horizontal offset' },
  point: { clicks: 1, label: 'Deviation', hint: 'click a point: coordinates and deviation from the ideal surface' },
  profile: { clicks: 1, label: 'Profile', hint: 'click the lining: cross-section at that chainage' },
};

function label(text, cls = '') {
  const el = document.createElement('div');
  el.className = `m-label ${cls}`;
  el.textContent = text;
  return new CSS2DObject(el);
}

export class Measurements {
  constructor({ scene, geom, onChange, onProfile }) {
    this.geom = geom;
    this.group = new THREE.Group();
    this.group.renderOrder = 30;
    scene.add(this.group);
    this.items = [];
    this.tool = null;
    this.pending = [];
    this.onChange = onChange;
    this.onProfile = onProfile;
    this.counter = {};
    this.dotMat = new THREE.SpriteMaterial({ map: this._dotTexture('#5c4bd6'), depthTest: false, sizeAttenuation: false });
    this.hoverMat = new THREE.SpriteMaterial({ map: this._dotTexture('#2196f3'), depthTest: false, sizeAttenuation: false, opacity: 0.9, transparent: true });
    this.lineMat = new THREE.LineBasicMaterial({ color: 0x5c4bd6, depthTest: false, transparent: true });
    this.dashMat = new THREE.LineDashedMaterial({ color: 0x5c4bd6, depthTest: false, transparent: true, dashSize: 0.06, gapSize: 0.04 });
    this.hover = new THREE.Sprite(this.hoverMat);
    this.hover.scale.setScalar(0.018);
    this.hover.renderOrder = 32;
    this.hover.visible = false;
    this.group.add(this.hover);
    this.preview = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), this.dashMat);
    this.preview.renderOrder = 31;
    this.preview.visible = false;
    this.group.add(this.preview);
  }

  _dotTexture(color) {
    const c = document.createElement('canvas'); c.width = c.height = 32;
    const g = c.getContext('2d');
    g.fillStyle = '#fff'; g.beginPath(); g.arc(16, 16, 14, 0, Math.PI * 2); g.fill();
    g.fillStyle = color; g.beginPath(); g.arc(16, 16, 10, 0, Math.PI * 2); g.fill();
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
  }
  _dot(p) { const s = new THREE.Sprite(this.dotMat); s.position.copy(p); s.scale.setScalar(0.014); s.renderOrder = 33; return s; }
  _line(pts, mat = this.lineMat) {
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat);
    if (mat === this.dashMat) l.computeLineDistances();
    l.renderOrder = 31; return l;
  }

  get info() { return this.tool ? TOOLS[this.tool] : null; }

  setTool(tool) {
    this.tool = this.tool === tool ? null : tool;
    this.cancelPending();
    this.onChange?.();
  }

  cancelPending() {
    for (const o of this.pendingObjs || []) this.group.remove(o);
    this.pendingObjs = [];
    this.pending = [];
    this.preview.visible = false;
  }

  /** Mouse moved over hit (or null). */
  hoverAt(hit) {
    this.hover.visible = !!(this.tool && hit);
    if (hit) this.hover.position.copy(hit.point);
    if (this.pending.length && hit) {
      const a = this.pending[0].point;
      this.preview.geometry.setFromPoints([a, hit.point]);
      this.preview.computeLineDistances();
      this.preview.visible = true;
    } else this.preview.visible = false;
  }

  /** A click while a tool is active. */
  click(hit) {
    if (!this.tool || !hit) return;
    this.pending.push(hit);
    const d = this._dot(hit.point);
    this.group.add(d); this.pendingObjs.push(d);
    if (this.pending.length < TOOLS[this.tool].clicks) return;
    const objs = this.pendingObjs; this.pendingObjs = [];
    const pts = this.pending; this.pending = [];
    this.preview.visible = false;
    this._finish(this.tool, pts, objs);
  }

  _name(tool) { this.counter[tool] = (this.counter[tool] || 0) + 1; return `${TOOLS[tool].label} ${this.counter[tool]}`; }

  _finish(tool, pts, objs) {
    const item = { id: crypto.randomUUID(), tool, name: this._name(tool), objs, pts: pts.map((h) => h.point.clone()) };
    const add = (o) => { this.group.add(o); objs.push(o); };
    if (tool === 'distance') {
      const [a, b] = item.pts;
      const dist = a.distanceTo(b);
      add(this._line([a, b]));
      const l = label(`${dist.toFixed(3)} m`); l.position.lerpVectors(a, b, 0.5); add(l);
      item.value = `${dist.toFixed(3)} m`;
      item.detail = `ΔX ${(b.x - a.x).toFixed(3)} · ΔY ${(b.y - a.y).toFixed(3)} · ΔZ ${(b.z - a.z).toFixed(3)} m`;
    } else if (tool === 'height') {
      const [a, b] = item.pts;
      const c = new THREE.Vector3(a.x, a.y, b.z);
      add(this._line([a, c], this.dashMat)); add(this._line([c, b], this.dashMat)); add(this._line([a, b]));
      const dz = b.z - a.z, dh = Math.hypot(b.x - a.x, b.y - a.y);
      const l1 = label(`↕ ${Math.abs(dz).toFixed(3)} m`); l1.position.lerpVectors(a, c, 0.5); add(l1);
      const l2 = label(`↔ ${dh.toFixed(3)} m`); l2.position.lerpVectors(c, b, 0.5); add(l2);
      item.value = `${dz >= 0 ? '+' : '−'}${Math.abs(dz).toFixed(3)} m`;
      item.detail = `vertical ${Math.abs(dz).toFixed(3)} m · horizontal ${dh.toFixed(3)} m · slope ${a.distanceTo(b).toFixed(3)} m`;
    } else if (tool === 'point') {
      const h = pts[0];
      const u = this.geom.describe(h.point);
      const lining = h.cls > 0;
      const dmm = lining ? h.dev / 10 : NaN;
      const l = label(lining ? `${dmm >= 0 ? '+' : ''}${dmm.toFixed(1)} mm` : `z ${h.point.z.toFixed(3)} m`, 'dev');
      l.position.copy(h.point); add(l);
      item.value = lining ? `${dmm >= 0 ? '+' : ''}${dmm.toFixed(1)} mm` : `z ${h.point.z.toFixed(3)}`;
      item.detail = lining
        ? `Ch ${this.geom.chainage(u.ch)} · s ${u.s.toFixed(3)} m · ${['road', 'block face', 'mortar joint'][h.cls]}${h.block !== 65535 ? ` · block ${h.block}` : ''}${h.synth ? ` · synthetic ${h.synth} mm` : ''}`
        : `road · x ${h.point.x.toFixed(3)} y ${h.point.y.toFixed(3)} m`;
      item.hit = { ...h, point: h.point.clone(), s: u.s, ch: u.ch };
    } else if (tool === 'profile') {
      const y = this.geom.describe(pts[0].point).ch;
      for (const o of objs) this.group.remove(o);
      objs.length = 0;
      add(profileLine(this.geom, y));
      const l = label(`Ch ${this.geom.chainage(y)}`, 'prof'); l.position.copy(this.geom.surfacePoint(this.geom.sCrown, y)); add(l);
      item.y = y;
      item.value = `Ch ${y.toFixed(2)} m`;
      item.detail = 'opens in Cross-sections';
    }
    this.items.push(item);
    this.onChange?.();
    if (tool === 'profile') this.onProfile?.(item);
  }

  remove(id) {
    const i = this.items.findIndex((m) => m.id === id);
    if (i < 0) return;
    for (const o of this.items[i].objs) { this.group.remove(o); if (o.element) o.element.remove(); }
    this.items.splice(i, 1);
    this.onChange?.();
  }

  clear() {
    for (const m of [...this.items]) this.remove(m.id);
    this.cancelPending();
    this.counter = {};
    this.onChange?.();
  }
}
