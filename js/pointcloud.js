// Streaming LOD point cloud renderer (from the Aldar scan viewer), extended for the
// tunnel data built by tools/build_web_data.py: every point also carries its measured
// deviation from the ideal surface, the synthetic defect depth, a class and a block id.
//
// Each frame (only when the camera moves or data arrives) the octree is traversed
// in order of projected screen size. Nodes are drawn until the point budget is
// reached; anything missing is fetched in the same priority order. Nodes that
// have not been visible for a while are evicted (LRU) to keep GPU memory bounded.
import * as THREE from 'three';

const VN_WIDTH = 2048;

const VERT = /* glsl */ `
  attribute vec3 rgb;
  attribute float intensity;
  attribute float dev;     // 0.1 mm, + = behind the ideal surface; -32768 = none
  attribute float synth;   // 0.1 mm, signed (ground truth)
  attribute float cls;     // 0 road, 1 block face, 2 mortar joint
  attribute float block;   // 65535 = none
  uniform float uDevScale; // mm at the ends of the colour ramp
  uniform float uJointGrey;
  uniform float uSelBlock;
  uniform float uCutX;     // hide points this far right of the centreline (m)
  uniform float uCX[202];  // centreline x at world y = 0, 0.5, 1, ... (curved alignment)
  float centreX(float y) {
    float f = clamp(y / 0.5, 0.0, 200.0);
    int i = int(floor(f));
    return mix(uCX[i], uCX[min(i + 1, 201)], f - float(i));
  }
  uniform sampler2D uVisibleNodes;
  uniform float uVNStart;
  uniform float uLevel;
  uniform float uRootSpacing;
  uniform float uSizeScale;
  uniform float uProjScale;
  uniform float uMinSize;
  uniform float uMaxSize;
  uniform int uColorMode;
  uniform vec2 uElevRange;
  uniform float uClipZ;
  uniform float uClipZMin;
  uniform vec3 uClipUp;   // crop axis: heights are dot(world, uClipUp) + uClipK (default: world z)
  uniform float uClipK;
  uniform vec3 uTint;
  varying vec3 vColor;

  vec3 ramp(float t) {
    // Perceptually ordered blue -> teal -> yellow ramp for elevation.
    vec3 c0 = vec3(0.16, 0.11, 0.42);
    vec3 c1 = vec3(0.13, 0.40, 0.56);
    vec3 c2 = vec3(0.13, 0.62, 0.53);
    vec3 c3 = vec3(0.48, 0.80, 0.33);
    vec3 c4 = vec3(0.99, 0.91, 0.15);
    t = clamp(t, 0.0, 1.0) * 4.0;
    if (t < 1.0) return mix(c0, c1, t);
    if (t < 2.0) return mix(c1, c2, t - 1.0);
    if (t < 3.0) return mix(c2, c3, t - 2.0);
    return mix(c3, c4, t - 3.0);
  }

  vec3 diverging(float t) { // -1 blue (in front) .. 0 neutral .. +1 red (behind)
    vec3 c0 = vec3(0.17, 0.33, 0.70), c1 = vec3(0.45, 0.68, 0.82), c2 = vec3(0.94, 0.94, 0.92);
    vec3 c3 = vec3(0.96, 0.43, 0.26), c4 = vec3(0.65, 0.0, 0.15);
    t = clamp(t, -1.0, 1.0) * 2.0 + 2.0;
    if (t < 1.0) return mix(c0, c1, t);
    if (t < 2.0) return mix(c1, c2, t - 1.0);
    if (t < 3.0) return mix(c2, c3, t - 2.0);
    return mix(c3, c4, t - 3.0);
  }
  vec3 heat(float t) { // 0 yellow .. 1 dark red
    vec3 c0 = vec3(1.0, 0.88, 0.45), c1 = vec3(0.99, 0.60, 0.25), c2 = vec3(0.90, 0.25, 0.15), c3 = vec3(0.60, 0.0, 0.15);
    t = clamp(t, 0.0, 1.0) * 3.0;
    if (t < 1.0) return mix(c0, c1, t);
    if (t < 2.0) return mix(c1, c2, t - 1.0);
    return mix(c2, c3, t - 2.0);
  }
  vec3 hashColor(float id) {
    vec3 h = fract(sin(vec3(id * 12.9898, id * 78.233, id * 37.719)) * 43758.5453);
    return 0.35 + 0.6 * h;
  }

  // Depth of the deepest drawn node containing this point (Potree's adaptive
  // point size). The visible-node texture stores, per drawn node in breadth-first
  // order, a mask of drawn children and the offset to the first of them.
  float lodDepth(vec3 p) {
    int idx = int(uVNStart + 0.5);
    float depth = uLevel;
    vec3 q = p;
    for (int i = 0; i < 16; i++) {
      vec4 v = texelFetch(uVisibleNodes, ivec2(idx % ${VN_WIDTH}, idx / ${VN_WIDTH}), 0);
      int mask = int(v.r * 255.0 + 0.5);
      ivec3 c = ivec3(step(vec3(0.5), q));
      int child = c.x * 4 + c.y * 2 + c.z;
      if (((mask >> child) & 1) == 0) break;
      int before = 0;
      for (int b = 0; b < 8; b++) {
        if (b < child && ((mask >> b) & 1) == 1) before++;
      }
      idx += int(v.g * 255.0 + 0.5) * 256 + int(v.b * 255.0 + 0.5) + before;
      depth += 1.0;
      q = q * 2.0 - vec3(c);
    }
    return depth;
  }

  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    float h = dot(world.xyz, uClipUp) + uClipK;
    if (h > uClipZ || h < uClipZMin || world.x - centreX(world.y) > uCutX) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0); // outside clip space -> culled
      gl_PointSize = 0.0;
      return;
    }
    vec4 mv = viewMatrix * world;
    gl_Position = projectionMatrix * mv;
    float spacing = uRootSpacing / exp2(lodDepth(position));
    float size = uSizeScale * spacing * uProjScale / max(-mv.z, 1e-3);
    gl_PointSize = clamp(size, uMinSize, uMaxSize);
    float grey = dot(rgb, vec3(0.3, 0.59, 0.11));
    vec3 context = vec3(0.55 + 0.4 * grey);
    if (uColorMode == 0) vColor = rgb;
    else if (uColorMode == 1) vColor = vec3(pow(intensity, 0.7));
    else if (uColorMode == 2) vColor = ramp((world.z - uElevRange.x) / (uElevRange.y - uElevRange.x));
    else if (uColorMode == 4) {
      if (dev < -32000.0) vColor = context * 0.8;
      else if (cls > 1.5 && uJointGrey > 0.5) vColor = vec3(0.78, 0.80, 0.82);
      else vColor = diverging(dev * 0.1 / uDevScale);
    }
    else if (uColorMode == 5) vColor = abs(synth) < 10.0 ? context : diverging(synth * 0.1 / uDevScale);
    else if (uColorMode == 6) vColor = cls < 0.5 ? vec3(0.45, 0.47, 0.5) : cls < 1.5 ? vec3(0.13, 0.59, 0.95) : vec3(1.0, 0.65, 0.15);
    else if (uColorMode == 7) vColor = block > 65534.0 ? context * 0.7 : hashColor(block);
    else vColor = uTint;
    if (abs(block - uSelBlock) < 0.5) vColor = mix(vColor, vec3(0.13, 0.59, 0.95), 0.55) + 0.08;
  }
`;

const FRAG = /* glsl */ `
  varying vec3 vColor;
  void main() {
    #ifdef ROUND_POINTS
      vec2 c = gl_PointCoord * 2.0 - 1.0;
      if (dot(c, c) > 1.0) discard;
    #endif
    gl_FragColor = vec4(vColor, 1.0);
  }
`;

const LEVEL_TINTS = [
  [0.95, 0.35, 0.30], [0.98, 0.62, 0.25], [0.96, 0.86, 0.30], [0.55, 0.85, 0.35],
  [0.30, 0.80, 0.75], [0.35, 0.60, 0.95], [0.60, 0.45, 0.95], [0.90, 0.45, 0.85],
].map((c) => new THREE.Color(...c));

class BinaryHeap {
  constructor() { this.items = []; }
  get size() { return this.items.length; }
  push(node, weight) {
    const a = this.items;
    a.push({ node, weight });
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].weight >= a[i].weight) break;
      [a[p], a[i]] = [a[i], a[p]];
      i = p;
    }
  }
  pop() {
    const a = this.items;
    const top = a[0];
    const last = a.pop();
    if (a.length) {
      a[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < a.length && a[l].weight > a[m].weight) m = l;
        if (r < a.length && a[r].weight > a[m].weight) m = r;
        if (m === i) break;
        [a[m], a[i]] = [a[i], a[m]];
        i = m;
      }
    }
    return top;
  }
}

class OctreeNode {
  constructor(name, count, cube) {
    this.name = name;
    this.level = name.length - 1;
    this.count = count;
    this.children = new Array(8).fill(null);
    this.parent = null;
    let size = cube.size;
    const min = new THREE.Vector3(...cube.min);
    for (let i = 1; i < name.length; i++) {
      const c = name.charCodeAt(i) - 48;
      size /= 2;
      min.x += ((c >> 2) & 1) * size;
      min.y += ((c >> 1) & 1) * size;
      min.z += (c & 1) * size;
    }
    this.min = min;
    this.size = size;
    this.box = new THREE.Box3(min.clone(), min.clone().addScalar(size));
    this.center = this.box.getCenter(new THREE.Vector3());
    this.radius = size * Math.sqrt(3) / 2;
    this.state = 'idle'; // idle | loading | loaded | failed
    this.mesh = null;
    this.lastVisible = 0;
    this.vnIndex = 0;
  }
}

export class PointCloudOctree extends THREE.Group {
  /** resolve(path) → URL lets the caller serve the files from elsewhere (e.g. a local folder). */
  static async load(baseUrl, { resolve = (p) => p } = {}) {
    const [metadata, hierarchy] = await Promise.all([
      fetch(resolve(`${baseUrl}/metadata.json`)).then((r) => { if (!r.ok) throw new Error(`metadata.json: HTTP ${r.status}`); return r.json(); }),
      fetch(resolve(`${baseUrl}/hierarchy.json`)).then((r) => { if (!r.ok) throw new Error(`hierarchy.json: HTTP ${r.status}`); return r.json(); }),
    ]);
    return new PointCloudOctree(baseUrl, metadata, hierarchy, resolve);
  }

  constructor(baseUrl, metadata, hierarchy, resolve = (p) => p) {
    super();
    this.baseUrl = baseUrl;
    this.resolve = resolve;
    this.metadata = metadata;
    this.nodes = new Map();
    const names = Object.keys(hierarchy).sort((a, b) => a.length - b.length);
    for (const name of names) {
      const node = new OctreeNode(name, hierarchy[name], metadata.cube);
      this.nodes.set(name, node);
      if (name.length > 1) {
        const parent = this.nodes.get(name.slice(0, -1));
        if (parent) {
          parent.children[name.charCodeAt(name.length - 1) - 48] = node;
          node.parent = parent;
        }
      }
    }
    this.root = this.nodes.get('r');

    // Settings (mutated by the UI).
    this.pointBudget = 2_000_000;
    this.minNodePixels = 100;
    this.maxConcurrentLoads = 6;
    this.maxLoadedPoints = 6_000_000;

    // Stats.
    this.visiblePoints = 0;
    this.visibleNodes = [];
    this.loadedPoints = 0;
    this.loadingCount = 0;
    this.bytesLoaded = 0;
    this.frame = 0;
    this.onNodeLoaded = null;

    const zmin = metadata.bounds.min[2];
    const zmax = metadata.bounds.max[2];
    this.uniforms = {
      uVisibleNodes: { value: null },
      uVNStart: { value: 0 },
      uLevel: { value: 0 },
      uRootSpacing: { value: metadata.spacing },
      uSizeScale: { value: 1.2 },
      uProjScale: { value: 1000 },
      uMinSize: { value: 1.5 },
      uMaxSize: { value: 28 },
      uColorMode: { value: 0 },
      uElevRange: { value: new THREE.Vector2(zmin, zmax) },
      uClipZ: { value: 1e9 },
      uClipZMin: { value: -1e9 },
      uClipUp: { value: new THREE.Vector3(0, 0, 1) },
      uClipK: { value: 0 },
      uTint: { value: new THREE.Color(1, 1, 1) },
      uDevScale: { value: 25 },
      uJointGrey: { value: 1 },
      uSelBlock: { value: -1 },
      uCutX: { value: 1e9 },
      uCX: { value: new Array(202).fill(0) },
    };
    this.material = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: VERT,
      fragmentShader: FRAG,
    });
    this._frustum = new THREE.Frustum();
    this._projView = new THREE.Matrix4();
    this._unitSphere = new THREE.Sphere(new THREE.Vector3(0.5, 0.5, 0.5), Math.sqrt(3) / 2);
    this._unitBox = new THREE.Box3(new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 1, 1));
  }

  get spacing() { return this.metadata.spacing; }

  setRoundPoints(on) {
    if (on) this.material.defines.ROUND_POINTS = '';
    else delete this.material.defines.ROUND_POINTS;
    this.material.needsUpdate = true;
  }

  /** Update visibility and kick off loads. Returns true if anything changed. */
  update(camera, viewportHeightPx) {
    this.frame++;
    const u = this.uniforms;
    u.uProjScale.value = viewportHeightPx / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    camera.updateMatrixWorld();
    this._projView.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this._frustum.setFromProjectionMatrix(this._projView);
    const camPos = camera.getWorldPosition(new THREE.Vector3());
    const clipZ = u.uClipZ.value;
    const clipZMin = u.uClipZMin.value;
    const up = u.uClipUp.value;
    const upSpan = (Math.abs(up.x) + Math.abs(up.y) + Math.abs(up.z)) / 2;

    const heap = new BinaryHeap();
    heap.push(this.root, Infinity);
    const visible = [];
    const toLoad = [];
    let points = 0;
    while (heap.size) {
      const { node } = heap.pop();
      if (!this._frustum.intersectsBox(node.box)) continue;
      const hc = up.dot(node.center) + u.uClipK.value, hr = upSpan * node.size;
      if (hc - hr > clipZ || hc + hr < clipZMin) continue;
      if (points + node.count > this.pointBudget && visible.length) break;
      if (node.state !== 'loaded') {
        if (node.state === 'idle') toLoad.push(node);
        continue; // do not descend below data we cannot draw yet
      }
      points += node.count;
      visible.push(node);
      node.lastVisible = this.frame;
      for (const child of node.children) {
        if (!child) continue;
        const dist = child.center.distanceTo(camPos);
        const screenRadius = dist <= child.radius ? Infinity : (child.radius / dist) * u.uProjScale.value;
        if (screenRadius < this.minNodePixels) continue;
        heap.push(child, screenRadius);
      }
    }

    // Visibility flags.
    const visibleSet = new Set(visible);
    for (const node of this.visibleNodes) if (!visibleSet.has(node) && node.mesh) node.mesh.visible = false;
    for (const node of visible) node.mesh.visible = true;
    this.visibleNodes = visible;
    this.visiblePoints = points;

    this._updateVisibleNodesTexture(visible, visibleSet);

    // Loads in priority order.
    for (const node of toLoad) {
      if (this.loadingCount >= this.maxConcurrentLoads) break;
      this._loadNode(node);
    }
    this._evict(visibleSet);
    return true;
  }

  _updateVisibleNodesTexture(visible, visibleSet) {
    // Breadth-first order keeps the drawn children of a node contiguous.
    const sorted = [...visible].sort((a, b) => a.level - b.level || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    sorted.forEach((n, i) => { n.vnIndex = i; });
    const rows = Math.max(1, Math.ceil(sorted.length / VN_WIDTH));
    let tex = this.uniforms.uVisibleNodes.value;
    if (!tex || tex.image.height !== rows) {
      if (tex) tex.dispose();
      tex = new THREE.DataTexture(new Uint8Array(VN_WIDTH * rows * 4), VN_WIDTH, rows, THREE.RGBAFormat, THREE.UnsignedByteType);
      tex.minFilter = tex.magFilter = THREE.NearestFilter;
      tex.generateMipmaps = false;
      this.uniforms.uVisibleNodes.value = tex;
    }
    const data = tex.image.data;
    data.fill(0);
    for (let i = 0; i < sorted.length; i++) {
      const node = sorted[i];
      let mask = 0;
      let first = -1;
      for (let c = 0; c < 8; c++) {
        const child = node.children[c];
        if (child && visibleSet.has(child)) {
          mask |= 1 << c;
          if (first < 0) first = child.vnIndex;
        }
      }
      const offset = first >= 0 ? first - i : 0;
      data[i * 4] = mask;
      data[i * 4 + 1] = (offset >> 8) & 255;
      data[i * 4 + 2] = offset & 255;
    }
    tex.needsUpdate = true;
  }

  async _loadNode(node) {
    node.state = 'loading';
    this.loadingCount++;
    try {
      const res = await fetch(this.resolve(`${this.baseUrl}/nodes/${node.name}.bin`));
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buffer = await res.arrayBuffer();
      const n = node.count;
      if (buffer.byteLength < n * 17) throw new Error('truncated node');
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Uint16Array(buffer, 0, n * 3), 3, true));
      geometry.setAttribute('rgb', new THREE.BufferAttribute(new Uint8Array(buffer, n * 6, n * 3), 3, true));
      geometry.setAttribute('intensity', new THREE.BufferAttribute(new Uint8Array(buffer, n * 9, n), 1, true));
      geometry.setAttribute('dev', new THREE.BufferAttribute(new Int16Array(buffer, n * 10, n), 1, false));
      geometry.setAttribute('synth', new THREE.BufferAttribute(new Int16Array(buffer, n * 12, n), 1, false));
      geometry.setAttribute('block', new THREE.BufferAttribute(new Uint16Array(buffer, n * 14, n), 1, false));
      geometry.setAttribute('cls', new THREE.BufferAttribute(new Uint8Array(buffer, n * 16, n), 1, false));
      geometry.boundingSphere = this._unitSphere.clone();
      geometry.boundingBox = this._unitBox.clone();
      const mesh = new THREE.Points(geometry, this.material);
      mesh.position.copy(node.min);
      mesh.scale.setScalar(node.size);
      mesh.frustumCulled = false;
      mesh.matrixAutoUpdate = false;
      mesh.updateMatrix();
      mesh.visible = false;
      mesh.userData.node = node;
      mesh.onBeforeRender = () => {
        this.uniforms.uVNStart.value = node.vnIndex;
        this.uniforms.uLevel.value = node.level;
        this.uniforms.uTint.value.copy(LEVEL_TINTS[node.level % LEVEL_TINTS.length]);
        this.material.uniformsNeedUpdate = true;
      };
      node.mesh = mesh;
      node.state = 'loaded';
      this.add(mesh);
      this.loadedPoints += n;
      this.bytesLoaded += buffer.byteLength;
    } catch (err) {
      console.warn(`node ${node.name} failed:`, err);
      node.state = 'failed';
    } finally {
      this.loadingCount--;
      if (this.onNodeLoaded) this.onNodeLoaded(node);
    }
  }

  _evict(visibleSet) {
    if (this.loadedPoints <= this.maxLoadedPoints) return;
    const candidates = [];
    for (const node of this.nodes.values()) {
      if (node.state === 'loaded' && !visibleSet.has(node) && node.level > 0) candidates.push(node);
    }
    candidates.sort((a, b) => a.lastVisible - b.lastVisible || b.level - a.level);
    for (const node of candidates) {
      if (this.loadedPoints <= this.maxLoadedPoints * 0.85) break;
      this.remove(node.mesh);
      node.mesh.geometry.dispose();
      node.mesh = null;
      node.state = 'idle';
      this.loadedPoints -= node.count;
    }
  }

  centreX(y) {
    const a = this.uniforms.uCX.value, f = Math.min(200, Math.max(0, y / 0.5)), i = Math.floor(f);
    return a[i] + (a[Math.min(i + 1, 201)] - a[i]) * (f - i);
  }

  /** Load every node (the tunnel cloud is small); resolves when all are in memory. */
  async loadAll() {
    const pending = [];
    for (const node of this.nodes.values()) if (node.state === 'idle') pending.push(this._loadNode(node));
    await Promise.all(pending);
    while ([...this.nodes.values()].some((nd) => nd.state === 'loading')) await new Promise((r) => setTimeout(r, 30));
  }

  /** Iterate over every loaded point: fn(x, y, z, dev, synth, cls, block); dev/synth in 0.1 mm. */
  forEachLoaded(fn, filterBox = null) {
    for (const node of this.nodes.values()) {
      if (node.state !== 'loaded') continue;
      if (filterBox && !filterBox.intersectsBox(node.box)) continue;
      const a = node.mesh.geometry.attributes;
      const pos = a.position.array, s = node.size / 65535;
      for (let i = 0; i < node.count; i++) {
        fn(node.min.x + pos[i * 3] * s, node.min.y + pos[i * 3 + 1] * s, node.min.z + pos[i * 3 + 2] * s,
          a.dev.array[i], a.synth.array[i], a.cls.array[i], a.block.array[i]);
      }
    }
  }

  /** Closest drawn point to a screen ray (CPU). Returns {point, dev, synth, cls, block} or null. */
  pick(raycaster, pixelAngle) {
    const ray = raycaster.ray;
    let best = null;
    let bestT = Infinity;
    const p = new THREE.Vector3();
    const v = new THREE.Vector3();
    const hit = new THREE.Vector3();
    const clipZ = this.uniforms.uClipZ.value;
    const clipZMin = this.uniforms.uClipZMin.value;
    const up = this.uniforms.uClipUp.value;
    const k = this.uniforms.uClipK.value;
    for (const node of this.visibleNodes) {
      if (!ray.intersectBox(node.box, hit)) continue;
      const pos = node.mesh.geometry.attributes.position.array;
      const s = node.size / 65535;
      const tolBase = Math.max(pixelAngle * 4, 1e-4);
      for (let i = 0; i < pos.length; i += 3) {
        p.set(node.min.x + pos[i] * s, node.min.y + pos[i + 1] * s, node.min.z + pos[i + 2] * s);
        const h = up.dot(p) + k;
        if (h > clipZ || h < clipZMin) continue;
        v.subVectors(p, ray.origin);
        const t = v.dot(ray.direction);
        if (t <= 0 || t >= bestT) continue;
        const d2 = v.lengthSq() - t * t;
        const tol = Math.max(tolBase * 1.5 * t, 0.006); // a few pixels; do not snap to far-off coarse points
        if (p.x - this.centreX(p.y) > this.uniforms.uCutX.value) continue;
        if (d2 < tol * tol) {
          bestT = t;
          const a = node.mesh.geometry.attributes, j = i / 3;
          best = { point: p.clone(), dev: a.dev.array[j], synth: a.synth.array[j], cls: a.cls.array[j], block: a.block.array[j] };
        }
      }
    }
    return best;
  }

  dispose() {
    for (const node of this.nodes.values()) {
      if (node.mesh) node.mesh.geometry.dispose();
    }
    this.material.dispose();
  }
}
