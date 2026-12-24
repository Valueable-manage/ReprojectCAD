// three.js viewer for modelling plans (Z-up, millimetres, same frames as core/plan.py)
import * as THREE from '../vendor/three.module.min.js';
import { OrbitControls } from '../vendor/OrbitControls.js';

const FRAMES = {
  Z: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  X: [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
  Y: [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
};
export const KIND_COLOR = { BOX: 0xCDD2D3, CYLINDER: 0x8199A4, EXTRUSION: 0xB9AE9C, TORUS: 0xE08A52, CONE: 0xD9B25F, HOLE: 0x2B3135 };
const HL = new THREE.Color(0xFF5A1F);
const VIEW_DIRS = {
  iso: [1, -1.35, 0.95],
  front: [0, -1, 0.0001],
  top: [0.0001, -0.0001, 1],
  side: [-1, 0, 0.0001],
};

export function primitiveGeometry(p) {
  let g;
  if (p.kind === 'BOX') {
    g = new THREE.BoxGeometry(p.xlen, p.ylen, p.zlen);
    g.translate(p.pos[0], p.pos[1], p.pos[2]);
  } else if (p.kind === 'CYLINDER') {
    g = new THREE.CylinderGeometry(p.diameter / 2, p.diameter / 2, p.height, 56, 1);
    if (p.axis === 'Z') g.rotateX(Math.PI / 2);
    else if (p.axis === 'X') g.rotateZ(-Math.PI / 2);
    g.translate(p.pos[0], p.pos[1], p.pos[2]);
  } else if (p.kind === 'CONE') {
    // `diameter` where the local Z axis starts, `top` where it points to; local Z of axis Y is -Y
    g = new THREE.CylinderGeometry(p.top / 2, p.diameter / 2, p.height, 56, 1);
    if (p.axis === 'Z') g.rotateX(Math.PI / 2);
    else if (p.axis === 'X') g.rotateZ(-Math.PI / 2);
    else g.rotateX(Math.PI);
    g.translate(p.pos[0], p.pos[1], p.pos[2]);
  } else if (p.kind === 'TORUS') {
    // pipe bend: lies in the local X-Y plane of its frame, sweeping from `start` (like AVEVA CTORUS)
    g = new THREE.TorusGeometry(p.radius, p.diameter / 2, 28, Math.max(12, Math.ceil(p.angle / 4)), (p.angle * Math.PI) / 180);
    g.rotateZ((p.start * Math.PI) / 180);
    const [fx, fy, fz] = FRAMES[p.axis] || FRAMES.Z;
    const m = new THREE.Matrix4().makeBasis(new THREE.Vector3(...fx), new THREE.Vector3(...fy), new THREE.Vector3(...fz));
    m.setPosition(p.pos[0], p.pos[1], p.pos[2]);
    g.applyMatrix4(m);
  } else {
    const shape = new THREE.Shape(p.verts.map(([u, v]) => new THREE.Vector2(u, v)));
    g = new THREE.ExtrudeGeometry(shape, { depth: p.height, bevelEnabled: false });
    const [fx, fy, fz] = FRAMES[p.axis] || FRAMES.Z;
    const m = new THREE.Matrix4().makeBasis(new THREE.Vector3(...fx), new THREE.Vector3(...fy), new THREE.Vector3(...fz));
    m.setPosition(p.pos[0], p.pos[1], p.pos[2]);
    g.applyMatrix4(m);
  }
  g.computeBoundingBox();
  return g;
}

export class Viewer3D {
  constructor(host, { grid = true, pad = 1.12 } = {}) {
    this.pad = pad;
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block';
    host.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 1e6);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(1500, -2000, 1400);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.screenSpacePanning = true;

    this.scene.add(new THREE.HemisphereLight(0xFFFFFF, 0xAEB4B6, 1.9));
    const key = new THREE.DirectionalLight(0xffffff, 1.9);
    key.position.set(0.8, -1.2, 2.0);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xE8ECEE, 0.5);
    fill.position.set(-1.5, 1.0, 0.6);
    this.scene.add(fill);
    this.key = key;

    this.model = new THREE.Group();
    this.scene.add(this.model);
    this.ghostGroup = new THREE.Group();
    this.scene.add(this.ghostGroup);
    this.ghosts = new Map();
    this.label = null;
    this.showGrid = grid;
    this.gridObj = null;
    this.axes = null;
    this.items = new Map();
    this.anims = [];
    this.camAnim = null;
    this.showHoles = true;
    this.wire = false;
    this.hovered = null;
    this.selected = null;
    this.marker = null;

    this._resize();
    new ResizeObserver(() => this._resize()).observe(host);
    this._loop = this._loop.bind(this);
    requestAnimationFrame(this._loop);
  }

  _resize() {
    const w = this.host.clientWidth || 300, h = this.host.clientHeight || 200;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  _loop(t) {
    requestAnimationFrame(this._loop);
    const now = performance.now();
    this.anims = this.anims.filter((a) => a(now));
    if (this.camAnim && !this.camAnim(now)) this.camAnim = null;
    this.controls.update();
    if (this.marker) this.marker.userData.ring.quaternion.copy(this.camera.quaternion);
    this.renderer.render(this.scene, this.camera);
    if (this.label) this._placeLabel(now);
  }

  setAutoRotate(on, speed = 1.2) {
    this.controls.autoRotate = on;
    this.controls.autoRotateSpeed = speed;
  }

  // ---------------------------------------------------------------- ghost preview (blueprint of the final model)
  setGhost(plan) {
    this.clearGhost();
    for (const p of plan.primitives) {
      if (p.negative) continue;
      const g = primitiveGeometry(p);
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(g, 28),
        new THREE.LineBasicMaterial({ color: 0xE8480C, transparent: true, opacity: 0, depthWrite: false }));
      g.dispose();
      this.ghostGroup.add(line);
      this.ghosts.set(p.id, line);
    }
    const t0 = performance.now();
    this.anims.push((now) => {
      const k = Math.min(1, (now - t0) / 1200);
      for (const l of this.ghosts.values()) if (!l.userData.busy) l.material.opacity = 0.42 * k;
      return k < 1;
    });
  }

  clearGhost() {
    for (const l of this.ghosts.values()) { l.geometry.dispose(); l.material.dispose(); }
    this.ghostGroup.clear();
    this.ghosts.clear();
  }

  /** Make the ghost of the part that is about to be created pulse. */
  pulseGhost(pid) {
    const l = this.ghosts.get(pid);
    if (!l) return;
    l.userData.busy = true;
    l.material.color.set(0xE8480C);
    const t0 = performance.now();
    this.anims.push((now) => {
      if (!this.ghosts.has(pid) || l.userData.gone) return false;
      l.material.opacity = 0.55 + 0.4 * Math.sin((now - t0) / 140);
      return true;
    });
  }

  _dropGhost(pid) {
    const l = this.ghosts.get(pid);
    if (!l) return;
    l.userData.gone = true;
    const o0 = l.material.opacity, t0 = performance.now();
    this.anims.push((now) => {
      const k = Math.min(1, (now - t0) / 500);
      l.material.opacity = o0 * (1 - k);
      if (k >= 1) { this.ghostGroup.remove(l); l.geometry.dispose(); l.material.dispose(); this.ghosts.delete(pid); return false; }
      return true;
    });
  }

  // ---------------------------------------------------------------- floating label next to the newest element
  showLabel(pid, html, cls = '', ms = 3400) {
    this.hideLabel(true);
    const it = this.items.get(pid);
    if (!it) return;
    const bb = it.mesh.geometry.boundingBox;
    const anchor = new THREE.Vector3((bb.min.x + bb.max.x) / 2, (bb.min.y + bb.max.y) / 2, bb.max.z);
    const div = document.createElement('div');
    div.className = 'vp-label ' + cls;
    div.innerHTML = `<div class="lb">${html}</div>`;
    this.host.appendChild(div);
    this.label = { div, anchor, until: performance.now() + ms };
  }

  hideLabel(now = false) {
    const lb = this.label;
    if (!lb) return;
    this.label = null;
    if (now) { lb.div.remove(); return; }
    lb.div.classList.add('out');
    setTimeout(() => lb.div.remove(), 500);
  }

  _placeLabel(now) {
    const { div, anchor, until } = this.label;
    const v = anchor.clone().project(this.camera);
    const w = this.host.clientWidth, h = this.host.clientHeight;
    div.style.left = ((v.x + 1) / 2) * w + 'px';
    div.style.top = ((1 - v.y) / 2) * h + 'px';
    if (now > until) this.hideLabel();
  }

  clear() {
    for (const it of this.items.values()) {
      it.mesh.geometry.dispose();
      it.mesh.material.dispose();
      it.edges.geometry.dispose();
      it.edges.material.dispose();
    }
    this.model.clear();
    this.items.clear();
    this.selected = null;
    this.hovered = null;
    this.clearMarker();
    this.anims = [];
    this.clearGhost();
    this.hideLabel(true);
    this.setAutoRotate(false);
  }

  /** Prepare grid and camera for the final extent of a plan (no geometry yet). */
  prepare(plan, animate = false) {
    const box = this._planBox(plan);
    this._grid(box);
    this.fitBox(box, 'iso', animate);
  }

  setPlan(plan) {
    this.clear();
    for (const p of plan.primitives) this.add(p, { animate: false });
    const box = this._planBox(plan);
    this._grid(box);
    this.fitBox(box, 'iso', false);
  }

  setCadMesh(preview, plan) {
    this.clear();
    const byId = new Map(plan.primitives.filter(p => !p.negative).map(p => [p.id, p]));
    const box = new THREE.Box3(...preview.bounds_mm.map(point => new THREE.Vector3(...point)));
    for (const body of preview.bodies) {
      const indexed = new THREE.BufferGeometry();
      indexed.setAttribute('position', new THREE.Float32BufferAttribute(body.vertices.flat(), 3));
      indexed.setIndex(body.triangles.flat());
      const geometry = indexed.toNonIndexed();
      indexed.dispose();
      geometry.computeVertexNormals();
      geometry.computeBoundingBox();
      this.add(byId.get(body.id) || { id: body.id, kind: 'BOX' }, { animate: false, geometry });
    }
    this._grid(box);
    this.fitBox(box, 'iso', false);
  }

  _planBox(plan) {
    const box = new THREE.Box3();
    for (const p of plan.primitives) {
      if (p.negative) continue;
      const g = primitiveGeometry(p);
      box.union(g.boundingBox);
      g.dispose();
    }
    if (box.isEmpty()) box.set(new THREE.Vector3(-500, -500, 0), new THREE.Vector3(500, 500, 500));
    return box;
  }

  _grid(box) {
    if (this.gridObj) { this.scene.remove(this.gridObj); this.gridObj.geometry.dispose(); }
    if (this.axes) { this.scene.remove(this.axes); }
    if (!this.showGrid) return;
    const size = box.getSize(new THREE.Vector3());
    const span = Math.max(size.x, size.y) * 2.4;
    const step = Math.pow(10, Math.floor(Math.log10(span / 10)));
    const total = Math.ceil(span / step / 2) * 2 * step;
    const grid = new THREE.GridHelper(total, Math.round(total / step), 0xB4BBBC, 0xD5DADA);
    grid.rotation.x = Math.PI / 2;
    const c = box.getCenter(new THREE.Vector3());
    grid.position.set(Math.round(c.x / step) * step, Math.round(c.y / step) * step, box.min.z - 0.5);
    grid.material.transparent = true;
    grid.material.opacity = 0.75;
    this.gridObj = grid;
    this.scene.add(grid);
    const ax = new THREE.AxesHelper(Math.max(size.x, size.y, size.z) * 0.35);
    ax.position.set(box.min.x - step * 0.5, box.min.y - step * 0.5, box.min.z);
    ax.material.depthTest = false;
    ax.renderOrder = 5;
    this.axes = ax;
    this.scene.add(ax);
  }

  add(p, { animate = true, geometry } = {}) {
    const geo = geometry || primitiveGeometry(p);
    const neg = !!p.negative;
    const base = new THREE.Color(neg ? KIND_COLOR.HOLE : KIND_COLOR[p.kind] || KIND_COLOR.BOX);
    const mat = new THREE.MeshStandardMaterial({
      color: base, metalness: 0.05, roughness: neg ? 0.9 : 0.65,
      emissive: new THREE.Color(0x000000), polygonOffset: true, polygonOffsetFactor: neg ? -1 : 1, polygonOffsetUnits: neg ? 1 : Math.max(1, 80 - 2 * this.items.size),
      wireframe: this.wire,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.userData.pid = p.id;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 28),
      new THREE.LineBasicMaterial({ color: neg ? 0xE8480C : 0x23292D, transparent: true, opacity: neg ? 0.5 : 0.55 }));
    const group = new THREE.Group();
    group.add(mesh, edges);
    group.visible = !neg || this.showHoles;
    this.model.add(group);
    this.items.set(p.id, { p, mesh, edges, group, base });

    this._dropGhost(p.id);
    if (animate) {
      const bb = geo.boundingBox;
      const t0 = performance.now();
      edges.material.color.set(neg ? 0xFFB08F : 0xE8480C);
      edges.material.opacity = 1;
      if (neg) {
        // "drilling": the cutter comes down from above, glowing orange, then settles into a hole
        const lift = Math.max(bb.max.z - bb.min.z, 60) * 3.5;
        const hot = new THREE.Color(0xFF8A5B);
        mat.color.copy(hot);
        mat.emissive.set(0xFF6A2B).multiplyScalar(0.9);
        group.position.z = lift;
        this.anims.push((now) => {
          const k = Math.min(1, (now - t0) / 650);
          group.position.z = lift * Math.pow(1 - k, 3);
          const glow = Math.max(0, 1 - (now - t0 - 650) / 900);
          mat.color.copy(base).lerp(hot, glow);
          mat.emissive.set(0xFF6A2B).multiplyScalar(0.9 * glow);
          if (k >= 1 && glow <= 0) {
            edges.material.color.set(0xE8480C);
            edges.material.opacity = 0.5;
            return false;
          }
          return true;
        });
      } else {
        // "growing": rises from its base (or extends along its axis for lying cylinders)
        let ax = 2;
        if (p.kind === 'CYLINDER' && p.axis === 'X') ax = 0;
        if (p.kind === 'CYLINDER' && p.axis === 'Y') ax = 1;
        const pivot = bb.getCenter(new THREE.Vector3());
        pivot.setComponent(ax, bb.min.getComponent(ax));
        group.position.copy(pivot);
        mesh.position.copy(pivot).negate();
        edges.position.copy(pivot).negate();
        group.scale.setComponent(ax, 0.001);
        mat.emissive.copy(HL).multiplyScalar(1.0);
        const dur = 820;
        this.anims.push((now) => {
          const k = Math.min(1, (now - t0) / dur);
          const e = 1 - Math.pow(1 - k, 3);
          group.scale.setComponent(ax, Math.max(0.001, e));
          const glow = Math.max(0, 1 - (now - t0) / 1900);
          mat.emissive.copy(HL).multiplyScalar(glow);
          if (k >= 1 && glow <= 0) {
            edges.material.color.set(0x23292D);
            edges.material.opacity = 0.55;
            return false;
          }
          return true;
        });
      }
    }
    return group;
  }

  highlight(pid) {
    this.hovered = pid;
    this._glow();
  }

  /** Keep one primitive lit after a click (hover still lights what the pointer is over). */
  select(pid) {
    this.selected = pid;
    this._glow();
  }

  _glow() {
    for (const [id, it] of this.items) {
      const k = id === this.selected ? 0.8 : id === this.hovered ? 0.45 : 0;
      it.mesh.material.emissive.copy(HL).multiplyScalar(k);
    }
  }

  /** Full hit of a screen position: which primitive, the world point and the face normal. */
  pickHit(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const meshes = [...this.items.values()].filter((it) => it.group.visible).map((it) => it.mesh);
    const hit = ray.intersectObjects(meshes, false)[0];
    if (!hit) return null;
    const n = hit.face ? hit.face.normal.clone().transformDirection(hit.object.matrixWorld) : new THREE.Vector3(0, 0, 1);
    return { pid: hit.object.userData.pid, point: [hit.point.x, hit.point.y, hit.point.z], normal: [n.x, n.y, n.z] };
  }

  _markerSize() {
    const box = this.modelBox();
    const s = box.isEmpty() ? 100 : box.getSize(new THREE.Vector3()).length();
    return Math.max(s * 0.012, 2);
  }

  /** Pin a visible marker on the clicked point (always drawn on top). */
  setMarker(pt) {
    this.clearMarker();
    const r = this._markerSize();
    const dot = new THREE.Mesh(new THREE.SphereGeometry(r * 0.5, 20, 14),
      new THREE.MeshBasicMaterial({ color: 0xE4572E, depthTest: false, transparent: true }));
    const ring = new THREE.Mesh(new THREE.RingGeometry(r, r * 1.3, 40),
      new THREE.MeshBasicMaterial({ color: 0xE4572E, depthTest: false, transparent: true, opacity: 0.95, side: THREE.DoubleSide }));
    dot.renderOrder = 12;
    ring.renderOrder = 11;
    const g = new THREE.Group();
    g.add(ring, dot);
    g.position.set(pt[0], pt[1], pt[2]);
    g.userData.ring = ring;
    this.marker = g;
    this.scene.add(g);
  }

  clearMarker() {
    if (!this.marker) return;
    for (const c of this.marker.children) { c.geometry.dispose(); c.material.dispose(); }
    this.scene.remove(this.marker);
    this.marker = null;
  }

  setHoles(on) {
    this.showHoles = on;
    for (const it of this.items.values()) if (it.p.negative) it.group.visible = on;
  }

  setWireframe(on) {
    this.wire = on;
    for (const it of this.items.values()) it.mesh.material.wireframe = on;
  }

  modelBox() {
    const box = new THREE.Box3();
    for (const it of this.items.values()) if (!it.p.negative) box.union(it.mesh.geometry.boundingBox);
    return box;
  }

  fit(view = 'iso', animate = true) {
    const box = this.modelBox();
    if (!box.isEmpty()) this.fitBox(box, view, animate);
  }

  /** Camera distance that shows every corner of the box when looking along -dir. */
  _fitDistance(box, dir) {
    const center = box.getCenter(new THREE.Vector3());
    const fwd = dir.clone().negate();
    let right = new THREE.Vector3().crossVectors(fwd, new THREE.Vector3(0, 0, 1));
    if (right.lengthSq() < 1e-8) right = new THREE.Vector3(1, 0, 0);
    right.normalize();
    const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
    const tanY = Math.tan(((this.camera.fov * Math.PI) / 180) / 2);
    const tanX = tanY * this.camera.aspect;
    let dist = 0;
    for (let i = 0; i < 8; i++) {
      const c = new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(center);
      const x = Math.abs(c.dot(right)) * this.pad, y = Math.abs(c.dot(up)) * this.pad, z = c.dot(fwd);
      dist = Math.max(dist, x / tanX - z, y / tanY - z);
    }
    return dist;
  }

  fitBox(box, view = 'iso', animate = true) {
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 50);
    const dir = new THREE.Vector3(...(VIEW_DIRS[view] || VIEW_DIRS.iso)).normalize();
    // fit the projected box (long ships fill the view); for the iso view also every turn of the
    // auto-rotation, so the model never leaves the picture while it spins
    let dist = this._fitDistance(box, dir);
    if (view === 'iso') {
      for (let k = 1; k < 12; k++) dist = Math.max(dist, this._fitDistance(box, dir.clone().applyAxisAngle(new THREE.Vector3(0, 0, 1), (k * Math.PI) / 6)));
    }
    dist = Math.max(dist, radius * 0.6);
    const pos = center.clone().add(dir.multiplyScalar(dist));
    this.camera.near = Math.max(1, dist / 200);
    this.camera.far = dist * 50;
    this.camera.updateProjectionMatrix();
    if (!animate) {
      this.camera.position.copy(pos);
      this.controls.target.copy(center);
      this.controls.update();
      return;
    }
    const p0 = this.camera.position.clone(), t0v = this.controls.target.clone();
    const start = performance.now(), dur = 650;
    this.camAnim = (now) => {
      const k = Math.min(1, (now - start) / dur);
      const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      this.camera.position.lerpVectors(p0, pos, e);
      this.controls.target.lerpVectors(t0v, center, e);
      return k < 1;
    };
  }

  pick(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const meshes = [...this.items.values()].filter((it) => it.group.visible).map((it) => it.mesh);
    const hit = ray.intersectObjects(meshes, false)[0];
    return hit ? hit.object.userData.pid : null;
  }
}
