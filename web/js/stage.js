// The one 3D scene behind the start page and the live run: the drawing lies on the table as a sheet of white paper,
// the model rises out of it. Z is up; the sheet is SHEET units wide, the model is scaled to stand on it.
import * as THREE from '../vendor/three.module.min.js';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { primitiveGeometry } from './viewer3d.js?v=0.13.3-12';
import { ORANGE, Swarm, blockPoints, cutOut, inkPoints, sparks, surfacePoints } from './show.js?v=0.13.3-12';

const SHEET = 15;
const MODEL = 6.2;
const ICE = 0xe8480c, WIRE = 0x3a4348, GLOW = ORANGE, STEEL = [0xd3d8d9, 0x9fb0b8, 0xb9bfc1, 0xd8cdb9, 0x7f929b, 0xe4e6e5], HOT = ORANGE, LOCK = ORANGE;
const CLAY = 0xf4f5f4, CLAY_NIGHT = 0xa9b4b8;
const POINTS = 11000;
const CALM = matchMedia('(prefers-reduced-motion: reduce)');
const ease = (k) => 1 - Math.pow(1 - k, 3);
const glide = (k) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);

const SHEET_SHADER = {
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: `
    uniform sampler2D map; uniform vec2 px; uniform float scan, glow, dim, time, night; varying vec2 vUv;
    float ink(vec2 p){ return 1.0 - dot(texture2D(map, p).rgb, vec3(.333)); }
    void main(){
      float a = max(ink(vUv), .75 * max(max(ink(vUv + vec2(px.x,0.)), ink(vUv - vec2(px.x,0.))), max(ink(vUv + vec2(0.,px.y)), ink(vUv - vec2(0.,px.y)))));
      a = smoothstep(.10, .55, a);
      float d = scan - vUv.x;
      float seen = scan < 0. ? 1. : step(0., d);
      float edge = scan < 0. ? 0. : exp(-abs(d) * 90.);
      float trail = scan < 0. ? 0. : seen * exp(-d * 7.);
      vec3 ink3 = mix(vec3(.55,.59,.60), vec3(.10,.12,.13), glow);
      ink3 = mix(ink3, vec3(.91,.28,.03), clamp(trail * 1.4, 0., 1.));
      float shown = a * (scan < 0. ? 1. : mix(.35, 1., seen));
      vec3 paper = mix(vec3(1.), vec3(1.,.90,.84), clamp(trail * .8 + edge, 0., 1.));
      vec2 b = min(vUv, 1. - vUv);
      float rim = smoothstep(.003, .0, min(b.x, b.y));
      vec3 col = mix(mix(paper, vec3(.68,.71,.72), rim), ink3, shown);
      vec3 lit = mix(vec3(.62,.70,.74), vec3(1.,.55,.28), clamp(trail * 1.4, 0., 1.));
      vec3 dark = mix(mix(vec3(.085,.098,.107), vec3(.34,.15,.06), clamp(trail * .5 + edge, 0., 1.)), lit, shown);
      col = mix(col, mix(dark, vec3(.30,.34,.36), rim), night);
      gl_FragColor = vec4(col, dim);
    }`,
};

export class Stage {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.75));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.className = 'stage-canvas';
    host.appendChild(this.renderer.domElement);
    this.labels = document.createElement('div');
    this.labels.className = 'stage-labels';
    host.appendChild(this.labels);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0xe9eceb, 0.02);
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.05, 400);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 60;
    this.controls.enableZoom = false;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xaeb4b6, 1.9));
    const key = new THREE.DirectionalLight(0xffffff, 1.9);
    key.position.set(6, -9, 14);
    const rim = new THREE.DirectionalLight(0xe8ecee, 0.6);
    rim.position.set(-9, 7, 5);
    this.scene.add(key, rim);

    this.hemi = this.scene.children[0];
    this.dark = { value: 0 };                       // shared by everything made of paper
    this.panes = new THREE.Group();
    this.looks = new THREE.Group();
    this.sizes = new THREE.Group();
    this.swarm = new Swarm(POINTS);
    this.scene.add(this.panes, this.looks, this.sizes, this.swarm.points);
    this.controls.addEventListener('start', () => { this.hands = performance.now() + 25000; });      // someone looks around: leave the camera to them
    this.floor = new THREE.Group();
    this.model = new THREE.Group();
    this.ghosts = new THREE.Group();
    this.marks = new THREE.Group();
    this.scene.add(this.floor, this.marks, this.model);
    this.model.add(this.ghosts);
    this._halo();
    this.anims = [];
    this.tags = [];
    this.items = new Map();
    this.meshes = new Map();
    this.shift = [0, 0];
    this.size = [SHEET, SHEET * 0.7];
    this.look('sheet', 0);
    this._resize();
    new ResizeObserver(() => this._resize()).observe(host);
    this._frame = this._frame.bind(this);
    requestAnimationFrame(this._frame);
  }

  // ------------------------------------------------------------ plumbing
  _resize() {
    const w = this.host.clientWidth || 800, h = this.host.clientHeight || 500;
    this.renderer.setSize(w, h, false);
    this.swarm.u.size.value = h * this.renderer.getPixelRatio() * 1.636 * 0.036;
    this.camera.aspect = w / h;
    // keep the subject in the free part of the screen, beside the panels
    this.camera.setViewOffset(w, h, -this.shift[0] * w, this.shift[1] * h, w, h);
    this.camera.updateProjectionMatrix();
  }

  /** Move the subject away from a panel: fractions of the width and height. */
  frameShift(x = 0, y = 0) {
    this.shift = [x, y];
    this._resize();
  }

  _frame(t) {
    requestAnimationFrame(this._frame);
    if (!this.host.offsetParent || document.hidden) return;
    this.anims = this.anims.filter((a) => a(t));
    const dt = Math.min(0.1, (t - (this.last ?? t)) / 1000);
    this.last = t;
    if (this.swing && !CALM.matches) { this.controls.autoRotate = true; this.controls.autoRotateSpeed = this.swing * Math.sin(t / 5200); }
    if (this.tour && t > this.tour.at) this._nextView(t);
    this.swarm.frame(t / 1000, dt);
    this.controls.update();
    if (this.sheet) this.sheet.material.uniforms.time.value = t / 1000;
    this.renderer.render(this.scene, this.camera);
    this._placeTags();
  }

  _run(ms, step, done) {
    let t0 = null;
    this.anims.push((t) => {
      t0 ??= t;
      const k = CALM.matches ? 1 : Math.min(1, (t - t0) / ms);
      step(k);
      if (k >= 1) done?.();
      return k < 1;
    });
  }

  _halo() {
    const make = (a, b, opacity) => {
      const grid = new THREE.GridHelper(90, 60, a, b);
      grid.rotation.x = Math.PI / 2;
      grid.position.z = -0.06;
      grid.material.transparent = true;
      grid.material.opacity = opacity;
      grid.renderOrder = -2;
      this.scene.add(grid);
      return grid;
    };
    this.grids = [make(0xa9b1b2, 0xcdd3d3, 0.55), make(0x4a5358, 0x262d31, 0.8)];
    this.grids[1].visible = false;
    // a soft shadow keeps the model on its paper
    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const x = c.getContext('2d'), g = x.createRadialGradient(64, 64, 6, 64, 64, 64);
    g.addColorStop(0, 'rgba(15,20,22,.42)');
    g.addColorStop(1, 'rgba(15,20,22,0)');
    x.fillStyle = g;
    x.fillRect(0, 0, 128, 128);
    this.shade = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, opacity: 0, depthWrite: false }));
    this.shade.position.z = 0.03;
    this.shade.renderOrder = 0;
    this.scene.add(this.shade);
  }

  /** Lights out for the audience, or on again. */
  setNight(on) {
    if (this.night === !!on) return;
    this.night = !!on;
    const from = this.dark.value;
    this._run(700, (k) => { this.dark.value = from + (on - from) * k; });
    this.grids[0].visible = !on;
    this.grids[1].visible = on;
    this.scene.fog.color.set(on ? 0x0d1012 : 0xe9eceb);
    this.hemi.intensity = on ? 0.9 : 1.9;
    this.swarm.night(on);
    this.ghosts.children.forEach((l) => l.material.color.set(l.isMesh ? (on ? CLAY_NIGHT : CLAY) : on ? 0x15181a : WIRE));
  }

  // ------------------------------------------------------------ the camera
  look(name, ms = 1400) {
    const [w, h] = this.size, far = Math.max(w * 0.78, h * 1.3);
    const tall = this.tall || 2.4, back = MODEL * (1 + Math.max(0, tall - 2.4) * 0.1);      // tall models: step back, so they stay clear of the panels
    const views = {
      sheet: [[0, -far * 0.62, far * 1.55], [0, 0, 0]],
      read: [[-far * 0.16, -far * 0.8, far * 1.28], [0, 0, 0]],
      front: [[-3.2, -17.5, 6.6], [0, 0, 2.3]],
      side: [[-12.5, -11.5, 7.2], [0, 0, 1.9]],
      low: [[7.5, -13.5, 3.6], [0, 0, 2.2]],
      above: [[-1.5, -11, 17], [0, 0, 0.6]],
      build: [[back * 1.55, -back * 2.15, back * 1.35], [0, 0, tall * 0.45]],
      proud: [[back * 1.5, -back * 2.1, back * 1.0], [0, 0, tall * 0.47]],
    };
    const [p, q] = views[name].map((v) => new THREE.Vector3(...v));
    const p0 = this.camera.position.clone(), q0 = this.controls.target.clone();
    this.cam = (this.cam || 0) + 1;
    const mine = this.cam;
    if (!ms) { this.camera.position.copy(p); this.controls.target.copy(q); return; }
    this._run(ms, (k) => {
      if (mine !== this.cam) return;
      this.camera.position.lerpVectors(p0, p, glide(k));
      this.controls.target.lerpVectors(q0, q, glide(k));
    });
  }

  /** A slow pendulum instead of a full turn, so that the walls stay behind the model. */
  sway(amount = 0.5) {
    this.swing = amount;
    if (!amount) this.controls.autoRotate = false;
  }

  _nextView(t) {
    this.tour.at = t + 20000;
    if (this.hands > performance.now() || CALM.matches) return;
    this.look(this.tour.views[this.tour.n++ % this.tour.views.length], 4200);
  }

  turn(on, speed = 0.8) {
    this.swing = 0;
    this.tour = null;
    this.controls.autoRotate = on && !CALM.matches;
    this.controls.autoRotateSpeed = speed;
  }

  // ------------------------------------------------------------ the drawing on the floor
  clearAll() {
    this.clearModel();
    this._stopShow();
    this.clearMarks();
    if (this.sheet) {
      this.floor.remove(this.sheet);
      this.sheet.material.uniforms.map.value?.dispose();
      this.sheet.material.dispose();
      this.sheet.geometry.dispose();
      this.sheet = null;
    }
  }

  /** ``source`` is an image address, or {entities, bbox} of a vector drawing without a picture. */
  async setSheet(source) {
    const image = typeof source === 'string' ? await loadImage(source) : drawEntities(source);
    if (!image) return false;
    this.clearAll();
    this.image = image;
    const map = new THREE.Texture(image);
    map.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    map.minFilter = THREE.LinearMipmapLinearFilter;
    map.generateMipmaps = true;
    map.needsUpdate = true;
    const ratio = image.height / image.width;
    this.size = ratio <= 1 ? [SHEET, SHEET * ratio] : [SHEET * 0.86 / ratio, SHEET * 0.86];
    this.sheet = new THREE.Mesh(new THREE.PlaneGeometry(...this.size), new THREE.ShaderMaterial({
      ...SHEET_SHADER, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { map: { value: map }, px: { value: new THREE.Vector2(0.8 / image.width, 0.8 / image.height) }, scan: { value: -1 }, glow: { value: 1 }, dim: { value: 0 }, time: { value: 0 }, night: this.dark },
    }));
    this.sheet.renderOrder = -1;                                    // the paper lies under everything drawn on it
    this.floor.add(this.sheet);
    const u = this.sheet.material.uniforms;
    this._run(700, (k) => { u.dim.value = ease(k); });
    return true;
  }

  dimSheet(to, ms = 900) {
    const u = this.sheet?.material.uniforms;
    if (!u) return;
    const from = u.dim.value, g = u.glow.value;
    this._run(ms, (k) => { u.dim.value = from + (to - from) * k; u.glow.value = g + ((to > 0.6 ? 1 : 0.25) - g) * k; });
  }

  /** A beam of light runs over the sheet; what it has passed lights up. */
  scan(ms = 2600) {
    const u = this.sheet?.material.uniforms;
    if (!u) return Promise.resolve();
    this.beam ??= this._beam();
    this.beam.visible = true;
    const [w, h] = this.size;
    this.beam.scale.set(1, h * 1.02, 1);
    const mine = this.scanId = (this.scanId || 0) + 1;
    return new Promise((resolve) => this._run(ms, (k) => {
      if (mine !== this.scanId) return;
      const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      u.scan.value = e * 1.02;
      this.beam.position.set((e - 0.5) * w, 0, 0);
      this.beam.material.opacity = 0.5 * Math.sin(Math.PI * Math.min(1, k * 1.02));
    }, () => {
      if (mine === this.scanId) { u.scan.value = -1; this.beam.visible = false; }
      resolve();
    }));
  }

  _beam() {
    const g = new THREE.PlaneGeometry(1, 1);
    g.rotateX(Math.PI / 2);
    g.rotateZ(Math.PI / 2);
    g.translate(0, 0, 0.5);
    const c = document.createElement('canvas');
    c.width = 4; c.height = 128;
    const x = c.getContext('2d'), grad = x.createLinearGradient(0, 128, 0, 0);
    grad.addColorStop(0, 'rgba(255,90,31,.85)');
    grad.addColorStop(0.25, 'rgba(255,120,60,.30)');
    grad.addColorStop(1, 'rgba(255,120,60,0)');
    x.fillStyle = grad;
    x.fillRect(0, 0, 4, 128);
    const beam = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false, side: THREE.DoubleSide }));
    beam.scale.z = 1.7;
    this.floor.add(beam);
    return beam;
  }

  // ------------------------------------------------------------ the show while the AI reads the sheet
  /** The ink starts to rise from the paper and gathers in a block that is not a model yet. */
  begin() {
    this._stopShow();
    if (!this.sheet) return;
    this.swarm.start(inkPoints(this.image, POINTS, this.size), blockPoints(POINTS, 2.7, 2.5));
    this.sway(0.3);
    this.tour = { views: ['front', 'above'], n: 0, at: performance.now() + 14000 };
  }

  _stopShow() {
    this.swarm.fade(0);
    this.swarm.u.alive.value = 0;
    this.swarm.points.visible = false;
    this.tour = null;
    this.swing = 0;
    for (const host of [this.panes, this.looks]) for (const o of [...host.children]) this._drop(o);
  }

  _drop(o) {
    o.removeFromParent();
    o.traverse((x) => { x.geometry?.dispose(); x.material?.dispose(); });
    this.tags = this.tags.filter((t) => t.owner !== o || (t.div.remove(), false));
  }

  _piece(box, w, h, zoom) {
    const px = this.sheet.material.uniforms.px.value;
    return cutOut(this.sheet.material.uniforms.map.value, box, [w, h], px, this.dark, zoom);
  }

  /** The front view leaves the paper and stands up for a moment; the other views only get an outline. */
  raise(items) {
    if (!this.sheet) return;
    for (const o of [...this.panes.children]) this._drop(o);
    const [w, h] = this.size, big = (it) => (it.box[2] - it.box[0]) * (it.box[3] - it.box[1]);
    const rest = [...items].sort((a, b) => big(b) - big(a)), take = (test) => { const i = rest.findIndex((it) => test.test(it.label)); return i < 0 ? null : rest.splice(i, 1)[0]; };
    const front = take(/主视|正视|立面|前视/) || take(/^(?!.*(俯|平面|顶)).*$/);
    const Y = Math.min(h / 2 + 0.2, 5.4);
    const walls = [
      front && [front, 9, 4.5, (hh) => new THREE.Vector3(0, Y, hh / 2 + 0.12), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2)],
    ].filter(Boolean);
    if (walls.length && !this.plan) { this.swarm.fade(0.2); this.look('front', 2600); }
    walls.forEach(([it, mw, mh, place, stand], n) => {
      const [x0, y0, x1, y1] = this._spot(it.box), pw = x1 - x0, ph = y1 - y0;
      if (!(pw > 0 && ph > 0)) return;
      const f = Math.min(mw / pw, mh / ph, 3), pane = this._piece(it.box, pw, ph, f), a = new THREE.Vector3((x0 + x1) / 2, (y0 + y1) / 2, 0.05), b = place(ph * f, pw * f), flat = new THREE.Quaternion();
      pane.position.copy(a);
      this.panes.add(pane);
      setTimeout(() => this._run(2600, (k) => {
        const e = glide(k), up = Math.min(1, k * 1.6);
        pane.position.lerpVectors(a, b, e);
        pane.position.z += Math.sin(Math.PI * k) * 1.6;
        pane.quaternion.slerpQuaternions(flat, stand, ease(up));
        pane.scale.setScalar(1 + (f - 1) * e);
        pane.material.uniforms.alive.value = Math.min(1, k * 4);
      }, () => {
        if (!pane.parent) return;
        this._tag(it.label, new THREE.Vector3(b.x, b.y, b.z + (ph * f) / 2));
        this.tags[this.tags.length - 1].owner = pane;
        setTimeout(() => {
          if (!pane.parent) return;
          if (!this.plan) this.swarm.fade(1);
          this._run(900, (q) => { pane.material.uniforms.alive.value = 1 - q; }, () => this._drop(pane));
        }, 6000);
      }), CALM.matches ? 0 : 300 + n * 700);
    });
    this.spots(rest.map((it) => ({ ...it, key: it.key })), { high: 0, every: 260, ms: 8000 });
  }

  /** What the AI is looking at right now comes up from the sheet, larger, and faces the audience. */
  peek(it) {
    if (!this.sheet) return;
    this.looks.children.forEach((o) => { o.userData.leave = true; });
    const [x0, y0, x1, y1] = this._spot(it.box), w = x1 - x0, h = y1 - y0;
    if (!(w > 0 && h > 0)) return;
    const g = new THREE.Group(), pane = this._piece(it.box, w, h, 4);
    const a = new THREE.Vector3((x0 + x1) / 2, (y0 + y1) / 2, 0.06), corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(([x, y]) => new THREE.Vector3(x, y, 0.06));
    const rays = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: ORANGE, transparent: true, opacity: 0.6 }));
    rays.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(48), 3));
    rays.frustumCulled = false;
    pane.renderOrder = 5;
    g.add(pane, rays);
    this.looks.add(g);
    const right = new THREE.Vector3(), up = new THREE.Vector3(), b = new THREE.Vector3(), flat = new THREE.Quaternion(), c = new THREE.Vector3();
    let k = 0, last = performance.now();
    const born = last;
    this.anims.push(() => {
      if (!g.parent) return false;
      const now = performance.now(), dt = (now - last) / 1000;
      last = now;
      const leaving = g.userData.leave || now - born > 4500;
      k = CALM.matches ? +!leaving : Math.max(0, Math.min(1, k + (leaving ? -dt : dt) / 1.1));
      if (leaving && k <= 0) { this._drop(g); return false; }
      const e = glide(k), q = this.camera.quaternion;
      right.set(1, 0, 0).applyQuaternion(q);
      up.set(0, 1, 0).applyQuaternion(q);
      // a fixed place on the screen, between the steps and the model, wherever the camera is
      const far = this.camera.position.distanceTo(this.controls.target) * 0.62, high = 2 * far * Math.tan((this.camera.fov * Math.PI) / 360), wide = high * this.camera.aspect;
      const f = Math.min((wide * 0.2) / w, (high * 0.3) / h);
      b.set(0, 0, -1).applyQuaternion(q).multiplyScalar(far).add(this.camera.position).addScaledVector(right, wide * -0.17).addScaledVector(up, high * 0.2);
      pane.position.lerpVectors(a, b, e);
      pane.quaternion.slerpQuaternions(flat, q, e);
      pane.scale.setScalar(1 + (f - 1) * e);
      pane.material.uniforms.alive.value = Math.min(1, k * 3);
      rays.material.opacity = 0.3 * Math.min(1, k * 3);
      const at = rays.geometry.attributes.position;
      [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([sx, sy], i) => {
        c.set((sx * w) / 2, (sy * h) / 2, 0).multiplyScalar(pane.scale.x).applyQuaternion(pane.quaternion).add(pane.position);
        at.setXYZ(i * 2, corners[i].x, corners[i].y, corners[i].z);
        at.setXYZ(i * 2 + 1, c.x, c.y, c.z);
        const nxt = corners[(i + 1) % 4];
        at.setXYZ(8 + i * 2, corners[i].x, corners[i].y, corners[i].z);
        at.setXYZ(9 + i * 2, nxt.x, nxt.y, nxt.z);
      });
      at.needsUpdate = true;
      return true;
    });
  }

  // ------------------------------------------------------------ what was found on the sheet
  _spot([x0, y0, x1, y1]) {
    const [w, h] = this.size;
    return [(x0 - 0.5) * w, (0.5 - y1) * h, (x1 - 0.5) * w, (0.5 - y0) * h];
  }

  /** Light up boxes of the sheet, one after the other. ``items``: [{id, label, box: fractions of the sheet}] */
  spots(items, { color = ICE, tag = true, every = 130, high = 0.55, most = 99, ms = 0 } = {}) {
    const round = this.round = this.round || 0;
    items.forEach((it, n) => setTimeout(() => { if (round === this.round) this._addSpot(it, color, tag && n < most, high, ms); }, CALM.matches ? 0 : n * every));
  }

  _addSpot(it, color, tag, high, ms) {
    if (!this.sheet) return;
    const old = this.marks.children.find((m) => m.userData.key === it.key);
    if (old && it.key) this._dropMark(old);
    const [x0, y0, x1, y1] = this._spot(it.box);
    const g = new THREE.Group();
    g.userData.key = it.key;
    const ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]].map(([x, y]) => new THREE.Vector3(x, y, 0.02));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(ring), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0 }));
    const wall = new THREE.BufferGeometry(), pos = [], shade = [], c = new THREE.Color(color);
    for (let i = 0; i < 4; i++) {
      const a = ring[i], b = ring[i + 1];
      pos.push(a.x, a.y, 0, b.x, b.y, 0, b.x, b.y, 1, a.x, a.y, 0, b.x, b.y, 1, a.x, a.y, 1);
      for (const k of [1, 1, 0, 1, 0, 0]) shade.push(c.r, c.g, c.b, k);
    }
    wall.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    wall.setAttribute('color', new THREE.Float32BufferAttribute(shade, 4));
    const curtain = new THREE.Mesh(wall, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.55, depthWrite: false, side: THREE.DoubleSide }));
    curtain.scale.z = 0.001;
    g.add(line, curtain);
    this.marks.add(g);
    this._run(650, (k) => { line.material.opacity = k; curtain.scale.z = Math.max(0.001, high * ease(k)); });
    this._run(3200, (k) => { curtain.material.opacity = 0.55 - 0.4 * k; });
    if (ms) setTimeout(() => { if (g.parent) this._run(700, (k) => { line.material.opacity = 1 - k; curtain.material.opacity = Math.min(curtain.material.opacity, 1 - k); }, () => { if (g.parent) this._dropMark(g); }); }, ms);
    if (tag && it.label) this._tag(it.label, new THREE.Vector3((x0 + x1) / 2, y1, high * 0.9), it.cls || '', it.key, ms);
  }

  _dropMark(g) {
    g.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    this.marks.remove(g);
    this.tags = this.tags.filter((t) => t.key !== g.userData.key || !t.key || (t.div.remove(), false));
  }

  clearMarks() {
    this.round = (this.round || 0) + 1;                 // marks still on their way do not come any more
    for (const g of [...this.marks.children]) this._dropMark(g);
    this.clearTags();
  }

  fadeMarks() {
    this.round = (this.round || 0) + 1;
    const all = [...this.marks.children];
    this.clearTags();
    this._run(700, (k) => all.forEach((g) => g.children.forEach((o) => { o.material.opacity *= 1 - k * 0.3; })), () => all.forEach((g) => this._dropMark(g)));
  }

  // ------------------------------------------------------------ labels in the page, pinned to points in space
  _tag(text, at, cls = '', key = '', ms = 0) {
    const div = document.createElement('div');
    div.className = 'stage-tag ' + cls;
    div.style.opacity = '0';
    div.style.transform = 'translate(-999px, 0)';
    const b = document.createElement('b');
    b.textContent = text;
    div.append(b);
    this.labels.append(div);
    this.tags.push({ div, at, key, until: ms ? performance.now() + ms : 0 });
    while (this.tags.length > 30) this.tags.shift().div.remove();
  }

  clearTags(all = false) {
    this.tags = this.tags.filter((t) => (!all && t.owner?.parent) || (t.div.remove(), false));
  }

  _placeTags() {
    if (!this.tags.length) return;
    const w = this.host.clientWidth, h = this.host.clientHeight, now = performance.now(), v = new THREE.Vector3(), used = [];
    const top = document.body.classList.contains('running') ? 110 : 44;      // below the title of the run
    this.tags = this.tags.filter((t) => !t.until || t.until > now || (t.div.remove(), false));
    for (const t of [...this.tags].reverse()) {
      v.copy(t.at);
      if (t.model) this.model.localToWorld(v);
      v.project(this.camera);
      let x = ((v.x + 1) / 2) * w, y = ((1 - v.y) / 2) * h;
      // the newest label keeps its place, older ones give way
      const half = (t.wide ??= t.div.offsetWidth) / 2, hits = () => used.some(([a, b, c]) => Math.abs(a - x) < half + c + 4 && Math.abs(b - y) < 28);
      for (let n = 0; n < 5 && hits(); n++) y -= 28;
      if (hits() || y < top) { t.div.style.opacity = '0'; continue; }
      used.push([x, y, half]);
      t.div.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -100%)`;
      t.div.style.opacity = v.z < 1 ? '' : '0';
    }
  }

  // ------------------------------------------------------------ the model
  clearModel() {
    for (const it of this.items.values()) it.group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    this.ghosts.children.forEach((o) => { o.geometry.dispose(); o.material.dispose(); });
    this.model.clear();
    this.ghosts.clear();
    this.model.add(this.ghosts);
    for (const o of [...this.sizes.children]) this._drop(o);
    this.exploded = null;
    this.shade.material.opacity = 0;
    this.items.clear();
    this.meshes.clear();
    this.plan = null;
  }

  /** The model as planned, in white: points gather into it the first time, later only what is new lights up. */
  setPlan(plan, { ghost = true, gather = false } = {}) {
    const known = this.plan && gather ? this.known : null;
    this.clearModel();
    this.plan = plan;
    this.known = new Set();
    const box = new THREE.Box3(), rows = plan.primitives.filter((p) => !p.negative).map((p) => [p, primitiveGeometry(p)]);
    rows.forEach(([, g]) => box.union(g.boundingBox));
    if (box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3());
    const scale = MODEL / Math.max(size.x, size.y, size.z * 1.15, 1);
    this.model.scale.setScalar(scale);
    this.model.position.set(-mid.x * scale, -mid.y * scale, -box.min.z * scale + 0.05);
    this.tall = size.z * scale;
    this.span = Math.max(size.x, size.y, size.z);
    this.real = size;
    this.local = box;
    this.scaled = scale;
    this.shade.scale.set(size.x * scale * 1.7, size.y * scale * 1.9, 1);
    const first = gather && this.sheet && !known;
    this.tour = null;
    if (first) {
      if (!this.swarm.points.visible) this.begin();
      this.tour = null;
      for (const o of [...this.panes.children]) this._drop(o);
      this.swarm.fade(1);
      this.swarm.aim(surfacePoints(rows.map(([, g]) => g), POINTS, scale, this.model.position));
      setTimeout(() => this.swarm.fade(0), 2600);
    } else this.swarm.fade(0);
    const wait = first && !CALM.matches ? 0.55 : 0, fresh = [];
    for (const [p, g] of rows) {
      if (!ghost) { g.dispose(); continue; }
      const { id, ...shape } = p, key = JSON.stringify(shape), old = known?.has(key);
      this.known.add(key);
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(g, 28), new THREE.LineBasicMaterial({ color: this.night ? 0x15181a : WIRE, transparent: true, opacity: old ? 0.7 : 0 }));
      const clay = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: this.night ? CLAY_NIGHT : CLAY, metalness: 0, roughness: 0.9, emissive: GLOW, emissiveIntensity: 0, transparent: !old, opacity: old ? 1 : 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: Math.max(1, 80 - this.ghosts.children.length) }));
      line.userData.id = clay.userData.id = id;
      this.ghosts.add(clay, line);
      if (!old) fresh.push([clay, line]);
    }
    if (!ghost) return;
    this._run(first ? 3200 : 1400, (k) => {
      const e = Math.max(0, (k - wait) / (1 - wait));
      for (const [clay, line] of fresh) {
        clay.material.opacity = Math.min(1, e * 1.5);
        clay.material.emissiveIntensity = first ? 0 : 0.7 * (1 - e);          // a part that is new in this round
        line.material.opacity = 0.7 * e;
        if (k === 1) { clay.material.transparent = false; clay.material.needsUpdate = true; }
      }
      this.shade.material.opacity = this.night ? 0 : Math.max(this.shade.material.opacity, 0.8 * e);
    });
  }

  /** Real CAD bodies with every cut in them, used instead of the plain shapes as soon as they are there. */
  setCad(preview) {
    for (const body of preview.bodies) {
      const raw = new THREE.BufferGeometry();
      raw.setAttribute('position', new THREE.Float32BufferAttribute(body.vertices.flat(), 3));
      raw.setIndex(body.triangles.flat());
      const g = raw.toNonIndexed();
      raw.dispose();
      g.computeVertexNormals();
      g.computeBoundingBox();
      this.meshes.set(body.id, g);
    }
    for (const [id, it] of this.items) if (!it.neg && this.meshes.has(id)) this._solid(id, false);
  }

  _solid(id, animate = true) {
    const p = this.plan?.primitives.find((q) => q.id === id);
    const geometry = this.meshes.get(id)?.clone() || (p && primitiveGeometry(p));
    if (!geometry) return null;
    const old = this.items.get(id);
    if (old) { this.model.remove(old.group); old.group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); }); }
    const material = new THREE.MeshStandardMaterial({ color: STEEL[Math.max(0, (this.plan?.primitives || []).filter((q) => !q.negative).findIndex((q) => q.id === id)) % STEEL.length], metalness: 0.04, roughness: 0.65, emissive: GLOW, emissiveIntensity: animate ? 0.9 : 0, transparent: true, opacity: 1, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
    material.polygonOffsetUnits = Math.max(1, 80 - 2 * this.items.size);      // faces that touch: the later part wins, no flicker
    const mesh = new THREE.Mesh(geometry, material);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 28), new THREE.LineBasicMaterial({ color: animate ? 0xff5a1f : 0x2b3135, transparent: true, opacity: animate ? 1 : 0.75 }));
    const group = new THREE.Group();
    group.add(mesh, edges);
    this.model.add(group);
    this.items.set(id, { group, mesh, edges, neg: false });
    this.ghosts.children.forEach((o) => { if (o.userData.id === id) o.visible = false; });          // steel takes the place of white
    if (!animate) return group;
    const drop = this.span * 0.55, cold = new THREE.Color(0x2b3135), lit = new THREE.Color(0xff5a1f);
    this._run(620, (k) => { group.position.z = drop * Math.pow(1 - k, 3); material.opacity = Math.min(1, k * 1.8); });
    this._run(1700, (k) => { material.emissiveIntensity = 0.9 * (1 - k) ** 2; edges.material.color.copy(lit).lerp(cold, k); edges.material.opacity = 1 - 0.25 * k; });
    return group;
  }

  /** One part is created: it lands in its place; a hole flashes where it is cut. */
  part(p, label = '') {
    if (p.negative) { this._cut(p); return; }
    if (!this._solid(p.id)) return;
    const total = this.plan.primitives.filter((q) => !q.negative).length;
    this.swarm.fade(0);
    this.shade.material.opacity = this.night ? 0 : Math.max(0.8, this.items.size / total);
    setTimeout(() => this._impact(p.id), CALM.matches ? 0 : 560);
    if (label) {
      const bb = this.items.get(p.id).mesh.geometry.boundingBox;
      this.tags.filter((t) => t.model).forEach((t) => { t.until = Math.min(t.until, performance.now() + 500); });
      this._tag(label, new THREE.Vector3((bb.min.x + bb.max.x) / 2, (bb.min.y + bb.max.y) / 2, bb.max.z), 'part', '', 2400);
      this.tags[this.tags.length - 1].model = true;
    }
  }

  /** Where a part lands: a ring runs over the paper and sparks fly. */
  _impact(id) {
    const it = this.items.get(id);
    if (!it || CALM.matches || (this.busy || 0) > 1) return;
    const bb = it.mesh.geometry.boundingBox, at = new THREE.Vector3((bb.min.x + bb.max.x) / 2, (bb.min.y + bb.max.y) / 2, bb.min.z);
    const wide = Math.max(bb.max.x - bb.min.x, bb.max.y - bb.min.y) * this.scaled;
    this.model.localToWorld(at);
    const fly = sparks(at, 24, 0.5 + wide * 0.22);
    fly.material.uniforms.size.value = this.swarm.u.size.value * 1.5;
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.94, 1, 64), new THREE.MeshBasicMaterial({ color: HOT, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
    ring.position.set(at.x, at.y, Math.max(0.05, at.z));
    this.scene.add(fly, ring);
    this.busy = (this.busy || 0) + 1;
    this._run(950, (k) => { fly.material.uniforms.k.value = k; ring.scale.setScalar(wide * 0.4 + 2.6 * ease(k)); ring.material.opacity = 0.5 * (1 - k); }, () => { this.busy -= 1; this._drop(fly); this._drop(ring); });
  }

  /** Length, width and height of the finished model, drawn like on a sheet. */
  dimensions() {
    for (const o of [...this.sizes.children]) this._drop(o);
    if (!this.local) return;
    const s = this.scaled, at = this.model.position, lo = this.local.min.clone().multiplyScalar(s).add(at), hi = this.local.max.clone().multiplyScalar(s).add(at), gap = 0.7, tick = 0.16;
    const rows = [
      [new THREE.Vector3(lo.x, lo.y - gap, 0.06), new THREE.Vector3(hi.x, lo.y - gap, 0.06), new THREE.Vector3(0, 1, 0), this.real.x],
      [new THREE.Vector3(hi.x + gap, lo.y, 0.06), new THREE.Vector3(hi.x + gap, hi.y, 0.06), new THREE.Vector3(1, 0, 0), this.real.y],
      [new THREE.Vector3(lo.x - gap, lo.y, lo.z), new THREE.Vector3(lo.x - gap, lo.y, hi.z), new THREE.Vector3(1, 0, 0), this.real.z],
    ];
    rows.forEach(([a, b, side, mm], n) => {
      const line = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: ORANGE, transparent: true })), v = side.clone().multiplyScalar(tick);
      line.geometry.setFromPoints([a, b, a.clone().sub(v), a.clone().addScaledVector(v, 1), b.clone().sub(v), b.clone().addScaledVector(v, 1)]);
      this.sizes.add(line);
      const pos = line.geometry.attributes.position, mid = a.clone().lerp(b, 0.5), full = pos.array.slice();
      this._run(900 + n * 250, (k) => { for (let i = 0; i < 6; i++) for (let c = 0; c < 3; c++) pos.array[i * 3 + c] = mid.getComponent(c) + (full[i * 3 + c] - mid.getComponent(c)) * ease(k); pos.needsUpdate = true; });
      this._tag(`${Math.round(mm).toLocaleString()} mm`, mid, 'dim');
      this.tags[this.tags.length - 1].owner = line;
    });
  }

  /** The model comes apart, so that every piece is seen, and closes again. */
  explode(done) {
    const mid = this.local.getCenter(new THREE.Vector3()), away = [...this.items.values()].map((it) => {
      const c = it.mesh.geometry.boundingBox.getCenter(new THREE.Vector3()).sub(mid);
      c.z += (mid.z - this.local.min.z);                     // everything leaves the paper upwards
      return [it.group, c.multiplyScalar(0.75)];
    });
    const mine = this.exploded = {};
    this._run(3400, (k) => {
      if (this.exploded !== mine) return;
      const e = k < 0.3 ? glide(k / 0.3) : k < 0.62 ? 1 + 0.05 * Math.sin((k - 0.3) * 9.8) : 1 - glide((k - 0.62) / 0.38);
      for (const [g, c] of away) g.position.copy(c).multiplyScalar(e);
    }, () => { if (this.exploded === mine) done?.(); });
  }

  _cut(p) {
    const g = primitiveGeometry(p);
    const flash = new THREE.LineSegments(new THREE.EdgesGeometry(g, 28), new THREE.LineBasicMaterial({ color: HOT, transparent: true, depthTest: false }));
    g.dispose();
    this.model.add(flash);
    this._run(900, (k) => { flash.material.opacity = 1 - k; }, () => { this.model.remove(flash); flash.geometry.dispose(); flash.material.dispose(); });
  }

  /** Everything at once, without a show: the background of the start page. */
  showModel(plan, preview) {
    this.setPlan(plan, { ghost: false });
    if (preview) this.setCad(preview);
    for (const p of plan.primitives) if (!p.negative) this._solid(p.id, false);
    this.items.forEach((it, id) => {
      it.mesh.material.opacity = 0;
      it.edges.material.opacity = 0;
      const wait = Math.random() * 0.5;
      this._run(1500, (k) => { const e = Math.max(0, (k - wait) / (1 - wait)); it.mesh.material.opacity = e; it.edges.material.opacity = 0.75 * e; });
    });
    this._run(1500, (k) => { if (this.plan === plan) this.shade.material.opacity = k; });
    this.dimensions();
  }

  finish() {
    this.clearTags();
    this.ghosts.visible = false;
    this.swarm.fade(0);
    this.tour = null;
    const walls = [...this.panes.children, ...this.looks.children];
    this._run(900, (k) => walls.forEach((o) => { if (o.material?.uniforms) o.material.uniforms.alive.value = Math.min(o.material.uniforms.alive.value, 1 - k); }), () => walls.forEach((o) => this._drop(o)));
    this._flash();
    this.look('proud', 1800);
    this.sway(0.6);
    const few = this.items.size > 1 && !CALM.matches, plan = this.plan;
    const end = () => {
      if (this.plan !== plan || !plan) return;
      this._flash();
      this.items.forEach((it) => this._run(1100, (k) => { it.mesh.material.emissive.set(LOCK); it.mesh.material.emissiveIntensity = 0.6 * (1 - k) ** 2; }));
      this.dimensions();
      this.turn(true, 1.2);
    };
    if (few) setTimeout(() => { if (this.plan === plan && plan) this.explode(end); }, 900); else end();
  }

  _flash() {
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.965, 1, 96), new THREE.MeshBasicMaterial({ color: LOCK, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
    ring.position.z = 0.04;
    this.scene.add(ring);
    this._run(1300, (k) => { ring.scale.setScalar(0.5 + 17 * ease(k)); ring.material.opacity = 1 - k; }, () => this._drop(ring));
  }

  reset() {
    this.ghosts.visible = true;
    this.turn(false);
    this._stopShow();
  }
}

function loadImage(url) {
  return new Promise((resolve) => {
    const im = new Image();
    im.onload = () => resolve(bolder(im));
    im.onerror = () => resolve(null);
    im.src = url;
  });
}

/** Hairlines vanish when a sheet lies far away: draw every line a little wider. */
function bolder(im) {
  const f = Math.min(1, 2600 / Math.max(im.width, im.height)), c = document.createElement('canvas');
  c.width = Math.round(im.width * f);
  c.height = Math.round(im.height * f);
  const g = c.getContext('2d');
  g.fillStyle = '#fff';
  g.fillRect(0, 0, c.width, c.height);
  g.globalCompositeOperation = 'darken';
  for (const [x, y] of [[0, 0], [1.2, 0], [-1.2, 0], [0, 1.2], [0, -1.2]]) g.drawImage(im, x, y, c.width, c.height);
  return c;
}

/** A DXF has no picture of its own: draw its lines on white paper. */
function drawEntities({ entities = [], bbox }) {
  if (!bbox || !entities.length) return null;
  const [x0, y0, x1, y1] = bbox, w = Math.max(x1 - x0, 1), h = Math.max(y1 - y0, 1), f = 2200 / Math.max(w, h);
  const c = document.createElement('canvas');
  c.width = Math.max(64, Math.round(w * f));
  c.height = Math.max(64, Math.round(h * f));
  const g = c.getContext('2d'), X = (v) => (v - x0) * f, Y = (v) => (y1 - v) * f;
  g.fillStyle = '#fff';
  g.fillRect(0, 0, c.width, c.height);
  g.strokeStyle = g.fillStyle = '#000';
  g.lineWidth = 2.4;
  for (const e of entities) {
    g.beginPath();
    if (e.t === 'L') { g.moveTo(X(e.p[0]), Y(e.p[1])); g.lineTo(X(e.p[2]), Y(e.p[3])); }
    else if (e.t === 'P' || e.t === 'S') { e.pts.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](X(p[0]), Y(p[1]))); if (e.closed) g.closePath(); }
    else if (e.t === 'C') g.arc(X(e.c[0]), Y(e.c[1]), e.r * f, 0, Math.PI * 2);
    else if (e.t === 'A') g.arc(X(e.c[0]), Y(e.c[1]), e.r * f, (-e.a[0] * Math.PI) / 180, (-e.a[1] * Math.PI) / 180, true);
    else if (e.t === 'T') { g.font = `${Math.max(8, e.h * f)}px sans-serif`; g.textAlign = ['left', 'center', 'right'][e.ha || 0]; g.fillText(e.txt, X(e.p[0]), Y(e.p[1])); continue; }
    g.stroke();
  }
  return c;
}
