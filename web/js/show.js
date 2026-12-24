// What makes the live run worth watching: the ink of the drawing turns into particles, the particles into the model.
import * as THREE from '../vendor/three.module.min.js';

export const ORANGE = 0xff5a1f;
const raw = (hex, c = new THREE.Color()) => c.setHex(hex, THREE.LinearSRGBColorSpace);      // own shaders write the screen colour as it is
const CALM = matchMedia('(prefers-reduced-motion: reduce)');

/** ``n`` random points on the dark lines of a sheet, on the plane z = 0. */
export function inkPoints(canvas, n, [w, h]) {
  const f = Math.min(1, 900 / Math.max(canvas.width, canvas.height)), c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(canvas.width * f));
  c.height = Math.max(1, Math.round(canvas.height * f));
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(canvas, 0, 0, c.width, c.height);
  const px = g.getImageData(0, 0, c.width, c.height).data, dark = [];
  for (let i = 0; i < c.width * c.height; i++) if (px[i * 4] + px[i * 4 + 1] + px[i * 4 + 2] < 480) dark.push(i);
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const at = dark.length ? dark[Math.floor(Math.random() * dark.length)] : Math.floor(Math.random() * c.width * c.height);
    out[i * 3] = (((at % c.width) + Math.random()) / c.width - 0.5) * w;
    out[i * 3 + 1] = (0.5 - (Math.floor(at / c.width) + Math.random()) / c.height) * h;
    out[i * 3 + 2] = 0.02;
  }
  return out;
}

/** A block of points that is not a model yet: most of them on its edges and on a lattice in its faces. */
export function blockPoints(n, s, z) {
  const out = new Float32Array(n * 3), snap = (v) => Math.round((v + 0.5) * 6) / 6 - 0.5;
  for (let i = 0; i < n; i++) {
    const p = [Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5], a = Math.floor(Math.random() * 3), b = (a + 1 + Math.floor(Math.random() * 2)) % 3;
    p[a] = Math.random() < 0.5 ? -0.5 : 0.5;
    p[b] = Math.random() < 0.45 ? (Math.random() < 0.5 ? -0.5 : 0.5) : snap(p[b]);
    out.set([p[0] * s, p[1] * s, p[2] * s + z], i * 3);
  }
  return out;
}

/** ``n`` points spread evenly over the faces of the parts, moved into the scene. */
export function surfacePoints(geometries, n, scale, at) {
  const tris = [], ends = [];
  let sum = 0;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), u = new THREE.Vector3(), v = new THREE.Vector3();
  for (const g of geometries) {
    const pos = g.attributes.position, ix = g.index, count = ix ? ix.count : pos.count;
    for (let i = 0; i < count; i += 3) {
      const [p, q, r] = [0, 1, 2].map((k) => (ix ? ix.getX(i + k) : i + k));
      a.fromBufferAttribute(pos, p); b.fromBufferAttribute(pos, q); c.fromBufferAttribute(pos, r);
      const area = u.subVectors(b, a).cross(v.subVectors(c, a)).length();
      if (!(area > 0)) continue;
      sum += Math.sqrt(area);                       // small parts get more than their share, so that they show
      ends.push(sum);
      tris.push([a.toArray(), b.toArray(), c.toArray()]);
    }
  }
  const out = new Float32Array(n * 3);
  if (!tris.length) return out;
  for (let i = 0; i < n; i++) {
    const want = Math.random() * sum;
    let lo = 0, hi = ends.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (ends[m] < want) lo = m + 1; else hi = m; }
    const [p, q, r] = tris[lo];
    let s = Math.random(), t = Math.random();
    if (s + t > 1) { s = 1 - s; t = 1 - t; }
    for (let k = 0; k < 3; k++) out[i * 3 + k] = (p[k] + (q[k] - p[k]) * s + (r[k] - p[k]) * t) * scale + at.getComponent(k);
  }
  return out;
}

const SWARM = {
  vertexShader: `
    attribute vec3 aInk, aFrom, aTo; attribute vec4 aSeed;
    uniform float time, form, morph, size, alive; varying float vA, vHot;
    void main(){
      vec3 goal = mix(aFrom, aTo, smoothstep(0., 1., clamp(morph * 1.5 - aSeed.y * .5, 0., 1.)));
      float stream = step(aSeed.w, .08);
      float k0 = clamp(form * 1.7 - aSeed.x * .7, 0., 1.); k0 = k0 * k0 * (3. - 2. * k0);
      float k1 = fract(time * (.05 + .07 * aSeed.z) + aSeed.x);
      float k = mix(k0, k1, stream), arc = sin(3.14159 * k), turn = aSeed.x * 6.283 + time * .6 + k * 5.;
      vec3 p = mix(aInk, goal, k);
      p.xy += vec2(cos(turn), sin(turn)) * arc * (.1 + .4 * aSeed.z * aSeed.z);
      p.z += arc * 1.2 * aSeed.y;
      p += .025 * sin(time * vec3(1.3, 1.7, 1.1) + aSeed.xyz * 40.) * k;
      p += (aSeed.xyz - .5) * morph * (1. - morph) * 5.;
      vec4 mv = modelViewMatrix * vec4(p, 1.);
      gl_Position = projectionMatrix * mv;
      gl_PointSize = size * mix(1., 1.35, stream) * (.55 + .9 * aSeed.z) / -mv.z;
      vHot = stream * (1. - k * .4);
      vA = alive * mix(mix(.0, .85, k), arc, stream);
    }`,
  fragmentShader: `
    uniform vec3 cold, hot; varying float vA, vHot;
    void main(){
      float d = length(gl_PointCoord - .5);
      gl_FragColor = vec4(mix(cold, hot, vHot), vA * smoothstep(.5, .32, d));
      if (gl_FragColor.a < .02) discard;
    }`,
};

export class Swarm {
  constructor(n = 26000) {
    this.n = n;
    const g = this.geometry = new THREE.BufferGeometry(), seed = new Float32Array(n * 4).map(() => Math.random());
    for (const name of ['position', 'aInk', 'aFrom', 'aTo']) g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 4));
    this.u = { time: { value: 0 }, form: { value: 0 }, morph: { value: 1 }, size: { value: 40 }, alive: { value: 0 }, cold: { value: raw(0x23292d) }, hot: { value: raw(0xff5a1f) } };
    this.points = new THREE.Points(g, new THREE.ShaderMaterial({ ...SWARM, uniforms: this.u, transparent: true, depthWrite: false }));
    this.points.frustumCulled = false;
    this.points.renderOrder = 4;
    this.points.visible = false;
    this.want = { alive: 0, form: 0, pace: 1 };
  }

  _fill(name, data) {
    this.geometry.attributes[name].array.set(data);
    this.geometry.attributes[name].needsUpdate = true;
  }

  /** The drawing starts to give off its ink; the points gather in a block over it. */
  start(ink, block) {
    this._fill('aInk', ink);
    this._fill('aFrom', block);
    this._fill('aTo', block);
    this.u.form.value = 0;
    this.u.morph.value = 1;
    this.grow(1, 26);
    this.want.alive = 1;
    this.points.visible = true;
  }

  /** ``to`` is how much of the block or model has formed in ``seconds`` from now. */
  grow(to, seconds) { this.want.form = to; this.want.pace = 1 / Math.max(0.1, seconds); }

  aim(target) {
    this._fill('aFrom', this.geometry.attributes.aTo.array);
    this._fill('aTo', target);
    this.u.morph.value = 0;
    this.grow(1, 2.5);
  }

  fade(to) { this.want.alive = to; }

  frame(seconds, dt) {
    if (!this.points.visible) return;
    const u = this.u, w = this.want, step = CALM.matches ? 1 : dt;
    u.time.value = CALM.matches ? 0 : seconds;
    u.form.value = Math.min(w.form, u.form.value + step * w.pace);
    u.morph.value = Math.min(1, u.morph.value + step / 2.2);
    u.alive.value += (w.alive - u.alive.value) * Math.min(1, step * (w.alive === 0 ? 4 : 1.6));
    if (w.alive === 0 && u.alive.value < 0.01) this.points.visible = false;
  }

  night(on) {
    raw(on ? 0x5d6f78 : 0x23292d, this.u.cold.value);
    raw(on ? 0xd9571f : 0xff5a1f, this.u.hot.value);
    this.points.material.blending = on ? THREE.AdditiveBlending : THREE.NormalBlending;
    this.points.material.needsUpdate = true;
  }
}

/** A piece of the sheet as a sheet of its own. ``box`` is in shares of the page, from its top left corner. */
export function cutOut(map, [x0, y0, x1, y1], [w, h], px, night, zoom = 1) {
  const material = new THREE.ShaderMaterial({
    transparent: true, side: THREE.DoubleSide,
    uniforms: { map: { value: map }, px: { value: px }, rect: { value: new THREE.Vector4(x0, 1 - y1, x1, 1 - y0) }, alive: { value: 0 }, night, lines: { value: new THREE.Vector2(0.045 / zoom / w, 0.045 / zoom / h) } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
    fragmentShader: `
      uniform sampler2D map; uniform vec4 rect; uniform vec2 px, lines; uniform float alive, night; varying vec2 vUv;
      float ink(vec2 p){ return 1. - dot(texture2D(map, p).rgb, vec3(.333)); }
      void main(){
        vec2 p = mix(rect.xy, rect.zw, vUv);
        float a = smoothstep(.1, .55, max(ink(p), .7 * max(ink(p + vec2(px.x, 0.)), ink(p + vec2(0., px.y)))));
        vec3 day = mix(vec3(1.), vec3(.09, .11, .12), a), dark = mix(vec3(.10, .115, .125), vec3(1., .82, .70), a);
        vec2 e = step(vUv, lines) + step(1. - lines, vUv);
        vec3 col = mix(mix(day, dark, night), vec3(1., .353, .122), clamp(e.x + e.y, 0., 1.));
        gl_FragColor = vec4(col, alive * mix(.95, .88, night));
        #include <colorspace_fragment>
      }`.replace('#include <colorspace_fragment>', ''),
  });
  return new THREE.Mesh(new THREE.PlaneGeometry(w, h), material);
}

/** Sparks that fly up and fall back. The caller drives ``k`` from 0 to 1. */
export function sparks(at, n, reach, color = ORANGE) {
  const g = new THREE.BufferGeometry(), v = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2, r = (0.4 + Math.random()) * reach;
    v.set([Math.cos(a) * r, Math.sin(a) * r, (0.8 + Math.random() * 1.8) * reach], i * 3);
  }
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute('aV', new THREE.BufferAttribute(v, 3));
  const m = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, uniforms: { k: { value: 0 }, size: { value: 60 }, color: { value: raw(color) } },
    vertexShader: 'attribute vec3 aV; uniform float k, size; void main(){ vec3 p = aV * k; p.z -= 2.2 * length(aV) * k * k; vec4 mv = modelViewMatrix * vec4(p, 1.); gl_Position = projectionMatrix * mv; gl_PointSize = size * (1. - k) / -mv.z; }',
    fragmentShader: 'uniform vec3 color; uniform float k; void main(){ float d = length(gl_PointCoord - .5); if (d > .5) discard; gl_FragColor = vec4(mix(vec3(1., .85, .5), color, k), 1. - k); }',
  });
  const p = new THREE.Points(g, m);
  p.position.copy(at);
  p.frustumCulled = false;
  p.renderOrder = 6;
  return p;
}
