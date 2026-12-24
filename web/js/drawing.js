// SVG renderer for the drawing entities produced by core/dxf_reader.py
const NS = 'http://www.w3.org/2000/svg';
const STYLE = {
  v: { stroke: '#1B2B33', width: 1.25 },
  h: { stroke: '#A8690A', width: 1, dash: '6 4' },
  c: { stroke: '#B8860B', width: .8, dash: '12 3 2 3' },
  d: { stroke: '#2D6A8E', width: .8 },
  f: { stroke: '#93A4AC', width: .8 },
  x: { stroke: '#4B606B', width: 1 },
  g: { stroke: '#4B606B', width: .8 },
};
const VIEW_LABEL = { front: '主视图', top: '俯视图', side: '侧视图' };
let UID = 0;

function el(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

function arcPath(cx, cy, r, a0, a1) {
  // DXF arcs are counter-clockwise; y is flipped on screen
  let sweep = a1 - a0;
  if (sweep <= 0) sweep += 360;
  const rad = (d) => (d * Math.PI) / 180;
  const x0 = cx + r * Math.cos(rad(a0)), y0 = -(cy + r * Math.sin(rad(a0)));
  const x1 = cx + r * Math.cos(rad(a0 + sweep)), y1 = -(cy + r * Math.sin(rad(a0 + sweep)));
  return `M${x0} ${y0}A${r} ${r} 0 ${sweep > 180 ? 1 : 0} 0 ${x1} ${y1}`;
}

export class DrawingView {
  constructor(host, { interactive = true, compact = false } = {}) {
    this.host = host;
    this.interactive = interactive;
    this.compact = compact;
    this.svg = el('svg', { class: 'dwg-svg', width: '100%', height: '100%', preserveAspectRatio: 'xMidYMid meet' });
    this.svg.style.cssText = 'position:absolute;inset:0;display:block;cursor:' + (interactive ? 'grab' : 'default');
    this.uid = ++UID;
    this.defs = el('defs');
    this.defs.innerHTML = `<linearGradient id="scanTrail${this.uid}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#E8480C" stop-opacity="0"/><stop offset="1" stop-color="#E8480C" stop-opacity=".32"/></linearGradient>`;
    this.gMain = el('g');
    this.gMark = el('g');
    this.gViews = el('g');
    this.gHl = el('g');
    this.gFx = el('g');
    this.svg.append(this.defs, this.gMain, this.gMark, this.gViews, this.gHl, this.gFx);
    host.appendChild(this.svg);
    this.byId = new Map();
    this.vb = null;
    if (interactive) this._bindInteraction();
    new ResizeObserver(() => this._applyVB()).observe(host);
  }

  load(entities, bbox) {
    this.svg.classList.remove('pdf-sheet');
    this.gMain.replaceChildren();
    this.gMark.replaceChildren();
    this.gViews.replaceChildren();
    this.gHl.replaceChildren();
    this.gFx.replaceChildren();
    this.gMain.removeAttribute('clip-path');
    this.byId.clear();
    this.bbox = bbox;
    const frag = document.createDocumentFragment();
    for (const e of entities) {
      const node = this._entity(e);
      if (node) { frag.appendChild(node); this.byId.set(e.id, { e, node }); }
    }
    this.gMain.appendChild(frag);
    this.fit();
  }

  // A local raster of the full page shares the vector view's paper coordinates.
  loadPage(url, pdf, onError) {
    const { width_mm: w, height_mm: h } = pdf;
    this.loadImage(url, w, h, onError);
    this.svg.classList.add('pdf-sheet');
  }

  // The sheet itself as a picture (a scanned PDF page has no vector entities at all).
  loadImage(url, width, height, onError) {
    this.load([], [0, 0, width, height]);
    const page = el('image', { x: 0, y: -height, width, height, 'pointer-events': 'none' });
    page.addEventListener('error', () => {
      if (page.parentNode === this.gMain && onError) onError();
    });
    this.gMain.appendChild(page);
    page.setAttribute('href', url);
  }

  _entity(e) {
    const st = STYLE[e.s] || STYLE.v;
    if (e.t === 'T') {
      if (this.compact && e.s === 'f') return null;
      const t = el('text', {
        x: e.p[0], y: -e.p[1], 'font-size': e.h * 1.05, fill: e.s === 'f' ? '#71848E' : (e.s === 'd' ? '#2D6A8E' : '#23292D'),
        'text-anchor': ['start', 'middle', 'end'][e.ha || 0],
        'dominant-baseline': ['alphabetic', 'text-after-edge', 'central', 'text-before-edge'][e.va || 0],
        'font-family': 'Microsoft YaHei UI, Microsoft YaHei, sans-serif',
      });
      if (e.rot) t.setAttribute('transform', `rotate(${-e.rot} ${e.p[0]} ${-e.p[1]})`);
      t.textContent = e.txt;
      return t;
    }
    let d = '';
    if (e.t === 'L') d = `M${e.p[0]} ${-e.p[1]}L${e.p[2]} ${-e.p[3]}`;
    else if (e.t === 'P' || e.t === 'S') {
      d = e.pts.map((p, i) => `${i ? 'L' : 'M'}${p[0]} ${-p[1]}`).join('') + (e.closed || e.t === 'S' ? 'Z' : '');
    } else if (e.t === 'C') {
      const [cx, cy] = e.c, r = e.r;
      d = `M${cx - r} ${-cy}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
    } else if (e.t === 'A') d = arcPath(e.c[0], e.c[1], e.r, e.a[0], e.a[1]);
    else return null;
    const attrs = {
      d, fill: e.t === 'S' ? st.stroke : 'none', stroke: st.stroke, 'stroke-width': this.compact ? st.width * .8 : st.width,
      'vector-effect': 'non-scaling-stroke', 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    };
    if (st.dash) attrs['stroke-dasharray'] = st.dash;
    if (this.compact && e.s === 'f') attrs.opacity = .55;
    return el('path', attrs);
  }

  fit() {
    if (!this.bbox) return;
    const [x0, y0, x1, y1] = this.bbox;
    const w = Math.max(x1 - x0, 1), h = Math.max(y1 - y0, 1);
    const pad = this.compact ? .03 : .05;
    this.vb = { x: x0 - w * pad, y: -y1 - h * pad, w: w * (1 + 2 * pad), h: h * (1 + 2 * pad) };
    this._applyVB();
  }

  focusBox(b, pad = .25) {
    const [x0, y0, x1, y1] = b;
    const w = Math.max(x1 - x0, 1), h = Math.max(y1 - y0, 1);
    this.vb = { x: x0 - w * pad, y: -y1 - h * pad, w: w * (1 + 2 * pad), h: h * (1 + 2 * pad) };
    this._applyVB();
  }

  _applyVB() {
    if (!this.vb) return;
    const { x, y, w, h } = this.vb;
    this.svg.setAttribute('viewBox', `${x} ${y} ${w} ${h}`);
  }

  _refDiag() {
    if (this.vb) return Math.hypot(this.vb.w, this.vb.h) / 1.1;
    return Math.hypot(this.bbox[2] - this.bbox[0], this.bbox[3] - this.bbox[1]);
  }

  setViews(views = [], visible = true, animate = false) {
    this.gViews.replaceChildren();
    if (!visible || !views.length || !this.bbox) return;
    const diag = this._refDiag();
    const fs = diag * (animate ? .024 : .018), pad = diag * .012;
    views.forEach((v, i) => {
      const [x0, y0, x1, y1] = v.bbox;
      const r = el('rect', {
        x: x0 - pad, y: -y1 - pad, width: x1 - x0 + 2 * pad, height: y1 - y0 + 2 * pad, rx: pad * .6,
        fill: 'rgba(232,72,12,.06)', stroke: '#E8480C', 'stroke-width': 1.3, 'stroke-dasharray': '7 5',
        'vector-effect': 'non-scaling-stroke',
      });
      const label = (animate ? '✓ ' : '') + (v.label || VIEW_LABEL[v.role] || v.role);
      const tw = fs * (label.length + .9);
      const tag = el('rect', { x: x0 - pad, y: -y1 - pad - fs * 1.7, width: tw, height: fs * 1.5, rx: fs * .3, fill: '#E8480C' });
      const t = el('text', { x: x0 - pad + fs * .45, y: -y1 - pad - fs * .62, 'font-size': fs, fill: '#fff', 'font-weight': 700,
        'font-family': 'Microsoft YaHei UI, sans-serif' });
      t.textContent = label;
      const g = el('g');
      g.append(r, tag, t);
      if (animate) {
        r.setAttribute('class', 'vbox');
        g.setAttribute('class', 'vgrp');
        g.style.animationDelay = `${i * 0.55}s`;
      }
      this.gViews.appendChild(g);
    });
  }

  /** Reveal the drawing with a sweeping scan line (run view). */
  scan(duration = 2200) {
    if (!this.vb) return Promise.resolve();
    const id = `scanClip${this.uid}`;
    this.defs.querySelector('#' + id)?.remove();
    const clip = el('clipPath', { id });
    const rect = el('rect');
    clip.appendChild(rect);
    this.defs.appendChild(clip);
    this.gMain.setAttribute('clip-path', `url(#${id})`);
    const trail = el('rect', { fill: `url(#scanTrail${this.uid})` });
    const line = el('rect', { fill: '#FF5A1F' });
    line.style.filter = 'drop-shadow(0 0 5px #E8480C)';
    this.gFx.append(trail, line);
    const { x, y, w, h } = this.vb;
    const X = x - w, W = w * 3, top = y - h * 0.05, span = h * 1.1;
    const t0 = performance.now();
    return new Promise((resolve) => {
      const step = (now) => {
        const k = Math.min(1, (now - t0) / duration);
        const cy = top + span * k;
        rect.setAttribute('x', X); rect.setAttribute('y', top - h); rect.setAttribute('width', W); rect.setAttribute('height', cy - top + h);
        const th = h * 0.14;
        trail.setAttribute('x', X); trail.setAttribute('y', cy - th); trail.setAttribute('width', W); trail.setAttribute('height', th);
        line.setAttribute('x', X); line.setAttribute('y', cy - h * 0.0025); line.setAttribute('width', W); line.setAttribute('height', h * 0.005);
        this.onScan?.(k);
        if (k < 1) requestAnimationFrame(step);
        else {
          this.gMain.removeAttribute('clip-path');
          clip.remove(); trail.remove(); line.remove();
          resolve();
        }
      };
      requestAnimationFrame(step);
    });
  }

  /** Persistent faint marking of already recognised / built parts. */
  mark(ids = [], color = '#E8480C') {
    for (const id of ids) {
      const item = this.byId.get(id);
      if (!item || item.e.t === 'T') continue;
      const c = item.node.cloneNode();
      c.setAttribute('stroke', color);
      c.setAttribute('stroke-width', 1.8);
      c.setAttribute('stroke-opacity', .75);
      c.removeAttribute('stroke-dasharray');
      c.setAttribute('fill', 'none');
      this.gMark.appendChild(c);
    }
  }

  clearMarks() { this.gMark.replaceChildren(); }

  /** Bright highlight plus a "lock-on" reticle around each place the part appears in the drawing. */
  target(ids = [], label = '', color = '#E8480C') {
    this.highlight(ids, false);
    if (!ids.length || !this.bbox) return;
    const boxes = [];
    for (const id of ids) {
      const item = this.byId.get(id);
      if (!item || item.e.t === 'T') continue;
      const b = item.node.getBBox();
      boxes.push([b.x, b.y, b.x + b.width, b.y + b.height]);
    }
    const diag = this._refDiag();
    const gap = diag * 0.02;
    const clusters = [];
    for (const b of boxes) {
      const hit = clusters.find((c) => b[0] <= c[2] + gap && b[2] >= c[0] - gap && b[1] <= c[3] + gap && b[3] >= c[1] - gap);
      if (hit) { hit[0] = Math.min(hit[0], b[0]); hit[1] = Math.min(hit[1], b[1]); hit[2] = Math.max(hit[2], b[2]); hit[3] = Math.max(hit[3], b[3]); }
      else clusters.push([...b]);
    }
    const pad = diag * 0.008;
    clusters.forEach((c, i) => {
      const [x0, y0, x1, y1] = [c[0] - pad, c[1] - pad, c[2] + pad, c[3] + pad];
      const L = Math.max(Math.min(x1 - x0, y1 - y0) * 0.28, diag * 0.01);
      const d = `M${x0} ${y0 + L}V${y0}H${x0 + L}M${x1 - L} ${y0}H${x1}V${y0 + L}M${x1} ${y1 - L}V${y1}H${x1 - L}M${x0 + L} ${y1}H${x0}V${y1 - L}`;
      const g = el('g', { class: 'reticle' });
      g.appendChild(el('path', { d, fill: 'none', stroke: color, 'stroke-width': 2.4, 'vector-effect': 'non-scaling-stroke', 'stroke-linecap': 'round' }));
      if (i === 0 && label) {
        const fs = diag * 0.02;
        const tw = fs * (label.length * 0.62 + 1.2);
        const tag = el('rect', { x: x0, y: y0 - fs * 1.75, width: tw, height: fs * 1.45, rx: fs * .3, fill: color });
        const t = el('text', { x: x0 + fs * .5, y: y0 - fs * .72, 'font-size': fs, fill: '#FFFFFF', 'font-weight': 700,
          'font-family': 'Microsoft YaHei UI, sans-serif' });
        t.textContent = label;
        g.append(tag, t);
      }
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      this.gHl.appendChild(g);
      const t0 = performance.now();
      const anim = (now) => {
        const k = Math.min(1, (now - t0) / 380);
        const s = 1 + 0.9 * Math.pow(1 - k, 3);
        g.setAttribute('transform', `translate(${cx} ${cy}) scale(${s}) translate(${-cx} ${-cy})`);
        g.setAttribute('opacity', Math.min(1, k * 1.6));
        if (k < 1) requestAnimationFrame(anim);
      };
      requestAnimationFrame(anim);
    });
  }

  highlight(ids = [], focus = false) {
    this.gHl.replaceChildren();
    const boxes = [];
    for (const id of ids) {
      const item = this.byId.get(id);
      if (!item || item.e.t === 'T') continue;
      const c = item.node.cloneNode();
      c.setAttribute('stroke', '#E8480C');
      c.setAttribute('stroke-width', this.compact ? 2.2 : 2.6);
      c.removeAttribute('stroke-dasharray');
      c.setAttribute('fill', 'rgba(232,72,12,.12)');
      c.style.filter = 'drop-shadow(0 0 3px rgba(232,72,12,.9))';
      this.gHl.appendChild(c);
      boxes.push(item.node.getBBox());
    }
    if (focus && boxes.length) {
      const x0 = Math.min(...boxes.map((b) => b.x)), x1 = Math.max(...boxes.map((b) => b.x + b.width));
      const y0 = Math.min(...boxes.map((b) => b.y)), y1 = Math.max(...boxes.map((b) => b.y + b.height));
      this.focusBox([x0, -y1, x1, -y0], .6);
    }
  }

  zoom(factor, x, y) {
    const v = this.vb;
    if (!v) return;
    x = x ?? (v.x + v.w / 2);
    y = y ?? (v.y + v.h / 2);
    let k = 1 / factor;
    if (this.svg.classList.contains('pdf-sheet')) {
      const width = Math.max(this.bbox[2] - this.bbox[0], 1);
      k = Math.max(width / 100, Math.min(width * 8, v.w * k)) / v.w;
    }
    this.vb = { x: x - (x - v.x) * k, y: y - (y - v.y) * k, w: v.w * k, h: v.h * k };
    this._applyVB();
  }

  _bindInteraction() {
    this.svg.addEventListener('wheel', (ev) => {
      ev.preventDefault();
      if (!this.vb) return;
      const rect = this.svg.getBoundingClientRect();
      const scale = Math.min(rect.width / this.vb.w, rect.height / this.vb.h);
      const offX = (rect.width - this.vb.w * scale) / 2, offY = (rect.height - this.vb.h * scale) / 2;
      const mx = this.vb.x + (ev.clientX - rect.left - offX) / scale;
      const my = this.vb.y + (ev.clientY - rect.top - offY) / scale;
      this.zoom(ev.deltaY > 0 ? 1 / 1.15 : 1.15, mx, my);
    }, { passive: false });
    let drag = null;
    this.svg.addEventListener('pointerdown', (ev) => {
      if (!this.vb) return;
      drag = { x: ev.clientX, y: ev.clientY, vb: { ...this.vb } };
      this.svg.setPointerCapture(ev.pointerId);
      this.svg.style.cursor = 'grabbing';
    });
    this.svg.addEventListener('pointermove', (ev) => {
      if (!drag) return;
      const rect = this.svg.getBoundingClientRect();
      const scale = Math.min(rect.width / drag.vb.w, rect.height / drag.vb.h);
      this.vb = { ...drag.vb, x: drag.vb.x - (ev.clientX - drag.x) / scale, y: drag.vb.y - (ev.clientY - drag.y) / scale };
      this._applyVB();
    });
    const end = () => { drag = null; this.svg.style.cursor = 'grab'; };
    this.svg.addEventListener('pointerup', end);
    this.svg.addEventListener('pointercancel', end);
    this.svg.addEventListener('dblclick', () => this.fit());
  }
}
