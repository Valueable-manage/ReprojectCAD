// How a part is called and measured in the interface
const KIND_CN = { BOX: '长方体', CYLINDER: '圆柱体', EXTRUSION: '拉伸体', TORUS: '弯头', CONE: '圆锥体' };
const n1 = (v) => (Math.round(v * 10) / 10).toString();

/** Short Chinese name of a part without the size that is shown separately (e.g. "圆柱 Ø273" -> "圆柱"). */
export function shortName(p) {
  const base = String(p.label || '').replace(/\s*[ØΦφ]\s*[\d.]+/g, '').trim();
  if (p.negative) return base && base !== '孔' ? `孔 · ${base}` : '孔';
  return base || KIND_CN[p.kind];
}

export function dimsText(p) {
  if (p.kind === 'BOX') return `${n1(p.xlen)} × ${n1(p.ylen)} × ${n1(p.zlen)}`;
  if (p.kind === 'CYLINDER') return `Ø${n1(p.diameter)} × ${n1(p.height)}`;
  if (p.kind === 'CONE') return `Ø${n1(p.diameter)} → Ø${n1(p.top)} × ${n1(p.height)}`;
  if (p.kind === 'TORUS') return `Ø${n1(p.diameter)} · R${n1(p.radius)} · ${n1(p.angle)}°`;
  return `${p.verts.length} 边形 × ${n1(p.height)}`;
}
