"""Offline rule engine: recognise orthographic views on a DXF and derive 3D primitives.

The engine handles parts built from boxes, cylinders (along X / Y / Z), prismatic
extrusions (brackets, gussets, hull waterline layers), pipe bends (a pair of concentric
arcs in one view) and round holes, drawn as a standard three-view drawing (front / top /
side, first- or third-angle). Part names written inside a part's outline, or at the end
of a leader line pointing into it, become the part labels. Its output is also handed to
the AI planner as a structured description of the drawing.
"""
from __future__ import annotations

import math
import re
import statistics

from . import plan as planlib

ROLE_LABEL = {"front": "主视图", "top": "俯视图", "side": "侧视图"}
ROLE_PATTERNS = {
    "front": re.compile(r"主视|正视|前视|FRONT|ELEVATION", re.I),
    "top": re.compile(r"俯视|顶视|平面|TOP\b|PLAN", re.I),
    "side": re.compile(r"左视|右视|侧视|SIDE|LEFT|RIGHT|END\s*VIEW", re.I),
}
TITLE_HINT = re.compile(r"比例|图号|设计|审核|校对|材料|SCALE|DRAWN|CHECKED", re.I)
# texts that are annotations, not part names
NAME_SKIP = re.compile(r"[ØΦφ⌀]|孔|注|视图|^\s*\d+\s*[-xX×]|^[\s\d.,×xX*+\-/:：()（）]+$")
LEADER_LAYER = re.compile(r"引|LEADER|LDR", re.I)


class AnalysisError(Exception):
    pass


# ------------------------------------------------------------------ geometry helpers
def ent_bbox(e):
    t = e["t"]
    if t == "L":
        x1, y1, x2, y2 = e["p"]
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    if t in ("P", "S"):
        xs = [p[0] for p in e["pts"]]
        ys = [p[1] for p in e["pts"]]
        return min(xs), min(ys), max(xs), max(ys)
    if t == "C":
        cx, cy = e["c"]
        r = e["r"]
        return cx - r, cy - r, cx + r, cy + r
    if t == "A":
        a0, sw = _arc_span(*e["a"])
        return _sector_bbox(e["c"][0], e["c"][1], e["r"], e["r"], a0, sw)
    x, y = e["p"]
    return x, y, x, y


def _arc_span(a0, a1):
    """(start, sweep) in degrees of a counter-clockwise DXF arc."""
    a0 %= 360.0
    sweep = (a1 - a0) % 360.0
    return a0, (sweep if sweep > 1e-6 else 360.0)


def _sector_bbox(cx, cy, r_in, r_out, a0, sweep):
    """Bounding box of the annular sector between two radii."""
    angs = [a0, a0 + sweep] + [k * 90.0 for k in range(math.ceil(a0 / 90.0), math.floor((a0 + sweep) / 90.0) + 1)]
    xs, ys = [], []
    for a in angs:
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        for r in (r_in, r_out):
            xs.append(cx + r * ca)
            ys.append(cy + r * sa)
    return min(xs), min(ys), max(xs), max(ys)


def _union_bbox(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# ------------------------------------------------------------------ clustering
def _cluster(geom, tol):
    boxes = [ent_bbox(e) for e in geom]
    order = sorted(range(len(geom)), key=lambda i: boxes[i][0])
    dsu = _DSU(len(geom))
    active: list[int] = []
    for i in order:
        bi = boxes[i]
        active = [j for j in active if boxes[j][2] + tol >= bi[0]]
        for j in active:
            bj = boxes[j]
            if bj[1] - tol <= bi[3] and bi[1] - tol <= bj[3]:
                dsu.union(i, j)
        active.append(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(geom)):
        groups.setdefault(dsu.find(i), []).append(i)
    clusters = []
    for idxs in groups.values():
        bb = _union_bbox([boxes[i] for i in idxs])
        clusters.append({"idx": idxs, "bbox": bb, "ents": [geom[i] for i in idxs]})
    return clusters


def _drop_frame_entities(geom, total_bb):
    """Remove a drawing border drawn on an ordinary layer (huge rectangle / long lines)."""
    w = total_bb[2] - total_bb[0] or 1.0
    h = total_bb[3] - total_bb[1] or 1.0
    keep = []
    for e in geom:
        b = ent_bbox(e)
        bw, bh = b[2] - b[0], b[3] - b[1]
        if e["t"] == "P" and bw > 0.7 * w and bh > 0.7 * h:
            continue
        if e["t"] == "L" and (bw > 0.8 * w or bh > 0.8 * h):
            continue
        keep.append(e)
    return keep


# ------------------------------------------------------------------ shapes in a view
def _is_axis_rect(pts, tol):
    if len(pts) == 5 and abs(pts[0][0] - pts[4][0]) < tol and abs(pts[0][1] - pts[4][1]) < tol:
        pts = pts[:4]
    if len(pts) != 4:
        return None
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    # a thin plate can be narrower than the drawing tolerance, so judge corners relative to its own size
    e = min(tol, 0.2 * (x1 - x0), 0.2 * (y1 - y0))
    for q in pts:
        if min(abs(q[0] - x0), abs(q[0] - x1)) > e or min(abs(q[1] - y0), abs(q[1] - y1)) > e:
            return None
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        if abs(a[0] - b[0]) > e and abs(a[1] - b[1]) > e:
            return None
    return x0, y0, x1, y1


def _segments(ents, tol):
    horiz, vert = [], []
    for e in ents:
        segs = []
        if e["t"] == "L":
            x1, y1, x2, y2 = e["p"]
            segs.append((x1, y1, x2, y2))
        elif e["t"] == "P" and not e.get("closed"):
            pts = e["pts"]
            segs += [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)]
        for x1, y1, x2, y2 in segs:
            if abs(y1 - y2) <= tol and abs(x1 - x2) > tol:
                horiz.append((min(x1, x2), max(x1, x2), (y1 + y2) / 2, e["s"] == "h", e["id"]))
            elif abs(x1 - x2) <= tol and abs(y1 - y2) > tol:
                vert.append((min(y1, y2), max(y1, y2), (x1 + x2) / 2, e["s"] == "h", e["id"]))
    return horiz, vert


def _line_rects(ents, tol):
    horiz, vert = _segments(ents, tol)
    rects = []
    horiz.sort(key=lambda s: s[2])
    for i in range(len(horiz)):
        a = horiz[i]
        for j in range(i + 1, len(horiz)):
            b = horiz[j]
            if b[2] - a[2] <= tol:
                continue
            if abs(a[0] - b[0]) > tol or abs(a[1] - b[1]) > tol:
                continue
            x0, x1, y0, y1 = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, a[2], b[2]
            left = [v for v in vert if abs(v[2] - x0) <= tol and v[0] <= y0 + tol and v[1] >= y1 - tol]
            right = [v for v in vert if abs(v[2] - x1) <= tol and v[0] <= y0 + tol and v[1] >= y1 - tol]
            if left and right:
                hidden = a[3] and b[3]
                ids = [a[4], b[4], left[0][4], right[0][4]]
                rects.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "hidden": hidden, "ids": ids})
    return rects


def _view_shapes(ents, tol):
    rects, circles, polys, arcs = [], [], [], []
    for e in ents:
        if e["t"] == "A":
            a0, sw = _arc_span(*e["a"])
            arcs.append({"cx": e["c"][0], "cy": e["c"][1], "r": e["r"], "a0": a0, "sw": sw,
                         "hidden": e["s"] == "h", "ids": [e["id"]]})
            continue
        if e["t"] == "P" and e.get("closed"):
            r = _is_axis_rect(e["pts"], tol)
            if r:
                rects.append({"x0": r[0], "y0": r[1], "x1": r[2], "y1": r[3], "hidden": e["s"] == "h", "ids": [e["id"]]})
            elif len(e["pts"]) >= 3:
                polys.append({"pts": e["pts"], "hidden": e["s"] == "h", "ids": [e["id"]],
                              "bbox": ent_bbox(e)})
        elif e["t"] == "C":
            circles.append({"cx": e["c"][0], "cy": e["c"][1], "r": e["r"], "hidden": e["s"] == "h", "ids": [e["id"]]})
    rects += _line_rects(ents, tol)
    # de-duplicate rectangles
    uniq = []
    for r in rects:
        dup = next((u for u in uniq if all(abs(u[k] - r[k]) <= tol for k in ("x0", "y0", "x1", "y1"))), None)
        if dup:
            dup["hidden"] = dup["hidden"] and r["hidden"]
            dup["ids"] = sorted(set(dup["ids"]) | set(r["ids"]))
        else:
            uniq.append(dict(r))
    cuniq = []
    for c in circles:
        if not any(abs(u["cx"] - c["cx"]) <= tol and abs(u["cy"] - c["cy"]) <= tol and abs(u["r"] - c["r"]) <= tol
                   for u in cuniq):
            cuniq.append(c)
    return uniq, cuniq, polys, arcs


# ------------------------------------------------------------------ view roles
def _assign_roles(clusters, texts):
    roles: dict[str, dict] = {}
    labelled = set()
    for t in texts:
        for role, pat in ROLE_PATTERNS.items():
            if role in roles or not pat.search(t["txt"]):
                continue
            x, y = t["p"]
            best, best_d = None, math.inf
            for c in clusters:
                if any(c is r for r in roles.values()):
                    continue
                b = c["bbox"]
                dx = max(b[0] - x, 0, x - b[2])
                dy = max(b[1] - y, 0, y - b[3])
                size = max(b[2] - b[0], b[3] - b[1])
                d = math.hypot(dx, dy)
                if d < best_d and d < 1.2 * size + 1e-6:
                    best, best_d = c, d
            if best is not None:
                roles[role] = best
                labelled.add(role)
    # layout fallback
    cands = sorted(clusters, key=lambda c: -(c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]))[:6]

    def xov(a, b):
        wa, wb = a["bbox"][2] - a["bbox"][0], b["bbox"][2] - b["bbox"][0]
        return _overlap(a["bbox"][0], a["bbox"][2], b["bbox"][0], b["bbox"][2]) / max(min(wa, wb), 1e-9)

    def yov(a, b):
        ha, hb = a["bbox"][3] - a["bbox"][1], b["bbox"][3] - b["bbox"][1]
        return _overlap(a["bbox"][1], a["bbox"][3], b["bbox"][1], b["bbox"][3]) / max(min(ha, hb), 1e-9)

    if "front" not in roles:
        best, best_s = None, -1.0
        for c in cands:
            if any(c is r for r in roles.values()):
                continue
            s = 0.0
            if any(xov(c, o) > 0.8 for o in cands if o is not c):
                s += 1
            if any(yov(c, o) > 0.8 for o in cands if o is not c):
                s += 1
            if roles.get("top") is not None and xov(c, roles["top"]) > 0.8:
                s += 2
            if roles.get("side") is not None and yov(c, roles["side"]) > 0.8:
                s += 2
            if s > best_s:
                best, best_s = c, s
        if best is not None:
            roles["front"] = best
    front = roles.get("front")
    if front is not None:
        if "top" not in roles:
            opts = [o for o in cands if o is not front and not any(o is r for r in roles.values()) and xov(front, o) > 0.8
                    and _overlap(front["bbox"][1], front["bbox"][3], o["bbox"][1], o["bbox"][3]) == 0]
            if opts:
                roles["top"] = max(opts, key=lambda o: xov(front, o))
        if "side" not in roles:
            opts = [o for o in cands if o is not front and not any(o is r for r in roles.values()) and yov(front, o) > 0.8
                    and _overlap(front["bbox"][0], front["bbox"][2], o["bbox"][0], o["bbox"][2]) == 0]
            if opts:
                roles["side"] = max(opts, key=lambda o: yov(front, o))
    return roles, labelled


# ------------------------------------------------------------------ matching
class _Ctx:
    def __init__(self, tol):
        self.tol = tol

    def eq(self, a0, a1, b0, b1):
        return abs(a0 - b0) <= self.tol and abs(a1 - b1) <= self.tol


def _distinct_ranges(ranges, tol):
    out = []
    for r in ranges:
        if not any(abs(r[0] - o[0]) <= tol and abs(r[1] - o[1]) <= tol for o in out):
            out.append(r)
    return out


def _elbows(arcs, tol):
    """Pair concentric arcs with the same sweep into pipe bends: (cx, cy, r_in, r_out, a0, sweep, ids)."""
    out, used = [], set()
    for i, a in enumerate(arcs):
        if i in used:
            continue
        group = [j for j, b in enumerate(arcs) if j not in used and abs(b["cx"] - a["cx"]) <= tol
                 and abs(b["cy"] - a["cy"]) <= tol and abs(b["a0"] - a["a0"]) <= 1.0 and abs(b["sw"] - a["sw"]) <= 1.0]
        radii = sorted({round(arcs[j]["r"], 3) for j in group})
        if len(radii) < 2 or radii[-1] - radii[0] <= tol or radii[0] < 0.05 * radii[-1]:
            continue
        used.update(group)
        out.append((a["cx"], a["cy"], radii[0], radii[-1], a["a0"], a["sw"], [arcs[j]["ids"][0] for j in group]))
    return out


def _solve(F, T, S, tol):
    """Derive primitives (drawing units, object coords) from normalised view shapes.

    F: front shapes, coords (X, Z); T: top shapes (X, Y); S: side shapes (Y, Z) or None.
    Returns (prims, unmatched_top_circles).
    """
    m = _Ctx(tol)
    prims = []
    used_top = set()

    def add(p, ids):
        p["_ids"] = sorted(set(ids))
        prims.append(p)

    def torus(axis, pos, el, ids, src):
        cx, cy, ri, ro, a0, sw, arc_ids = el
        add({"kind": "TORUS", "axis": axis, "pos": pos, "diameter": ro - ri, "radius": (ro + ri) / 2,
             "angle": sw, "start": a0, "src": src}, arc_ids + ids)

    # 0. pipe bends: two concentric arcs in one view, a band of the tube's diameter in the others
    for el in _elbows(T.get("arcs", []), tol):          # bend in the X-Y plane
        cx, cy, ri, ro, a0, sw, _ = el
        bx0, by0, bx1, by1 = _sector_bbox(cx, cy, ri, ro, a0, sw)
        seen = []
        for f in F["rects"]:
            if not m.eq(f["x0"], f["x1"], bx0, bx1) or abs((f["y1"] - f["y0"]) - (ro - ri)) > tol:
                continue
            ids = list(f["ids"])
            if S is not None:
                sides = [q for q in S["rects"] if m.eq(q["x0"], q["x1"], by0, by1) and m.eq(q["y0"], q["y1"], f["y0"], f["y1"])]
                if not sides:
                    continue
                ids += sides[0]["ids"]
            zc = (f["y0"] + f["y1"]) / 2
            if any(abs(zc - z) <= tol for z in seen):
                continue
            seen.append(zc)
            torus("Z", [cx, cy, zc], el, ids, "俯视图 同心圆弧 + 主视图 矩形（弯头）")
    for el in _elbows(F.get("arcs", []), tol):          # bend in the X-Z plane
        cx, cz, ri, ro, a0, sw, _ = el
        bx0, bz0, bx1, bz1 = _sector_bbox(cx, cz, ri, ro, a0, sw)
        for i, t in enumerate(T["rects"]):
            if not m.eq(t["x0"], t["x1"], bx0, bx1) or abs((t["y1"] - t["y0"]) - (ro - ri)) > tol:
                continue
            ids = list(t["ids"])
            if S is not None:
                sides = [q for q in S["rects"] if m.eq(q["x0"], q["x1"], t["y0"], t["y1"]) and m.eq(q["y0"], q["y1"], bz0, bz1)]
                if not sides:
                    continue
                ids += sides[0]["ids"]
            used_top.add(i)
            torus("Y", [cx, (t["y0"] + t["y1"]) / 2, cz], el, ids, "主视图 同心圆弧 + 俯视图 矩形（弯头）")
    if S is not None:
        for el in _elbows(S.get("arcs", []), tol):      # bend in the Y-Z plane
            cy, cz, ri, ro, a0, sw, _ = el
            by0, bz0, by1, bz1 = _sector_bbox(cy, cz, ri, ro, a0, sw)
            for i, t in enumerate(T["rects"]):
                if not m.eq(t["y0"], t["y1"], by0, by1) or abs((t["x1"] - t["x0"]) - (ro - ri)) > tol:
                    continue
                fronts = [f for f in F["rects"] if m.eq(f["x0"], f["x1"], t["x0"], t["x1"]) and m.eq(f["y0"], f["y1"], bz0, bz1)]
                if not fronts:
                    continue
                used_top.add(i)
                torus("X", [(t["x0"] + t["x1"]) / 2, cy, cz], el, t["ids"] + fronts[0]["ids"],
                      "侧视图 同心圆弧 + 俯视图/主视图 矩形（弯头）")

    # 1. front circles -> cylinders along Y
    for c in F["circles"]:
        x0, x1 = c["cx"] - c["r"], c["cx"] + c["r"]
        z0, z1 = c["cy"] - c["r"], c["cy"] + c["r"]
        tops = [(i, r) for i, r in enumerate(T["rects"]) if m.eq(r["x0"], r["x1"], x0, x1)]
        found = []
        for i, tr in tops:
            if S is not None:
                sides = [s for s in S["rects"] if m.eq(s["x0"], s["x1"], tr["y0"], tr["y1"]) and m.eq(s["y0"], s["y1"], z0, z1)]
                if not sides:
                    continue
                found.append(((tr["y0"], tr["y1"]), [i], tr["ids"] + sides[0]["ids"]))
            else:
                found.append(((tr["y0"], tr["y1"]), [i], tr["ids"]))
        for (y0, y1), ti, ids in found:
            used_top.update(ti)
            add({"kind": "CYLINDER", "axis": "Y", "pos": [c["cx"], (y0 + y1) / 2, c["cy"]],
                 "diameter": 2 * c["r"], "height": y1 - y0, "src": "主视图 圆 + 俯视图 矩形"}, c["ids"] + ids)

    # 2. side circles -> cylinders along X
    if S is not None:
        for c in S["circles"]:
            y0, y1 = c["cx"] - c["r"], c["cx"] + c["r"]
            z0, z1 = c["cy"] - c["r"], c["cy"] + c["r"]
            found = []
            for i, tr in enumerate(T["rects"]):
                if not m.eq(tr["y0"], tr["y1"], y0, y1):
                    continue
                fronts = [f for f in F["rects"] if m.eq(f["x0"], f["x1"], tr["x0"], tr["x1"]) and m.eq(f["y0"], f["y1"], z0, z1)]
                if fronts:
                    found.append(((tr["x0"], tr["x1"]), i, tr["ids"] + fronts[0]["ids"]))
            for (xa, xb), i, ids in found:
                used_top.add(i)
                add({"kind": "CYLINDER", "axis": "X", "pos": [(xa + xb) / 2, c["cx"], c["cy"]],
                     "diameter": 2 * c["r"], "height": xb - xa, "src": "侧视图 圆 + 俯视图/主视图 矩形"}, c["ids"] + ids)

    # 3. top circles -> cylinders along Z
    unmatched = []
    for c in T["circles"]:
        x0, x1 = c["cx"] - c["r"], c["cx"] + c["r"]
        y0, y1 = c["cy"] - c["r"], c["cy"] + c["r"]
        ranges = []
        for f in F["rects"]:
            if not m.eq(f["x0"], f["x1"], x0, x1):
                continue
            if S is not None:
                sides = [s for s in S["rects"] if m.eq(s["x0"], s["x1"], y0, y1) and m.eq(s["y0"], s["y1"], f["y0"], f["y1"])]
                if not sides:
                    continue
                ranges.append(((f["y0"], f["y1"]), f["ids"] + sides[0]["ids"], f["hidden"]))
            else:
                ranges.append(((f["y0"], f["y1"]), f["ids"], f["hidden"]))
        seen = []
        for (za, zb), ids, hidden in ranges:
            if any(abs(za - s[0]) <= tol and abs(zb - s[1]) <= tol for s in seen):
                continue
            seen.append((za, zb))
            add({"kind": "CYLINDER", "axis": "Z", "pos": [c["cx"], c["cy"], (za + zb) / 2],
                 "diameter": 2 * c["r"], "height": zb - za, "src": "俯视图 圆 + 主视图 矩形",
                 "_hidden_front": hidden}, c["ids"] + ids)
        if not seen:
            unmatched.append(c)

    # 4. polygons -> extrusions
    for poly in F["polys"]:
        px0, pz0, px1, pz1 = poly["bbox"]
        for i, tr in enumerate(T["rects"]):
            if i in used_top or not m.eq(tr["x0"], tr["x1"], px0, px1):
                continue
            ids = list(tr["ids"])
            if S is not None:
                sides = [s for s in S["rects"] if m.eq(s["x0"], s["x1"], tr["y0"], tr["y1"]) and m.eq(s["y0"], s["y1"], pz0, pz1)]
                if not sides:
                    continue
                ids += sides[0]["ids"]
            used_top.add(i)
            verts = [[p[0] - px0, p[1] - pz0] for p in poly["pts"]]
            add({"kind": "EXTRUSION", "axis": "Y", "pos": [px0, tr["y1"], pz0], "verts": verts,
                 "height": tr["y1"] - tr["y0"], "src": "主视图 多边形 + 俯视图 矩形"}, poly["ids"] + ids)
    if S is not None:
        for poly in S["polys"]:
            py0, pz0, py1, pz1 = poly["bbox"]
            for i, tr in enumerate(T["rects"]):
                if i in used_top or not m.eq(tr["y0"], tr["y1"], py0, py1):
                    continue
                fronts = [f for f in F["rects"] if m.eq(f["x0"], f["x1"], tr["x0"], tr["x1"]) and m.eq(f["y0"], f["y1"], pz0, pz1)]
                if not fronts:
                    continue
                used_top.add(i)
                verts = [[p[0] - py0, p[1] - pz0] for p in poly["pts"]]
                add({"kind": "EXTRUSION", "axis": "X", "pos": [tr["x0"], py0, pz0], "verts": verts,
                     "height": tr["x1"] - tr["x0"], "src": "侧视图 多边形 + 俯视图/主视图 矩形"},
                    poly["ids"] + tr["ids"] + fronts[0]["ids"])
    for poly in T["polys"]:
        px0, py0, px1, py1 = poly["bbox"]
        for f in F["rects"]:
            if not m.eq(f["x0"], f["x1"], px0, px1):
                continue
            ids = list(f["ids"])
            if S is not None:
                sides = [s for s in S["rects"] if m.eq(s["x0"], s["x1"], py0, py1) and m.eq(s["y0"], s["y1"], f["y0"], f["y1"])]
                if not sides:
                    continue
                ids += sides[0]["ids"]
            verts = [[p[0] - px0, p[1] - py0] for p in poly["pts"]]
            add({"kind": "EXTRUSION", "axis": "Z", "pos": [px0, py0, f["y0"]], "verts": verts,
                 "height": f["y1"] - f["y0"], "src": "俯视图 多边形 + 主视图 矩形"}, poly["ids"] + ids)
            break

    # 5. remaining top rectangles -> boxes
    for i, tr in enumerate(T["rects"]):
        if i in used_top:
            continue
        ranges = []
        for f in F["rects"]:
            if not m.eq(f["x0"], f["x1"], tr["x0"], tr["x1"]):
                continue
            if S is not None:
                sides = [s for s in S["rects"] if m.eq(s["x0"], s["x1"], tr["y0"], tr["y1"]) and m.eq(s["y0"], s["y1"], f["y0"], f["y1"])]
                if not sides:
                    continue
                ranges.append(((f["y0"], f["y1"]), f["ids"] + sides[0]["ids"]))
            else:
                ranges.append(((f["y0"], f["y1"]), f["ids"]))
        seen = []
        for (za, zb), ids in ranges:
            if any(abs(za - s[0]) <= tol and abs(zb - s[1]) <= tol for s in seen):
                continue
            seen.append((za, zb))
            add({"kind": "BOX", "axis": "Z",
                 "pos": [(tr["x0"] + tr["x1"]) / 2, (tr["y0"] + tr["y1"]) / 2, (za + zb) / 2],
                 "xlen": tr["x1"] - tr["x0"], "ylen": tr["y1"] - tr["y0"], "zlen": zb - za,
                 "src": "俯视图 矩形 + 主视图 矩形" + (" + 侧视图 矩形" if S is not None else "")},
                tr["ids"] + ids)
    return prims, unmatched


def _bounds_raw(p):
    q = {"kind": p["kind"], "axis": p["axis"], "pos": p["pos"], "xlen": p.get("xlen", 0), "ylen": p.get("ylen", 0),
         "zlen": p.get("zlen", 0), "diameter": p.get("diameter", 0), "height": p.get("height", 0),
         "verts": p.get("verts", []), "radius": p.get("radius", 0), "angle": p.get("angle", 0),
         "start": p.get("start", 0)}
    return planlib.bounds(q)


def _mark_holes(prims, unmatched, tol):
    boxes = [p for p in prims if p["kind"] == "BOX"]
    # cylinders fully inside a box volume are holes in that box
    for c in prims:
        if c["kind"] != "CYLINDER":
            continue
        cmn, cmx = _bounds_raw(c)
        owners = []
        for b in boxes:
            bmn, bmx = _bounds_raw(b)
            if all(bmn[k] - tol <= cmn[k] and cmx[k] <= bmx[k] + tol for k in range(3)):
                owners.append(b)
        if owners:
            c.update(negative=True, _owner=owners[0], _owner_candidates=owners)
            c["src"] += "（位于板内 → 孔）"
    # unmatched plan circles inside a box footprint become through-holes
    for c in unmatched:
        owners = []
        for b in boxes:
            bmn, bmx = _bounds_raw(b)
            if bmn[0] - tol <= c["cx"] - c["r"] and c["cx"] + c["r"] <= bmx[0] + tol and \
               bmn[1] - tol <= c["cy"] - c["r"] and c["cy"] + c["r"] <= bmx[1] + tol:
                owners.append(b)
        if owners:
            bmn, bmx = _bounds_raw(owners[0])
            prims.append({"kind": "CYLINDER", "axis": "Z", "pos": [c["cx"], c["cy"], (bmn[2] + bmx[2]) / 2],
                          "diameter": 2 * c["r"], "height": bmx[2] - bmn[2], "negative": True,
                          "_owner": owners[0], "_owner_candidates": owners,
                          "src": "俯视图 圆（贯穿孔）", "_ids": c["ids"]})


def _dedupe(prims, tol):
    out = []
    for p in prims:
        dup = False
        for q in out:
            if p["kind"] != q["kind"] or p["axis"] != q["axis"] or bool(p.get("negative")) != bool(q.get("negative")):
                continue
            if any(abs(p["pos"][k] - q["pos"][k]) > tol for k in range(3)):
                continue
            keys = ("xlen", "ylen", "zlen", "diameter", "height", "radius", "angle", "start")
            if all(abs(p.get(k, 0) - q.get(k, 0)) <= tol for k in keys):
                dup = True
                break
        if not dup:
            out.append(p)
    return out


# ------------------------------------------------------------------ part names from the drawing's text
def _poly_area(pts):
    return abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                   for i in range(len(pts)))) / 2


def _point_in_poly(pt, pts):
    x, y = pt
    inside = False
    for i in range(len(pts)):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % len(pts)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _shape_area_if_contains(e, pt, eps):
    """Area of the entity's outline if it contains the point, else None."""
    if e["t"] == "C":
        r = e["r"]
        return math.pi * r * r if math.hypot(pt[0] - e["c"][0], pt[1] - e["c"][1]) <= r + eps else None
    if e["t"] != "P" or not e.get("closed"):
        return None
    b = ent_bbox(e)
    if not (b[0] - eps <= pt[0] <= b[2] + eps and b[1] - eps <= pt[1] <= b[3] + eps):
        return None
    if _is_axis_rect(e["pts"], eps or 1e-6) or _point_in_poly(pt, e["pts"]):
        return max(_poly_area(e["pts"]), 1e-9)
    return None


def _name_parts(prims, roles, ents, tol):
    """Give parts the names written on the drawing.

    A name is a short text placed inside a part's outline in one view, or at the start of a
    leader line (on a layer named 引出线 / LEADER) whose other end points into the part.
    The smallest outline that contains the point wins, so a name inside a deck house is not
    taken by the hull around it.
    """
    view_of, ent_by_id = {}, {}
    for role, c in roles.items():
        for e in c["ents"]:
            view_of[e["id"]] = role
            ent_by_id[e["id"]] = e
    leaders = []
    for e in ents:
        if e["s"] != "d" or not LEADER_LAYER.search(e.get("ly", "")):
            continue
        if e["t"] == "L":
            leaders.append(((e["p"][0], e["p"][1]), (e["p"][2], e["p"][3])))
        elif e["t"] == "P" and len(e["pts"]) >= 2:
            leaders.append((tuple(e["pts"][0]), tuple(e["pts"][-1])))
    positives = [p for p in prims if not p.get("negative")]
    named = 0
    for t in ents:
        if t["t"] != "T" or t["s"] != "x":
            continue
        txt = t["txt"].strip()
        if (not txt or len(txt) > 16 or NAME_SKIP.search(txt) or TITLE_HINT.search(txt)
                or any(pat.search(txt) for pat in ROLE_PATTERNS.values())
                or not re.search(r"[\u4e00-\u9fffA-Za-z]", txt)):
            continue
        h = t.get("h") or 1.0
        target = tuple(t["p"])
        reach = max(len(txt) * h * 0.6, 1.5 * h) + h
        best = None
        for a, b in leaders:
            for near, far in ((a, b), (b, a)):
                d = math.hypot(near[0] - t["p"][0], near[1] - t["p"][1])
                if d <= reach and (best is None or d < best[0]):
                    best = (d, far)
        if best:
            target = best[1]
        role = next((r for r, c in roles.items()
                     if c["bbox"][0] - 2 * tol <= target[0] <= c["bbox"][2] + 2 * tol
                     and c["bbox"][1] - 2 * tol <= target[1] <= c["bbox"][3] + 2 * tol), None)
        if role is None:
            continue
        choice = None
        for p in positives:
            for eid in p.get("_ids", []):
                if view_of.get(eid) != role:
                    continue
                area = _shape_area_if_contains(ent_by_id[eid], target, tol)
                if area is not None and (choice is None or area < choice[0]):
                    choice = (area, p)
        if choice and not choice[1].get("_name"):
            choice[1]["_name"] = txt
            choice[1]["_name_id"] = t["id"]
            named += 1
    # identical members at the same height share a name (one callout names all bottom longitudinals)
    keys = ("xlen", "ylen", "zlen", "diameter", "height", "radius", "angle")
    for p in positives:
        if p.get("_name"):
            continue
        twin = next((q for q in positives if q.get("_name") and q["kind"] == p["kind"] and q["axis"] == p["axis"]
                     and abs(q["pos"][2] - p["pos"][2]) <= tol
                     and all(abs(q.get(k, 0) - p.get(k, 0)) <= tol for k in keys)), None)
        if twin:
            p["_name"] = twin["_name"]
            named += 1
    return named


# ------------------------------------------------------------------ public API
def _normalise_view(cluster, role, tol, mirror=False):
    ents = cluster["ents"]
    rects, circles, polys, arcs = _view_shapes(ents, tol)
    x0, y0, x1, y1 = cluster["bbox"]

    def fx(x):
        return (x1 - x) if mirror else (x - x0)

    out = {"rects": [], "circles": [], "polys": [], "arcs": []}
    for a in arcs:
        # mirroring reverses the direction of rotation
        a0 = ((180.0 - (a["a0"] + a["sw"])) % 360.0) if mirror else a["a0"]
        out["arcs"].append({"cx": fx(a["cx"]), "cy": a["cy"] - y0, "r": a["r"], "a0": a0, "sw": a["sw"],
                            "hidden": a["hidden"], "ids": a["ids"]})
    for r in rects:
        a, b = sorted((fx(r["x0"]), fx(r["x1"])))
        out["rects"].append({"x0": a, "x1": b, "y0": r["y0"] - y0, "y1": r["y1"] - y0, "hidden": r["hidden"], "ids": r["ids"]})
    for c in circles:
        out["circles"].append({"cx": fx(c["cx"]), "cy": c["cy"] - y0, "r": c["r"], "hidden": c["hidden"], "ids": c["ids"]})
    for p in polys:
        pts = [[fx(q[0]), q[1] - y0] for q in p["pts"]]
        if mirror:
            pts = pts[::-1]
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        out["polys"].append({"pts": pts, "hidden": p["hidden"], "ids": p["ids"],
                             "bbox": (min(xs), min(ys), max(xs), max(ys))})
    return out


def _detect_scale(drawing):
    if "pdf" in drawing:
        return drawing["pdf"]["scale"], "pdf" if drawing["pdf"]["scale_detected"] else "default"
    ratios = [d["shown"] / d["measured"] for d in drawing.get("dims", []) if d.get("measured") and d.get("shown")]
    if len(ratios) >= 2:
        k = statistics.median(ratios)
        if 0.001 < k < 1000:
            # snap to a clean value (1, 2, 5, 10, 0.5 ...)
            for nice in (1, 2, 2.5, 4, 5, 10, 20, 25, 50, 100, 0.5, 0.25, 0.2, 0.1):
                if abs(k - nice) / nice < 0.01:
                    return float(nice), "dims"
            return round(k, 4), "dims"
    return 1.0, "default"


def analyze(drawing: dict, *, scale: float | None = None, origin: str = "bottom-center",
            equipment_name: str = "") -> dict:
    ents = drawing["entities"]
    geom = [e for e in ents if e["s"] in ("v", "h") and e["t"] in ("L", "P", "C", "A")]
    texts = [e for e in ents if e["t"] == "T" and e["s"] != "f"]
    warnings: list[str] = []
    if len(geom) < 3:
        raise AnalysisError("图纸中可用于建模的轮廓线太少")

    total = _union_bbox([ent_bbox(e) for e in geom])
    geom = _drop_frame_entities(geom, total)
    if not geom:
        raise AnalysisError("未找到图框内的有效建模轮廓")
    total = _union_bbox([ent_bbox(e) for e in geom])
    diag = math.hypot(total[2] - total[0], total[3] - total[1]) or 1.0
    ctol = max(diag * 0.004, 1e-3)
    clusters = _cluster(geom, ctol)

    # drop tiny clusters and title-block-like clusters
    all_texts = [e for e in ents if e["t"] == "T"]
    big = max((c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]) for c in clusters) or 1.0
    kept = []
    for c in clusters:
        b = c["bbox"]
        area = (b[2] - b[0]) * (b[3] - b[1])
        # One stroked PDF rectangle is a valid view of a simple plate.
        single_pdf_shape = ("pdf" in drawing and len(c["ents"]) == 1 and
                            (c["ents"][0].get("closed") or c["ents"][0]["t"] == "C"))
        if (len(c["ents"]) < 2 and not single_pdf_shape) or area < big * 0.002:
            continue
        inside = [t for t in all_texts if b[0] <= t["p"][0] <= b[2] and b[1] <= t["p"][1] <= b[3]]
        if sum(1 for t in inside if TITLE_HINT.search(t["txt"])) >= 2:
            continue
        kept.append(c)
    if not kept:
        raise AnalysisError("没有找到可识别的视图")

    roles, labelled = _assign_roles(kept, texts)
    front, top, side = roles.get("front"), roles.get("top"), roles.get("side")
    if front is None or top is None:
        raise AnalysisError("未能识别出主视图和俯视图（至少需要这两个视图），可尝试使用 AI 识别")
    if side is None:
        warnings.append("没有识别到侧视图，深度方向仅由主视图/俯视图推断，可能存在歧义")

    projection = "first" if top["bbox"][3] <= front["bbox"][1] + ctol else "third"
    side_right = side is not None and (side["bbox"][0] >= front["bbox"][2] - ctol)
    # default mirror guess, refined by trying both
    default_mirror = (projection == "first") == side_right

    size = max(front["bbox"][2] - front["bbox"][0], front["bbox"][3] - front["bbox"][1],
               top["bbox"][3] - top["bbox"][1])
    tol = max(size * 0.003, 0.01)

    F = _normalise_view(front, "front", tol)
    T = _normalise_view(top, "top", tol)
    best = None
    for mirror in ([default_mirror, not default_mirror] if side is not None else [False]):
        S = _normalise_view(side, "side", tol, mirror=mirror) if side is not None else None
        prims, unmatched = _solve(F, T, S, tol)
        score = len(prims)
        if best is None or score > best[0]:
            best = (score, prims, unmatched, mirror, S)
    _, prims, unmatched, mirror, S = best
    _mark_holes(prims, unmatched, tol)
    prims = _dedupe(prims, tol)
    n_named = _name_parts(prims, roles, ents, tol)
    if not [p for p in prims if not p.get("negative")]:
        raise AnalysisError("识别到了视图，但没能对应出任何三维实体（图形可能不是由矩形/圆/封闭多段线组成）")

    # unmatched shapes -> warnings for the user / AI
    n_top_rects = len(T["rects"])
    if n_top_rects and len([p for p in prims if p["kind"] == "BOX"]) == 0:
        warnings.append("俯视图中的矩形没有在主视图中找到对应高度")

    # ---- scale & origin
    if scale and scale > 0:
        k, scale_src = float(scale), "manual"
    else:
        k, scale_src = _detect_scale(drawing)
    k *= drawing.get("unit_to_mm", 1.0)

    def bnds(p):
        return _bounds_raw(p)

    mins = [min(bnds(p)[0][i] for p in prims if not p.get("negative")) for i in range(3)]
    maxs = [max(bnds(p)[1][i] for p in prims if not p.get("negative")) for i in range(3)]
    if origin == "drawing":
        off = [0.0, 0.0, 0.0]
    else:
        off = [(mins[0] + maxs[0]) / 2, (mins[1] + maxs[1]) / 2, mins[2]]

    t = drawing.get("title", {})
    equip = planlib.ascii_name(equipment_name or t.get("tag") or t.get("number") or "", "EQUIP-01")

    # build order: bottom-up, larger parts first; holes after their plates
    def _vol(p):
        mn, mx = bnds(p)
        return (mx[0] - mn[0]) * (mx[1] - mn[1]) * (mx[2] - mn[2])
    positives = sorted((p for p in prims if not p.get("negative")),
                       key=lambda p: (round(bnds(p)[0][2] / max(tol, 1e-9)), -_vol(p)))
    negatives = [p for p in prims if p.get("negative")]
    negatives.sort(key=lambda p: next((i for i, q in enumerate(positives) if q is p.get("_owner")), 0))
    prims = positives + negatives
    counters: dict[str, int] = {}
    out_prims, links, structure_candidates = [], {}, []
    id_of = {}
    for n, p in enumerate(prims, 1):
        pid = f"P{n}"
        id_of[id(p)] = pid
    for n, p in enumerate(prims, 1):
        pid = id_of[id(p)]
        neg = bool(p.get("negative"))
        pos = [(p["pos"][i] - off[i]) * k for i in range(3)]
        q = {"id": pid, "kind": p["kind"], "axis": p["axis"], "negative": neg,
             "owner": id_of.get(id(p.get("_owner")), "") if neg else "",
             "pos": pos, "xlen": p.get("xlen", 0) * k, "ylen": p.get("ylen", 0) * k, "zlen": p.get("zlen", 0) * k,
             "diameter": p.get("diameter", 0) * k, "height": p.get("height", 0) * k,
             "verts": [[v[0] * k, v[1] * k] for v in p.get("verts", [])], "source": p["src"],
             "radius": p.get("radius", 0) * k, "angle": p.get("angle", 0), "start": p.get("start", 0)}
        if neg:
            q["height"] += 2.0  # clean cut through coplanar faces
            code, label = "HOLE", f"孔 Ø{q['diameter']:g}"
        elif p["kind"] == "BOX":
            dims = sorted([q["xlen"], q["ylen"], q["zlen"]])
            is_plate = dims[0] <= 0.25 * dims[1]
            code, label = ("PL", "板") if is_plate else ("BLK", "块")
            label += f" {min(dims):g}厚" if is_plate else ""
        elif p["kind"] == "CYLINDER":
            code, label = "CYL", f"圆柱 Ø{q['diameter']:g}"
        elif p["kind"] == "TORUS":
            code, label = "ELB", f"弯头 {q['angle']:g}°"
        else:
            code, label = "BRKT", "肘板/拉伸体"
        structure_candidates.append({
            "id": pid, "shape": code, "name": p.get("_name") if "_name_id" in p else None,
            "name_id": p.get("_name_id"), "entity_ids": p.get("_ids", []),
            "owner_ids": [id_of.get(id(owner)) for owner in p.get("_owner_candidates", [])],
        })
        if not neg and p.get("_name"):
            label = p["_name"]
        counters[code] = counters.get(code, 0) + 1
        q["name"] = f"{equip}-{code}{counters[code]}"
        q["label"] = label
        out_prims.append(q)
        links[pid] = p.get("_ids", [])

    title = drawing.get("title", {})
    raw_plan = {
        "part_name": title.get("name") or "零件",
        "equipment_name": equip,
        "summary": f"由{len(roles)}个视图识别出 {sum(1 for p in out_prims if not p['negative'])} 个实体"
                   f"、{sum(1 for p in out_prims if p['negative'])} 个孔"
                   + (f"，{n_named} 个零件名称取自图纸标注" if n_named else "") + "。",
        "warnings": warnings,
        "primitives": out_prims,
        "engine": "rule",
    }
    plan = planlib.normalize(raw_plan)

    # ---- structured description of the views for the AI planner (object coords, mm)
    def tf(view, a, b):
        if view == "front":
            return [round((a - off[0]) * k, 2), round((b - off[2]) * k, 2)]
        if view == "top":
            return [round((a - off[0]) * k, 2), round((b - off[1]) * k, 2)]
        return [round((a - off[1]) * k, 2), round((b - off[2]) * k, 2)]

    def describe_view(view, V):
        if V is None:
            return None
        return {
            "axes": {"front": "X(E) 横向, Z(U) 竖向", "top": "X(E) 横向, Y(N) 竖向", "side": "Y(N) 横向, Z(U) 竖向"}[view],
            "rects": [tf(view, r["x0"], r["y0"]) + tf(view, r["x1"], r["y1"]) + (["hidden"] if r["hidden"] else [])
                      for r in V["rects"]],
            "circles": [tf(view, c["cx"], c["cy"]) + [round(c["r"] * k, 2)] + (["hidden"] if c["hidden"] else [])
                        for c in V["circles"]],
            "polygons": [[tf(view, q[0], q[1]) for q in p["pts"]] for p in V["polys"]],
            "arcs": [tf(view, a["cx"], a["cy"]) + [round(a["r"] * k, 2), round(a["a0"], 2), round(a["sw"], 2)]
                     + (["hidden"] if a["hidden"] else []) for a in V.get("arcs", [])],
        }

    view_info = []
    for role, c in roles.items():
        view_info.append({"role": role, "label": ROLE_LABEL[role], "bbox": [round(v, 3) for v in c["bbox"]],
                          "labelled": role in labelled, "entity_ids": sorted(e["id"] for e in c["ents"])})

    ai_context = {
        "units": "mm",
        "projection": "第一角投影（GB）" if projection == "first" else "第三角投影",
        "scale_factor": round(k, 4),
        "views": {"front": describe_view("front", F), "top": describe_view("top", T), "side": describe_view("side", S)},
        "dimension_values": sorted({d["shown"] for d in drawing.get("dims", [])})[:80],
        "notes": [x["txt"] for x in texts if not any(p.search(x["txt"]) for p in ROLE_PATTERNS.values())][:60],
        "title": title,
    }
    return {
        "views": view_info,
        "projection": projection,
        "side_mirrored": mirror,
        "scale": round(k, 4),
        "scale_source": scale_src,
        "shape_counts": {r: {"rects": len(V["rects"]), "circles": len(V["circles"]), "polys": len(V["polys"])}
                         for r, V in (("front", F), ("top", T), ("side", S)) if V is not None},
        "plan": plan,
        "links": links,
        "structure_candidates": structure_candidates,
        "warnings": warnings,
        "ai_context": ai_context,
    }


def raw_context(drawing: dict, limit: int = 600) -> dict:
    """Fallback description when no views could be recognised: raw geometry for the AI."""
    ents = [e for e in drawing["entities"] if e["s"] in ("v", "h") and e["t"] in ("L", "P", "C", "A")][:limit]
    texts = [e["txt"] for e in drawing["entities"] if e["t"] == "T"][:80]
    k = drawing.get("unit_to_mm", 1.0)
    simple = []
    for e in ents:
        item = {"t": e["t"], "s": e["s"]}
        for key in ("p", "c", "r", "a", "pts", "closed"):
            if key in e:
                item[key] = e[key]
        simple.append(item)
    return {"units": "drawing units", "unit_to_mm": k, "entities": simple, "texts": texts,
            "dimension_values": sorted({d["shown"] for d in drawing.get("dims", [])})[:80]}
