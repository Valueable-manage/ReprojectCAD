"""Compare a modelling plan made by the AI with the lines of the sheet, and say what is wrong.

The AI decides what the parts are. This module only measures: which drawn plates, rectangles and
holes have nothing in the model, which printed sizes the model does not keep, which solids run into
each other. The findings go back to the AI with exact coordinates; whatever is still open after the
last round is shown to the person. Nothing here depends on the kind of item.
"""
from __future__ import annotations

import copy
import json
import math
import re

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from . import plan as planlib

THIN = 2.0               # millimetres on paper: a plate drawn thinner than this may be one line on its middle plane
MAX_FINDINGS = 40
ROUNDS = 3
BATCH = 14               # a small model loses track of a longer list
AXIS = {"X": 0, "Y": 1, "Z": 2}
SIZE = re.compile(r"(?:(\d+)\s*[-–xX×]\s*)?(?<![\d.])(\d{2,4})\s*[xX×]\s*(\d{2,4})\s*[xX×]\s*(\d{1,2})(?![\d.])")     # "6-90X90X10"


def _fine(plan):
    """The step coordinates of an item are rounded to: a thousandth of its size or less, 1 mm for an item of metres."""
    lo, hi = planlib.plan_bounds(plan)
    size = max(b - a for a, b in zip(lo, hi))
    return 10.0 ** min(0, math.floor(math.log10(size / 1000))) if size > 0 else 0.1


def _vertices(p):
    """World corners of an extrusion, bottom and top."""
    u, v, w = planlib.FRAMES[p["axis"]]
    out = []
    for h in (0, p["height"]):
        out.append([[p["pos"][i] + a * u[i] + b * v[i] + h * w[i] for i in range(3)] for a, b in p["verts"]])
    return out


def outline(p, i, j):
    """The outline of a primitive seen along the third axis, as a shapely shape."""
    if p["kind"] == "CYLINDER" and AXIS[p["axis"]] not in (i, j):
        return Point(p["pos"][i], p["pos"][j]).buffer(p["diameter"] / 2, 32)
    if p["kind"] == "CONE" and AXIS[p["axis"]] not in (i, j):
        return Point(p["pos"][i], p["pos"][j]).buffer(max(p["diameter"], p["top"]) / 2, 32)
    if p["kind"] == "CONE":
        a = AXIS[p["axis"]]
        up = sum(planlib.FRAMES[p["axis"]][2]) * p["height"] / 2
        ends = [(-up, p["diameter"] / 2), (up, p["top"] / 2)]
        ring = [(h, r) for h, r in ends] + [(h, -r) for h, r in ends[::-1]]
        return Polygon([(p["pos"][i] + (h if a == i else r), p["pos"][j] + (h if a == j else r)) for h, r in ring])
    if p["kind"] == "EXTRUSION" and AXIS[p["axis"]] not in (i, j):
        shape = Polygon([(q[i], q[j]) for q in _vertices(p)[0]])
        return shape if shape.is_valid else shape.buffer(0)
    lo, hi = planlib.bounds(p)
    return box(lo[i], lo[j], hi[i], hi[j])


def _edges(p, i, j, thin=0.0):
    """Everything of a primitive that may be a line in this view."""
    shape = outline(p, i, j)
    rows = [shape.boundary]
    lo, hi = planlib.bounds(p)
    for a, b in ((i, j), (j, i)):
        if hi[a] - lo[a] <= thin:                       # seen edge-on
            m = (lo[a] + hi[a]) / 2
            rows.append(LineString([(m, lo[b]), (m, hi[b])] if a == i else [(lo[b], m), (hi[b], m)]))
    if p["kind"] == "EXTRUSION" and AXIS[p["axis"]] in (i, j):
        for a, b in ((q[i], q[j]) for q in _vertices(p)[0]):
            if AXIS[p["axis"]] == i:
                rows.append(LineString([(lo[i], b), (hi[i], b)]))
            else:
                rows.append(LineString([(a, lo[j]), (a, hi[j])]))
    return [r for r in rows if r.length > 0]


def frames(views):
    """Views whose (u, v) are coordinates of the item: (view, first axis, second axis)."""
    out = []
    for v in views:
        if v.get("role_reason") or v["role"] in ("aux", "detail"):
            continue
        axis = (v.get("shapes") or {}).get("axis")
        pair = {"front": (0, 2), "top": (0, 1), "side": (1, 2), "side_left": (1, 2)}.get(v["role"])
        if v["role"] == "section" and axis:
            pair = (AXIS[axis], 2)
        if pair:
            out.append((v, *pair))
    return out


def drawn(view):
    """What is certainly part geometry in a view: (kind, points, text). Dimension lines never get here."""
    shapes = view.get("shapes") or {}
    rows = [("plate", [p["a"], p["b"]], {"hidden": "虚线", "chain": "点划线"}.get(p["line"], "粗实线"))
            for p in shapes.get("plates_edge_on", []) if p["line"] != "chain"]
    for s in shapes.get("slanted_lines", []):
        rows.append(("slanted", [s["a"], s["b"]], ""))
    for r in shapes.get("rectangles", []):
        if r.get("joined"):
            continue
        (x0, y0), (x1, y1) = r["min"], r["max"]
        rows.append(("rectangle", [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], r["id"]))
    for c in shapes.get("circles", []):
        rows.append(("circle", c["centre"], c["diameter"]))
    for c in view.get("contours") or []:
        if c.get("kind") == "outer" and c.get("verts"):
            rows.append(("outline", c["verts"] + c["verts"][:1], c["id"]))
    return rows


def _fmt(p):
    return "(" + ", ".join(f"{x:g}" for x in p) + ")"


def review(plan, views, k, passed=None):
    """List of findings {id, kind, view, message, at}; an empty list means nothing was found wrong.

    ``passed`` collects what does agree: {kind, view, message, count}.
    """
    solids = [p for p in plan["primitives"] if not p["negative"]]
    holes = [p for p in plan["primitives"] if p["negative"]]
    if not solids:
        return [{"id": "F1", "kind": "empty", "view": "", "message": "方案里没有任何实体", "at": []}]
    # what can be told apart on the sheet: an eighth of a millimetre of paper, and never less than a thousandth of the item
    whole = planlib.plan_bounds({"primitives": solids})
    tol = max(0.12 * (k or 0), 0.001 * max(b - a for a, b in zip(*whole)))
    thin = THIN * (k or 0)
    room = 0.1 * max(b - a for a, b in zip(*whole))
    found = []

    def add(kind, view, message, at=(), weight=100.0, drawn_at=None):
        found.append({"drawn": drawn_at, "kind": kind, "view": view, "message": message, "at": [round(float(x), 1) for x in at], "weight": round(weight, 1)})

    lo, hi = planlib.plan_bounds({"primitives": solids})
    flat = [outline(p, 0, 1) for p in solids if planlib.bounds(p)[1][2] - planlib.bounds(p)[0][2] <= thin]
    surface = unary_union(flat).buffer(-tol) if flat else Polygon()
    for view, i, j in frames(views):
        section = view["role"] == "section"
        names = ("XYZ"[i], "XYZ"[j])
        # a section does not say from which side it is seen: take the side that fits better
        best = None
        for sign in ((1, -1) if section else (1,)):
            turn = lambda q, s=sign: (q[0] * s, q[1])
            region = box(lo[i] - room, lo[j] - room, hi[i] + room, hi[j] + room)
            lines = unary_union([e for p in solids for e in _edges(p, i, j, thin)])
            net = lines.buffer(tol)
            # heights in a section are often schematic: two thin plates drawn as one line
            loose = lines.buffer(max(tol, 0.5 * k)) if section else net
            slopes = unary_union([e for p in solids for e in _edges(p, i, j, thin)]).buffer(max(tol, 0.5 * k)) if section else net
            rows, seen, across = [], [], []
            good = {}
            for n, (kind, points, note) in enumerate(drawn(view)):
                if kind == "circle":
                    x, y = turn(points)
                    if not region.contains(Point(x, y)):
                        continue
                    near = [h for h in holes if h["kind"] == "CYLINDER" and math.dist((h["pos"][i], h["pos"][j]), (x, y)) <= tol]
                    near += [p for p in solids if p["kind"] == "CYLINDER" and math.dist((p["pos"][i], p["pos"][j]), (x, y)) <= tol]
                    if not near:
                        rows.append((kind, f"图上有一个直径约 {note:g} 的圆，圆心 {names[0]}={x:g}、{names[1]}={y:g}，模型这里没有孔或圆柱", (x, y), 200, n))
                    else:
                        good[kind] = good.get(kind, 0) + 1
                    continue
                pts = [turn(q) for q in points]
                line = LineString(pts)
                if line.length < 2 * tol or not (region.buffer(2 + tol) if kind == "slanted" else region).contains(line):
                    continue
                missing = line.difference(slopes if kind == "slanted" else loose if section and kind == "plate" else net)
                if kind in ("rectangle", "outline") and seen and not missing.is_empty:
                    # neighbouring rectangles share their sides: say each side once
                    missing = missing.difference(unary_union(seen).buffer(tol))
                if missing.length <= max(2 * tol, (0.4 if kind == "slanted" else 0.03) * line.length):
                    good[kind] = good.get(kind, 0) + 1
                    continue
                if kind == "slanted":
                    rows.append((kind, f"图上有一条斜边，从 {names[0]}={pts[0][0]:g}、Z={pts[0][1]:g} 到 {names[0]}={pts[1][0]:g}、Z={pts[1][1]:g}，"
                                 "模型里没有这条斜边", (*pts[0], *pts[1]), 2 * missing.length, n))
                    continue
                if kind in ("rectangle", "outline") and view["role"] == "top" and missing.difference(surface).length <= 4 * tol:
                    across.append((missing, n))
                    continue
                seen.append(missing)
                if kind == "plate":
                    rest = max(getattr(missing, "geoms", [missing]), key=lambda g: g.length)
                    a, b = rest.coords[0], rest.coords[-1]
                    rows.append((kind, f"图上有一块侧立着的板（{note}），从 {names[0]}={pts[0][0]:g}、{names[1]}={pts[0][1]:g} 到 "
                                 f"{names[0]}={pts[1][0]:g}、{names[1]}={pts[1][1]:g}；其中 ({a[0]:.0f}, {a[1]:.0f}) 到 ({b[0]:.0f}, {b[1]:.0f}) "
                                 f"这 {rest.length:.0f} mm 模型里没有板", (*a, *b), 2 * missing.length, n))
                else:
                    x0, y0, x1, y1 = line.bounds
                    name = "轮廓" if kind == "outline" else "矩形"
                    rest = [g for g in getattr(missing, "geoms", [missing]) if g.length > tol]
                    where = "、".join(f"({g.coords[0][0]:.0f}, {g.coords[0][1]:.0f})→({g.coords[-1][0]:.0f}, {g.coords[-1][1]:.0f})" for g in rest[:4])
                    rows.append((kind, f"图上的{name} {note}（{names[0]} {x0:g}～{x1:g}，{names[1]} {y0:g}～{y1:g}）的这些边在模型里"
                                 f"找不到对应的面：{where}", (x0, y0, x1, y1), 0.3 * missing.length, n))
            if across:
                # a line over the face of a plate: where two plates are joined, or something behind it
                rest = [g for m, _ in across for g in getattr(m, "geoms", [m]) if g.length > 4 * tol]
                spots = sorted({(names[1], round(g.centroid.y)) if g.bounds[2] - g.bounds[0] > g.bounds[3] - g.bounds[1] else
                                (names[0], round(g.centroid.x)) for g in rest})
                if spots:
                    rows.append(("crossing", f"图上有线穿过板面，位置在 {'、'.join(f'{a}={x}' for a, x in spots)}：可能是板的拼缝，"
                                 "也可能是后面别的东西的线，模型在这里没有分开", unary_union(rest).bounds, 0.1 * sum(g.length for g in rest), across[0][1]))
            worth = sum(r[3] for r in rows)
            if best is None or worth < best[2]:
                best = (rows, sign, worth, good)
        rows, sign, _, good = best
        for kind, message, at, weight, n in rows:
            add(kind, view["label"], message, at, weight, n)
        if passed is not None:
            words = {"plate": "块侧立的板", "slanted": "条斜边", "circle": "个圆", "rectangle": "个矩形", "outline": "个外轮廓"}
            passed += [{"kind": kind, "view": view["label"], "count": n, "sign": sign, "message": f"图上的 {n} {words[kind]}在模型里都有对应"}
                       for kind, n in good.items()]
            passed.append({"kind": "frame", "view": view["label"], "count": 0, "sign": sign, "message": ""})

        # printed sizes whose two ends were found on the sheet: the model needs something at both ends
        stops = {a: sorted({x for p in solids for x in (*[planlib.bounds(p)[s][a] for s in (0, 1)], p["pos"][a] if p["kind"] != "EXTRUSION"
                                                        else sum(planlib.bounds(p)[s][a] for s in (0, 1)) / 2)} |
                           {h["pos"][a] for h in holes} |
                           {planlib.bounds(h)[s][a] for h in holes if h["kind"] in ("BOX", "EXTRUSION") for s in (0, 1)}) for a in (i, j)}
        for d in view.get("dims") or []:
            if not d.get("ok") or not d.get("from") or not d.get("to"):
                continue
            a = i if d["axis"] == "h" else j
            n = 0 if d["axis"] == "h" else 1
            ends = sorted(q[n] * (sign if a == i else 1) for q in (d["from"], d["to"]))
            if ends[0] < lo[a] - 2 * tol or ends[1] > hi[a] + 2 * tol:
                continue
            open_ends = [e for e in ends if not any(abs(e - s) <= tol for s in stops[a])]
            if not open_ends and passed is not None:
                passed.append({"kind": "dimension", "view": view["label"], "count": 1, "sign": sign,
                               "message": f"印刷尺寸 {d['text']}（{'XYZ'[a]} 从 {ends[0]:g} 到 {ends[1]:g}）两端在模型里都有对应的面或孔心"})
            if open_ends:
                add("dimension", view["label"], f"印刷尺寸 {d['text']}（{'XYZ'[a]} 从 {ends[0]:g} 到 {ends[1]:g}）的端点 "
                    + "、".join(f"{'XYZ'[a]}={e:g}" for e in open_ends) + " 在模型里没有对应的面或孔心", ends)

        # plates of the model whose ends nobody drew (only where the view shows everything)
        if view["role"] == "top" and (view.get("shapes") or {}).get("plates_edge_on"):
            ink = unary_union([LineString(pts) for kind, pts, _ in drawn(view) if kind != "circle"]).buffer(tol)
            for p in solids:
                shape = outline(p, i, j)
                x0, y0, x1, y1 = shape.bounds
                if min(x1 - x0, y1 - y0) > thin:
                    continue
                sides = ([LineString([(x, y0), (x, y1)]) for x in (x0, (x0 + x1) / 2, x1)] if x1 - x0 < y1 - y0 else
                        [LineString([(x0, y), (x1, y)]) for y in (y0, (y0 + y1) / 2, y1)])
                free = min(e.difference(ink).length / e.length for e in sides)
                if free > 0.3:
                    add("not_drawn", view["label"], f"模型的 {p['id']} {p.get('label', '')}（X {x0:g}～{x1:g}，Y {y0:g}～{y1:g}）"
                        f"有 {free * 100:.0f}% 的长度在图上没有线", (x0, y0, x1, y1), free * max(x1 - x0, y1 - y0))

    # the CAD kernel already cut these parts to fit each other (cad_settle), with their true shapes
    settled = any(p.get("label") == "贴合切口" for p in holes)
    for n, a in enumerate([] if settled else solids):
        for b in solids[n + 1:]:
            common = _clash(a, b)
            if common:
                add("overlap", "", f"{a['id']} {a.get('label', '')} 和 {b['id']} {b.get('label', '')} 互相穿过，重叠 "
                    + " × ".join(f"{c:g}" for c in common) + " mm；请让其中一块在另一块的表面断开", (), 20)

    unique = []
    for row in found:
        if not any(row["message"] == r["message"] for r in unique):
            unique.append(row)
    order = {"empty": 0, "plate": 1, "slanted": 1, "circle": 2, "dimension": 3, "outline": 4, "rectangle": 5, "crossing": 5, "not_drawn": 6, "overlap": 7}
    unique.sort(key=lambda r: order[r["kind"]])
    for n, row in enumerate(unique[:MAX_FINDINGS], 1):
        row["id"] = f"F{n}"
    return unique[:MAX_FINDINGS]


def correct(plan):
    """What needs no judgement: tidy coordinates, and holes that go through everything they meet."""
    plan = copy.deepcopy(plan)
    notes, moved = [], 0
    step = _fine(plan) if plan["primitives"] else 1.0
    tidy = lambda v: round(round(v / step) * step, 6)
    for p in plan["primitives"]:
        before = copy.deepcopy(p)
        if p["kind"] == "BOX":
            for a, key in enumerate(("xlen", "ylen", "zlen")):
                low, high = tidy(p["pos"][a] - p[key] / 2), tidy(p["pos"][a] + p[key] / 2)
                if high > low:
                    p["pos"][a], p[key] = (low + high) / 2, high - low
        elif p["kind"] == "CYLINDER":
            along = AXIS[p["axis"]]
            p["pos"] = [x if a == along else tidy(x) for a, x in enumerate(p["pos"])]
            p["diameter"] = tidy(p["diameter"]) or p["diameter"]
        moved += p != before
    if moved:
        notes.append(f"{moved} 个形体的坐标按 {step:g} mm 取整")
    solids = [p for p in plan["primitives"] if not p["negative"]]
    names = {p["id"] for p in plan["primitives"]}
    added = []
    for h in [p for p in plan["primitives"] if p["negative"] and p["kind"] == "CYLINDER"]:
        along = AXIS[h["axis"]]
        others = [a for a in range(3) if a != along]
        chain, low, high = [], h["pos"][along] - h["height"] / 2, h["pos"][along] + h["height"] / 2
        for p in solids:
            (a, b) = planlib.bounds(p)
            if all(a[q] < h["pos"][q] < b[q] for q in others) and min(high, b[along]) - max(low, a[along]) > 0.5:
                chain.append(p)
        for p in chain:
            if p["id"] == h["owner"] or any(q["negative"] and q["owner"] == p["id"] and q["kind"] == "CYLINDER" and
                                            math.dist(q["pos"], h["pos"]) <= 1 for q in plan["primitives"] + added):
                continue
            n = next(n for n in range(1, 999) if f"{h['id']}-{n}" not in names)
            names.add(f"{h['id']}-{n}")
            added.append({**copy.deepcopy(h), "id": f"{h['id']}-{n}", "name": f"{h['name']}-{n}", "owner": p["id"]})
    if added:
        plan["primitives"] += added
        notes.append(f"{len(added)} 处孔原来只切了一层，已补成打穿")
    return plan, notes


def _prism(p):
    """(axis, i, j, shape in the plane i-j, from, to) of a box or an extrusion; None for anything round."""
    if p["kind"] not in ("BOX", "EXTRUSION"):
        return None
    lo, hi = planlib.bounds(p)
    a = AXIS[p["axis"]] if p["kind"] == "EXTRUSION" else min(range(3), key=lambda n: hi[n] - lo[n])
    i, j = [n for n in range(3) if n != a]
    return a, i, j, outline(p, i, j), lo[a], hi[a]


def _shadow(p, plate):
    """What *p* occupies in the plane of *plate* within the thickness of that plate."""
    a, i, j, _, low, high = _prism(plate)
    b, bi, bj, shape, start, end = _prism(p)
    if b == a:
        return shape if min(end, high) - max(start, low) > 0.01 else Polygon()
    other = next(n for n in range(3) if n not in (a, b))
    slab = shape.intersection(box(low, -1e6, high, 1e6) if bi == a else box(-1e6, low, 1e6, high))
    if slab.is_empty or slab.area < 0.01:
        return Polygon()
    x0, y0, x1, y1 = slab.bounds
    v0, v1 = (y0, y1) if bi == a else (x0, x1)
    return box(start, v0, end, v1) if b == i else box(v0, start, v1, end)


def _clash(a, b, least=0.6):
    """The size of the space two plates share, or None when it is thinner than *least*."""
    (la, ha), (lb, hb) = planlib.bounds(a), planlib.bounds(b)
    common = [min(ha[q], hb[q]) - max(la[q], lb[q]) for q in range(3)]
    if min(common) <= least or not _prism(a) or not _prism(b):
        return None
    # the shadow of a slanted plate is only a rectangle: both directions have to see the overlap
    for first, second in ((a, b), (b, a)):
        shared = _prism(first)[3].intersection(_shadow(second, first))
        if shared.is_empty or shared.buffer(-least / 2).area <= 0:
            return None
    return common


def _pieces(plate, other):
    """*plate* interrupted at the faces of *other*, as primitives."""
    a, i, j, shape, low, high = _prism(plate)
    left = shape.difference(_shadow(other, plate).buffer(0))
    rows = [g for g in getattr(left, "geoms", [left]) if g.geom_type == "Polygon" and g.area > 25]
    out = []
    for n, g in enumerate(sorted(rows, key=lambda g: g.bounds), 1):
        x0, y0, x1, y1 = g.bounds
        row = {**copy.deepcopy(plate), "id": plate["id"] if n == 1 else f"{plate['id']}-{n}"}
        row["name"] = plate.get("name") if n == 1 else f"{plate.get('name') or plate['id']}-{n}"
        if g.interiors:
            return None
        if abs(g.area - (x1 - x0) * (y1 - y0)) < 0.5:
            pos, size = [0.0] * 3, [0.0] * 3
            pos[a], pos[i], pos[j] = (low + high) / 2, (x0 + x1) / 2, (y0 + y1) / 2
            size[a], size[i], size[j] = high - low, x1 - x0, y1 - y0
            row.update(kind="BOX", axis="Z", pos=pos, xlen=size[0], ylen=size[1], zlen=size[2], verts=[], height=0.0)
        else:
            points = [[round(x, 3), round(y, 3)] for x, y in g.exterior.coords[:-1]]
            row.update(planlib.from_absolute({"primitives": [{
                "id": row["id"], "kind": "EXTRUSION", "plane": "XYZ"[i] + "XYZ"[j], "points": points, "from": low, "to": high}]})
                ["primitives"][0] | {key: row[key] for key in ("name", "label", "source", "negative", "owner") if key in row},
                xlen=0.0, ylen=0.0, zlen=0.0)
        out.append(row)
    return out


def separate(plan):
    """Interrupt plates that still run through each other: a solid model cannot hold the same space twice.

    Which of the two is interrupted is a workshop decision the drawing may not show, so every case is
    returned as a note for the person.
    """
    plan, notes = copy.deepcopy(plan), []
    for _ in range(200):
        solids = [p for p in plan["primitives"] if not p["negative"]]
        pair = next(((a, b) for n, a in enumerate(solids) for b in solids[n + 1:] if _clash(a, b, 0.01)), None)
        if not pair:
            break
        options = [(len(rows), sum(planlib.bounds(p)[1][q] - planlib.bounds(p)[0][q] for q in range(3)), p, other, rows)
                   for p, other in (pair, pair[::-1]) if (rows := _pieces(p, other))]
        if not options:
            break
        _, _, cut, other, rows = min(options, key=lambda o: o[:2])
        at = plan["primitives"].index(cut)
        plan["primitives"][at:at + 1] = rows
        for hole in plan["primitives"]:
            if hole["negative"] and hole["owner"] == cut["id"]:
                home = next((r for r in rows if all(planlib.bounds(r)[0][q] < hole["pos"][q] < planlib.bounds(r)[1][q]
                                                      for q in range(3) if q != AXIS[hole["axis"]])), rows[0])
                hole["owner"] = home["id"]
        if min(_clash(*pair, 0.01)) > 1:
            notes.append(f"{cut.get('label') or cut['id']}（{cut['id']}）在{other.get('label') or other['id']}（{other['id']}）处断开")
    return plan, notes


# ------------------------------------------------------------------ what must hold after every change
def broken(plan):
    """{id: reason} of primitives no CAD kernel can build. One of them would cost the whole model."""
    out = {}
    for p in plan["primitives"]:
        if p["kind"] == "EXTRUSION":
            shape = Polygon(p["verts"])
            if not shape.is_valid or shape.area <= 1:
                out[p["id"]] = "轮廓自己压到自己，或者没有面积"
        elif min(b - a for a, b in zip(*planlib.bounds(p))) <= 0.01:
            out[p["id"]] = "尺寸为零"
    return out


def build_error(plan):
    """The first reason why the plan cannot be handed to the CAD kernel, or None."""
    from . import review_route
    bad = broken(plan)
    if bad:
        key, reason = next(iter(bad.items()))
        return f"{key} {reason}"
    try:
        check = review_route.model(plan, "page", {"id": "check", "name": "check"})["precheck"]
    except (ValueError, KeyError, TypeError) as exc:
        return str(exc)
    return None if check["status"] == "ready" else check["issues"][0]["message"]


def mend(plan):
    """Repair or take out single bad primitives, so that the rest of the model can still be built."""
    plan, notes = copy.deepcopy(plan), []
    for key, reason in broken(plan).items():
        p = next(q for q in plan["primitives"] if q["id"] == key)
        name = f"{key} {p.get('label', '')}".strip()
        shape = Polygon(p["verts"]).buffer(0) if p["kind"] == "EXTRUSION" else Polygon()
        hull = Polygon(p["verts"]).convex_hull.area if p["kind"] == "EXTRUSION" else 0
        if shape.geom_type == "Polygon" and not shape.interiors and shape.area > 0.5 * hull > 0:
            p["verts"] = [[round(x, 3), round(y, 3)] for x, y in shape.exterior.coords[:-1]]
            notes.append(f"{name}：{reason}，程序已理顺轮廓，请核对形状")
        else:
            rest = [q for q in plan["primitives"] if q["id"] != key and q["owner"] != key]
            if not any(not q["negative"] for q in rest):
                continue
            plan["primitives"] = rest
            notes.append(f"{name}：{reason}，已单独去掉，其余照常建模")
    return plan, notes


def printed_sizes(texts):
    """Sizes printed for whole parts: [{pair: the two sizes that identify it, thickness, count, text}]."""
    out = []
    for text in texts:
        for m in SIZE.finditer(text):
            row = {"pair": (float(m.group(2)), float(m.group(3))), "thickness": float(m.group(4)),
                   "count": int(m.group(1)) if m.group(1) else None, "text": m.group(0)}
            if not any(row["pair"] == o["pair"] for o in out):
                out.append(row)
    return out


def _of_size(plan, pair):
    """Solids with these two sizes among their three."""
    rows = []
    for p in plan["primitives"]:
        if not p["negative"]:
            sizes = [b - a for a, b in zip(*planlib.bounds(p))]
            if any(abs(sizes[i] - pair[0]) <= 2 and abs(sizes[j] - pair[1]) <= 2 for i in range(3) for j in range(3) if i != j):
                rows.append(p)
    return rows


def keep_printed(plan, sizes):
    """Give parts whose number and outline are printed ("6-90X90X10") the printed thickness, on the face they rest on."""
    plan, notes = copy.deepcopy(plan), []
    for row in sizes:
        fits = [p for p in _of_size(plan, row["pair"]) if p["kind"] == "BOX"]
        if row["thickness"] and len(fits) == row["count"] and any(abs(p["zlen"] - row["thickness"]) > 0.1 for p in fits):
            if all(abs(p["xlen"] * p["ylen"] - row["pair"][0] * row["pair"][1]) < 500 for p in fits):
                for p in fits:
                    p["pos"][2] += (row["thickness"] - p["zlen"]) / 2
                    p["zlen"] = row["thickness"]
                notes.append(f"{len(fits)} 个零件的厚度按图上印的「{row['text']}」改为 {row['thickness']:g}")
    return plan, notes


def _refusal(before, after, sizes):
    """Why a change may not be kept however well it scores, or None."""
    for row in sizes:
        if len(_of_size(after, row["pair"])) < len(_of_size(before, row["pair"])):
            return f"改后少了图上印着规格「{row['text']}」的零件"
    old = broken(before)
    new = {k: v for k, v in broken(after).items() if k not in old}
    if new:
        key, reason = next(iter(new.items()))
        return f"{key} {reason}，建不成实体"
    problem = build_error(after) if not old else None
    return f"改后建不成实体：{problem}" if problem and not build_error(before) else None


def total(findings, settled=()):
    return sum(f["weight"] for f in findings if f["message"] not in settled)


def lines_near(findings, views, entities, k, settled=()):
    """The drawn lines around the open findings, in the coordinates of the plan, so nobody has to compute one."""
    out = []
    for view, i, j in frames(views):
        if view["role"] != "section":
            continue
        ox, oy = view["origin_paper"]
        x0, y0, x1, y1 = view["bbox_paper"]
        rows = set()
        for e in entities:
            if e["t"] == "L":
                pieces = [(e["p"][:2], e["p"][2:])]
            elif e["t"] == "P" and len(e["pts"]) <= 8:
                pieces = list(zip(e["pts"], e["pts"][1:]))
            else:
                continue
            for a, b in pieces:
                if e.get("s") not in ("v", "h", "d") or not all(x0 <= q[0] <= x1 and y0 <= q[1] <= y1 for q in (a, b)):
                    continue
                p, q = [[round((c[0] - ox) * k), round((c[1] - oy) * k)] for c in (a, b)]
                if math.dist(p, q) < 12 or max(p[1], q[1]) < -5:
                    continue
                rows.add((*min(p, q), *max(p, q)))
        if rows:
            out.append({"view": view["label"], "axes": "u=±" + "XYZ"[i] + ", v=Z",
                        "lines": [list(r) for r in sorted(rows, key=lambda r: -math.dist(r[:2], r[2:]))[:60]]})
    return out


REPLY = """You already made a plan for this sheet. A program compared it with the drawn lines by measuring; the findings below
are the places where your model and the drawing disagree. All coordinates are exact and in the frame of your plan.
Work through the findings one after the other, looking at the pictures. Return ONLY the corrections as JSON:
{"changes": [
   {"finding": ["F1"], "remove": ["P13"], "add": [ {complete primitive, see below} ], "reason": "短句"}
 ],
 "not_part": [ {"finding": "F7", "reason": "短句"} ]}
Rules:
  - Each entry of "changes" is one self-contained correction. The program measures every entry by itself and keeps it only if the
    model then agrees better with the drawing. To alter a primitive, remove it and add the corrected one under the same id.
    New primitives get new ids. Leave out everything that needs no change.
  - "plate": something drawn as one thick line has nothing in your model there: a part is missing, or one ends too early.
  - "slanted": the outline of a part runs at a slant there, and your model has a straight end or nothing.
  - The shape of a part comes from the view that looks at its face. "section_lines" lists the drawn lines [u0, v0, u1, v1] of the
    sections. A part with a slanted side is an EXTRUSION with that polygon, not a BOX, and the slanted line is one side of the
    polygon. Lines may also be leaders or dimension lines; a slanted line that closes an outline is not.
  - The same part may occur several times: correct all of them in the same entry.
  - "not_part" is only for lines of the surroundings, reference lines, or a joint between two parts; say which.
  - "crossing": lines over the face of a part. Only if a line is a joint, split the part there.
  - "dimension": a printed size ends where your model has nothing. Sizes to a reference line are "not_part".
  - Never add a part only to make a finding disappear, and never invent a size.
  - Answer briefly: corrections only, no explanation outside the JSON.

Your plan below and everything in "add" use this absolute form (it replaces the form with pos/xlen/verts):
""" + planlib.ABSOLUTE_FORM + """
Example of one entry that replaces a straight plate by one with slanted ends:
{"finding":["F1","F4"],"remove":["P9"],"add":[{"id":"P9","label":"板","kind":"EXTRUSION","plane":"XZ","from":195,"to":205,
 "points":[[-350,0],[350,0],[350,15],[300,90],[-300,90],[-350,15]]}],"reason":"板伸到 ±350，两端斜切"}
"""


def message(plan, findings, near=(), refused=()):
    pack = lambda data: json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    text = REPLY + "\nFindings:\n" + "\n".join(f"{f['id']} [{f['kind']}] {f['view']}：{f['message']}" for f in findings)
    if refused:
        text += ("\n\nCorrections of your last answer that were measured and refused (do not repeat them unchanged):\n"
                 + "\n".join(f"- {r['reason']}：{r['why']}" for r in refused))
    return (text + "\n\nsection_lines:\n" + pack(list(near)) + "\n\nYour plan:\n"
            + pack([planlib.to_absolute(p) for p in plan["primitives"]]))


def batch(findings, settled=()):
    """The findings of the next request: the heaviest ones, those of one kind together.

    Plates that only run through each other are left out: ``separate`` does that without the AI.
    """
    rows = [f for f in findings if f["message"] not in settled and f["kind"] != "overlap"]
    chosen = {f["id"] for f in sorted(rows, key=lambda f: -f["weight"])[:BATCH]}
    return [f for f in rows if f["id"] in chosen]


def _swap(plan, change):
    """The plan after one change of the AI, or PlanError."""
    listed = lambda key: change[key] if isinstance(change.get(key), list) else []
    gone = {str(x) for x in listed("remove")}
    fresh = [p for p in listed("add") if isinstance(p, dict)]
    if not gone and not fresh:
        raise planlib.PlanError("空的修改")
    if planlib.is_absolute({"primitives": fresh}):
        # every entry on its own: a small model may mix the two forms
        fresh = [planlib.from_absolute({"primitives": [p]})["primitives"][0] if planlib.is_absolute({"primitives": [p]}) else p
                 for p in fresh]
    ids = {str(p.get("id")) for p in fresh}
    kept = [p for p in plan["primitives"] if p["id"] not in gone | ids]
    # holes stay with the place they were in when their plate is replaced
    alive = {p["id"] for p in kept} | ids
    kept = [p if not p["negative"] or p["owner"] in alive else {**p, "owner": ""} for p in kept]
    result = planlib.normalize({**plan, "primitives": kept + fresh})
    if sum(p["negative"] for p in result["primitives"]) < sum(p["negative"] for p in kept):
        raise planlib.PlanError("修改后有孔失去了所在的板")
    return {**plan, "primitives": result["primitives"]}


def improve(plan, answer, findings, views, k, sizes=()):
    """Try every change by itself and keep what brings the model closer to the drawing.

    A change that cannot be built, or that loses a part whose size is printed (``sizes``), is refused
    whatever it scores: a better score has been reached before by bending a part or deleting it.

    Returns (plan, findings, settled, log); the plan can never get worse than it was.
    """
    log, settled = [], {}
    by_id = {f["id"]: f for f in findings}
    listed = lambda key: answer.get(key) if isinstance(answer.get(key), list) else []
    for row in listed("not_part"):
        f = by_id.get(str(row.get("finding"))) if isinstance(row, dict) else None
        reason = str(row.get("reason") or "").strip() if f else ""
        if reason:
            settled[f["message"]] = reason
    best = total(findings)
    waiting = []
    for change in listed("changes"):
        if not isinstance(change, dict):
            continue
        if change.get("remove") or change.get("add"):
            waiting.append(change)
            continue
        # a small model often says "not part of the item" as a change without content
        ids, reason = change.get("finding"), str(change.get("reason") or "").strip()
        for key in ids if isinstance(ids, list) else [ids]:
            if reason and str(key) in by_id:
                settled[by_id[str(key)]["message"]] = reason
    progress = True
    while waiting and progress:
        # a change may only fit after another one: go round until nothing more helps
        progress, later = False, []
        for change in waiting:
            try:
                candidate, _ = correct(_swap(plan, change))
                rest = review(candidate, views, k)
            except planlib.PlanError as exc:
                log.append({"accepted": False, "reason": str(change.get("reason") or ""), "why": str(exc)})
                continue
            better = total(rest) < best - 1
            refusal = _refusal(plan, candidate, sizes) if better else None
            if refusal:
                log.append({"accepted": False, "reason": str(change.get("reason") or ""), "why": refusal})
                continue
            if better:
                log.append({"accepted": True, "reason": str(change.get("reason") or ""), "gain": round(best - total(rest))})
                plan, findings, best, progress = candidate, rest, total(rest), True
            else:
                later.append(change)
        waiting = later
    log += [{"accepted": False, "reason": str(c.get("reason") or ""), "why": "改后和图纸没有更接近"} for c in waiting]
    return plan, findings, settled, log
