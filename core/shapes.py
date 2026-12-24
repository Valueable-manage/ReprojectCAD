"""The few basic shapes a model is put together from, as the AI writes them, turned into primitives of the plan.

A part is described in coordinates of the item (X right, Y back, Z up, millimetres). A direction in which it has a
length is a pair [from, to]; one in which it is round is the number of its centre. What the part is called decides
nothing: any item is a combination of these shapes.
"""
from __future__ import annotations

import math

from . import plan as planlib

SHAPES = ("box", "cylinder", "cone", "plate", "pipe", "turned")
AXES = "xyz"
LEAST = 1e-3


class ShapeError(ValueError):
    """Said to the AI word for word: it has to tell what is wrong and what is wanted."""


def _number(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ShapeError(f"{what} 要写一个数字")
    return float(v)


def _pair(v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ShapeError(f"{what} 要写成 [起点, 终点]")
    lo, hi = sorted(_number(x, what) for x in v)
    if hi - lo < LEAST:
        raise ShapeError(f"{what} 的长度是 0")
    return [lo, hi]


def _size(part, key, *, zero=False):
    v = _number(part.get(key), key)
    if v < 0 or not (v or zero):
        raise ShapeError(f"{key} 必须大于 0")
    return v


def complete(part):
    """Fill in what is left out but follows from the rest: the shape from the fields that only this shape has, the plane from the thickness."""
    part = dict(part)
    pairs = [a for a in AXES if isinstance(part.get(a), (list, tuple))]
    if part.get("shape") not in SHAPES:
        found = ("pipe" if part.get("path") else "turned" if part.get("steps") else "plate" if part.get("points") else "cone" if part.get("d2") is not None
                 else "cylinder" if part.get("d") else "box" if len(pairs) == 3 else None)
        if found:
            part["shape"] = found
    if part.get("shape") == "plate" and not part.get("plane") and len(pairs) == 1:
        part["plane"] = AXES.replace(pairs[0], "")
    if part.get("shape") == "turned" and not part.get("axis") and len(pairs) == 1:
        part["axis"] = pairs[0]
    return part


def axis_of(part):
    """The direction (0, 1, 2) in which a round part has its length."""
    if part.get("shape") == "turned":
        a = str(part.get("axis") or "").lower()
        if a not in AXES or not a:
            raise ShapeError("turned 要写 axis：x、y 或 z")
        return AXES.index(a)
    long = [n for n, a in enumerate(AXES) if isinstance(part.get(a), (list, tuple))]
    if len(long) != 1:
        raise ShapeError("圆形零件的轴向写 [起点, 终点]，另外两个方向各写圆心坐标（一个数字）")
    return long[0]


def _centres(part, a):
    return [None if n == a else _number(part.get(AXES[n]), f"圆心 {AXES[n]}") for n in range(3)]


def _round(a, centre, lo, hi, d0, d1):
    """A cylinder or a cone along world axis *a* with diameter d0 at *lo* and d1 at *hi*."""
    pos = [(lo + hi) / 2 if n == a else centre[n] for n in range(3)]
    row = {"axis": "XYZ"[a], "pos": pos, "height": hi - lo}
    if abs(d0 - d1) < LEAST:
        return {**row, "kind": "CYLINDER", "diameter": d0}
    if planlib.FRAMES["XYZ"[a]][2][a] < 0:
        d0, d1 = d1, d0
    return {**row, "kind": "CONE", "diameter": d0, "top": d1}


def _plate(part):
    plane = "".join(sorted(str(part.get("plane") or "").lower()))
    if plane not in ("xy", "xz", "yz"):
        raise ShapeError("plate 要写 plane：xy、xz 或 yz（轮廓所在的平面）")
    points = part.get("points")
    if not isinstance(points, (list, tuple)) or len(points) < 3 or any(not isinstance(q, (list, tuple)) or len(q) != 2 for q in points):
        raise ShapeError("plate 要写 points：至少三个角点 [[a, b], …]，坐标按 plane 的字母顺序")
    ring = [[_number(q[0], "points"), _number(q[1], "points")] for q in points]
    from shapely.geometry import Polygon
    shape = Polygon(ring)
    if not shape.is_valid or shape.area < LEAST:
        raise ShapeError("points 连成的轮廓自己相交或者没有面积，请按轮廓走向依次写角点")
    a = next(n for n in range(3) if AXES[n] not in plane)
    lo, hi = _pair(part.get(AXES[a]), f"厚度方向 {AXES[a]}")
    pos = [0.0, 0.0, 0.0]
    pos[a] = hi if a == 1 else lo                                               # the frame of axis Y grows towards -Y
    return [{"kind": "EXTRUSION", "axis": "XYZ"[a], "pos": pos, "verts": ring, "height": hi - lo}]


def _pipe(part):
    path, d = part.get("path"), _size(part, "d")
    if not isinstance(path, (list, tuple)) or len(path) < 2 or any(not isinstance(q, (list, tuple)) or len(q) != 3 for q in path):
        raise ShapeError("pipe 要写 path：依次经过的点 [[x, y, z], …]，拐弯处写两段中心线的交点")
    points = [[_number(v, "path") for v in q] for q in path]
    legs = []
    for p, q in zip(points, points[1:]):
        moved = [n for n in range(3) if abs(p[n] - q[n]) > 0.01 * math.dist(p, q)]
        if len(moved) != 1:
            raise ShapeError("pipe 的每一段要平行于 x、y 或 z；斜的部分请用 plate 按投影轮廓来做")
        legs.append((moved[0], 1 if q[moved[0]] > p[moved[0]] else -1, math.dist(p, q)))
    bend = _number(part["bend"], "bend") if part.get("bend") else 1.5 * d
    out, cut = [], [0.0] * len(points)                                          # what a bend takes from the legs at each corner
    for n in range(1, len(points) - 1):
        (a, s, long), (b, t, wide) = legs[n - 1], legs[n]
        if a == b:
            if s != t:
                raise ShapeError("pipe 的 path 在一点上原路返回了")
            continue
        r = min(bend, 0.999 * (long - cut[n - 1]), 0.999 * wide if n == len(points) - 2 else 0.5 * wide)
        if r <= d / 2 + LEAST:
            raise ShapeError(f"pipe 第 {n + 1} 个点两边的直段太短，放不下直径 {d:g} 的弯")
        cut[n] = r
        normal = 3 - a - b
        x, y, _ = planlib.FRAMES["XYZ"[normal]]
        centre = list(points[n])
        centre[a] -= s * r
        centre[b] += t * r
        # from the centre the bend starts against the way out and ends along the way in
        first, last = [0.0] * 3, [0.0] * 3
        first[b], last[a] = -t, s
        turn = lambda v: math.degrees(math.atan2(sum(p * q for p, q in zip(v, y)), sum(p * q for p, q in zip(v, x)))) % 360
        start = turn(first) if abs((turn(last) - turn(first)) % 360 - 90) < 1 else turn(last)
        out.append((n, {"kind": "TORUS", "axis": "XYZ"[normal], "pos": centre, "diameter": d, "radius": r, "angle": 90.0, "start": start}))
    for n, (a, s, long) in enumerate(legs):
        lo, hi = points[n][a] + s * cut[n], points[n + 1][a] - s * cut[n + 1]
        if abs(hi - lo) > LEAST:
            out.append((n + 0.5, _round(a, points[n], min(lo, hi), max(lo, hi), d, d)))
    return [row for _, row in sorted(out, key=lambda r: r[0])]


def _turned(part):
    a = axis_of(part)
    steps = part.get("steps")
    if not isinstance(steps, (list, tuple)) or len(steps) < 2 or any(not isinstance(q, (list, tuple)) or len(q) != 2 for q in steps):
        raise ShapeError("turned 要写 steps：沿轴线依次 [[位置, 直径], …]，直径突变处同一位置写两次")
    rows = [(_number(q[0], "steps"), _number(q[1], "steps")) for q in steps]
    if rows[0][0] > rows[-1][0]:
        rows.reverse()
    if any(q[0] < p[0] - LEAST for p, q in zip(rows, rows[1:])) or min(q[1] for q in rows) < 0:
        raise ShapeError("steps 的位置要沿一个方向依次写，直径不能是负数")
    centre = _centres(part, a)
    out = [_round(a, centre, lo, hi, d0, d1) for (lo, d0), (hi, d1) in zip(rows, rows[1:]) if hi - lo > LEAST and max(d0, d1) > 0]
    if not out:
        raise ShapeError("steps 里没有任何一段有长度")
    return out


def _single(part):
    shape = part.get("shape")
    if shape == "box":
        e = [_pair(part.get(a), a) for a in AXES]
        size = [hi - lo for lo, hi in e]
        return [{"kind": "BOX", "axis": "Z", "pos": [sum(q) / 2 for q in e], "xlen": size[0], "ylen": size[1], "zlen": size[2]}]
    if shape in ("cylinder", "cone"):
        a = axis_of(part)
        d = _size(part, "d", zero=shape == "cone")
        d2 = _size(part, "d2", zero=True) if shape == "cone" else d
        if not max(d, d2):
            raise ShapeError("cone 两头的直径不能都是 0")
        return [_round(a, _centres(part, a), *_pair(part[AXES[a]], AXES[a]), d, d2)]
    if shape == "plate":
        return _plate(part)
    if shape == "pipe":
        return _pipe(part)
    if shape == "turned":
        return _turned(part)
    raise ShapeError(f"没有 {shape!r} 这种形状，只能用 {'、'.join(SHAPES)}")


def places(part):
    """The shifts [dx, dy, dz] at which a part stands, the first one is itself."""
    out = [[0.0, 0.0, 0.0]]
    copies = part.get("copies") or []
    if not isinstance(copies, (list, tuple)) or any(not isinstance(q, (list, tuple)) or len(q) != 3 for q in copies):
        raise ShapeError("copies 要写成相对第一个的位移 [[dx, dy, dz], …]")
    out += [[_number(v, "copies") for v in q] for q in copies if any(q)]
    ring = part.get("ring")
    if ring:
        try:
            n, a, (cu, cv) = int(ring["n"]), AXES.index(str(ring["axis"]).lower()), [float(v) for v in ring["center"]]
        except (KeyError, TypeError, ValueError):
            raise ShapeError("ring 要写成 {\"n\": 个数, \"axis\": 绕哪个轴, \"center\": [另外两个方向的中心坐标]}") from None
        if part.get("shape") not in ("cylinder", "cone", "turned") or axis_of(part) != a:
            raise ShapeError("ring 只用于轴线平行于 ring.axis 的圆形零件或圆孔")
        i, j = [m for m in range(3) if m != a]
        centre = _centres(part, a)
        u, v = centre[i] - cu, centre[j] - cv
        if not 2 <= n <= 200 or math.hypot(u, v) < LEAST:
            raise ShapeError("ring 的 n 要在 2～200 之间，零件不能就在圆心上")
        out = []
        for m in range(n):
            c, s = math.cos(2 * math.pi * m / n), math.sin(2 * math.pi * m / n)
            step = [0.0] * 3
            step[i], step[j] = u * c - v * s - u, u * s + v * c - v
            out.append(step)
    if len(out) > 400:
        raise ShapeError("同一种零件最多 400 个")
    return out


def compile_part(part):
    """Primitives of one part (without owner), each {kind, axis, pos, …, "id"}; ShapeError when it cannot be built."""
    base, out = _single(part), []
    inner = part.get("inner")
    if inner and part["shape"] not in ("cylinder", "turned", "cone"):
        inner = None
    for m, off in enumerate(places(part)):
        for n, row in enumerate(base):
            key = part["id"] + (f"-{m + 1}" if m else "") + (f".{n + 1}" if len(base) > 1 else "")
            row = {**row, "id": key, "copy": m, "pos": [round(v + o, 4) for v, o in zip(row["pos"], off)]}
            out.append(row)
            if inner:
                d = _number(inner, "inner")
                if not 0 < d < min(row["diameter"], row.get("top", row["diameter"])):
                    if part["shape"] != "cylinder":
                        continue                                                # a closed end: the bore stops there
                    raise ShapeError("inner 是内径，要小于外径 d")
                out.append({"kind": "CYLINDER", "axis": row["axis"], "pos": row["pos"], "diameter": d, "height": row["height"], "id": key + "N", "copy": m, "owner": key})
    return out


def _meet(a, b):
    (p, q), (r, s) = planlib.bounds(a), planlib.bounds(b)
    return all(min(q[n], s[n]) - max(p[n], r[n]) > LEAST for n in range(3))


def to_plan(parts, name):
    """(normalised plan, {primitive id: part id}, notes) of all parts. Everything has been compiled once before."""
    rows, of, notes = [], {}, []
    solids = {}
    for part in parts:
        if part.get("cut_from"):
            continue
        for q in compile_part(part):
            q.update(label=part["name"], source=part.get("basis") or "", negative="owner" in q)
            rows.append(q)
            of[q["id"]] = part["id"]
            if not q["negative"]:
                solids.setdefault(part["id"], []).append(q)
    for part in parts:
        hosts = part.get("cut_from")
        if not hosts:
            continue
        hosts = hosts if isinstance(hosts, (list, tuple)) else [hosts]
        used = 0
        for q in compile_part(part):
            if "owner" in q:
                continue
            for host in [s for h in hosts for s in solids.get(str(h), []) if _meet(s, q)]:
                used += 1
                key = f"{q['id']}" if used == 1 else f"{part['id']}~{used}"
                rows.append({**q, "id": key, "owner": host["id"], "negative": True, "label": part["name"], "source": part.get("basis") or ""})
                of[key] = part["id"]
        if not used:
            notes.append(f"{part['id']}「{part['name']}」没有碰到要切的零件 {'、'.join(map(str, hosts))}")
    if not any(not r["negative"] for r in rows):
        return None, of, notes
    data = planlib.normalize({"part_name": name, "equipment_name": name, "primitives": rows})
    return data, of, notes
