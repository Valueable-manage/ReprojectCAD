"""The modelling plan: the structured description of a part that every stage shares.

World axes follow AVEVA conventions: X = East, Y = North, Z = Up, units mm.

A primitive is one of
  BOX        centred at ``pos``; sizes ``xlen``/``ylen``/``zlen``
  CYLINDER   centred at ``pos``; ``diameter``/``height`` along ``axis``
  EXTRUSION  polygon ``verts`` (local u, v relative to ``pos``) extruded by ``height``
             along the local Z axis of the frame selected by ``axis`` (see FRAMES)
  TORUS      pipe bend (AVEVA CTORUS): ``pos`` = bend centre, ``radius`` = bend radius,
             ``diameter`` = tube diameter; the bend lies in the local X-Y plane of the frame
             selected by ``axis`` and sweeps ``angle`` degrees counter-clockwise from ``start``
             (measured from local X)
  CONE       truncated cone centred at ``pos``; ``diameter`` at the end where the local Z axis starts, ``top`` at the
             end it points to (0 for a tip), ``height`` along ``axis``
``negative`` primitives (holes) are subtracted from their ``owner``.
"""
from __future__ import annotations

import hashlib
import math
import re

KINDS = ("BOX", "CYLINDER", "EXTRUSION", "TORUS", "CONE")
AXES = ("X", "Y", "Z")

# Local frame (local X, local Y, local Z expressed in world axes) for each axis value.
# Z: plan polygon extruded upwards; X: polygon in the Y-Z plane extruded towards +X;
# Y: polygon in the X-Z plane extruded towards -Y (so the local frame stays right-handed).
FRAMES = {
    "Z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "X": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "Y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}

PLAN_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "part_name": {"type": "string", "description": "Chinese display name of the part"},
        "equipment_name": {"type": "string", "description": "Equipment name as typed, Chinese allowed"},
        "summary": {"type": "string", "description": "One or two sentences (Chinese) describing the part"},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "primitives": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string", "description": "ASCII element name, unique"},
                    "label": {"type": "string", "description": "Short Chinese label, e.g. 底板"},
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "negative": {"type": "boolean"},
                    "owner": {"type": "string", "description": "id of the positive primitive a hole cuts, else empty"},
                    "axis": {"type": "string", "enum": list(AXES)},
                    "pos": {"type": "array", "items": {"type": "number"}},
                    "xlen": {"type": "number"},
                    "ylen": {"type": "number"},
                    "zlen": {"type": "number"},
                    "diameter": {"type": "number"},
                    "height": {"type": "number"},
                    "verts": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    "radius": {"type": "number", "description": "TORUS bend radius, else 0"},
                    "angle": {"type": "number", "description": "TORUS sweep in degrees, else 0"},
                    "start": {"type": "number", "description": "TORUS start angle in degrees, else 0"},
                    "source": {"type": "string", "description": "Which views/shapes this came from (Chinese)"},
                },
                "required": ["id", "name", "label", "kind", "negative", "owner", "axis", "pos",
                             "xlen", "ylen", "zlen", "diameter", "height", "verts", "radius", "angle",
                             "start", "source"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["part_name", "equipment_name", "summary", "warnings", "primitives"],
    "additionalProperties": False,
}


class PlanError(ValueError):
    pass


_NAME_RE = re.compile(r"[^A-Z0-9\-_]")


def ascii_name(text: str, fallback: str = "EQUIP-01") -> str:
    name = _NAME_RE.sub("-", (text or "").upper().replace(" ", "-")).strip("-")
    name = re.sub(r"-{2,}", "-", name)
    return name[:40] or fallback

_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")


def has_non_ascii(text: str) -> bool:
    return bool(_NON_ASCII_RE.search(text or ""))


def element_name(text: str, fallback: str = "EQUIP-01") -> str:
    """ASCII element name for AM12, derived from the (possibly Chinese) equipment name.

    AM12 element names and the generated PML macro stay ASCII-only, so a name typed in
    Chinese keeps its Chinese form in equipment_name (shown in the app and stored in the
    plan) while AM12 gets a stable ASCII code: the Latin letters of the name plus a short
    hash of the full name, e.g. a Chinese name becomes EQUIP-3F2A.
    """
    raw = (text or "").strip()
    stem = ascii_name(raw, fallback="")
    if not has_non_ascii(raw):
        return stem or fallback
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:4].upper()
    letters = re.sub(r"[^A-Z]", "", stem)[:12] or fallback.split("-")[0]
    return f"{letters}-{digest}"


def _num(v, field, pid) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise PlanError(f"{pid}: {field} 不是数字") from None
    if not math.isfinite(f):
        raise PlanError(f"{pid}: {field} 不是有效数字")
    return f


def normalize(plan: dict) -> dict:
    """Validate a plan from any source and return a cleaned copy (raises PlanError)."""
    if not isinstance(plan, dict):
        raise PlanError("建模方案不是 JSON 对象")
    prims_in = plan.get("primitives")
    if not isinstance(prims_in, list) or not prims_in:
        raise PlanError("建模方案中没有任何实体")
    out_prims: list[dict] = []
    ids: set[str] = set()
    names: set[str] = set()
    for i, p in enumerate(prims_in):
        if not isinstance(p, dict):
            raise PlanError(f"第 {i + 1} 个实体格式错误")
        pid = str(p.get("id") or f"P{i + 1}")
        if pid in ids:
            pid = f"{pid}-{i + 1}"
        kind = str(p.get("kind", "")).upper()
        if kind in ("CYL", "CYLI"):
            kind = "CYLINDER"
        if kind in ("EXTR", "EXTRU"):
            kind = "EXTRUSION"
        if kind in ("CTOR", "CTORUS", "ELBOW"):
            kind = "TORUS"
        if kind not in KINDS:
            raise PlanError(f"{pid}: 不支持的实体类型 {kind}")
        axis = str(p.get("axis") or "Z").upper()
        if axis not in AXES:
            axis = "Z"
        pos = p.get("pos") or [0, 0, 0]
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise PlanError(f"{pid}: pos 需要 [x, y, z]")
        pos = [round(_num(v, "pos", pid), 3) for v in pos]
        q = {
            "id": pid,
            "kind": kind,
            "negative": bool(p.get("negative", False)),
            "owner": str(p.get("owner") or ""),
            "axis": axis,
            "pos": pos,
            "xlen": 0.0, "ylen": 0.0, "zlen": 0.0, "diameter": 0.0, "height": 0.0,
            "verts": [], "radius": 0.0, "angle": 0.0, "start": 0.0,
            "label": str(p.get("label") or ""),
            "source": str(p.get("source") or ""),
        }
        if kind == "BOX":
            for f in ("xlen", "ylen", "zlen"):
                q[f] = round(_num(p.get(f), f, pid), 3)
                if q[f] <= 0:
                    raise PlanError(f"{pid}: {f} 必须大于 0")
        elif kind == "CYLINDER":
            for f in ("diameter", "height"):
                q[f] = round(_num(p.get(f), f, pid), 3)
                if q[f] <= 0:
                    raise PlanError(f"{pid}: {f} 必须大于 0")
        elif kind == "CONE":
            q["height"] = round(_num(p.get("height"), "height", pid), 3)
            q["diameter"], q["top"] = (round(_num(p.get(f), f, pid), 3) for f in ("diameter", "top"))
            if q["height"] <= 0 or min(q["diameter"], q["top"]) < 0 or max(q["diameter"], q["top"]) <= 0:
                raise PlanError(f"{pid}: 圆锥的高度和直径必须大于 0")
        elif kind == "TORUS":
            for f in ("diameter", "radius", "angle"):
                q[f] = round(_num(p.get(f), f, pid), 3)
                if q[f] <= 0:
                    raise PlanError(f"{pid}: {f} 必须大于 0")
            if q["radius"] <= q["diameter"] / 2:
                raise PlanError(f"{pid}: 弯头的弯曲半径必须大于管子半径")
            q["angle"] = min(q["angle"], 360.0)
            q["start"] = round(_num(p.get("start", 0), "start", pid) % 360, 3)
        else:
            q["height"] = round(_num(p.get("height"), "height", pid), 3)
            if q["height"] <= 0:
                raise PlanError(f"{pid}: height 必须大于 0")
            verts = p.get("verts") or []
            clean = []
            for v in verts:
                if isinstance(v, (list, tuple)) and len(v) >= 2:
                    pt = [round(_num(v[0], "verts", pid), 3), round(_num(v[1], "verts", pid), 3)]
                    if not clean or abs(pt[0] - clean[-1][0]) > 1e-6 or abs(pt[1] - clean[-1][1]) > 1e-6:
                        clean.append(pt)
            if len(clean) > 3 and abs(clean[0][0] - clean[-1][0]) < 1e-6 and abs(clean[0][1] - clean[-1][1]) < 1e-6:
                clean.pop()
            if len(clean) < 3:
                raise PlanError(f"{pid}: 拉伸体至少需要 3 个顶点")
            q["verts"] = clean
        base = ascii_name(str(p.get("name") or ""), fallback=f"{kind[:4]}-{i + 1}")
        name = base
        n = 2
        while name in names:
            name = f"{base}-{n}"
            n += 1
        names.add(name)
        q["name"] = name
        ids.add(pid)
        out_prims.append(q)

    by_id = {p["id"]: p for p in out_prims}
    warnings = [str(w) for w in (plan.get("warnings") or []) if w]
    for p in out_prims:
        if p["negative"]:
            owner = by_id.get(p["owner"])
            if owner is None or owner["negative"]:
                # find a positive primitive containing the hole centre, else drop ownership
                host = _containing_positive(p, out_prims)
                if host:
                    p["owner"] = host["id"]
                else:
                    p["negative"] = False
                    p["owner"] = ""
                    warnings.append(f"{p['name']} 找不到被切割的实体，已按普通实体创建")
        else:
            p["owner"] = ""
    # positives first (owners must exist before their holes), keep relative order
    ordered = [p for p in out_prims if not p["negative"]] + [p for p in out_prims if p["negative"]]
    return {
        "part_name": str(plan.get("part_name") or "零件"),
        "equipment_name": str(plan.get("equipment_name") or "").strip() or "EQUIP-01",
        "element_name": element_name(str(plan.get("equipment_name") or ""), "EQUIP-01"),
        "summary": str(plan.get("summary") or ""),
        "warnings": warnings,
        "primitives": ordered,
        "engine": plan.get("engine", ""),
    }


def bounds(p: dict) -> tuple[list[float], list[float]]:
    """Axis-aligned world bounds (min, max) of a primitive."""
    x, y, z = p["pos"]
    if p["kind"] == "BOX":
        h = [p["xlen"] / 2, p["ylen"] / 2, p["zlen"] / 2]
        return [x - h[0], y - h[1], z - h[2]], [x + h[0], y + h[1], z + h[2]]
    if p["kind"] in ("CYLINDER", "CONE"):
        r, hh = max(p["diameter"], p.get("top", 0)) / 2, p["height"] / 2
        ext = {"X": (hh, r, r), "Y": (r, hh, r), "Z": (r, r, hh)}[p["axis"]]
        return [x - ext[0], y - ext[1], z - ext[2]], [x + ext[0], y + ext[1], z + ext[2]]
    fx, fy, fz = FRAMES[p["axis"]]
    origin = p["pos"]
    if p["kind"] == "TORUS":
        r, a0 = p["diameter"] / 2, p["start"]
        a1 = a0 + p["angle"]
        angles = [a0, a1] + [k * 90.0 for k in range(math.ceil(a0 / 90), math.floor(a1 / 90) + 1)]
        pts = []
        for a in angles:
            ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            for rr in (p["radius"] - r, p["radius"] + r):
                for w in (-r, r):
                    pts.append([origin[k] + rr * (ca * fx[k] + sa * fy[k]) + w * fz[k] for k in range(3)])
        return [min(pt[k] for pt in pts) for k in range(3)], [max(pt[k] for pt in pts) for k in range(3)]
    pts = []
    for u, v in p["verts"]:
        for w in (0.0, p["height"]):
            pts.append([origin[k] + u * fx[k] + v * fy[k] + w * fz[k] for k in range(3)])
    mn = [min(pt[k] for pt in pts) for k in range(3)]
    mx = [max(pt[k] for pt in pts) for k in range(3)]
    return mn, mx


def _containing_positive(hole: dict, prims: list[dict]):
    c = hole["pos"]
    for p in prims:
        if p["negative"] or p is hole:
            continue
        mn, mx = bounds(p)
        if all(mn[k] - 1e-6 <= c[k] <= mx[k] + 1e-6 for k in range(3)):
            return p
    return None


def plan_bounds(plan: dict) -> tuple[list[float], list[float]]:
    mins, maxs = [math.inf] * 3, [-math.inf] * 3
    for p in plan["primitives"]:
        if p["negative"]:
            continue
        mn, mx = bounds(p)
        mins = [min(mins[k], mn[k]) for k in range(3)]
        maxs = [max(maxs[k], mx[k]) for k in range(3)]
    return mins, maxs


def describe(p: dict) -> str:
    if p["kind"] == "BOX":
        return f"{p['xlen']:g} × {p['ylen']:g} × {p['zlen']:g}"
    if p["kind"] == "CYLINDER":
        return f"Ø{p['diameter']:g} × {p['height']:g}（{p['axis']} 向）"
    if p["kind"] == "TORUS":
        return f"Ø{p['diameter']:g} R{p['radius']:g} {p['angle']:g}°"
    if p["kind"] == "CONE":
        return f"Ø{p['diameter']:g}～Ø{p['top']:g} × {p['height']:g}（{p['axis']} 向）"
    return f"{len(p['verts'])} 边形 × {p['height']:g}（{p['axis']} 向）"


# ---------------------------------------------------------------- absolute coordinates
# When the model reads a picture (a scan or a bitmap) it is asked for absolute
# world coordinates: a box by its two corners, a cylinder by its centre and
# length, an extrusion by its polygon in a world plane and the range it spans.
# There is no local frame, no offset and no "grows towards -Y" for it to get
# wrong - the arithmetic that models keep failing is done here instead.
ABSOLUTE_FORM = """Primitives - every coordinate is an absolute world coordinate in millimetres (X = East, Y = North,
Z = Up). There is no local frame and no offset to add, so nothing has to be computed:
  BOX         the two opposite corners x0,y0,z0 and x1,y1,z1 (x0 < x1, y0 < y1, z0 < z1)
  CYLINDER    axis "X", "Y" or "Z"; x,y,z = the centre of the cylinder; diameter; length along the axis
  EXTRUSION   a polygon in a world plane, extruded through a range:
              plane "XY" (points are [x, y]) with from/to = the z range;
              plane "YZ" (points are [y, z]) with from/to = the x range;
              plane "XZ" (points are [x, z]) with from/to = the y range.
              Use it for a stepped, L-shaped or curved outline: the points are the outline as it is drawn
              in the view that shows it, copied without any change.
  negative = true makes the primitive a hole cut from the positive primitive named in owner (by id).
Every feature must lie inside the solid it belongs to, in these same coordinates: a hole whose centre or
walls fall outside the body is a mistake, not a simplification.
"""

PLAN_SCHEMA_ABS: dict = {
    "type": "object",
    "properties": {
        "part_name": {"type": "string", "description": "Chinese display name of the part"},
        "equipment_name": {"type": "string", "description": "Equipment name as typed, Chinese allowed"},
        "summary": {"type": "string", "description": "One or two sentences (Chinese) describing the part"},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "measurements": {
            "type": "array",
            "description": "Every number read on the sheet, each with the view it was read in",
            "items": {
                "type": "object",
                "properties": {
                    "view": {"type": "string", "description": "label of the view the number was read in"},
                    "item": {"type": "string", "description": "what it measures, e.g. 总长 / 台阶位置"},
                    "value": {"type": "number"},
                },
                "required": ["view", "item", "value"],
                "additionalProperties": False,
            },
        },
        "extents": {
            "type": "array",
            "description": "The three overall sizes of the part (X, Y and Z), each with the view that shows that direction and the printed numbers it follows from",
            "items": {
                "type": "object",
                "properties": {
                    "axis": {"type": "string", "enum": ["X", "Y", "Z"]},
                    "value": {"type": "number", "description": "overall size in millimetres"},
                    "views": {"type": "array", "items": {"type": "string"},
                              "description": "labels of the views that show this direction (both of them when the sheet has three views)"},
                    "basis": {"type": "string", "description": "the printed numbers and the arithmetic, e.g. 25x2"},
                },
                "required": ["axis", "value", "views", "basis"],
                "additionalProperties": False,
            },
        },
        "primitives": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string", "description": "ASCII element name, unique"},
                    "label": {"type": "string", "description": "Short Chinese label"},
                    "kind": {"type": "string", "enum": ["BOX", "CYLINDER", "EXTRUSION"]},
                    "negative": {"type": "boolean"},
                    "owner": {"type": "string", "description": "id of the positive primitive a hole cuts, else empty"},
                    "x0": {"type": "number"}, "y0": {"type": "number"}, "z0": {"type": "number"},
                    "x1": {"type": "number"}, "y1": {"type": "number"}, "z1": {"type": "number"},
                    "axis": {"type": "string", "enum": ["X", "Y", "Z"]},
                    "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
                    "diameter": {"type": "number"},
                    "length": {"type": "number"},
                    "plane": {"type": "string", "enum": ["XY", "YZ", "XZ"]},
                    "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    "from": {"type": "number"},
                    "to": {"type": "number"},
                    "source": {"type": "string", "description": "Which view and which printed number this came from"},
                },
                "required": ["id", "name", "label", "kind", "negative", "owner", "source"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["part_name", "equipment_name", "summary", "warnings", "measurements", "extents", "primitives"],
    "additionalProperties": False,
}


def is_absolute(data) -> bool:
    """True when a plan from the model uses the absolute-coordinate fields."""
    for p in (data or {}).get("primitives") or []:
        if isinstance(p, dict) and any(k in p for k in ("x0", "plane", "from", "length")):
            return True
    return False


def to_absolute(p: dict) -> dict:
    """One internal primitive in the absolute form, the inverse of from_absolute; a torus stays as it is."""
    n = lambda v: round(float(v), 1)
    q = {"id": p["id"], "label": p.get("label", ""), "kind": p["kind"]}
    if p.get("negative"):
        q.update(negative=True, owner=p.get("owner", ""))
    if p["kind"] == "BOX":
        (x0, y0, z0), (x1, y1, z1) = bounds(p)
        q.update(x0=n(x0), y0=n(y0), z0=n(z0), x1=n(x1), y1=n(y1), z1=n(z1))
    elif p["kind"] == "CYLINDER":
        q.update(axis=p["axis"], x=n(p["pos"][0]), y=n(p["pos"][1]), z=n(p["pos"][2]), diameter=n(p["diameter"]),
                 length=n(p["height"]))
    elif p["kind"] == "EXTRUSION":
        a = "XYZ".index(p["axis"])
        i, j = [(1, 2), (0, 2), (0, 1)][a]
        lo, hi = bounds(p)
        q.update(plane="XYZ"[i] + "XYZ"[j], points=[[n(u + p["pos"][i]), n(v + p["pos"][j])] for u, v in p["verts"]],
                 **{"from": n(lo[a]), "to": n(hi[a])})
    else:
        q.update({k: p[k] for k in ("axis", "pos", "radius", "diameter", "angle", "start")})
    return q


def from_absolute(data: dict) -> dict:
    """Turn an absolute-coordinate answer into the internal primitives.

    The mapping is exact: an extrusion in the world plane "XZ" spanning y0..y1
    becomes the internal axis "Y" primitive that starts at pos.y = y1 and grows
    towards -Y, and so on.
    """
    out = {k: data.get(k) for k in ("part_name", "equipment_name", "summary", "warnings")}
    out["measurements"] = data.get("measurements") or []
    out["extents"] = data.get("extents") or []
    prims: list[dict] = []
    for i, p in enumerate(data.get("primitives") or []):
        if not isinstance(p, dict):
            raise PlanError(f"第 {i + 1} 个实体格式错误")
        pid = str(p.get("id") or f"P{i + 1}")
        kind = str(p.get("kind", "")).upper()
        q = {"id": pid, "name": p.get("name"), "label": str(p.get("label") or ""),
             "negative": bool(p.get("negative")), "owner": str(p.get("owner") or ""),
             "source": str(p.get("source") or "")}
        try:
            if kind == "BOX":
                x0, y0, z0, x1, y1, z1 = (float(p[k]) for k in ("x0", "y0", "z0", "x1", "y1", "z1"))
                q.update(kind="BOX", axis="Z", pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
                         xlen=abs(x1 - x0), ylen=abs(y1 - y0), zlen=abs(z1 - z0))
            elif kind == "CYLINDER":
                q.update(kind="CYLINDER", axis=str(p.get("axis") or "Z").upper(),
                         pos=[float(p["x"]), float(p["y"]), float(p["z"])],
                         diameter=float(p["diameter"]), height=float(p["length"]))
            elif kind == "EXTRUSION":
                plane = str(p.get("plane") or "XY").upper()
                pts = [[float(a), float(b)] for a, b in (p.get("points") or [])]
                lo, hi = float(p["from"]), float(p["to"])
                if hi < lo:
                    lo, hi = hi, lo
                if plane == "XY":
                    q.update(kind="EXTRUSION", axis="Z", pos=[0.0, 0.0, lo], verts=pts, height=hi - lo)
                elif plane == "YZ":
                    q.update(kind="EXTRUSION", axis="X", pos=[lo, 0.0, 0.0], verts=pts, height=hi - lo)
                elif plane == "XZ":
                    # the internal frame of axis "Y" grows towards -Y, so it starts at the upper face
                    q.update(kind="EXTRUSION", axis="Y", pos=[0.0, hi, 0.0], verts=pts, height=hi - lo)
                else:
                    raise PlanError(f"{pid}: 拉伸平面 {plane} 不支持（只能是 XY、YZ、XZ）")
            else:
                raise PlanError(f"{pid}: 不支持的实体类型 {kind}（扫描件只能用 BOX、CYLINDER、EXTRUSION）")
        except (KeyError, TypeError, ValueError) as exc:
            raise PlanError(f"{pid}: 缺少或错误的坐标字段（{exc}）") from None
        prims.append(q)
    out["primitives"] = prims
    return out
