"""Check a modelling plan against the drawing it claims to come from.

The model reads a picture and answers with numbers. Nothing in that answer is
verified, so a plan can be geometrically impossible (a motor floating 15 mm
above the pump it sits on, a bolt hole outside the plate it is drilled in) or
simply not traceable to the sheet (a height that no dimension supports).
This module finds both kinds and says so in Chinese.

Two levels:
  errors    - the geometry cannot be built as described. For a scanned sheet or
              a bitmap these trigger one corrective call to the model; for a
              vector sheet they are only reported, because the rule engine and
              the preprocessing already work in real millimetres and a
              bounding-box test can be too strict for them.
  warnings  - a number cannot be traced to a dimension read from the sheet, or
              the plan itself says the value is an estimate.

Nothing here calls a model.
"""
from __future__ import annotations

import bisect
import math
import re

from .plan import FRAMES, bounds, plan_bounds

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_ESTIMATE_WORDS = ("估算", "推得", "推断", "估计", "近似", "按比例", "假设", "大概",
                   "approx", "estimate", "assumed", "guess")
_TOUCH_TOL = 2.0        # mm - two solids closer than this are in contact
_HOLE_TOL = 4.0         # mm - a hole may stick out of its plate by this much (it is cut a little longer)
_MAX_KNOWN = 150


def _numbers(known) -> list[float]:
    out: list[float] = []
    for v in known or []:
        if isinstance(v, (int, float)):
            out.append(abs(float(v)))
            continue
        for m in _NUM.finditer(str(v)):
            try:
                out.append(abs(float(m.group(0).replace(",", "."))))
            except ValueError:
                pass
    return out[:_MAX_KNOWN]


def _candidates(known) -> list[float]:
    """Printed values plus what can be derived from them by simple arithmetic."""
    vals = {v for v in _numbers(known) if v > 0}
    out = set(vals) | {0.0}
    for a in vals:
        out.add(a / 2)
        out.add(a * 2)
    ordered = sorted(vals)
    for i, a in enumerate(ordered):
        for b in ordered[i:]:
            out.add(a + b)
            out.add(b - a)
    return sorted(out)


def _traced(value: float, cands: list[float]) -> bool:
    """True when the value is printed on the sheet or follows from printed values."""
    tol = max(1.0, 0.01 * abs(value))
    i = bisect.bisect_left(cands, value - tol)
    return i < len(cands) and cands[i] <= value + tol


def _primitive_numbers(p: dict) -> list[float]:
    vals = [abs(float(v)) for v in p["pos"]]
    if p["kind"] == "BOX":
        vals += [p["xlen"], p["ylen"], p["zlen"]]
    elif p["kind"] == "CYLINDER":
        vals += [p["diameter"], p["height"]]
    elif p["kind"] == "CONE":
        vals += [p["diameter"], p["top"], p["height"]]
    elif p["kind"] == "TORUS":
        vals += [p["diameter"], p["radius"]]
    else:
        vals += [p["height"]]
    return [v for v in vals if abs(v) > 1e-6]


def _contact(a: dict, b: dict) -> bool:
    amn, amx = bounds(a)
    bmn, bmx = bounds(b)
    return all(amn[k] - _TOUCH_TOL <= bmx[k] and bmn[k] - _TOUCH_TOL <= amx[k] for k in range(3))


def _distance(a: dict, b: dict) -> float:
    amn, amx = bounds(a)
    bmn, bmx = bounds(b)
    gap = [max(amn[k] - bmx[k], bmn[k] - amx[k], 0.0) for k in range(3)]
    return math.sqrt(sum(g * g for g in gap))


def _floating(positives: list[dict]) -> list[str]:
    """Solids that touch no other solid: a part standing in the air."""
    if len(positives) < 2:
        return []
    parent = list(range(len(positives)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(positives)):
        for j in range(i + 1, len(positives)):
            if _contact(positives[i], positives[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(len(positives)):
        groups.setdefault(find(i), []).append(i)
    if len(groups) < 2:
        return []

    def size(idx: list[int]) -> float:
        vol = 0.0
        for i in idx:
            mn, mx = bounds(positives[i])
            vol += math.prod(max(mx[k] - mn[k], 1.0) for k in range(3))
        return vol

    main = max(groups.values(), key=size)
    out: list[str] = []
    for idx in groups.values():
        if idx is main:
            continue
        for i in idx:
            p = positives[i]
            others = [positives[j] for j in range(len(positives)) if j not in idx]
            near = min(others, key=lambda q: _distance(p, q), default=None)
            gap = _distance(p, near) if near else 0.0
            who = f"{near['id']} {near.get('label') or near['name']}" if near else "任何实体"
            out.append(f"{p['id']} {p.get('label') or p['name']} 与其它实体不接触，"
                       f"悬空约 {gap:.0f} mm（最近的是 {who}）")
    return out


def _holes(prims: list[dict]) -> list[str]:
    """Holes that stick out of the solid they are cut from."""
    by_id = {p["id"]: p for p in prims}
    axis_index = {"X": 0, "Y": 1, "Z": 2}
    axes = "XYZ"
    out: list[str] = []
    for p in prims:
        if not p["negative"]:
            continue
        owner = by_id.get(p["owner"])
        if owner is None or owner["negative"]:
            continue
        omn, omx = bounds(owner)
        hmn, hmx = bounds(p)
        for k in range(3):
            over = max(omn[k] - hmn[k], hmx[k] - omx[k])
            if over > max(_HOLE_TOL, 0.02 * (omx[k] - omn[k])):
                out.append(f"{p['id']} {p.get('label') or p['name']} 超出所属实体 "
                           f"{owner['id']} {owner.get('label') or owner['name']} 的 {axes[k]} 向范围 {over:.0f} mm")
        if owner["kind"] == "CYLINDER" and p["kind"] == "CYLINDER" and p["axis"] == owner["axis"]:
            plane = [k for k in range(3) if k != axis_index[owner["axis"]]]
            off = math.hypot(*[p["pos"][k] - owner["pos"][k] for k in plane])
            if off + p["diameter"] / 2 > owner["diameter"] / 2 + _HOLE_TOL:
                out.append(f"{p['id']} {p.get('label') or p['name']} 的孔心偏离 "
                           f"{owner['id']} {owner.get('label') or owner['name']} 的轴线 {off:.0f} mm，"
                           f"孔已切出圆柱外")
    return out


_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def _seg_dist(px: float, py: float, a, b) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _in_polygon(u: float, v: float, verts: list, tol: float) -> bool:
    n = len(verts)
    inside = False
    j = n - 1
    for i in range(n):
        ui, vi = verts[i]
        uj, vj = verts[j]
        if (vi > v) != (vj > v):
            if u < ui + (v - vi) * (uj - ui) / (vj - vi):
                inside = not inside
        j = i
    if inside:
        return True
    return any(_seg_dist(u, v, verts[i], verts[(i + 1) % n]) <= tol for i in range(n))


def _inside(pt, p: dict, tol: float = 1.5) -> bool:
    """True when a world point lies in the solid of a primitive (a hair outside counts)."""
    if p["kind"] == "BOX":
        mn, mx = bounds(p)
        return all(mn[k] - tol <= pt[k] <= mx[k] + tol for k in range(3))
    if p["kind"] == "CYLINDER":
        ax = _AXIS_INDEX[p["axis"]]
        if abs(pt[ax] - p["pos"][ax]) > p["height"] / 2 + tol:
            return False
        return math.hypot(*[pt[k] - p["pos"][k] for k in range(3) if k != ax]) <= p["diameter"] / 2 + tol
    if p["kind"] == "EXTRUSION":
        fx, fy, fz = FRAMES[p["axis"]]
        d = [pt[k] - p["pos"][k] for k in range(3)]
        w = sum(d[k] * fz[k] for k in range(3))
        if w < -tol or w > p["height"] + tol:
            return False
        return _in_polygon(sum(d[k] * fx[k] for k in range(3)), sum(d[k] * fy[k] for k in range(3)),
                           p["verts"], tol)
    mn, mx = bounds(p)
    return all(mn[k] - tol <= pt[k] <= mx[k] + tol for k in range(3))


def _samples(p: dict) -> list[list[float]]:
    """Points on the surface and inside of a hole, to test against the solid it cuts."""
    if p["kind"] == "BOX":
        h = [p["xlen"] / 2, p["ylen"] / 2, p["zlen"] / 2]
        return [[p["pos"][0] + sx * h[0], p["pos"][1] + sy * h[1], p["pos"][2] + sz * h[2]]
                for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz in (-1, 0, 1)]
    if p["kind"] == "CYLINDER":
        ax = _AXIS_INDEX[p["axis"]]
        plane = [k for k in range(3) if k != ax]
        r, hh = p["diameter"] / 2, p["height"] / 2
        pts = []
        for t in (-1.0, 0.0, 1.0):
            for ang in range(0, 360, 45):
                c, s = math.cos(math.radians(ang)) * r, math.sin(math.radians(ang)) * r
                for rad in (0.0, 1.0):
                    q = list(p["pos"])
                    q[ax] = p["pos"][ax] + t * hh
                    q[plane[0]] += c * rad
                    q[plane[1]] += s * rad
                    pts.append(q)
        return pts
    if p["kind"] == "EXTRUSION":
        fx, fy, fz = FRAMES[p["axis"]]
        n = len(p["verts"])
        cu = sum(v[0] for v in p["verts"]) / n
        cv = sum(v[1] for v in p["verts"]) / n
        pts = []
        for u, v in list(p["verts"]) + [[cu, cv]]:
            for w in (0.0, p["height"] / 2, p["height"]):
                pts.append([p["pos"][k] + u * fx[k] + v * fy[k] + w * fz[k] for k in range(3)])
        return pts
    return [list(p["pos"])]


# A hole is deliberately cut a little longer than the plate it goes through, so a sample
# that is a few millimetres outside the solid is normal.
_SAMPLE_TOL = 5.0


def _holes_inside(prims: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """Holes that are not really inside the solid they cut.

    A bounding box is not enough: the box of a stepped body covers the empty
    space above its low step, so a hole drilled into that space passes the box
    test and still cuts nothing. Returns (errors, warnings, useless): a hole
    that is mostly outside is an error, one that only pokes out is a warning,
    and one whose every sample point lies outside cuts nothing at all - that is
    an error whatever the plan came from, because no drawing asks for it.
    """
    by_id = {p["id"]: p for p in prims}
    errors: list[str] = []
    warnings: list[str] = []
    useless: list[str] = []
    for p in prims:
        if not p["negative"]:
            continue
        owner = by_id.get(p["owner"])
        if owner is None or owner["negative"] or owner["kind"] in ("TORUS", "CONE"):
            continue
        pts = _samples(p)
        outside = sum(1 for q in pts if not _inside(q, owner, _SAMPLE_TOL))
        share = outside / len(pts)
        if share < 0.10:
            continue
        if outside >= len(pts):
            useless.append(f"{p['id']} {p.get('label') or p['name']} 的 {len(pts)} 个采样点全部落在所属实体 "
                           f"{owner['id']} {owner.get('label') or owner['name']} 之外，这个孔切不到任何东西")
            continue
        text = (f"{p['id']} {p.get('label') or p['name']} 有 {outside}/{len(pts)} 个采样点落在所属实体 "
                f"{owner['id']} {owner.get('label') or owner['name']} 之外，"
                + ("孔大部分没有落在实体内部，切不到实体" if share >= 0.30 else "孔有一部分伸出实体之外"))
        (errors if share >= 0.30 else warnings).append(text)
    return errors, warnings, useless


def _contained(positives: list[dict]) -> list[str]:
    """A solid lying completely inside another one: it changes nothing in the model.

    Two overlapping boxes where one is swallowed by the other is how a stepped
    body turns into a plain block: the step is there in the plan and gone in
    the 3D model.
    """
    out: list[str] = []
    for a in positives:
        amn, amx = bounds(a)
        for b in positives:
            if a is b:
                continue
            bmn, bmx = bounds(b)
            inside = all(bmn[k] - 1e-6 <= amn[k] and amx[k] <= bmx[k] + 1e-6 for k in range(3))
            bigger = any(bmx[k] - bmn[k] > (amx[k] - amn[k]) + 1e-6 for k in range(3))
            if inside and bigger:
                out.append(f"{a['id']} {a.get('label') or a['name']} 完全位于 "
                           f"{b['id']} {b.get('label') or b['name']} 内部，两个实体重叠，模型外形上看不出它")
                break
    return out


def _untraced(prims: list[dict], cands: list[float]) -> list[str]:
    out: list[str] = []
    for p in prims:
        missing = [v for v in _primitive_numbers(p) if not _traced(v, cands)]
        if missing:
            vals = "、".join(f"{v:g}" for v in dict.fromkeys(missing))
            out.append(f"{p['id']} {p.get('label') or p['name']}：{vals}")
    return out


def _estimates(prims: list[dict]) -> list[str]:
    out: list[str] = []
    for p in prims:
        text = (p.get("source") or "").lower()
        if any(w in text for w in _ESTIMATE_WORDS):
            out.append(f"{p['id']} {p.get('label') or p['name']}（{p['source'][:40]}）")
    return out


def _claimed(prims: list[dict], printed: list[float]) -> list[str]:
    """Numbers the plan says it read on the sheet, but that no OCR value confirms.

    A value that is printed on the sheet and was also read by the OCR is the
    only kind of quoted evidence that can be checked here: the OCR misses
    numbers, so this is a hint to look at the drawing, not a proof of invention.
    """
    if not printed:
        return []
    out: list[str] = []
    for p in prims:
        missing: list[float] = []
        for m in _NUM.finditer(p.get("source") or ""):
            try:
                v = abs(float(m.group(0).replace(",", ".")))
            except ValueError:
                continue
            if v < 1e-6:
                continue
            tol = max(1.0, 0.01 * v)
            i = bisect.bisect_left(printed, v - tol)
            if not (i < len(printed) and printed[i] <= v + tol) and v not in missing:
                missing.append(v)
        if missing:
            vals = "、".join(f"{v:g}" for v in missing[:6])
            out.append(f"{p['id']} {p.get('label') or p['name']}：{vals}")
    return out


def hole_ids_in_error(plan: dict) -> list[str]:
    """Ids of the holes the geometry checks reject (a hole that cuts nothing)."""
    prims = plan.get("primitives") or []
    outside, _, useless = _holes_inside(prims)
    ids: set[str] = set()
    for e in _holes(prims) + outside + useless:
        m = re.match(r"\s*(P\d+)", e)
        if m:
            ids.add(m.group(1))
    return [p["id"] for p in prims if p["negative"] and p["id"] in ids]


def check_measurements(measurements, views) -> list[str]:
    """Numbers the model says it read in a view, checked against what the OCR read there.

    A number the OCR found in another view but not in the cited one is the
    classic cross-view mistake (a height used as a width); a number no view's
    OCR found may simply be a miss of the OCR.
    """
    by_label: dict[str, set[float]] = {}
    for v in views or []:
        vals: set[float] = set()
        for t in v.get("dimension_values") or []:
            for m in _NUM.finditer(str(t)):
                try:
                    vals.add(float(m.group(0).replace(",", ".")))
                except ValueError:
                    pass
        by_label[str(v.get("label") or "")] = vals
    every = set().union(*by_label.values()) if by_label else set()

    def has(vals, value: float) -> bool:
        return any(abs(value - x) <= max(1.0, 0.01 * abs(value)) for x in vals)

    wrong_view: list[str] = []
    unread: list[str] = []
    for m in measurements or []:
        try:
            value = float(m.get("value"))
        except (TypeError, ValueError, AttributeError):
            continue
        label = str(m.get("view") or "")
        item = str(m.get("item") or "")
        target = _match_view(by_label, label)
        if target is None:
            continue        # the model named the view in its own words: nothing to compare
        if has(by_label[target], value):
            continue
        others = [lb for lb, vals in by_label.items() if lb != target and has(vals, value)]
        if others:
            wrong_view.append(f"{item} {value:g}（标为 {target}，只在 {'、'.join(others)} 读到）")
        elif not has(every, value):
            unread.append(f"{item} {value:g}（{target}）")
    out: list[str] = []
    if wrong_view:
        out.append("以下数值取自别的视图，不是它所标注的视图，请核对：" + "；".join(wrong_view[:8]))
    if unread:
        out.append("以下数值本机 OCR 在任何视图里都没读到（可能是漏读，也可能是模型编造，请对照图纸）："
                   + "；".join(unread[:8]))
    return out


def _printed_by_view(views) -> dict[str, set[float]]:
    """Printed dimension values per view label."""
    out: dict[str, set[float]] = {}
    for v in views or []:
        vals: set[float] = set()
        for t in v.get("dimension_values") or []:
            for m in _NUM.finditer(str(t)):
                try:
                    vals.add(abs(float(m.group(0).replace(",", "."))))
                except ValueError:
                    pass
        out[str(v.get("label") or "")] = vals
    return out


def _match_view(by_label: dict[str, set[float]], label: str) -> str | None:
    """The view a label written by the model refers to.

    The model tends to add its own words to the name it was given
    ("视图 2（上右）" comes back as "视图 2（上右，Left view）"), so a plain
    substring test misses it. Fall back to the view number, which is the one
    part both sides agree on; an ambiguous number matches nothing.
    """
    if not label:
        return None
    hit = next((lb for lb in by_label if label == lb or label in lb or lb in label), None)
    if hit is not None:
        return hit
    idx = re.search(r"(\d+)", label)
    if not idx:
        return None
    pat = re.compile(r"^\s*(?:轴测示意图|视图)\s*" + idx.group(1) + r"\s*(?:[（(]|$)")
    hits = [lb for lb in by_label if pat.match(lb)]
    return hits[0] if len(hits) == 1 else None


def _derivable(value: float, pool) -> bool:
    """True when the value follows from printed numbers by + - x2 /2."""
    vals = sorted({v for v in pool if v > 0})
    tol = max(1.0, 0.01 * abs(value))
    cands = set(vals)
    for a in vals:
        cands.add(2 * a)
        cands.add(a / 2)
        for b in vals:
            cands.add(a + b)
            cands.add(abs(a - b))
    return any(abs(value - c) <= tol for c in cands)


def check_extents(plan: dict, extents, views=None, known=None) -> tuple[list[str], list[str]]:
    """Where each overall size of the part comes from, checked against the OCR of that view.

    A model that has no printed size for one direction tends to borrow it from
    another view (the height of the front view becomes the width of the part)
    and then to confirm itself by listing the borrowed number among its own
    measurements. So only what the OCR read INSIDE the cited view counts here;
    the model's own measurements are not evidence. The OCR misses printed
    numbers, so everything that depends on it is a warning: the hard error for
    a wrong overall size comes from check_proportions, which measures the views.
    Returns (errors, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []
    try:
        mn, mx = plan_bounds(plan)
    except Exception:
        return errors, warnings
    sizes = [mx[k] - mn[k] for k in range(3)]
    by_label = _printed_by_view(views) if views else {}
    sheet: set[float] = set().union(*by_label.values()) if by_label else {
        abs(v) for v in _numbers(known or [])}
    seen: dict[str, dict] = {}
    for item in extents or []:
        if not isinstance(item, dict):
            continue
        axis = str(item.get("axis") or "").upper()
        if len(axis) == 1 and axis in "XYZ":
            seen[axis] = item
    for k, axis in enumerate("XYZ"):
        name = f"{axis} 向整体尺寸"
        item = seen.get(axis)
        if item is None:
            warnings.append(f"没有交代 {name}（模型外形在该方向是 {sizes[k]:g} mm）出自哪个视图、依据哪些印刷数字")
            continue
        try:
            value = float(item.get("value"))
        except (TypeError, ValueError):
            warnings.append(f"{name} 的数值无法读取")
            continue
        if abs(value - sizes[k]) > max(1.0, 0.01 * abs(sizes[k])):
            errors.append(f"{name} 声明为 {value:g} mm，但模型外形在该方向是 {sizes[k]:g} mm，两者不一致")
            continue
        cited = item.get("views") if item.get("views") is not None else item.get("view")
        if isinstance(cited, str):
            cited = [cited]
        basis = str(item.get("basis") or "")
        stripped = re.sub(r"\d+(?:[.,]\d+)?\s*[×x*÷/]\s*\d+(?:[.,]\d+)?", " ", basis)
        operands = [abs(float(m.group(0).replace(",", "."))) for m in _NUM.finditer(stripped)]
        labels: list[str] = []
        for lb in cited or []:
            lb = str(lb)
            target = _match_view(by_label, lb) if by_label else lb
            if target is None:
                warnings.append(f"{name} 引用的视图「{lb}」找不到，或不是可以读数的视图")
            elif target not in labels:
                labels.append(target)
        if not labels:
            if not cited:
                warnings.append(f"{name} 没有写出它出自哪个视图")
            continue
        supported: list[str] = []
        doubts: list[str] = []
        for lb in labels:
            pool = set(by_label.get(lb, set())) if by_label else set(sheet)
            if len(pool) < 2:
                continue                      # the OCR read almost nothing there: it cannot judge
            missing = [v for v in operands if not any(abs(v - x) <= max(1.0, 0.01 * v) for x in pool)]
            if missing:
                doubts.append(f"{lb} 的标注里没有 {'、'.join(f'{v:g}' for v in list(dict.fromkeys(missing))[:4])}")
            elif not _derivable(value, pool):
                doubts.append(f"{lb} 的标注（{'、'.join(f'{v:g}' for v in sorted(pool)[:8])}）加减或乘 2、除 2 推不出 {value:g} mm")
            else:
                supported.append(lb)
        if not supported and doubts:
            warnings.append(f"{name} {value:g} mm 的依据「{basis}」站不住：" + "；".join(doubts)
                            + "。请对照图纸核对（本机 OCR 也会漏读）")
    return errors, warnings


def check_proportions(plan: dict, measures, tol: float = 0.06) -> list[str]:
    """The outline of every view must have the proportions of two of the overall sizes.

    The views are projections of one solid, so the outline of a view is two of
    the three overall sizes of the part. A view whose proportions fit no pair
    of the model's sizes means a size was read from the wrong direction (the
    height of one view used as the width of the part). Only views whose outline
    was measured confidently are used, and a view much smaller than the others
    (a detail view) is left out.
    """
    errors: list[str] = []
    try:
        mn, mx = plan_bounds(plan)
    except Exception:
        return errors
    dims = sorted(mx[k] - mn[k] for k in range(3))
    if min(dims) <= 0:
        return errors
    ratios = {a / b for a in dims for b in dims}
    conf = [m for m in measures or [] if m.get("confident")]
    if len(conf) < 2:
        return errors
    biggest = max(m["w"] * m["h"] for m in conf)
    for m in conf:
        if m["w"] * m["h"] < 0.4 * biggest:
            continue
        r = float(m["ratio"])
        best = min(ratios, key=lambda q: abs(q - r) / r)
        if abs(best - r) / r <= tol:
            continue
        shown = "、".join(f"{q:.2f}" for q in sorted(ratios))
        errors.append(f"{m['label']} 的外框宽高比是 {r:.2f}（本机按像素量得 {m['w']}×{m['h']} px），"
                      f"而模型外形 {'×'.join(f'{d:g}' for d in dims)} mm 的任意两个方向之比是 {shown}，"
                      f"没有一个能对上；说明某个方向的尺寸读错了，请回到这个视图重新读标注")
    return errors


def check_bound_dimensions(plan: dict, artifacts: dict, *, include_holes: bool = True) -> dict:
    """Check only resolved parameters whose IDs still identify the same rule primitives."""
    solution = artifacts["solution"]
    by_id = {p["id"]: p for p in plan["primitives"]}
    tolerance = solution["absolute_tolerance"] + 1e-9
    errors = []
    checked = 0
    for row in solution["values"]:
        if row["status"] != "determined":
            continue
        if row["kind"] == "diameter" and include_holes:
            primitive = by_id.get(row["feature_id"])
            if not primitive or not primitive["negative"] or primitive["kind"] != "CYLINDER":
                continue
            actual = primitive["diameter"]
            label = f"{primitive['id']} 孔径"
        elif row["kind"] == "extent":
            primitive = by_id.get(row["part_id"])
            if not primitive or primitive["negative"]:
                continue
            lo, hi = bounds(primitive)
            j = "xyz".index(row["axis"])
            actual = hi[j] - lo[j]
            label = f"{primitive['id']} {row['axis'].upper()} 向尺寸"
        else:
            continue
        checked += 1
        if abs(actual - row["value"]) > tolerance:
            errors.append(f"{label}为 {actual:g} mm，已绑定的尺寸要求 {row['value']:g} mm。")
    variables = artifacts["constraints"]["variables"]
    if include_holes:
        for constraint in artifacts["constraints"]["constraints"]:
            if constraint["kind"] != "center_distance":
                continue
            terms = [(variables[key], factor) for key, factor in constraint["terms"].items()]
            candidates = [by_id.get(row["feature_id"]) for row, _ in terms]
            if not all(p and p["negative"] and p["kind"] == "CYLINDER" for p in candidates):
                continue
            axis = "xyz".index(terms[0][0]["axis"])
            actual = abs(sum(term[1] * p["pos"][axis] for term, p in zip(terms, candidates)))
            checked += 1
            if abs(actual - constraint["value"]) > tolerance:
                a, b = (p["id"] for p in candidates)
                errors.append(f"{a} 与 {b} 的中心距为 {actual:g} mm，已绑定的标注要求 {constraint['value']:g} mm。")
    return {"checked": checked, "errors": errors,
            "status": "failed" if errors else "checked" if checked else "not_checked"}


def check(plan: dict, known=None, strict: bool = False) -> dict:
    """Check a normalised plan.

    'known' are the dimension values read from the sheet (numbers or strings);
    without them only the geometry is checked. 'strict' marks a source where
    the model read the picture itself (a scan or a bitmap): there the geometry
    errors are hard errors, elsewhere they are reported as warnings.
    """
    prims = plan.get("primitives") or []
    positives = [p for p in prims if not p["negative"]]
    floating = _floating(positives)
    holes = _holes(prims)
    contained = _contained(positives)
    outside, poking, useless = _holes_inside(prims)
    geometry = floating + holes + contained + outside
    warnings: list[str] = []
    for e in geometry:
        warnings.append(e if strict else "（提示）" + e)
    warnings.extend(poking)
    detail: dict = {"floating": floating, "holes": holes, "contained": contained,
                    "outside": outside + useless, "useless": useless}
    if known:
        untraced = _untraced(prims, _candidates(known))
        if untraced:
            shown = "；".join(untraced[:6]) + (f" 等 {len(untraced)} 个实体" if len(untraced) > 6 else "")
            warnings.append("以下数值在图面读到的标注中找不到出处（可能是本机 OCR 漏读，也可能是模型臆造，"
                            "请对照图纸核对）：" + shown)
        detail["untraced"] = untraced
    if known:
        claimed = _claimed(prims, sorted({v for v in _numbers(known) if v > 0}))
        if claimed:
            shown = "；".join(claimed[:6]) + (f" 等 {len(claimed)} 个实体" if len(claimed) > 6 else "")
            warnings.append("以下实体在来源里引用的标注值，本机 OCR 在图上没有读到（可能是 OCR 漏读，"
                            "也可能是模型编造，请对照图纸核对）：" + shown)
        detail["claimed"] = claimed
    estimated = _estimates(prims)
    if estimated:
        warnings.append("以下实体的尺寸是模型自己标注的估算值，未在图上直接标出："
                        + "；".join(estimated[:6]) + (f" 等 {len(estimated)} 个" if len(estimated) > 6 else ""))
        detail["estimated"] = estimated
    return {
        "errors": (geometry if strict else []) + useless,
        "warnings": warnings,
        "detail": detail,
        "strict": bool(strict),
    }
