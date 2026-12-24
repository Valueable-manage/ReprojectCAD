"""Drawings nobody has tuned the program for: random items, drawn as orthographic views by the CAD kernel.

Every item is put together from plain solids with random sizes and names without a meaning ("件A"), so a rule that
only works for one known drawing, one kind of equipment or one word cannot help here. The answers of the AI are
simulated from the true model with the faults a small model has: it reads the ruler roughly, overlooks parts and
sometimes points at the wrong place.
"""
from __future__ import annotations

import math
import random

NAMES = [f"件{c}" for c in "ABCDEFGHJKLMNPQRSTUVW"]
AXIS = ("左右", "前后", "上下")


def item(seed):
    """A random item: rows {name, shape, axis, box [[x0, x1], [y0, y1], [z0, z1]], points, copies, cut, host}."""
    r = random.Random(seed)
    size = r.choice([1, 1, 2, 4, 10]) * r.uniform(60, 130)              # from a small bracket to a skid of metres
    q = lambda v: max(1.0, round(v))
    rows = []

    def add(shape, box, axis=None, **more):
        rows.append({"name": NAMES[len(rows)], "shape": shape, "axis": axis, "box": [[float(a), float(b)] for a, b in box],
                     "copies": [(0.0, 0.0, 0.0)], "cut": False, "host": "", "points": None, "bore": None, **more})
        return rows[-1]

    long, deep, thick = q(size * r.uniform(2, 3.2)), q(size * r.uniform(1.1, 1.9)), q(size * r.uniform(0.12, 0.3))
    form = r.choice(["plate", "plate", "round", "profile"])
    if form == "round":
        d = min(long, deep)
        base = add("实心圆柱", [[-d / 2, d / 2], [-d / 2, d / 2], [0, thick]], 2)
        half = (0.33 * d, 0.33 * d)
    elif form == "profile":
        t = q(thick * 0.6)
        base = add("异形", [[-long / 2, long / 2], [-deep / 2, deep / 2], [0, 3 * thick]])
        # a channel, open towards the top, seen from the side
        base["points"] = ("YZ", [[-deep / 2, 0], [deep / 2, 0], [deep / 2, 3 * thick], [deep / 2 - t, 3 * thick], [deep / 2 - t, t],
                                 [-deep / 2 + t, t], [-deep / 2 + t, 3 * thick], [-deep / 2, 3 * thick]])
        half = (0.42 * long, 0.5 * deep - t - 1)
        thick = t
    else:
        base = add("长方体", [[-long / 2, long / 2], [-deep / 2, deep / 2], [0, thick]])
        half = (0.45 * long, 0.42 * deep)

    # what stands on it: side by side along X, one or two storeys high
    n = r.choice([1, 2, 2, 3])
    wide = 2 * half[0] / n
    for i in range(n):
        x = -half[0] + (i + 0.5) * wide
        level = thick
        for storey in range(r.choice([1, 1, 2])):
            kind = r.choice(["box", "cylinder", "lying", "wedge", "tube", "angle"])
            w, dp, h = q(wide * r.uniform(0.45, 0.85)), q(2 * half[1] * r.uniform(0.4, 0.9)), q(size * r.uniform(0.35, 1.1))
            y = r.choice([0, 0, r.uniform(-1, 1) * (half[1] - dp / 2)])
            y = round(y)
            x_ = round(x)
            box = [[x_ - w / 2, x_ + w / 2], [y - dp / 2, y + dp / 2], [level, level + h]]
            if kind == "box":
                add("长方体", box)
            elif kind in ("cylinder", "tube"):
                d = q(min(w, dp))
                p = add("实心圆柱" if kind == "cylinder" else "空心圆筒", [[x_ - d / 2, x_ + d / 2], [y - d / 2, y + d / 2], [level, level + h]], 2)
                if kind == "tube":
                    p["bore"] = q(d * r.uniform(0.5, 0.8))
            elif kind == "lying":
                a = r.choice([0, 1])
                d = q(min(h, dp if a == 0 else w))
                box = [[x_ - w / 2, x_ + w / 2], [y - dp / 2, y + dp / 2], [level, level + d]]
                box[1 - a] = [(y if a == 0 else x_) - d / 2, (y if a == 0 else x_) + d / 2]
                add("实心圆柱", box, a)
                break                                                     # nothing stands on a round back
            elif kind == "wedge":
                (x0, x1), _, (z0, z1) = box
                p = add("异形", box)
                p["points"] = ("XZ", [[x0, z0], [x1, z0], [x1, z0 + q(0.3 * h)], [x0 + q(0.3 * w), z1], [x0, z1]])
                break
            else:
                (x0, x1), _, (z0, z1) = box
                t = q(0.2 * min(w, h))
                p = add("异形", box)
                p["points"] = ("XZ", [[x0, z0], [x1, z0], [x1, z0 + t], [x0 + t, z0 + t], [x0 + t, z1], [x0, z1]])
                break
            level += h
    # equal holes in the base, or equal studs under it
    if form != "round" and r.random() < 0.75:
        d = q(min(long, deep) * r.uniform(0.05, 0.08))
        ex, ey = q(0.05 * long), q(0.07 * deep)
        nx = r.choice([2, 2, 3, 4])
        x0, y0 = -long / 2 + ex, -deep / 2 + ey
        step = [(long - 2 * ex) / (nx - 1), deep - 2 * ey]
        copies = [(i * step[0], j * step[1], 0.0) for i in range(nx) for j in range(2)]
        if form == "plate" and r.random() < 0.6:
            add("实心圆柱", [[x0 - d / 2, x0 + d / 2], [y0 - d / 2, y0 + d / 2], [-1, thick + 1]], 2, cut=True, host=base["name"], copies=copies)
        else:
            tall = q(size * r.uniform(0.3, 0.6))
            square = r.random() < 0.5
            add("长方体" if square else "实心圆柱", [[x0 - d / 2, x0 + d / 2], [y0 - d / 2, y0 + d / 2], [-tall, 0]], None if square else 2, copies=copies)
    return rows


def solids(rows):
    """CadQuery solids {name: [one per copy]}, holes already cut, positions as in the rows."""
    import cadquery as cq
    out = {}

    def shape(p, off):
        (x0, x1), (y0, y1), (z0, z1) = [[v + o for v in e] for e, o in zip(p["box"], off)]
        if p["points"]:
            plane, pts = p["points"]
            if plane == "XZ":
                return cq.Workplane("XZ", origin=(off[0], y1, off[2])).polyline(pts).close().extrude(y1 - y0)
            return cq.Workplane("YZ", origin=(x0, off[1], off[2])).polyline(pts).close().extrude(x1 - x0)
        if p["axis"] is None:
            return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))
        lo, hi = [(x0, x1), (y0, y1), (z0, z1)][p["axis"]]
        d = [(y1 - y0), (x1 - x0), (x1 - x0)][p["axis"]]
        mid = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
        mid[p["axis"]] = lo
        ring = cq.Workplane(cq.Plane(origin=tuple(mid), normal=[(1, 0, 0), (0, 1, 0), (0, 0, 1)][p["axis"]])).circle(d / 2)
        return (ring.circle(p["bore"] / 2) if p["bore"] else ring).extrude(hi - lo)

    for p in rows:
        if not p["cut"]:
            out[p["name"]] = [shape(p, off) for off in p["copies"]]
    for p in rows:
        if p["cut"]:
            for off in p["copies"]:
                out[p["host"]][0] = out[p["host"]][0].cut(shape(p, off))
    return out


VIEW = {"front": ((0, -1, 0), (1, 0, 0), (0, 2)), "top": ((0, 0, 1), (1, 0, 0), (0, 1)), "side": ((1, 0, 0), (0, 1, 0), (1, 2))}


def projected(bodies, role):
    """Edges of the item seen in one view: [(hidden, [(u, v), ...])]."""
    import cadquery as cq
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    out, (normal, right, _) = [], VIEW[role]
    whole = cq.Compound.makeCompound([s.val() for rows in bodies.values() for s in rows])
    hlr = HLRBRep_Algo()
    hlr.Add(whole.wrapped)
    hlr.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*normal), gp_Dir(*right))))
    hlr.Update()
    hlr.Hide()
    got = HLRBRep_HLRToShape(hlr)
    for hidden, parts in ((False, (got.VCompound(), got.OutLineVCompound())), (True, (got.HCompound(), got.OutLineHCompound()))):
        for c in parts:
            if c is None or c.IsNull():
                continue
            BRepLib.BuildCurves3d_s(c)
            for e in cq.Shape(c).Edges():
                n = 2 if e.geomType() == "LINE" else 48
                pts = [e.positionAt(i / (n - 1)) for i in range(n)]
                out.append((hidden, [(p.x, p.y) for p in pts]))
    return out


def sheet(rows, path, *, first_angle=False, seed=0, tilt=0.0, wide=3000, high=2122):
    """Draw the sheet; returns {"texts", "views": {role: box}, "k", "at": role -> function (u, v) -> pixel}."""
    from PIL import Image, ImageDraw, ImageFont
    r = random.Random(seed)
    bodies = solids(rows)
    lo = [min(p["box"][a][0] + min(o[a] for o in p["copies"]) for p in rows if not p["cut"]) for a in range(3)]
    hi = [max(p["box"][a][1] + max(o[a] for o in p["copies"]) for p in rows if not p["cut"]) for a in range(3)]
    size = [h - l for l, h in zip(lo, hi)]
    k = max((size[0] + size[1]) / (0.62 * wide), (size[1] + size[2]) / (0.60 * high))
    im = Image.new("L", (wide, high), 255)
    d, font = ImageDraw.Draw(im), ImageFont.load_default(26)
    d.rectangle([20, 20, wide - 20, high - 20], outline=0, width=4)
    w, dp, h = (s / k for s in size)
    x, y0 = 0.10 * wide, 0.10 * high
    gap = 0.12 * high
    front = (x, y0) if first_angle else (x, y0 + dp + gap)
    top = (x, y0 + h + gap) if first_angle else (x, y0)
    side = (x + w + 0.10 * wide, front[1])
    corner = {"front": front, "top": top, "side": side}
    # first angle: the view from the left stands on the right, and there the back of the item is on the left
    mirror = first_angle
    at = {}
    for role, (_, _, (a, b)) in VIEW.items():
        cx, cy = corner[role]
        if role == "side" and mirror:
            at[role] = lambda u, v, cx=cx, cy=cy, a=a, b=b: (cx + (hi[a] - u) / k, cy + (hi[b] - v) / k)
        else:
            at[role] = lambda u, v, cx=cx, cy=cy, a=a, b=b: (cx + (u - lo[a]) / k, cy + (hi[b] - v) / k)
    views, texts = {}, []
    for role, (_, _, (a, b)) in VIEW.items():
        for hidden, pts in projected(bodies, role):
            line = [at[role](u, v) for u, v in pts]
            if not hidden:
                d.line(line, fill=0, width=4, joint="curve")
                continue
            run, pen = 0.0, True
            for (x0, y0_), (x1, y1_) in zip(line, line[1:]):
                n = max(1, int(math.dist((x0, y0_), (x1, y1_)) // 2))
                for i in range(n):
                    p, q_ = i / n, (i + 1) / n
                    if run % 28 < 18:
                        d.line([x0 + (x1 - x0) * p, y0_ + (y1_ - y0_) * p, x0 + (x1 - x0) * q_, y0_ + (y1_ - y0_) * q_], fill=0, width=2)
                    run += math.dist((x0, y0_), (x1, y1_)) / n
        cx, cy = corner[role]
        views[role] = [cx, cy, cx + size[a] / k, cy + size[b] / k]

    def dimension(role, axis, p, q_, level):
        """A printed size along one axis of a view, outside of it."""
        (x0, y0_), (x1, y1_) = p, q_
        value = round((abs(x1 - x0) if axis == 0 else abs(y1_ - y0_)) * k)
        text = str(value)
        if axis == 0:
            y = views[role][3] + 34 + 40 * level
            d.line([x0, y, x1, y], fill=0, width=2)
            for x_ in (x0, x1):
                d.line([x_, views[role][3] + 6, x_, y + 8], fill=0, width=2)
            spot = ((x0 + x1) / 2, y - 16)
        else:
            x_ = views[role][0] - 34 - 40 * level
            d.line([x_, y0_, x_, y1_], fill=0, width=2)
            for y in (y0_, y1_):
                d.line([x_ - 8, y, views[role][0] - 6, y], fill=0, width=2)
            spot = (x_ - 30, (y0_ + y1_) / 2)
        box = d.textbbox(spot, text, font=font, anchor="mm")
        d.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=255) if axis else None
        d.text(spot, text, fill=0, font=font, anchor="mm")
        texts.append({"text": text, "box_px": [float(v) for v in box]})

    for role, axis, a in (("front", 0, 0), ("front", 1, 2), ("side", 0, 1)):
        x0, y0_, x1, y1_ = views[role]
        dimension(role, axis, (x0, y0_), (x1, y1_), 2)
    for p in r.sample([p for p in rows if not p["cut"]], min(3, sum(not p["cut"] for p in rows))):
        x0, y1_ = at["front"](p["box"][0][0], p["box"][2][0])
        x1, y0_ = at["front"](p["box"][0][1], p["box"][2][1])
        if x1 - x0 > 60:
            dimension("front", 0, (x0, y0_), (x1, y1_), r.choice([0, 1]))
    if tilt:
        im = im.rotate(tilt, fillcolor=255, resample=Image.BICUBIC)
    im.convert("RGB").save(path)
    return {"texts": texts, "views": views, "k": k, "at": at}


def boxes(page, seed=0, *, first_angle=False, wide=3000, high=2122):
    """What a person would point out as the views: rough boxes in percent, with the direction they are seen from."""
    r = random.Random(seed)
    looks = {"front": "front", "top": "top", "side": "side"}
    front = {"front_at": "right" if first_angle else "left"}
    out = []
    for role, b in page["views"].items():
        grown = [b[0] - 20, b[1] - 20, b[2] + 20, b[3] + 20]
        out.append({"name": role, "looks": looks[role], **(front if role == "side" else {}), "box": [100 * v / (wide, high)[n % 2] + r.gauss(0, 0.3) for n, v in enumerate(grown)]})
    return out


def parts(rows, shift=(0.0, 0.0, 0.0)):
    """The true item the way the AI hands in its parts, in coordinates moved by *shift*."""
    out = []
    for n, p in enumerate(rows):
        box = [[a + d, b + d] for (a, b), d in zip(p["box"], shift)]
        row = {"id": f"P{n + 1}", "name": p["name"], "copies": [list(c) for c in p["copies"][1:]]}
        if p["points"]:
            plane = p["points"][0].lower()
            i, j = ("xyz".index(c) for c in plane)
            a = 3 - i - j
            row.update(shape="plate", plane=plane, points=[[u + shift[i], v + shift[j]] for u, v in p["points"][1]], **{"xyz"[a]: box[a]})
        elif p["axis"] is None:
            row.update(shape="box", **dict(zip("xyz", box)))
        else:
            a = p["axis"]
            row.update(shape="cylinder", d=box[(a + 1) % 3][1] - box[(a + 1) % 3][0], **{"xyz"[m]: box[m] if m == a else sum(box[m]) / 2 for m in range(3)})
            if p["bore"]:
                row["inner"] = p["bore"]
        if p["cut"]:
            row["cut_from"] = [next(f"P{m + 1}" for m, q in enumerate(rows) if q["name"] == p["host"])]
        out.append(row)
    return out
