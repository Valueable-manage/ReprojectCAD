"""Preprocessing stage: turn a parsed sheet into a small, clean description.

Six deterministic steps. This module itself never calls a model: the printed values it
works with are read before it runs (a local OCR, and optionally a vision model - see
core/prep_vision.py) and handed to it as a text layer. Every value is then tied to a
measured distance, so a misread number cannot become a size:

  1. sheet segmentation   - frame, title block, parts list, notes, detail views, views
  2. contour extraction   - closed outlines made of straight lines and fitted arcs
  3. dimension anchoring  - every printed number tied to the two points it spans
  4. consistency check    - the scale from the dimensions, and what disagrees with it
  5. denoising            - table headers, signatures and dates are dropped
  6. input assembly       - one cropped picture per view plus a compact JSON description

The result is cached as prep.json next to drawing.json.
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path

from . import prep_geom as G
from . import prep_orient as O
from . import line_rescue
from . import prep_sheet as S

VERSION = 4
MAX_INNER = 8
MAX_UNREAD = 4
MAX_IMAGES = 5
CROP_MAX_EDGE = 1568
CROP_MIN_EDGE = 1000


# How a view's (u, v) pair maps onto the object axes, and whether v is centred on the depth
# of the part (plan views) or starts at its bottom. The frame is final: the model must not
# move a single coordinate, which is where it used to mangle the outlines.
VIEW_FRAMES = {
    "front": ("X = u，Z = v（u = 0 是最大外轮廓的左右中线，v = 0 是底边）", False),
    "top": ("X = u，Y = v（u = 0 是最大外轮廓的左右中线，v = 0 是前后中线）", True),
    "bottom": ("X = u，Y = -v（u = 0 是最大外轮廓的左右中线，v = 0 是前后中线）", True),
    "side": ("Y = u，Z = v（u = 0 是最大外轮廓的左右中线，v = 0 是底边）", False),
    "side_left": ("Y = -u，Z = v（u = 0 是最大外轮廓的左右中线，v = 0 是底边）", False),
    "aux": ("辅助视图，方向请对照裁图确认；默认 X = u，Z = v（u = 0 是最大外轮廓的左右中线，v = 0 是底边）", False),
    "section": ("剖面或立面：v 是高度 Z（v = 0 是底边）；u 沿剖切方向，是 X 还是 Y 要看俯视图上同名剖切符号的位置，"
                "对照裁图确认", False),
    "detail": ("零件自身坐标（u 向右、v 向上，u = 0 是最大外轮廓的左右中线，v = 0 是底边）；"
               "安装位置从主视图/俯视图读", False),
}


# ------------------------------------------------------------------ helpers
def _pt(p, origin, k):
    return [round((p[0] - origin[0]) * k, 1), round((p[1] - origin[1]) * k, 1)]


def _convert_contour(c, origin, k, cid):
    edges = []
    for e in c["edges"]:
        if e["type"] == "line":
            edges.append({"type": "line", "a": _pt(e["a"], origin, k), "b": _pt(e["b"], origin, k)})
        elif e["type"] == "arc":
            edges.append({"type": "arc", "c": _pt(e["c"], origin, k), "r": round(e["r"] * k, 1),
                          "a0": round(e["a0"], 1), "sweep": round(e["sweep"], 1),
                          "residual": e["residual"]})
        else:
            edges.append({"type": "poly", "pts": [_pt(p, origin, k) for p in e["pts"]]})
    out = {
        "id": cid, "kind": c["kind"], "depth": c["depth"],
        "size_mm": [round((c["bbox"][2] - c["bbox"][0]) * k, 1), round((c["bbox"][3] - c["bbox"][1]) * k, 1)],
        "edges": edges,
        "verts": _polygon(c, origin, k),
    }
    if c["kind"] == "inner":
        # shares part of the outline: a piece of the surface, not an opening
        out["face"] = bool(c.get("face"))
    return out


def _polygon(c: dict, origin, k, step_deg: float = 10.0) -> list[list[float]]:
    """The outline as a plain polygon: arcs are sampled every *step_deg*.

    The model has to hand an EXTRUSION a vertex list, and letting it sample the
    arcs itself is where it invents a wrong radius. Doing it here keeps the
    round shape exact.
    """
    pts: list = []
    for e in c["edges"]:
        if e["type"] == "line":
            pts.append(e["a"])
        elif e["type"] == "arc":
            cx, cy = e["c"]
            n = max(2, int(math.ceil(abs(e["sweep"]) / step_deg)))
            for i in range(n):
                ang = math.radians(e["a0"] + e["sweep"] * i / n)
                pts.append((cx + e["r"] * math.cos(ang), cy + e["r"] * math.sin(ang)))
        else:
            pts.extend(e["pts"][:-1])
    out: list[list[float]] = []
    for q in pts:
        m = _pt(q, origin, k)
        if not out or abs(m[0] - out[-1][0]) > 0.05 or abs(m[1] - out[-1][1]) > 0.05:
            out.append(m)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < 0.05 and abs(out[0][1] - out[-1][1]) < 0.05:
        out.pop()
    return out


def _is_circle(c) -> bool:
    return len(c["edges"]) == 1 and c["edges"][0]["type"] == "arc" \
        and abs(abs(c["edges"][0]["sweep"]) - 360.0) < 1.0


def _pick_inner(inner: list[dict]) -> list[dict]:
    """Keep the largest outlines and every circle: a small hole matters more than
    a large sliver between two hidden lines."""
    circles = [c for c in inner if _is_circle(c)]
    rest = [c for c in inner if not _is_circle(c)][:MAX_INNER]
    return rest + circles[:8]


def _convert_dims(dims, origin, k):
    out = []
    for d in dims:
        span = round(d["measured_pt"] * k, 2)
        ok = d["value"] > 0 and abs(span - d["value"]) / d["value"] <= 0.02
        out.append({"text": d["raw"], "value": d["value"], "axis": d["axis"],
                    "span_mm": span, "ok": ok, "source": d.get("source", "ocr"),
                    "from": _pt(d["from"], origin, k), "to": _pt(d["to"], origin, k)})
    return out


def _convert_round(rounds, origin, k):
    return [{"text": r["raw"], "kind": r["kind"], "value": r["value"], "count": r["count"],
             "radius_mm": round(r["radius_pt"] * k, 2), "source": r.get("source", "ocr"),
             "centres": [_pt(c, origin, k) for c in r["centres"]]} for r in rounds]


def _touch_segments(contours: dict) -> list[tuple]:
    """Every contour edge as straight pieces, to test whether a point lies on the part."""
    segs: list[tuple] = []
    for c in list(contours.get("outer") or []) + list(contours.get("inner") or []):
        for e in c["edges"]:
            if e["type"] == "line":
                segs.append((tuple(e["a"]), tuple(e["b"])))
            elif e["type"] == "arc":
                cx, cy = e["c"]
                n = max(6, int(abs(e["sweep"]) / 5) + 1)
                pts = [(cx + e["r"] * math.cos(math.radians(e["a0"] + e["sweep"] * i / n)),
                        cy + e["r"] * math.sin(math.radians(e["a0"] + e["sweep"] * i / n)))
                       for i in range(n + 1)]
                segs += [(pts[i], pts[i + 1]) for i in range(n)]
            else:
                pts = [tuple(q) for q in e["pts"]]
                segs += [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    return segs


def _keep_unread(unread, dims, contours, origin, k):
    """Dimension lines whose number the OCR missed, kept only when both ends
    really land on the part and the distance is not already covered by a
    dimension that was read."""
    segs = _touch_segments(contours)
    known = [d["measured_pt"] for d in dims if d["measured_pt"] > 0]
    out = []
    for u in unread:
        if not all(any(G.point_seg_dist(pt, a, b) <= 1.0 for a, b in segs)
                   for pt in (u["from"], u["to"])):
            continue
        if any(abs(u["measured_pt"] - m) / m < 0.01 for m in known):
            continue
        if any(abs(u["measured_pt"] - o["measured_pt"]) / o["measured_pt"] < 0.01 for o in out):
            continue
        out.append(u)
    return [{"axis": u["axis"], "span_mm": round(u["measured_pt"] * k, 1),
             "from": _pt(u["from"], origin, k), "to": _pt(u["to"], origin, k),
             "unverified": True} for u in out[:MAX_UNREAD]]


def _outer_box(outer: list[dict], fallback) -> list[float]:
    """The extent of everything the outer contours of a view enclose.

    A view can end up with more than one outer contour - a band and a lug hanging off it,
    when the lines between them do not close into one ring. Taking the largest one alone
    puts the origin in the wrong place and leaves the others outside the part.
    """
    if not outer:
        return fallback
    return [min(c["bbox"][0] for c in outer), min(c["bbox"][1] for c in outer),
            max(c["bbox"][2] for c in outer), max(c["bbox"][3] for c in outer)]


def _tiles_outer(contours: dict) -> bool:
    """True when the inner contours divide the whole outline instead of cutting into it.

    The faces directly inside the outline add up to its area exactly when the lines
    inside the view are joined to the outline (fold lines, panels, creases). Cutting
    all of them would leave nothing at all, so the model has to be told.
    """
    outer = contours.get("outer") or []
    inner = contours.get("inner") or []
    if not outer or not inner:
        return False
    base = sum(c["area"] for c in outer)
    top = sum(c["area"] for c in inner if c.get("depth") == 1)
    return base > 0 and 0.97 <= top / base <= 1.03


def _view_box(v: dict) -> list[float]:
    return _outer_box((v.get("_contours") or {}).get("outer") or [], v["solid_bbox"])


# a projection of the front view shares one size with it; beyond this they are not the same part
PROJECTION_TOL = 0.03


def _demote_unprojected(views: list[dict]) -> None:
    """A view beside the front view is only its projection when one size matches.

    A side view has the height of the front view, a top or bottom view its width. A view
    that has neither is another picture altogether - of the same item from somewhere else,
    or of a different part drawn next to it. Calling it a projection hands the model a
    frame that maps its coordinates onto the body, and it drills the body's holes along
    an axis the drawing never meant.
    """
    front = next((v for v in views if v["role"] == "front"), None)
    if front is None:
        return
    fb = _view_box(front)
    fw, fh = fb[2] - fb[0], fb[3] - fb[1]
    for v in views:
        if v["role"] not in ("top", "bottom", "side", "side_left"):
            continue
        b = _view_box(v)
        w, h = b[2] - b[0], b[3] - b[1]
        if v["role"] in ("side", "side_left"):
            what, mine, theirs = "高度", h, fh
        else:
            what, mine, theirs = "宽度", w, fw
        if theirs > 0 and abs(mine - theirs) <= PROJECTION_TOL * theirs:
            continue
        v["role"], v["label"] = "aux", "辅助视图"
        v["role_reason"] = (
            f"与主视图的{what}对不上（相差 {abs(mine - theirs) / theirs * 100:.1f}%），不是主视图的投影："
            "它是另一个视图或另一个零件的图，坐标不能映射到零件上")


def _view_record(v, contours, dims, unread, rounds, k, scale_note):
    outer = contours.get("outer") or []
    bb = _outer_box(outer, v["solid_bbox"])
    size = [round((bb[2] - bb[0]) * k, 1), round((bb[3] - bb[1]) * k, 1)]
    # final frame: u = 0 on the centre line of the part, v = 0 at its bottom
    # (plan views: on the middle of its depth)
    mapping, centred_v = VIEW_FRAMES.get(v["role"], VIEW_FRAMES["front"])
    origin = ((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0 if centred_v else bb[1])
    if v.get("_origin"):
        origin, mapping = v["_origin"], v["_mapping"]
    note = "坐标已是最终坐标，不要再平移：" + mapping
    if v.get("role_reason"):
        note = (v["role_reason"] + "。这张图只用来对照确认：不得用它的坐标去切主视图的实体，"
                "也不得用它的尺寸决定零件外形；它的 (u, v) 不映射到零件坐标上")
    items = []
    for i, c in enumerate(outer[:4]):
        c = dict(c, kind="outer")
        items.append(_convert_contour(c, origin, k, f"{v['role']}-C{i + 1}"))
    for i, c in enumerate(_pick_inner(contours.get("inner") or [])):
        c = dict(c, kind="inner")
        items.append(_convert_contour(c, origin, k, f"{v['role']}-H{i + 1}"))
    arcs = []
    for c in items:
        for e in c["edges"]:
            if e["type"] == "arc" and e["r"] >= 5.0:
                arcs.append({"contour": c["id"], "r": e["r"], "centre": e["c"],
                             "a0": e["a0"], "sweep": e["sweep"]})
    arcs.sort(key=lambda a: -a["r"])
    return {
        "role": v["role"], "label": v["label"],
        "role_reason": v.get("role_reason", ""),
        "inner_tiles_outer": bool(v.get("_tiles")),
        "bbox_paper": [round(x, 3) for x in v["bbox"]],
        "origin_paper": [round(origin[0], 3), round(origin[1], 3)],
        "origin_note": note,
        "size_mm": size,
        "scale": scale_note,
        "contours": items,
        "arcs": arcs[:8],
        "dims": _convert_dims(dims, origin, k),
        "unread_dims": _keep_unread(unread, dims, contours, origin, k),
        "round_dims": _convert_round(rounds, origin, k),
        "hidden_lines": contours.get("hidden_lines", 0),
        "centre_lines": contours.get("centre_lines", 0),
        "degraded": bool(contours.get("degraded")),
        "degraded_reason": contours.get("reason", ""),
        "texts": [t["text"] for t in v.get("texts", []) if t["kind"] == "text"][:12],
    }


# ------------------------------------------------------------------ main entry
def _span_key(rec: dict) -> tuple:
    """The two points a dimension spans, rounded: the identity of a dimension line."""
    return (round(rec["from"][0], 1), round(rec["from"][1], 1),
            round(rec["to"][0], 1), round(rec["to"][1], 1))


def _declared_scale(drawing: dict) -> float | None:
    """mm of part per mm of paper printed in the title block, when there is one."""
    pdf = drawing.get("pdf") or {}
    # an undetected PDF scale is stored as 1.0: that is a default, not something printed on the sheet
    for source in (pdf.get("scale") if pdf.get("scale_detected") else None,
                   (drawing.get("title") or {}).get("scale")):
        if isinstance(source, (int, float)) and source > 0:
            return float(source)
        if isinstance(source, str) and source:
            m = re.search(r"(\d+(?:\.\d+)?)\s*[:：/]\s*(\d+(?:\.\d+)?)", source)
            if m and float(m.group(1)) > 0:
                return float(m.group(2)) / float(m.group(1))
    return None


_THICK_WORD = re.compile(r"(?:板厚|壁厚|厚度|厚|thickness|thk)\s*[=:：]?\s*(\d+(?:\.\d+)?)\s*(?:mm)?", re.I)
_THICK_T = re.compile(r"(?<![A-Za-z])t\s*[=:：]\s*(\d+(?:\.\d+)?)\s*(?:mm)?", re.I)


def _thickness_hint(notes, parts) -> dict | None:
    """A thickness printed on the sheet in words (a note or a parts-table row).

    Only then may a single-view sheet be modelled without asking the user: the
    number is on the drawing and can be quoted as evidence.
    """
    hay = [str(n) for n in (notes or [])]
    for row in (parts or []):
        if isinstance(row, dict):
            hay += [str(v) for v in row.values() if v not in (None, "")]
    for text in hay:
        for rx in (_THICK_WORD, _THICK_T):
            m = rx.search(text)
            if not m:
                continue
            try:
                value = float(m.group(1))
            except ValueError:
                continue
            if 0 < value <= 100000:
                return {"axis": "Y", "value": value, "source": text.strip()[:60]}
    return None


def _with_vision(local: list[dict], extra: list[dict]) -> list[dict]:
    """Local readings first; a vision reading joins only when the OCR missed that value."""
    seen: set = set()
    out = list(local)
    for t in local:
        parsed = S.parse_dim(str(t.get("text") or ""))
        if parsed:
            seen.add((parsed[0], parsed[1]))
    for t in extra:
        parsed = S.parse_dim(str(t.get("text") or ""))
        if parsed and (parsed[0], parsed[1]) in seen:
            continue
        if parsed:
            seen.add((parsed[0], parsed[1]))
        out.append(t)
    return out


def run(drawing: dict, ocr: dict, straighten: bool = True, vision: dict | None = None,
        *, labelled_views: tuple[str, ...] = ()) -> dict:
    """Run the six steps on one parsed sheet and return the prep.json content.

    Step 0 turns a sheet that is not upright (a landscape drawing saved sideways,
    a scan that is a degree or two off) before anything is measured on it.

    *ocr* is the local text layer and it alone drives the segmentation: regions, views,
    detail views, title block, notes. *vision* is what a vision model read off the
    rendered page; its boxes are only approximate, so it may never create a region or
    cut a view - it only adds printed values (dimension numbers, diameters, radii) the
    local OCR missed, and each of them still has to match a measured distance.
    """
    orientation = {"applied": False, "angle": 0.0, "reason": "已关闭自动摆正"}
    drawing = {**drawing, "entities": line_rescue.rescue(drawing.get("entities") or [])}
    if straighten and drawing.get("entities"):
        orientation = O.detect(drawing, ocr)
        if orientation["applied"]:
            base = drawing
            drawing, ocr = O.apply(base, ocr, orientation["angle"])
            if vision:
                _, vision = O.apply(base, vision, orientation["angle"])
    seg = S.segment(drawing, ocr)
    texts, regions = seg["texts"], seg["regions"]
    views = seg["views"]
    page_h = float(drawing["bbox"][3])
    vtexts = S.text_boxes(vision, page_h) if vision else []
    for t in vtexts:
        t["used"] = True          # a vision reading never feeds the region detection
    for d in seg["details"]:
        d["_round_texts"] = _with_vision(d["texts"], [t for t in vtexts
                                                      if S._inside(t["box"], d["bbox"], 8.0)])
    for v in views:
        part, annot = S.split_annotation(v["entities"])
        cs = S.build_contours(part)
        if cs["degraded"] and annot:
            # this view does not follow the 1:2 line weights after all: keep every line
            part, annot, cs = v["entities"], [], S.build_contours(v["entities"])
        v["_part"], v["_annot"], v["_contours"] = part, annot, cs
        v["_tiles"] = _tiles_outer(cs)
        v["_cands"] = S.dim_candidates(v["entities"], v["solid_bbox"], annot, v["texts"])
        v["_round_texts"] = _with_vision(v["texts"], [t for t in vtexts
                                                      if S._inside(t["box"], v["bbox"], 6.0)])
    # a couple of stray lines from the title block are not a view
    tiny = [v for v in views if not v["_contours"]["outer"] and len(v["entities"]) < 20]
    views = [v for v in views if v not in tiny]
    titled = S.titled_views([v["solid_bbox"] for v in views], [(t["text"], t["box"]) for t in texts])
    if titled:
        for i, v in enumerate(views):
            role, title, _ = titled.get(i, ("aux", "", None))
            v["role"] = role
            v["label"] = "辅助视图" if role == "aux" else f"俯视图（{title}）" if role == "top" else f"剖面 {title}"
    # a view next to the front view that shares no size with it is not its projection
    _demote_unprojected(views)
    # printed numbers against measured distances: this is what pins a value read
    # from a picture to the two points it really spans, without trusting the box
    # the reading came with
    # the vision model is the reader of the printed values; the local OCR fills what it missed
    # a box read off a picture is good to a centimetre or two, not to the millimetre the
    # OCR gives: 20 mm of reach keeps every real dimension and drops the page furniture
    readings = [{"text": t["text"], "box": t["box"], "source": t.get("source", "ocr"),
                 "radius": 20.0 if t.get("source") == "vision" else 12.0}
                for t in list(vtexts) + list(texts) if t["kind"] in ("dim", "number")]
    cross = S.cross_check(readings, [v["_cands"] for v in views],
                          hint=_declared_scale(drawing))
    for v in views:
        v["_dims"], v["_unread"] = S.extract_dims(v["entities"], v["texts"], v["solid_bbox"], v["_annot"],
                                                  v["_cands"], k=cross["k"] if cross["located"] >= 3 else None)
    for d in cross["dims"]:
        v = views[d["view"]]
        v["_dims"] = [x for x in v["_dims"] if _span_key(x) != _span_key(d)] + [d]
    for v in views:
        taken = {_span_key(d) for d in v["_dims"]}
        v["_unread"] = [u for u in v["_unread"] if _span_key(u) not in taken]
    scale = S.calibrate([d for v in views for d in v["_dims"]], near=cross["k"] if cross["located"] >= 3 else None)
    k = scale["k"] or 1.0
    good, bad = S.check_dims([d for v in views for d in v["_dims"]], scale["k"])
    scale_note = (f"1 mm 图纸 = {k:.4f} mm 实物（{scale['source']}，{scale['samples']} 个标注，"
                  f"中位偏差 {scale['spread'] * 100:.2f}%，{scale['outliers']} 个对不上）")

    view_records = []
    for v in views:
        rounds = S.attach_round_dims(v["_round_texts"], v["_contours"], scale["k"])
        for r in rounds:
            good.append(f"标注 {r['raw']} = 图上圆/弧半径 {r['radius_pt'] * k:.2f}（{len(r['centres'])} 处）")
        view_records.append(_view_record(v, v["_contours"], v["_dims"], v["_unread"],
                                           rounds, k, scale_note))

    detail_records = []
    for d in seg["details"]:
        cs = S.build_contours(d["entities"])
        dims, unread = S.extract_dims(d["entities"], d["texts"], d["bbox"])
        sc = S.calibrate(dims)
        kd = sc["k"] or d["declared_scale"] or k
        note = (f"1 mm 图纸 = {kd:.4f} mm 实物（" +
                (f"标注标定，{sc['samples']} 个标注）" if sc["k"] else
                 f"按标题比例 1:{d['declared_scale']:g}，图上没有可用的标注）"
                 if sc["k"] or d["declared_scale"] else "比例未知"))
        dv = {"role": "detail", "label": d["label"], "solid_bbox": d["bbox"], "bbox": d["bbox"],
              "texts": d["texts"], "_tiles": _tiles_outer(cs)}
        rounds = S.attach_round_dims(d["_round_texts"], cs, sc["k"])
        rec = _view_record(dv, cs, dims, unread, rounds, kd, note)
        rec["declared_scale"] = d["declared_scale"]
        detail_records.append(rec)

    parts_region = next((r["bbox"] for r in regions if r["role"] == "parts_list"), None)
    title = S.parse_title(texts, regions, (drawing.get("title") or {}).get("name", ""))
    notes = S.parse_notes(texts, regions)
    kept_texts = sum(len(v["texts"]) for v in views) + sum(len(d["texts"]) for d in seg["details"])
    for raw in cross["unmatched"]:
        bad.append(f"标注「{raw}」在图上找不到对应的尺寸线：可能是直径或半径，"
                   f"也可能标在视图之外，请对照裁图确认")
    # one view alone cannot show how thick the part is, and nothing on the sheet
    # says so either: the model must not invent it
    parts = S.parse_parts(texts, parts_region) if parts_region else []
    depth_views = [v for v in views if v["role"] in ("top", "bottom", "side", "side_left", "section")]
    thickness = None
    thick_hint = None
    labelled_depth = "front" in labelled_views and any(role in labelled_views for role in ("top", "side"))
    if views and not depth_views and not labelled_depth:
        thick_hint = _thickness_hint(notes, parts)
        if thick_hint is None:
            thickness = {"axis": "Y", "view": views[0]["label"],
                         "reason": "图上只有主视图，没有任何视图或标注给出厚度方向的尺寸"}
    return {
        "version": VERSION,
        "thickness_required": thickness,
        "thickness_hint": thick_hint,
        "cross_check": {"k": cross["k"], "agreed": cross["agreed"],
                        "located": cross["located"],
                        "unmatched": cross["unmatched"],
                        "ignored": cross.get("ignored") or [],
                        "spare_lines": len(cross["spare"])},
        "straighten": orientation,
        "page_mm": [round(x, 3) for x in seg["page"]],
        "scale": scale,
        "regions": regions,
        "views": view_records,
        "details": detail_records,
        "parts_list": parts,
        "title": title,
        "notes": notes,
        "consistent": good,
        "conflicts": bad,
        "stats": {
            "entities_in": len(drawing["entities"]),
            "entities_used": sum(len(v["entities"]) for v in views),
            "texts_in": len(texts),
            "texts_vision": len(vtexts),
            "texts_kept": kept_texts,
            "dropped": seg["dropped"],
            "tiny_views": sum(len(v["entities"]) for v in tiny),
            "annotation_lines": sum(len(v["_annot"]) for v in views),
            "part_lines": sum(len(v["_part"]) for v in views),
        },
    }


def build(drawing: dict, ocr: dict, preview: Path | None, out_dir: Path,
          straighten: bool = True, vision: dict | None = None, *, labelled_views: tuple[str, ...] = ()) -> dict:
    """Run the stage, cache prep.json and write one cropped picture per view."""
    data = run(drawing, ocr, straighten=straighten, vision=vision, labelled_views=labelled_views)
    data["crops"] = []
    if preview is not None and preview.is_file():
        data["crops"] = crop_views(data, preview, out_dir)
    (out_dir / "prep.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    return data


def load(folder: Path) -> dict | None:
    path = folder / "prep.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ cropping
def _payload(img) -> dict:
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=6)
    data, media = buf.getvalue(), "image/png"
    if len(data) > 4 * 1024 * 1024:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        data, media = buf.getvalue(), "image/jpeg"
    return {"media_type": media, "data": base64.b64encode(data).decode("ascii")}


def crop_views(prep: dict, preview: Path, out_dir: Path) -> list[dict]:
    """One picture per view, cut out of the rendered sheet at its own scale."""
    try:
        from PIL import Image
    except (ImportError, OSError):
        return []
    try:
        img = Image.open(preview).convert("RGB")
    except Exception:
        return []
    # the sheet was turned before it was measured: the picture has to turn with it,
    # or the model would see a view that no longer matches its coordinates
    turn = float((prep.get("straighten") or {}).get("angle") or 0.0)
    if abs(turn) > 1e-6:
        img = img.rotate(turn, expand=True, fillcolor=(255, 255, 255))
    pw, ph = img.size
    page_w, page_h = prep["page_mm"]
    sx, sy = pw / page_w, ph / page_h
    order = {"front": 0, "top": 1, "section": 2, "side": 2, "side_left": 3, "bottom": 4, "aux": 5, "detail": 6}
    items = list(prep["views"]) + list(prep["details"])
    items.sort(key=lambda v: order.get(v["role"], 9))
    out: list[dict] = []
    for v in items[:MAX_IMAGES]:
        b = v["bbox_paper"]
        m = 4.0
        x0 = max(0, int((b[0] - m) * sx))
        x1 = min(pw, int((b[2] + m) * sx))
        y0 = max(0, int((page_h - (b[3] + m)) * sy))
        y1 = min(ph, int((page_h - (b[1] - m)) * sy))
        if x1 - x0 < 24 or y1 - y0 < 24:
            continue
        crop = img.crop((x0, y0, x1, y1))
        w, h = crop.size
        long_edge = max(w, h)
        target = min(CROP_MAX_EDGE, max(CROP_MIN_EDGE, long_edge))
        if abs(target / long_edge - 1.0) > 0.02:
            f = target / long_edge
            crop = crop.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
        name = f"prep_{v['role']}_{len(out) + 1}.png"
        try:
            crop.save(out_dir / name, "PNG", compress_level=6)
        except OSError:
            pass
        payload = _payload(crop)
        payload["label"] = v["label"]
        payload["role"] = v["role"]
        payload["file"] = name
        payload["size_px"] = list(crop.size)
        out.append(payload)
    return out


# ------------------------------------------------------------------ model input
def context(prep: dict) -> dict:
    """The compact description handed to the model instead of the raw entities."""
    def slim(v):
        return {
            "role": v["role"], "label": v["label"], "size_mm": v["size_mm"],
            "role_reason": v.get("role_reason", ""),
            "inner_tiles_outer": v.get("inner_tiles_outer", False),
            "origin_note": v["origin_note"], "scale": v["scale"],
            "contours": v["contours"], "arcs": v["arcs"],
            "dims": v["dims"], "unread_dims": v["unread_dims"], "round_dims": v["round_dims"],
            "notes_on_view": v.get("texts", []),
        }

    out = {
        "units": "mm",
        "how_to_read": (
            "这是对图纸做确定性预处理后的结果：轮廓已重建为闭合的直线与圆弧，"
            "每个标注都已归位到它所量的两个点，坐标一律换算成实物毫米。"
            "contours 里 kind=outer 是外轮廓，kind=inner 是外轮廓内部的闭合环；"
            "inner 里 face=true 表示它与外轮廓共边，是外轮廓表面被折线或分格线分出来的一块，"
            "不是开口，不得切成负实体；face=false 才是被完全围住的开口、凹槽或孔。"
            "inner_tiles_outer=true 表示该视图的内轮廓恰好把外轮廓的整个面分完："
            "把它们全部切掉会把实体切空，只切图上明确是孔或开口的那些。"
            "role_reason 非空表示该视图不是主视图的投影，只用来对照确认："
            "不得用它的坐标去切主视图的实体，也不得用它的尺寸决定零件外形；"
            "dims 里 span_mm 是图上量到的距离，value 是图上印的数值，ok=false 表示两者对不上，"
            "此时以图面为准。value 由图面读数得到（本机 OCR 与视觉模型），span_mm、from、to 由确定性几何给出，"
            "两者已按数值交叉校验过：出现在 dims 里的标注，它的数值与图上量到的距离在 2% 以内。"
            "dims 里 source=vision 表示该数值由视觉模型从图面读出，source=ocr 表示由本机 OCR 读出。"
            "thickness_required 表示图上只有主视图、没有任何厚度方向的尺寸：此时厚度只能来自用户给出的 thickness，"
            "不得从图上推定；thickness_hint 是图面文字里写明的厚度，可以直接引用。"
            "unread_dims 是图上有尺寸线但没有读到数字的位置（unverified=true），"
            "span_mm 是量到的距离，请对照裁图确认后再用。"
            "round_dims 是直径/半径标注，centres 是它指的圆心；arcs 是轮廓里的圆弧。"
            "没有出现在这里的东西，图上就没有依据。"),
        "title": prep["title"],
        "parts_list": prep["parts_list"],
        "notes": prep["notes"],
        "views": [slim(v) for v in prep["views"]],
        "details": [slim(d) for d in prep["details"]],
        "consistent": prep["consistent"],
        "conflicts": prep["conflicts"],
    }
    if prep["scale"]["k"] is None:
        out["scale_warning"] = "图上没能标定出比例，坐标仍是纸面毫米，不能当作实物尺寸。"
    if prep.get("thickness_required"):
        out["thickness_required"] = prep["thickness_required"]
    if prep.get("thickness_hint"):
        out["thickness_hint"] = prep["thickness_hint"]
    if prep.get("cross_check"):
        out["cross_check"] = prep["cross_check"]
    return out
