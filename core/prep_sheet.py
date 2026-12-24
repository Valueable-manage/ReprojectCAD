"""Sheet segmentation, dimension anchoring, scale calibration and denoising.

This half of the preprocessing stage answers "what is on the sheet and what does
each printed number mean". It is plain geometry plus a small rule table: no model
is called, so it costs no tokens.
"""
from __future__ import annotations

import bisect
import math
import re

from . import prep_geom as G, stroke_text

TITLE_KEYS = {
    "设计", "Design", "校对", "Proofread", "审核", "Check", "工艺", "Craft", "批准", "Permit",
    "标准化", "Standard", "签名", "Signature", "Sigature", "日期", "Date", "年月日",
    "共张", "Pages", "Total", "第", "Page", "标记", "Mark", "处数", "分区", "更改文件号",
    "底图总号", "旧底图总号", "OriginaldrawingNo.", "LatestdrawingNo.", "借(通)件登记",
    "Registration", "阶段标记重量比例", "DrawingMarkWeightScale", "Doc.No.", "Rev.", "Rev.No",
    "Material", "Q'TY", "Remark", "PartName", "No.",
}
PARTS_HEADER = ("序号", "名称", "材质", "数量", "备注")
NOTE_HEAD = "技术要求"
DETAIL_RE = re.compile(r"1\s*[:：]\s*(\d+(?:\.\d+)?)")
DRAWING_NO_RE = re.compile(r"[A-Z]{2,}[-_][A-Z0-9][A-Z0-9-_]{2,}")
WEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[kK][gG]")
SCALE_RE = re.compile(r"1\s*[:：]\s*(\d+(?:\.\d+)?)")
VIEW_PAD = 2.5


# ------------------------------------------------------------------ text
def parse_dim(text: str):
    """Read a printed dimension: (kind, value, count) or None.

    kind is "linear", "diameter" or "radius". OCR on a drawing regularly turns
    the diameter sign into a zero or an O, so those spellings are accepted here
    and repaired instead of being handed to the model as a wrong number.
    """
    s = re.sub(r"\s+", "", text or "").replace("×", "x").replace("X", "x")
    # a printed diameter sign: Ø, Φ, φ, ø, or the O an OCR engine reads instead
    m = re.fullmatch(r"(\d+)?-?[ØΦφøO](\d+(?:\.\d+)?)", s)
    if m:
        return _positive("diameter", m.group(2), int(m.group(1) or 1))
    # OCR also turns Ø into 0. A zero that follows digits is only a diameter sign
    # when a count and a dash say so ("2-08.5"); read as a plain number, "100"
    # used to come back as a diameter of 0 and "105" as Ø5.
    m = re.fullmatch(r"(\d+)-0(\d+(?:\.\d+)?)", s)
    if m:
        return _positive("diameter", m.group(2), int(m.group(1)))
    m = re.fullmatch(r"0(\d{2,}(?:\.\d+)?)", s)
    if m:
        return _positive("diameter", m.group(1), 1)
    m = re.fullmatch(r"[Rr](\d+(?:\.\d+)?)", s)
    if m:
        return _positive("radius", m.group(1), 1)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)", s)
    if m:
        return _positive("linear", m.group(1), 1)
    return None


def _positive(kind: str, digits: str, count: int):
    """A printed dimension of 0 is an OCR misread (an Ø read as 0, a stray 00),
    never a real size - and every later step divides by it."""
    value = float(digits)
    return (kind, value, count) if value > 0 else None


def classify_text(text: str) -> str:
    n = re.sub(r"\s+", "", text or "")
    if not n:
        return "empty"
    if n in PARTS_HEADER:
        return "parts_header"
    if n.startswith(NOTE_HEAD):
        return "notes_head"
    if n in TITLE_KEYS:
        return "title"
    if DETAIL_RE.search(n) and len(n) <= 14:
        return "detail"
    if re.fullmatch(r"\d{1,2}", n):
        return "number"
    if parse_dim(n):
        return "dim"
    return "text"


def text_boxes(ocr: dict, page_h: float) -> list[dict]:
    """OCR boxes are paper millimetres with Y pointing down; the geometry uses Y up."""
    out = []
    for t in (ocr or {}).get("texts") or []:
        b = t.get("box_mm") or [0, 0, 0, 0]
        txt = str(t.get("text") or "")
        out.append({"text": txt, "score": float(t.get("score") or 0),
                    "box": [float(b[0]), page_h - float(b[3]), float(b[2]), page_h - float(b[1])],
                    "kind": classify_text(txt), "used": False,
                    "source": str(t.get("source") or "ocr")})
    return out


def _center(b) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _inside(b, region, pad: float = 0.0) -> bool:
    cx, cy = _center(b)
    return region[0] - pad <= cx <= region[2] + pad and region[1] - pad <= cy <= region[3] + pad


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _grow(box, boxes, pred, rounds: int = 8):
    b = list(box)
    for _ in range(rounds):
        changed = False
        for t in boxes:
            if t["used"] or not pred(t, b):
                continue
            nb = _union(b, t["box"])
            if nb != b:
                b = nb
                changed = True
            t["used"] = True
        if not changed:
            break
    return b


# ------------------------------------------------------------------ clustering
def _cluster(items, pad: float) -> list[list[int]]:
    """Group (index, bbox) pairs whose boxes touch after growing by *pad*."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        bi = items[i][1]
        for j in range(i + 1, n):
            bj = items[j][1]
            if (bi[0] - pad <= bj[2] and bj[0] - pad <= bi[2]
                    and bi[1] - pad <= bj[3] and bj[1] - pad <= bi[3]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(items[i][0])
    return list(groups.values())


def entity_bbox(e: dict) -> list[float]:
    pts, _ = G.entity_points(e)
    return G.bbox_of(pts)


def _is_leader(e: dict) -> bool:
    """A long diagonal open line is a balloon leader, not geometry.

    Only a straight line: an arc of the outline is long, open and wide as well,
    and taking it for a leader tore the outline into pieces that were then hung
    back on whichever view happened to be nearest.
    """
    if e.get("t") not in ("L", "P") or e.get("closed"):
        return False
    pts, curved = G.entity_points(e)
    if curved:
        return False
    length = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                 for i in range(len(pts) - 1))
    b = G.bbox_of(pts)
    return length >= 12.0 and min(b[2] - b[0], b[3] - b[1]) > 2.0


def _is_frame(e: dict, page_w: float, page_h: float) -> bool:
    pts, _ = G.entity_points(e)
    b = G.bbox_of(pts)
    w, h = b[2] - b[0], b[3] - b[1]
    if e.get("closed") and w * h > 0.4 * page_w * page_h:
        return True
    if (e.get("closed") and w > 0.8 * page_w and h < 0.12 * page_h
            and (b[1] < 0.1 * page_h or b[3] > 0.9 * page_h)):
        # a strip across the sheet along one edge: the title block of a sheet whose
        # text was exported as outlines, so no keyword can find it
        return True
    return (h < 0.5 and w > 0.8 * page_w) or (w < 0.5 and h > 0.8 * page_h)


# ------------------------------------------------------------------ segmentation
def segment(drawing: dict, ocr: dict, *, source_texts: list[dict] | None = None) -> dict:
    """Split the sheet into frame, title block, parts list, notes, detail views
    and the orthographic views, and say which entities belong to each."""
    page_w, page_h = float(drawing["bbox"][2]), float(drawing["bbox"][3])
    # an entity of the PDF text layer carries no outline: the printed text is read from
    # the OCR layer, so such an entity has nothing to measure or to cluster here
    ents: list[dict] = []
    boxes: dict = {}
    for e in drawing["entities"]:
        if e.get("s") == stroke_text.STYLE:
            continue              # lettering exported as strokes: the text layer already carries it
        pts, _ = G.entity_points(e)
        if not pts:
            continue
        ents.append(e)
        boxes[e.get("id")] = G.bbox_of(pts)
    texts = text_boxes(ocr, page_h) if source_texts is None else source_texts
    regions: list[dict] = []
    details: list[dict] = []
    consumed: set = set()
    dropped = {"frame": 0, "title_block": 0, "parts_list": 0, "notes": 0, "detail": 0,
               "leaders": 0, "border": 0}

    for e in ents:
        if source_texts is None:
            frame = _is_frame(e, page_w, page_h)
        else:
            b = boxes[e.get("id")]
            frame = e.get("s") == "f" or (_is_frame(e, page_w, page_h) and
                    min(b[0], b[1], page_w - b[2], page_h - b[3]) < 5)
        if frame:
            consumed.add(e.get("id"))
            dropped["frame"] += 1

    def take(region, role, label):
        ids = [e.get("id") for e in ents
               if e.get("id") not in consumed and _inside(boxes[e.get("id")], region, 0.5)]
        for i in ids:
            consumed.add(i)
        for t in texts:
            if _inside(t["box"], region, 1.0):
                t["used"] = True
        regions.append({"role": role, "label": label,
                        "bbox": [round(v, 3) for v in region], "entity_ids": ids})
        dropped[role] = dropped.get(role, 0) + len(ids)

    table = find_parts_table(texts)
    if table:
        box, _, turn = table
        if turn == 0:
            width = box[2] - box[0]
            for e in ents:
                if e.get("id") in consumed:
                    continue
                b = boxes[e.get("id")]
                if b[2] - b[0] > 0.5 and b[3] - b[1] > 0.5:
                    continue
                overlap = min(b[2], box[2]) - max(b[0], box[0])
                if overlap > 0.5 * width and b[1] >= box[1] - 6 and b[3] <= box[3] + 6:
                    box = _union(box, b)
        take(box, "parts_list", "零件表")

    # title block: the keyword texts form one or more blocks along the bottom
    title_texts = [t for t in texts if t["kind"] == "title" and not t["used"]]
    for t in title_texts:
        t["used"] = True
    if title_texts:
        items = [(i, t["box"]) for i, t in enumerate(title_texts)]
        for group in _cluster(items, 25.0):
            box = title_texts[group[0]]["box"]
            for i in group[1:]:
                box = _union(box, title_texts[i]["box"])
            take([box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3], "title_block", "标题栏")

    # technical notes
    for t in [t for t in texts if t["kind"] == "notes_head" and not t["used"]]:
        t["used"] = True
        box = _grow(t["box"], texts, lambda q, b: (
            b[0] - 2 <= _center(q["box"])[0] <= b[2] + 2
            and b[1] - 34 <= _center(q["box"])[1] <= b[3] + 2
            and q["kind"] not in ("title", "parts_header", "notes_head")))
        take([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], "notes", "技术要求")

    # detail views: a label such as "水枪支架 1:2" with its own graphic underneath
    detail_titles = [t for t in texts if t["kind"] == "detail" and not t["used"]]
    for t in detail_titles:
        t["used"] = True
        box = list(t["box"])
        detail_ids = set()
        siblings = [other for other in detail_titles if other is not t]
        own_title_x, own_title_y = _center(t["box"])
        for _ in range(3):
            grown = list(box)
            for e in ents:
                eid = e.get("id")
                if eid in consumed:
                    continue
                if source_texts is not None and _is_frame(e, page_w, page_h):
                    continue
                b = boxes[eid]
                cx, cy = _center(b)
                if any(abs(_center(other["box"])[1]-own_title_y) <= 10 and
                       ((other_x > own_title_x and cx >= (own_title_x+other_x)/2) or
                        (other_x < own_title_x and cx <= (own_title_x+other_x)/2))
                       for other in siblings for other_x, _ in [_center(other["box"])]):
                    continue
                if box[0] - 30 <= cx <= box[2] + 30 and box[1] - 70 <= cy <= box[1]:
                    grown = _union(grown, b)
                    consumed.add(eid)
                    detail_ids.add(eid)
                    dropped["detail"] += 1
            if grown == box:
                break
            box = grown
        members = [e for e in ents if e.get("id") in detail_ids]
        scale = DETAIL_RE.search(t["text"])
        details.append({"label": t["text"].strip(), "bbox": [round(v, 3) for v in box],
                        "entities": members,
                        "declared_scale": float(scale.group(1)) if scale else None, "title_text": t,
                        "texts": [x for x in texts if not x["used"] and _inside(x["box"], box, 8.0)]})
        regions.append({"role": "detail", "label": t["text"].strip(),
                        "bbox": [round(v, 3) for v in box], "entity_ids": [e.get("id") for e in members]})

    for r in regions:
        for t in texts:
            if _inside(t["box"], r["bbox"], 1.0):
                t["used"] = True

    # what is left is geometry: cluster it into views
    leaders = [e for e in ents if e.get("id") not in consumed and
               (_is_leader(e) or e.get("line_role") == "leader"
                or re.search(r"引出|引线|LEADER", e.get("ly", ""), re.I))]
    for e in leaders:
        consumed.add(e.get("id"))
        dropped["leaders"] += 1
    rest = [e for e in ents if e.get("id") not in consumed]
    items = [(i, boxes[e.get("id")]) for i, e in enumerate(rest)]
    views: list[dict] = []
    for group in _cluster(items, VIEW_PAD):
        members = [rest[i] for i in group]
        solid = [e for e in members if e.get("s") != "d"]
        if not solid:
            continue
        sb = G.bbox_of([p for e in solid for p in G.entity_points(e)[0]])
        if (sb[2] - sb[0]) * (sb[3] - sb[1]) < 4.0:
            dropped["border"] += len(members)
            continue
        if source_texts is None and (sb[2] < 32 or sb[0] > page_w - 32 or sb[3] < 32 or sb[1] > page_h - 32) \
                and (sb[2] - sb[0]) < 40:
            dropped["border"] += len(members)
            continue
        full = G.bbox_of([p for e in members for p in G.entity_points(e)[0]])
        views.append({"entities": members, "solid_bbox": sb, "bbox": full})
    for e in leaders:
        cx, cy = _center(boxes[e.get("id")])
        best, bd = None, 1e9
        for v in views:
            dx = max(v["solid_bbox"][0] - cx, 0, cx - v["solid_bbox"][2])
            dy = max(v["solid_bbox"][1] - cy, 0, cy - v["solid_bbox"][3])
            dist = math.hypot(dx, dy)
            if dist < bd:
                best, bd = v, dist
        if best is not None and bd < 40:
            best["entities"].append(e)
    views.sort(key=lambda v: -(v["solid_bbox"][2] - v["solid_bbox"][0])
               * (v["solid_bbox"][3] - v["solid_bbox"][1]))
    _assign_roles(views)
    for v in views:
        v["entity_ids"] = [e.get("id") for e in v["entities"]]
        v["texts"] = [t for t in texts if not t["used"] and _inside(t["box"], v["bbox"], 6.0)]
    return {"page": [page_w, page_h], "regions": regions, "views": views, "details": details,
            "texts": texts, "dropped": dropped}


PLAN_TITLE = re.compile(r"\bPLAN\b", re.I)
SECTION_TITLE = re.compile(r"^([A-Z])['’]?\s*[-–—]\s*\1['’]?\s*(?:ELEV|SEC|VIEW)|^(?:[A-Z]+\s+)?(?:SEC|ELEV)\b", re.I)
TITLE_REACH = 55.0        # paper mm between a title and the top of its view


def titled_views(boxes: list, titles: list[tuple[str, list]]) -> dict[int, tuple[str, str, int]]:
    """Views named by an English title above them: view index -> (role, title, title index).

    Yard drawings are often one plan with a few sections, not a set of projections. The
    names only count when a plan is among them, so an ordinary three-view sheet, whose
    views are found by position, is not affected.
    """
    named: dict[int, tuple[str, str, int]] = {}
    for n, (text, box) in enumerate(titles):
        text = " ".join(str(text).split())
        role = "top" if PLAN_TITLE.search(text) else "section" if SECTION_TITLE.search(text) else None
        if role is None:
            continue
        cx = (box[0] + box[2]) / 2
        under = [(box[1] - b[3], i) for i, b in enumerate(boxes)
                 if -3 <= box[1] - b[3] <= TITLE_REACH and b[0] - 15 <= cx <= b[2] + 15
                 and b[2] - b[0] >= 8 and b[3] - b[1] >= 3]
        if not under:
            continue
        # a plan is the big picture under its heading; a stray line in between is not
        i = (max(under, key=lambda row: (boxes[row[1]][2] - boxes[row[1]][0]) * (boxes[row[1]][3] - boxes[row[1]][1]))
             if role == "top" else min(under))[1]
        if i not in named or role == "top":
            named[i] = (role, text, n)
    return named if sum(role == "top" for role, _, _ in named.values()) == 1 else {}


def _assign_roles(views: list[dict]) -> None:
    """Name the views by where they sit relative to the largest one.

    Only the closest view above or below the front view is a projection of it;
    anything further away is a separate picture of the same part and is called
    an auxiliary view instead of being mistaken for a second projection.
    """
    if not views:
        return
    front = views[0]
    front["role"], front["label"] = "front", "主视图"
    fb = front["solid_bbox"]
    fw, fh = fb[2] - fb[0], fb[3] - fb[1]
    below, above, right, left = [], [], [], []
    for v in views[1:]:
        b = v["solid_bbox"]
        w, h = b[2] - b[0], b[3] - b[1]
        ox = min(fb[2], b[2]) - max(fb[0], b[0])
        oy = min(fb[3], b[3]) - max(fb[1], b[1])
        if ox > 0.5 * min(fw, w) and oy <= 0:
            (below if b[3] <= fb[1] else above).append(v)
        elif oy > 0.5 * min(fh, h) and ox <= 0:
            (right if b[0] >= fb[2] else left).append(v)
        else:
            v["role"], v["label"] = "aux", "辅助视图"
    for group, role, label in ((below, "top", "俯视图"), (above, "bottom", "仰视图"),
                               (right, "side", "侧视图"), (left, "side_left", "左视图")):
        if not group:
            continue
        group.sort(key=lambda v: min(abs(v["solid_bbox"][3] - fb[1]), abs(v["solid_bbox"][1] - fb[3])))
        group[0]["role"], group[0]["label"] = role, label
        for v in group[1:]:
            v["role"], v["label"] = "aux", "辅助视图"


# ------------------------------------------------------------------ contours
def _interior_point(pts: list) -> tuple[float, float]:
    """A point strictly inside a ring, so nesting tests never land on a shared edge."""
    sign = 1.0 if G.ring_area(pts) > 0 else -1.0
    n = len(pts)
    best = None
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length > 1e-9 and (best is None or length < best[0]):
            best = (length, a, b)
    length, a, b = best
    eps = min(0.05, length * 0.1)
    return ((a[0] + b[0]) / 2 - sign * (b[1] - a[1]) / length * eps,
            (a[1] + b[1]) / 2 + sign * (b[0] - a[0]) / length * eps)


def build_contours(entities: list[dict], *, limit: bool = True) -> dict:
    """Closed contours of one view: the outer boundary plus everything inside it."""
    segs = G.entity_segments([e for e in entities if e.get("s") != "d"])
    if not segs:
        return {"outer": [], "inner": [], "degraded": True, "reason": "没有可见图元"}
    lines = G.merge_collinear(segs)
    solid = [l for l in lines if not l["dashed"]]
    dashed = [l for l in lines if l["dashed"]]
    nodes, edges = G.build_graph(solid)
    nodes, edges = G.prune_dangling(nodes, edges)
    rings = G.outer_rings(nodes, edges)
    if not rings:
        return {"outer": [], "inner": [], "degraded": True, "reason": "实线连不成闭合轮廓"}
    outer_pts = [[nodes[i] for i in ring] for ring in rings]
    # a hidden line that crosses the outer boundary is a centre line, not geometry
    hidden = [l for l in dashed
              if any(G.point_in_ring(l["a"], r) and G.point_in_ring(l["b"], r) for r in outer_pts)]
    n2, e2 = G.build_graph(solid + hidden)
    n2, e2 = G.prune_dangling(n2, e2)
    # Every face once, wound the same way round. The walk that encloses nothing - the
    # unbounded side of a component - is the same boundary walked backwards: it is the
    # outline of the whole view when lines cut the inside up, and a second copy of a
    # simple ring when they do not. The two are told apart by the edges they use, so a
    # ring is never counted twice and a subdivided view keeps its outline.
    seen: set = set()
    rings: list[list[int]] = []
    keys: list[frozenset] = []
    for ring in G.faces(n2, e2):
        key = frozenset((min(u, v), max(u, v)) for u, v in zip(ring, ring[1:] + ring[:1]))
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        rings.append(ring[::-1] if G.ring_area([n2[i] for i in ring]) < 0 else ring)
    face_pts = [[n2[i] for i in f] for f in rings]
    inner_pts = [_interior_point(p) for p in face_pts]
    areas = [abs(G.ring_area(p)) for p in face_pts]
    depths = [sum(1 for j in range(len(rings))
                   if j != idx and areas[j] > areas[idx] * (1 + 1e-9)
                   and G.point_in_ring(inner_pts[idx], face_pts[j]))
              for idx in range(len(rings))]
    # Every edge the outlines of this view are made of. An inner ring that shares one of
    # them is a piece of the surface the outline is divided into - a fold line, a crease,
    # a panel - and not an opening cut into it. A ring that shares none is enclosed on
    # every side and may be an opening, a recess or a hole.
    outline_keys: set = set()
    for idx in range(len(rings)):
        if depths[idx] == 0 and areas[idx] >= 0.3:
            outline_keys |= keys[idx]
    outer: list[dict] = []
    inner: list[dict] = []
    for idx, ring in enumerate(rings):
        area = areas[idx]
        if area < 0.3:
            continue
        desc = G.ring_primitives(n2, e2, ring)
        desc["depth"] = depths[idx]
        if depths[idx] == 0:
            outer.append(desc)
        else:
            desc["face"] = bool(keys[idx] & outline_keys)
            inner.append(desc)
    outer.sort(key=lambda c: -c["area"])
    inner.sort(key=lambda c: -c["area"])
    return {"outer": outer[:6] if limit else outer, "inner": inner[:24] if limit else inner, "degraded": False,
            "hidden_lines": len(hidden), "centre_lines": len(dashed) - len(hidden)}


# ------------------------------------------------------------------ annotation lines
# GB/T 4457.4 draws visible outlines with a thick line and dimensions, extension
# lines and centre lines with a thin one, at a ratio of 2:1. A sheet exported
# with every stroke at the same width has no classes and is left alone.
THIN_RATIO = 0.62
MAX_DIM_LINES = 900       # reading every line as a dimension line is quadratic


def split_annotation(entities: list[dict]) -> tuple[list[dict], list[dict]]:
    """Part lines and annotation lines of one view: (part, annotation).

    The reader marks thin lines as "d" whenever the sheet follows the usual
    weights. When it could not - every stroke exported at the same width, or a
    page whose line weights all sit above the printed threshold - the widths
    themselves are compared here, so a dimension line still does not end up in
    the outline.
    """
    marked = [e for e in entities if e.get("s") == "d"]
    if marked:
        return [e for e in entities if e.get("s") != "d"], marked
    widths = sorted({round(float(e.get("w") or 0.0), 4) for e in entities
                     if (e.get("w") or 0) > 0})
    if len(widths) < 2:
        return list(entities), []
    thin = {w for w in widths if w <= widths[-1] * THIN_RATIO}
    if not thin:
        return list(entities), []
    part = [e for e in entities if round(float(e.get("w") or 0.0), 4) not in thin]
    annot = [e for e in entities if round(float(e.get("w") or 0.0), 4) in thin]
    if not part or not annot:
        return list(entities), []
    return part, annot


# ------------------------------------------------------------------ dimensions
def _dim_candidates(lines: list[dict], bbox: list[float] | None = None) -> list[dict]:
    """Every axis-aligned helper line read as a dimension line.

    The printed line is usually cut short by its arrowheads, so the distance is
    taken between the two extension lines that cross it, not from its own ends.
    """
    out = []
    for main in lines:
        ax, ay = main["a"]
        bx, by = main["b"]
        length = math.hypot(bx - ax, by - ay)
        if length < 0.15:
            continue
        ux, uy = (bx - ax) / length, (by - ay) / length
        if abs(ux) > 0.02 and abs(uy) > 0.02:
            continue
        ext = []
        for l in lines:
            if l is main:
                continue
            dx, dy = l["b"][0] - l["a"][0], l["b"][1] - l["a"][1]
            ll = math.hypot(dx, dy)
            if ll < 0.15 or abs((dx * ux + dy * uy) / ll) > 0.05:
                continue
            t = (l["a"][0] - ax) * ux + (l["a"][1] - ay) * uy
            p = (ax + t * ux, ay + t * uy)
            if G.point_seg_dist(p, l["a"], l["b"]) > 1.2 or t < -10 or t > length + 10:
                continue
            # the end that reaches towards the part; a helper line that was
            # merged with a longer one may stick out on the far side as well
            ends = [l["a"], l["b"]]
            if bbox is not None:
                inside = [q for q in ends
                          if bbox[0] - 1 <= q[0] <= bbox[2] + 1 and bbox[1] - 1 <= q[1] <= bbox[3] + 1]
                ends = inside or ends
            far = max(ends, key=lambda q: math.hypot(q[0] - p[0], q[1] - p[1]))
            ext.append((t, far, math.hypot(far[0] - p[0], far[1] - p[1]), l["ids"]))
        strong = False
        ids = set(main["ids"])
        if len(ext) >= 2:
            # several helper lines can cross one dimension line; the two that
            # belong to it are the ones closest to its own ends
            near = sorted(ext, key=lambda x: max(0.0, -x[0]) + max(0.0, x[0] - length))[:2]
            near.sort(key=lambda x: x[0])
            lo, hi = near[0], near[1]
            measured, frm, to = hi[0] - lo[0], lo[1], hi[1]
            if measured < 0.15:
                continue
            # a real dimension has both helper lines reaching to the same side
            strong = lo[2] >= 1.5 and hi[2] >= 1.5
            ids.update(lo[3])
            ids.update(hi[3])
        else:
            measured, frm, to = length, main["a"], main["b"]
        out.append({"main": main, "axis": "h" if abs(ux) > abs(uy) else "v",
                    "measured": measured, "from": frm, "to": to, "claimed": False,
                    "has_ext": len(ext) >= 2, "strong": strong, "entity_ids": sorted(ids)})
    return out


def dim_candidates(entities: list[dict], bbox: list[float] | None = None,
                   annot: list[dict] | None = None, texts: list[dict] | None = None) -> list[dict]:
    """Every line of one view that could carry a dimension, with the distance it spans.

    The reader's own thin lines come first; when it found none, the annotation
    lines separated by their line weight are used. A sheet may draw its dimensions
    with the pen of the part: when the printed *texts* do not fit the thin lines but
    do fit the lines of the whole view, those are used instead.
    """
    def read(rows):
        lines = G.merge_collinear(G.entity_segments(rows), tol=0.06, gap_tol=0.4)
        return _dim_candidates(lines, bbox)

    d_ents = [e for e in entities if e.get("s") == "d"] or list(annot or [])
    found = read(d_ents) if d_ents else []
    if texts:
        def located(cands):
            rows = [{"text": t["text"], "box": t["box"]} for t in texts if t["kind"] in ("dim", "number")]
            return cross_check(rows, [cands])["located"]

        if located(found) < 3:
            straight = [e for e in entities if e["t"] == "L" and e.get("s") in ("v", "d")]
            if len(straight) <= MAX_DIM_LINES:
                every = read(straight)
                if located(every) >= 3:
                    return every
    return found


def view_dims(entities, bbox, annot, texts) -> tuple[list[dict], list[dict]]:
    """The dimensions of one view, paired with the help of the scale its own numbers show."""
    cands = dim_candidates(entities, bbox, annot, texts)
    rows = [{"text": t["text"], "box": t["box"]} for t in texts if t["kind"] in ("dim", "number")]
    cross = cross_check(rows, [cands])
    return extract_dims(entities, texts, cands=cands, k=cross["k"] if cross["located"] >= 3 else None)


def extract_dims(entities: list[dict], texts: list[dict],
                  bbox: list[float] | None = None,
                  annot: list[dict] | None = None,
                  cands: list[dict] | None = None, k: float | None = None) -> tuple[list[dict], list[dict]]:
    """Every dimension of one view: the printed value and the two points it spans.

    The number is matched to its line by where the text sits on the sheet, which
    is what the local OCR gives. Where several lines run close together and the scale
    *k* is already known, the one with the printed length is taken. Also returns the dimension lines whose number was
    not read that way, so the distance they show is not lost.
    """
    if cands is None:
        cands = dim_candidates(entities, bbox, annot)
    if not cands:
        return [], []
    out: list[dict] = []
    out_unread: list[dict] = []
    for idx, t in enumerate(texts):
        if t["kind"] not in ("dim", "number"):
            continue
        c = _center(t["box"])
        parsed = parse_dim(t["text"])
        near = sorted(((G.point_seg_dist(c, cand["main"]["a"], cand["main"]["b"]), i)
                       for i, cand in enumerate(cands) if not cand["claimed"]))
        near = [(dist, i) for dist, i in near if dist <= 6.0]
        if not near:
            continue
        best = cands[near[0][1]]
        if k and parsed and parsed[0] == "linear" and parsed[1] > 0:
            best = next((cands[i] for _, i in near
                         if abs(cands[i]["measured"] * k - parsed[1]) <= 0.02 * parsed[1]), best)
        if parsed is None or parsed[0] != "linear":
            continue
        best["claimed"] = True
        kind, value, count = parsed
        out.append({
            "raw": t["text"], "kind": kind, "value": value, "count": count,
            "axis": best["axis"], "measured_pt": round(best["measured"], 4),
            "from": [round(best["from"][0], 3), round(best["from"][1], 3)],
            "to": [round(best["to"][0], 3), round(best["to"][1], 3)],
            "text_box": [round(v, 2) for v in t["box"]],
            "source": str(t.get("source") or "ocr"), "confidence": t.get("score"),
            "text_id": t.get("evidence_id"), "entity_ids": best["entity_ids"],
        })
    for cand in cands:
        if not cand["claimed"] and cand["strong"] and cand["measured"] > 0.5:
            out_unread.append({"axis": cand["axis"], "measured_pt": round(cand["measured"], 4),
                               "from": [round(cand["from"][0], 3), round(cand["from"][1], 3)],
                               "to": [round(cand["to"][0], 3), round(cand["to"][1], 3)],
                               "entity_ids": cand["entity_ids"]})
    out_unread.sort(key=lambda d: -d["measured_pt"])
    return out, out_unread


def cross_check(readings: list[dict], cands: list[list[dict]],
                hint: float | None = None, radius: float = 12.0) -> dict:
    """Tie the printed numbers to the distances measured on the sheet.

    A number printed next to a dimension line is what the sheet says; the two
    points the line spans are what the geometry says. Matching the two needs the
    position of the text not at all, so a value read from a picture - whose box is
    only approximate - still lands on the right line, and a line whose number
    nobody read stays left over instead of being given a neighbour's value.

    *readings* are {"text", "box" (optional, paper mm, Y up), "radius" (optional)};
    *cands* are the dimension lines of each view. A reading that sits further than
    its radius from every dimension line is not a dimension of this part - a page
    number, a note in the title block - and is left out, so it can neither fix the
    scale nor be reported as a conflict.
    """
    every = [(vi, ci, c) for vi, group in enumerate(cands) for ci, c in enumerate(group)]
    spans = [(vi, ci, c) for vi, ci, c in every if c["measured"] > 0.5]
    values: list[tuple[str, float, str, tuple | None]] = []
    placed: dict[float, list[list[float]]] = {}     # value -> lengths of the lines it is printed beside
    seen: set[float] = set()
    ignored: list[str] = []
    for r in readings:
        raw = str(r.get("text") or "").strip()
        parsed = parse_dim(raw)
        if parsed is None or parsed[0] != "linear" or parsed[1] <= 0:
            continue
        box = r.get("box")
        c = None
        if box:
            c = ((float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2)
            reach = float(r.get("radius") or radius)
            if not any(G.point_seg_dist(c, cd["main"]["a"], cd["main"]["b"]) <= reach
                       for _, _, cd in every):
                if parsed[1] not in seen:
                    ignored.append(raw)
                continue
            beside = [cc["measured"] for _, _, cc in spans
                      if G.point_seg_dist(c, cc["main"]["a"], cc["main"]["b"]) <= min(reach, 4.0)]
            if beside and str(r.get("source") or "ocr") != "vision":
                placed.setdefault(parsed[1], []).append(beside)
        if parsed[1] in seen:
            continue
        seen.add(parsed[1])
        values.append((raw, parsed[1], str(r.get("source") or "ocr"), c))
    readings_pairs = values
    out = {"k": None, "dims": [], "unmatched": [r[0] for r in readings_pairs],
           "ignored": ignored, "spare": [(vi, ci) for vi, ci, _ in spans], "agreed": 0, "located": 0}
    if not readings_pairs or not spans:
        return out
    # The scale that makes the most printed numbers fit the line they are printed beside.
    # A crowded sheet has a line of almost any length somewhere, so a number that fits a
    # distant line proves little: that count only decides between equals, and after it the
    # scale printed in the title block.
    target = hint if hint and hint > 0 else 1.0
    lengths = sorted(c["measured"] for _, _, c in spans)

    def fits(value, k):
        i = bisect.bisect_left(lengths, 0.98 * value / k)
        return i < len(lengths) and lengths[i] <= 1.02 * value / k

    def beside(k):
        """Numbers that fit beside their own line, and how closely they do."""
        off = [min(abs(v - m * k) / v for row in rows for m in row) for v, rows in placed.items()]
        good = [d for d in off if d <= 0.02]
        return len(good), -sum(good) / max(1, len(good))

    trial = {v / m for v, rows in placed.items() for row in rows for m in row}
    trial = [k for k in trial if 1e-4 <= k <= 1e5]
    located = max((beside(k)[0] for k in trial), default=0)
    if located >= 3:
        trial = [k for k in trial if beside(k)[0] == located]
    else:
        located = 0
        trial = [v / m for _, v, _, _ in readings_pairs for m in lengths if 1e-4 <= v / m <= 1e5]
    best_k, best_n, best_rank = None, 0, None
    for k in trial:
        n = sum(fits(v, k) for _, v, _, _ in readings_pairs)
        rank = (n, -abs(math.log(k / target)) if hint or not located else beside(k)[1])
        if n and (best_rank is None or rank > best_rank):
            best_k, best_n, best_rank = k, n, rank
    if best_k is None:
        return out
    used: set[tuple[int, int]] = set()
    dims: list[dict] = []
    unmatched: list[str] = []
    for raw, value, src, centre in readings_pairs:
        fitting = [(vi, ci, c) for vi, ci, c in spans if (vi, ci) not in used
                   and abs(value - c["measured"] * best_k) <= 0.02 * value]
        hit = min(fitting, key=lambda row: G.point_seg_dist(centre, row[2]["main"]["a"], row[2]["main"]["b"])
                  if centre else 0, default=None)
        if hit is None:
            unmatched.append(raw)
            continue
        used.add((hit[0], hit[1]))
        vi, ci, c = hit
        dims.append({"view": vi, "cand": ci, "raw": raw, "kind": "linear", "value": value,
                     "count": 1, "axis": c["axis"], "measured_pt": round(c["measured"], 4),
                     "from": [round(c["from"][0], 3), round(c["from"][1], 3)],
                     "to": [round(c["to"][0], 3), round(c["to"][1], 3)],
                     "matched": "value", "source": src})
    out.update(k=round(best_k, 5), dims=dims, unmatched=unmatched,
               spare=[(vi, ci) for vi, ci, _ in spans if (vi, ci) not in used], agreed=best_n, located=located)
    return out


def attach_round_dims(texts: list[dict], contours: dict, k: float | None) -> list[dict]:
    """Diameter and radius callouts have no dimension line: match them to the
    circle or arc they point at, using the scale worked out from the linear ones."""
    if not k:
        return []
    circles, arcs = [], []
    for c in contours.get("outer", []) + contours.get("inner", []):
        for e in c["edges"]:
            if e["type"] != "arc":
                continue
            (circles if abs(abs(e["sweep"]) - 360.0) < 1.0 else arcs).append(e)
    out = []
    for t in texts:
        if t["kind"] != "dim":
            continue
        parsed = parse_dim(t["text"])
        if parsed is None or parsed[0] == "linear" or parsed[1] <= 0:
            continue
        kind, value, count = parsed
        hits = []
        for e in circles if kind == "diameter" else arcs:
            size = (2 * e["r"] if kind == "diameter" else e["r"]) * k
            if abs(size - value) / value < 0.03:
                hits.append(e)
        if kind == "diameter" and not hits:
            # a Ø callout on part of a circle: the arc belongs to that circle
            hits = [e for e in arcs if abs(2 * e["r"] * k - value) / value < 0.03]
        if not hits:
            continue
        if kind == "radius":
            hits = [max(hits, key=lambda e: e["r"])]
        seen = set()
        centres = []
        for e in hits:
            key = (round(e["c"][0], 2), round(e["c"][1], 2))
            if key not in seen:
                seen.add(key)
                centres.append([round(e["c"][0], 3), round(e["c"][1], 3)])
        out.append({"raw": t["text"], "kind": kind, "value": value, "count": count,
                    "axis": "radial",
                    "centres": centres[:4],
                    "radius_pt": round(hits[0]["r"], 4),
                    "text_box": [round(v, 2) for v in t["box"]],
                    "source": str(t.get("source") or "ocr")})
    return out


# ------------------------------------------------------------------ scale
STANDARD_SCALES = (1, 2, 2.5, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200, 250, 500)


def calibrate(dims: list[dict], near: float | None = None) -> dict:
    """Scale from the largest mutually consistent group of printed dimensions.

    *near* is the scale already established from where the numbers are printed; when any
    dimension supports it, a larger chance group elsewhere no longer counts.
    """
    rows = [(d["value"] / d["measured_pt"], d["value"]) for d in dims
            if d["kind"] == "linear" and d["measured_pt"] > 0.5 and d["value"] > 0]
    if not rows:
        return {"k": None, "source": "未找到可用的线性标注", "spread": 0.0,
                "samples": 0, "outliers": 0}

    def group(k):
        return [(ratio, value) for ratio, value in rows if abs(ratio-k)/k <= .02]

    # A plain median of all ratios can sit between the valid cluster and several
    # OCR/line-pairing outliers.  RANSAC-style support keeps the largest cluster.
    best = group(near) if near else []
    best = best or max((group(k) for k, _ in rows),
               key=lambda items: (len(items), len({value for _, value in items}),
                                  -sum(abs(math.log(ratio/items[0][0])) for ratio, _ in items)))
    ks = sorted(ratio for ratio, _ in best)
    mid = ks[len(ks) // 2] if len(ks) % 2 else (ks[len(ks) // 2 - 1] + ks[len(ks) // 2]) / 2
    best = group(mid)
    ks = sorted(ratio for ratio, _ in best)
    mid = ks[len(ks) // 2] if len(ks) % 2 else (ks[len(ks) // 2 - 1] + ks[len(ks) // 2]) / 2
    if near:
        # Lines are placed to a few hundredths of a millimetre whatever their length, so the
        # long ones say most about the scale: the median counts every dimension by its value.
        total = 0.0
        for mid, value in sorted(best):
            total += value
            if total >= sum(v for _, v in best) / 2:
                break
        nominal = min(STANDARD_SCALES, key=lambda s: abs(s - mid) / s)
        if len(best) >= 3 and abs(nominal - mid) <= 0.0015 * nominal:
            mid = float(nominal)
    devs = [abs(k-mid)/mid for k in ks]
    spread = sum(devs) / len(devs) if devs else 0.0
    return {"k": round(mid, 5), "source": "标注标定", "spread": round(spread, 5),
            "samples": len(best), "outliers": len(rows)-len(best)}


def check_dims(dims: list[dict], k: float | None) -> tuple[list[str], list[str]]:
    """Compare the distance the drawing shows with the number printed on it."""
    good: list[str] = []
    bad: list[str] = []
    if not k:
        return good, bad
    for d in dims:
        if d["kind"] != "linear" or d["value"] <= 0:
            continue
        mm = d["measured_pt"] * k
        err = abs(mm - d["value"]) / d["value"]
        if err > 0.02:
            bad.append(f"标注文字「{d['raw']}」读到的数值与图上距离 {mm:.1f} 对不上"
                       f"（差 {err * 100:.0f}%），疑为 OCR 漏读；该处实际距离 {mm:.1f}")
        else:
            good.append(f"标注 {d['raw']} = 图上距离 {mm:.1f}")
    return good, bad


# ------------------------------------------------------------------ denoise
def _rows(items: list[dict]) -> list[list[dict]]:
    """Group texts into table rows: two texts share a row when they overlap in y."""
    out: list[list[dict]] = []
    for t in sorted(items, key=lambda x: -_center(x["box"])[1]):
        placed = False
        for row in out:
            top = max(x["box"][3] for x in row)
            bot = min(x["box"][1] for x in row)
            if min(top, t["box"][3]) - max(bot, t["box"][1]) > 0.4 * min(top - bot, t["box"][3] - t["box"][1]):
                row.append(t)
                placed = True
                break
        if not placed:
            out.append([t])
    return out


def _header_row(rows: list[list[dict]]):
    for row in rows:
        names = {re.sub(r"\s+", "", x["text"]) for x in row}
        if len(names & set(PARTS_HEADER)) >= 3:
            return row
    return None


def _columns(header: list[dict]):
    cols = []
    for key in PARTS_HEADER:
        hit = [x for x in header if re.sub(r"\s+", "", x["text"]) == key]
        cols.append(_center(hit[0]["box"])[0] if hit else None)
    return cols


def parts_region(texts: list[dict]):
    """Where the parts table is: the header row plus every row that carries a
    number in the first column. Growing by position alone would run into the
    title block, which sits directly underneath."""
    heads = [t for t in texts if t["kind"] == "parts_header"]
    if not heads:
        return None
    box = heads[0]["box"]
    for t in heads[1:]:
        box = _union(box, t["box"])
    cand = [t for t in texts
            if t["kind"] not in ("title", "parts_header")
            and box[0] - 2 <= _center(t["box"])[0] <= box[2] + 2
            and box[1] - 34 <= _center(t["box"])[1] <= box[3] + 34]
    rows = _rows(cand + heads)
    header = _header_row(rows)
    if header is None:
        return box
    cols = _columns(header)
    if cols[0] is None:
        return box
    kept = [header]
    for row in rows:
        if row is header:
            continue
        first = [t for t in row if abs(_center(t["box"])[0] - cols[0]) < 6]
        if len(row) >= 3 and any(re.fullmatch(r"\d{1,2}", t["text"].strip()) for t in first):
            kept.append(row)
    if len(kept) < 2:
        return box
    b = kept[0][0]["box"]
    for row in kept:
        for t in row:
            b = _union(b, t["box"])
    return b


def parse_parts(texts: list[dict], region: list[float], *, cite_cells: bool = False) -> list[dict]:
    inside = [t for t in texts if _inside(t["box"], region, 1.0)]
    if not inside:
        return []
    rows = _rows(inside)
    header = _header_row(rows)
    if header is None:
        return []
    cols = _columns(header)
    known = [(i, c) for i, c in enumerate(cols) if c is not None]
    out = []
    for row in rows:
        if row is header:
            continue
        rec = {"no": None, "name": "", "material": "", "qty": None, "remark": ""}
        cells: dict[str, list[dict]] = {}
        for t in row:
            idx = min(known, key=lambda kv: abs(kv[1] - _center(t["box"])[0]))[0]
            txt = t["text"].strip()
            if idx == 0 and re.fullmatch(r"\d+", txt):
                rec["no"] = int(txt)
                cells.setdefault("no", []).append(t)
            elif idx == 1:
                rec["name"] = txt
                cells.setdefault("name", []).append(t)
            elif idx == 2:
                rec["material"] = txt
            elif idx == 3 and re.fullmatch(r"\d+", txt):
                rec["qty"] = int(txt)
                cells.setdefault("qty", []).append(t)
            elif idx == 4:
                rec["remark"] = (rec["remark"] + " " + txt).strip()
        if rec["no"] is not None and rec["name"]:
            if cite_cells:
                if len(cells["no"]) != 1 or len(cells["name"]) != 1:
                    continue
                if len(cells.get("qty", ())) != 1 or not 0 < (rec["qty"] or 0) <= 9999:
                    rec["qty"] = None
                rec["cells"] = {name: ts[0]["evidence_id"] for name, ts in cells.items() if len(ts) == 1}
            out.append(rec)
    out.sort(key=lambda r: r["no"])
    return out


def _quarter_turn(box, turn):
    x0, y0, x1, y1 = box
    return [-y1, x0, -y0, x1] if turn == 1 else [y0, -x1, y1, -x0]


def find_parts_table(texts: list[dict], *, cite_cells: bool = False):
    """Return page-space bounds and observed rows for a normal or sideways table."""
    box = parts_region(texts)
    rows = parse_parts(texts, box, cite_cells=cite_cells) if box is not None else []
    if rows:
        return box, rows, 0

    if len({t["text"].strip() for t in texts if t["kind"] == "parts_header"}) < 3:
        return None

    for turn in (1, -1):
        reoriented = [{**text, "box": _quarter_turn(text["box"], turn)} for text in texts]
        box = parts_region(reoriented)
        if box is None:
            continue
        header = _header_row(_rows([t for t in reoriented if t["kind"] == "parts_header" and _inside(t["box"], box)]))
        if header is None:
            continue
        number_col, name_col, *_ = _columns(header)
        if number_col is None or name_col is None or number_col >= name_col:
            continue
        rows = parse_parts(reoriented, box, cite_cells=cite_cells)
        if rows and len({row["no"] for row in rows}) == len(rows):
            return _quarter_turn(box, -turn), rows, turn
    return None


def parse_title(texts: list[dict], regions: list[dict], fallback: str) -> dict:
    title = {"name": fallback, "drawing_no": "", "weight_kg": None, "scale": ""}
    best_h = 0.0
    for r in regions:
        if r["role"] != "title_block":
            continue
        for t in texts:
            if not _inside(t["box"], r["bbox"], 1.0):
                continue
            txt = t["text"].strip()
            m = DRAWING_NO_RE.search(txt)
            if m and not title["drawing_no"]:
                title["drawing_no"] = m.group(0)
            m = WEIGHT_RE.search(txt)
            if m and title["weight_kg"] is None:
                title["weight_kg"] = float(m.group(1))
            m = SCALE_RE.search(txt)
            if m and not title["scale"]:
                title["scale"] = f"1:{m.group(1)}"
            h = t["box"][3] - t["box"][1]
            if (t["kind"] == "text" and h > best_h and not re.search(r"[A-Za-z]{4,}", txt)
                    and not re.search(r"\d{3,}", txt)):
                best_h = h
                title["name"] = txt
    return title


def parse_notes(texts: list[dict], regions: list[dict]) -> list[str]:
    out: list[str] = []
    for r in regions:
        if r["role"] != "notes":
            continue
        rows = [t for t in texts if _inside(t["box"], r["bbox"], 1.0)]
        rows.sort(key=lambda t: -_center(t["box"])[1])
        for t in rows:
            txt = t["text"].strip()
            if not txt.startswith(NOTE_HEAD):
                out.append(re.sub(r"^\d+\s*[、.]\s*", "", txt))
    return out[:8]
