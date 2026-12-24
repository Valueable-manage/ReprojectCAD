"""Trace the lines of a bitmap drawing into vector entities, for display only.

A scanned PDF page has no vector geometry, so the picture panel has nothing to
draw but the picture itself. This module turns the dark
strokes into the same small entity dicts the DXF and PDF readers produce
(line, polyline, circle, arc, text), so the panel can show a line drawing.

The result is an approximation made from pixels: it is good enough to look at
and to see where the views and the dimension lines are, and it is never used
for modelling - sizes still come from the printed dimensions. Nothing here
calls a model.
"""
from __future__ import annotations

import math
from pathlib import Path

MAX_EDGE = 1600          # px - a larger sheet is traced on a reduced copy
MAX_ENTITIES = 8000
_MIN_PATH = 5            # px - shorter skeleton fragments are specks
_EPSILON = 1.2           # px - polyline simplification
_THICK = 2.0             # px - strokes at least this wide are part outlines


def _thin(dark):
    """Zhang-Suen thinning: a 1 px wide skeleton of the strokes."""
    import numpy as np
    img = np.pad((dark > 0).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            c = img[1:-1, 1:-1]
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            for a, b in ((p3, p4), (p4, p5), (p5, p6), (p6, p7), (p7, p8), (p8, p9), (p9, p2)):
                transitions = transitions + ((a == 0) & (b == 1)).astype(np.uint8)
            if step == 0:
                keep = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                keep = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            hit = (c == 1) & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1) & keep
            if hit.any():
                c[hit] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1]


def _neighbours(skel) -> dict:
    import numpy as np
    ys, xs = np.nonzero(skel)
    pts = set(zip(ys.tolist(), xs.tolist()))
    out: dict = {}
    for y, x in pts:
        nb = [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
              if (dy or dx) and (y + dy, x + dx) in pts]
        out[(y, x)] = nb
    return out


def _paths(adj: dict) -> list[list]:
    """Walk the skeleton into polylines, one per branch between endpoints and junctions."""
    walked: set = set()
    paths: list[list] = []

    def walk(start, first):
        path = [start, first]
        walked.add(frozenset((start, first)))
        prev, cur = start, first
        while len(adj[cur]) == 2:
            nxt = [p for p in adj[cur] if p != prev]
            if not nxt:
                break
            edge = frozenset((cur, nxt[0]))
            if edge in walked:
                break
            walked.add(edge)
            path.append(nxt[0])
            prev, cur = cur, nxt[0]
        return path

    for p, nb in adj.items():
        if len(nb) == 2:
            continue
        for q in nb:
            if frozenset((p, q)) not in walked:
                paths.append(walk(p, q))
    for p, nb in adj.items():          # what is left are closed loops
        for q in nb:
            if frozenset((p, q)) not in walked:
                paths.append(walk(p, q))
    return paths


def _circle(pts):
    """Centre and radius when the points lie on one circle, else None."""
    n = len(pts)
    if n < 8:
        return None
    sx = sum(p[0] for p in pts) / n
    sy = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - sx) ** 2 for p in pts)
    syy = sum((p[1] - sy) ** 2 for p in pts)
    sxy = sum((p[0] - sx) * (p[1] - sy) for p in pts)
    det = sxx * syy - sxy * sxy
    if abs(det) < 1e-9:
        return None
    a = (syy * sum((p[0] - sx) * ((p[0] - sx) ** 2 + (p[1] - sy) ** 2) for p in pts)
         - sxy * sum((p[1] - sy) * ((p[0] - sx) ** 2 + (p[1] - sy) ** 2) for p in pts)) / (2 * det)
    b = (sxx * sum((p[1] - sy) * ((p[0] - sx) ** 2 + (p[1] - sy) ** 2) for p in pts)
         - sxy * sum((p[0] - sx) * ((p[0] - sx) ** 2 + (p[1] - sy) ** 2) for p in pts)) / (2 * det)
    cx, cy = sx + a, sy + b
    r = math.hypot(a, b)
    if not 1.5 <= r <= 1e5:
        return None
    if any(abs(math.hypot(p[0] - cx, p[1] - cy) - r) > max(1.2, 0.04 * r) for p in pts):
        return None
    return cx, cy, r


def trace(path: Path) -> dict:
    """Vector entities of a bitmap sheet: {"entities": [...], "bbox": [0, 0, w, h], "traced": True}."""
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except (ImportError, OSError):
        return {}
    with Image.open(path) as im:
        gray = im.convert("L")
        width, height = gray.size
        factor = min(1.0, MAX_EDGE / max(width, height, 1))
        if factor < 1.0:
            gray = gray.resize((max(1, int(width * factor)), max(1, int(height * factor))), Image.LANCZOS)
        arr = np.asarray(gray)
    dark = (arr < 170).astype(np.uint8)
    if dark.size == 0 or not dark.any():
        return {"entities": [], "bbox": [0, 0, width, height], "traced": True}
    scale = 1.0 / factor
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 3)
    # the text is read first: the strokes of the glyphs would otherwise be traced as hundreds of
    # short line fragments, so every path that lies inside a text box is dropped
    texts: list[dict] = []
    try:
        from . import ocr
        seen: set = set()
        for t in ocr.read_sheet(path).get("texts") or []:
            box = t.get("box_px") or [0, 0, 0, 0]
            txt = str(t.get("text") or "").strip()
            if not txt or box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            key = (txt, round((box[0] + box[2]) / 16), round((box[1] + box[3]) / 16))
            if key in seen:
                continue
            seen.add(key)
            texts.append({"txt": txt[:60], "box": [v / factor for v in box]})
    except Exception:
        texts = []

    def in_text(y: float, x: float) -> bool:
        for t in texts:
            b = t["box"]
            if b[0] - 2 <= x <= b[2] + 2 and b[1] - 2 <= y <= b[3] + 2:
                return True
        return False

    adj = _neighbours(_thin(dark))
    entities: list[dict] = []
    for path_pts in _paths(adj):
        if len(path_pts) < _MIN_PATH or len(entities) >= MAX_ENTITIES:
            continue
        sample = path_pts[:: max(1, len(path_pts) // 10)]
        if sum(1 for p in sample if in_text(p[0], p[1])) >= 0.6 * len(sample):
            continue
        pts = np.array([[p[1], p[0]] for p in path_pts], dtype=np.float32)
        closed = len(path_pts) > 6 and math.dist(path_pts[0], path_pts[-1]) <= 2.5
        simple = cv2.approxPolyDP(pts.reshape(-1, 1, 2), _EPSILON, closed).reshape(-1, 2)
        width_px = 2.0 * float(np.median([dist[p[0], p[1]] for p in path_pts[:: max(1, len(path_pts) // 12)]]))
        style = "v" if width_px >= _THICK else ("h" if len(path_pts) < 14 else "d")
        pts_mm = [[round(float(x) * scale, 2), round((arr.shape[0] - float(y)) * scale, 2)] for x, y in simple]
        ent = None
        circle = _circle([(float(x), float(y)) for x, y in simple]) if len(simple) >= 8 else None
        if circle:
            cx, cy, r = circle
            centre = [round(cx * scale, 2), round((arr.shape[0] - cy) * scale, 2)]
            if closed:
                ent = {"t": "C", "c": centre, "r": round(r * scale, 2)}
            else:
                a0 = math.degrees(math.atan2(-(simple[0][1] - cy), simple[0][0] - cx)) % 360
                a1 = math.degrees(math.atan2(-(simple[-1][1] - cy), simple[-1][0] - cx)) % 360
                ent = {"t": "A", "c": centre, "r": round(r * scale, 2), "a": [round(a0, 2), round(a1, 2)]}
        elif len(pts_mm) == 2:
            ent = {"t": "L", "p": pts_mm[0] + pts_mm[1]}
        elif len(pts_mm) >= 2:
            ent = {"t": "P", "pts": pts_mm, "closed": bool(closed)}
        if ent:
            ent["s"] = style
            entities.append(ent)
    for t in texts[:600]:
        box = t["box"]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        entities.append({"t": "T", "s": "x", "txt": t["txt"], "p": [round(cx, 2), round(height - cy, 2)],
                         "h": round(max(6.0, (box[3] - box[1]) * 0.8), 2), "rot": 0, "ha": 1, "va": 2})
    layer = {"v": "轮廓", "h": "虚线", "c": "中心线", "d": "辅助线", "x": "文字"}
    for i, ent in enumerate(entities):
        ent.update(id=i, ly=layer[ent["s"]])
    return {"entities": entities, "bbox": [0, 0, width, height], "traced": True,
            "width_px": width, "height_px": height}
