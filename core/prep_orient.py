"""Step 0 of the preprocessing: put a sheet that is not upright back upright.

Two independent corrections, both deterministic and free of any model call:

* a quarter turn (90 / 180 / 270 degrees) when the text on the sheet runs
  sideways, or when the title block sits in the wrong corner;
* a small skew (a scanned sheet that is a degree or two off) measured from the
  direction of its straight lines.

Everything downstream only reads coordinates, so rotating the sheet here is
enough: the six preprocessing steps need no change at all.
"""
from __future__ import annotations

import math
import re

from . import prep_geom as G
from .prep_sheet import PARTS_HEADER, TITLE_KEYS

SKEW_MIN = 0.5        # degrees: below this a sheet is considered straight
SKEW_SUPPORT = 0.3    # share of the line length that must look axis-aligned
MIN_TEXTS = 8         # fewer text boxes than this: do not guess a turn


# ------------------------------------------------------------------ rotation
def _rot(x: float, y: float, c: float, s: float) -> tuple[float, float]:
    return (x * c - y * s, x * s + y * c)


def frame(page_w: float, page_h: float, angle: float):
    """Rotation constants plus the bounding box of the rotated page."""
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    corners = [_rot(0.0, 0.0, c, s), _rot(page_w, 0.0, c, s),
               _rot(page_w, page_h, c, s), _rot(0.0, page_h, c, s)]
    minx = min(p[0] for p in corners)
    miny = min(p[1] for p in corners)
    return c, s, minx, miny, max(p[0] for p in corners) - minx, max(p[1] for p in corners) - miny


def _rotate_entity(e: dict, P) -> dict:
    out = dict(e)
    t = e.get("t")
    if t == "L" and isinstance(e.get("p"), (list, tuple)) and len(e["p"]) >= 4:
        x1, y1 = P(e["p"][0], e["p"][1])
        x2, y2 = P(e["p"][2], e["p"][3])
        out["p"] = [x1, y1, x2, y2]
    elif t in ("A", "C") and isinstance(e.get("c"), (list, tuple)):
        cx, cy = P(e["c"][0], e["c"][1])
        out["c"] = [cx, cy]
        if t == "A" and isinstance(e.get("a"), (list, tuple)) and len(e["a"]) >= 2:
            out["a"] = [e["a"][0] + P.angle, e["a"][1] + P.angle]
    elif e.get("pts"):
        out["pts"] = [list(P(x, y)) for x, y in e["pts"]]
    return out


def apply(drawing: dict, ocr: dict, angle: float) -> tuple[dict, dict]:
    """Rotate the sheet counter-clockwise by angle degrees (Y up, as the geometry is)."""
    if abs(angle) < 1e-6:
        return drawing, ocr
    page_w, page_h = float(drawing["bbox"][2]), float(drawing["bbox"][3])
    c, s, minx, miny, w2, h2 = frame(page_w, page_h, angle)

    def P(x: float, y: float):
        rx, ry = _rot(x, y, c, s)
        return (rx - minx, ry - miny)

    P.angle = angle

    d2 = dict(drawing)
    d2["entities"] = [_rotate_entity(e, P) for e in (drawing.get("entities") or [])]
    if drawing.get("dims"):
        d2["dims"] = [_rotate_entity(e, P) for e in drawing["dims"]]
    d2["bbox"] = [0.0, 0.0, w2, h2]

    o2 = dict(ocr or {})
    texts = []
    for t in (ocr or {}).get("texts") or []:
        b = t.get("box_mm") or [0, 0, 0, 0]
        # OCR boxes are paper millimetres with Y down: flip, rotate, flip back on the new page
        x0, y0 = P(float(b[0]), page_h - float(b[3]))
        x1, y1 = P(float(b[2]), page_h - float(b[1]))
        t2 = dict(t)
        t2["box_mm"] = [min(x0, x1), h2 - max(y0, y1), max(x0, x1), h2 - min(y0, y1)]
        texts.append(t2)
    o2["texts"] = texts
    return d2, o2


# ------------------------------------------------------------------ detection
def _text_stats(ocr: dict, page_h: float):
    """How many text boxes are taller than wide, and where the title/parts words sit."""
    tall = wide = 0
    anchors: list[tuple[float, float]] = []
    for t in (ocr or {}).get("texts") or []:
        b = t.get("box_mm") or [0, 0, 0, 0]
        w, h = abs(float(b[2]) - float(b[0])), abs(float(b[3]) - float(b[1]))
        if w < 0.8 and h < 0.8:
            continue
        if h > w * 1.15:
            tall += 1
        elif w > h * 1.15:
            wide += 1
        n = re.sub(r"\s+", "", str(t.get("text") or ""))
        if n in TITLE_KEYS or n in PARTS_HEADER:
            anchors.append(((float(b[0]) + float(b[2])) / 2, page_h - (float(b[1]) + float(b[3])) / 2))
    return tall, wide, anchors


def _quarter_turn(tall: int, wide: int, anchors, page_w: float, page_h: float):
    if tall + wide < MIN_TEXTS:
        return 0, "图上文字太少，判断不了方向，保持原样"
    vertical = tall > wide * 1.2
    turns = (90, 270) if vertical else (0, 180)
    best, best_score = turns[0], None
    for k in turns:
        c, s, minx, miny, w2, h2 = frame(page_w, page_h, k)
        if anchors:
            pts = [_rot(x, y, c, s) for x, y in anchors]
            cx = sum(p[0] for p in pts) / len(pts) - minx
            cy = sum(p[1] for p in pts) / len(pts) - miny
            score = math.hypot(w2 - cx, cy)      # distance to the bottom-right corner
        else:
            score = 0.0 if w2 >= h2 else 1.0     # no title words: prefer a landscape sheet
        if best_score is None or score < best_score:
            best, best_score = k, score
    if best == 0:
        return 0, f"文字已是横排（竖 {tall} / 横 {wide}），标题栏位置正常"
    return best, f"文字{'竖排' if vertical else '横排'}（竖 {tall} / 横 {wide}），按标题栏位置转 {best}°"


def detect_skew(drawing: dict) -> tuple[float, float]:
    """Tilt of the axis-aligned lines in degrees, and the share of length that supports it."""
    s4 = c4 = total = axis = 0.0
    for seg in G.entity_segments(drawing.get("entities") or []):
        ax, ay = seg["a"]
        bx, by = seg["b"]
        length = math.hypot(bx - ax, by - ay)
        if length < 3.0:
            continue
        total += length
        ang = math.degrees(math.atan2(by - ay, bx - ax)) % 90.0
        if ang > 45.0:
            ang -= 90.0
        if abs(ang) > 6.0:
            continue                              # a real diagonal, not a tilted axis
        axis += length
        r = math.radians(4.0 * ang)               # period 90 degrees
        s4 += length * math.sin(r)
        c4 += length * math.cos(r)
    if total <= 0 or axis < SKEW_SUPPORT * total:
        return 0.0, (axis / total if total else 0.0)
    return math.degrees(math.atan2(s4, c4)) / 4.0, axis / total


def detect(drawing: dict, ocr: dict) -> dict:
    """What has to be rotated, and why. The angle is the counter-clockwise turn to apply."""
    page_w, page_h = float(drawing["bbox"][2]), float(drawing["bbox"][3])
    tall, wide, anchors = _text_stats(ocr, page_h)
    quarter, why = _quarter_turn(tall, wide, anchors, page_w, page_h)
    skew, support = detect_skew(drawing)
    used_skew = skew if abs(skew) >= SKEW_MIN and support >= SKEW_SUPPORT else 0.0
    angle = quarter - used_skew
    if used_skew:
        why += f"；直线整体倾斜 {skew:+.2f}°（{support * 100:.0f}% 的线长支持），反向转正"
    return {
        "angle": round(angle, 3),
        "quarter_turn": quarter,
        "skew_deg": round(skew, 3),
        "skew_support": round(support, 3),
        "text_boxes_tall": tall,
        "text_boxes_wide": wide,
        "reason": why,
        "applied": abs(angle) >= 1e-6,
    }


def straighten(drawing: dict, ocr: dict) -> tuple[dict, dict, dict]:
    """Detect and apply. Returns the corrected sheet, the corrected OCR and the report."""
    report = detect(drawing, ocr)
    if not report["applied"]:
        return drawing, ocr, report
    d2, o2 = apply(drawing, ocr, report["angle"])
    return d2, o2, report
