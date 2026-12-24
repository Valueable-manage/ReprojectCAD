"""Measure the outline of each view on a sheet, in pixels (no model involved).

A model that reads a picture can borrow a size from the wrong direction (the
height of the front view becomes the width of the part). Nothing in its answer
shows that, but the drawing does: the three views are projections of one solid,
so the outline of every view has the proportions of two of the three overall
sizes. This module measures those outlines so the proportions can be checked.

The outline is taken as the largest rectangle whose four sides are drawn with
long straight runs: dimension lines are thinner and do not close a rectangle
with the part, and a stepped or curved outline simply fails the test, which is
why a view is only trusted when that rectangle covers most of the ink of the
view. Nothing here calls a model.
"""
from __future__ import annotations

from pathlib import Path

_MIN_RUN = 20        # px - shorter strokes are text, arrowheads and hatching
_SIDES = 14          # longest runs considered per direction
_CONFIDENCE = 0.55   # the rectangle must cover this share of the view's ink box


def _runs(line) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for i, v in enumerate(line):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= _MIN_RUN:
                out.append((start, i - 1))
            start = None
    if start is not None and len(line) - start >= _MIN_RUN:
        out.append((start, len(line) - 1))
    return out


def _largest_rectangle(dark):
    """The largest rectangle whose four sides are covered by long runs."""
    h_rows = [_runs(dark[y]) for y in range(dark.shape[0])]
    v_cols = [_runs(dark[:, x]) for x in range(dark.shape[1])]

    def longest(runs):
        return max((b - a for a, b in runs), default=0)

    def side_h(y, x0, x1):
        for yy in (y - 1, y, y + 1):
            if 0 <= yy < len(h_rows):
                for a, b in h_rows[yy]:
                    if a <= x0 + 3 and b >= x1 - 3:
                        return True
        return False

    def side_v(x, y0, y1):
        for xx in (x - 1, x, x + 1):
            if 0 <= xx < len(v_cols):
                for a, b in v_cols[xx]:
                    if a <= y0 + 3 and b >= y1 - 3:
                        return True
        return False

    ys = sorted(range(len(h_rows)), key=lambda y: -longest(h_rows[y]))[:_SIDES]
    xs = sorted(range(len(v_cols)), key=lambda x: -longest(v_cols[x]))[:_SIDES]
    best = None
    for i, y0 in enumerate(ys):
        for y1 in ys[i + 1:]:
            ya, yb = min(y0, y1), max(y0, y1)
            if yb - ya < 15:
                continue
            for j, x0 in enumerate(xs):
                for x1 in xs[j + 1:]:
                    xa, xb = min(x0, x1), max(x0, x1)
                    if xb - xa < 15:
                        continue
                    if not (side_h(ya, xa, xb) and side_h(yb, xa, xb)
                            and side_v(xa, ya, yb) and side_v(xb, ya, yb)):
                        continue
                    area = (xb - xa) * (yb - ya)
                    if best is None or area > best[0]:
                        best = (area, xa, ya, xb - xa, yb - ya)
    return best[1:] if best else None


def _ink_box(dark):
    """Bounding box of the closed regions of the view (an upper bound of the outline)."""
    try:
        import cv2
    except (ImportError, OSError):
        return None
    contours, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    holes = []
    for i, c in enumerate(contours):
        if hier[0][i][3] == -1:          # only the enclosed regions
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 8 or h < 8:
            continue
        holes.append((cv2.contourArea(c), x, y, w, h))
    if not holes:
        return None
    top = max(h[0] for h in holes)
    keep = [h for h in holes if h[0] >= 0.25 * top]
    x0 = min(h[1] for h in keep)
    y0 = min(h[2] for h in keep)
    x1 = max(h[1] + h[3] for h in keep)
    y1 = max(h[2] + h[4] for h in keep)
    return (x0, y0, x1 - x0, y1 - y0)


def measure_crop(gray) -> dict | None:
    """Outline of the part in one view crop: {w, h, ratio, confident} in pixels."""
    try:
        import numpy as np
    except (ImportError, OSError):
        return None
    arr = np.asarray(gray)
    if arr.ndim != 2 or arr.size == 0:
        return None
    dark = (arr < 170).astype(np.uint8)
    rect = _largest_rectangle(dark)
    if rect is None:
        return None
    _, _, w, h = rect
    if w < 20 or h < 20:
        return None
    ink = _ink_box(dark)
    cover = (w * h) / float(ink[2] * ink[3]) if ink and ink[2] and ink[3] else 0.0
    return {"w": int(w), "h": int(h), "ratio": w / float(h),
            "confident": bool(cover >= _CONFIDENCE)}


def measure(preview: Path, views) -> list[dict]:
    """Outline of every picture view, read from the sheet at its printed size."""
    out: list[dict] = []
    try:
        from PIL import Image
        import numpy as np
    except (ImportError, OSError):
        return out
    if not Path(preview).is_file():
        return out
    with Image.open(preview) as im:
        page = im.convert("L")
        for v in views or []:
            if not v.get("picture"):
                continue
            box = v.get("box_px") or []
            if len(box) != 4:
                continue
            try:
                m = measure_crop(page.crop(tuple(box)))
            except Exception:
                m = None
            if m:
                out.append({"label": str(v.get("label") or ""), **m})
    return out
