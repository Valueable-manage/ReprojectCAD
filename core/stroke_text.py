"""Tell lettering that was exported as strokes from the lines of the part.

Many CAD systems plot text with stroke fonts: the PDF then holds no text at all, and an
ordinary sheet turns into thousands of tiny polylines. Left among the outlines they form
false views and spoil the scale. A label is recognised from its layout only - several
glyphs of one height, on one baseline, close together - and nothing here is deleted: the
strokes only get their own line style ("g") and the number of their label, so the sheet
still shows them. What a label says is read by the local OCR, from a clean and upright
picture of its strokes alone: no line crosses it and vertical text is not a special case.
"""
from __future__ import annotations

import math
from collections import defaultdict

STYLE = "g"
MAX_SIZE = 9.0            # paper mm: larger strokes are never lettering
MIN_HEIGHT, MAX_HEIGHT = 1.0, 8.0
SAME_HEIGHT = 0.10        # glyphs of one label differ by less than this share of their height
MAX_GAP = 1.5             # gap between two glyphs, in glyph heights
MAX_STROKES = 7           # a hatched section has more lines than any character
MIN_LABELS = 5            # fewer labels than this: not a sheet with stroked lettering


def _points(e):
    if e["t"] == "L":
        x0, y0, x1, y1 = e["p"]
        return [(x0, y0), (x1, y1)]
    if e["t"] == "P":
        return e["pts"] + (e["pts"][:1] if e.get("closed") else [])
    if e["t"] in ("C", "A"):
        a0, a1 = e.get("a", (0.0, 360.0))
        sweep = (a1 - a0) % 360 or 360.0
        n = max(3, int(sweep / 20) + 1)
        return [(e["c"][0] + e["r"] * math.cos(math.radians(a0 + sweep * i / n)),
                 e["c"][1] + e["r"] * math.sin(math.radians(a0 + sweep * i / n))) for i in range(n + 1)]
    return []


def _box(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _union(boxes):
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


class _Groups:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        self.parent[self.find(i)] = self.find(j)

    def rows(self):
        out = defaultdict(list)
        for i in range(len(self.parent)):
            out[self.find(i)].append(i)
        return list(out.values())


def _neighbours(boxes, reach):
    """Pairs of boxes no further apart than *reach*, found through a grid."""
    cells = defaultdict(list)
    for i, b in enumerate(boxes):
        for cx in range(int((b[0] - reach) // 10), int((b[2] + reach) // 10) + 1):
            for cy in range(int((b[1] - reach) // 10), int((b[3] + reach) // 10) + 1):
                cells[cx, cy].append(i)
    seen = set()
    for rows in cells.values():
        for k, i in enumerate(rows):
            for j in rows[k + 1:]:
                if (i, j) not in seen:
                    seen.add((i, j))
                    a, b = boxes[i], boxes[j]
                    if (max(a[0], b[0]) - min(a[2], b[2]) <= reach
                            and max(a[1], b[1]) - min(a[3], b[3]) <= reach):
                        yield i, j


def _rectangle(points):
    """An axis-parallel rectangle: a small plate or bar section, not a letter."""
    if len(points) != 5 or math.dist(points[0], points[-1]) > 1e-6:
        return False
    return all(min(abs(a[0] - b[0]), abs(a[1] - b[1])) < 0.02 for a, b in zip(points, points[1:]))


def _crosses(a, b, box):
    """Does the segment a-b pass through the box?"""
    lo, hi = 0.0, 1.0
    for p, q, low, high in ((a[0], b[0], box[0], box[2]), (a[1], b[1], box[1], box[3])):
        d = q - p
        if abs(d) < 1e-9:
            if not low <= p <= high:
                return False
            continue
        t0, t1 = sorted(((low - p) / d, (high - p) / d))
        lo, hi = max(lo, t0), min(hi, t1)
        if lo > hi:
            return False
    return True


class _Glyph:
    free = True               # no long line of the drawing runs into it

    def __init__(self, members, strokes, boxes):
        self.members = members
        self.box = _union([boxes[i] for i in members])
        x0, y0, _, _ = self.box
        rows = [strokes[i] for i in members]
        directions = {round(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180 / 15) % 12
                      for pts in rows for a, b in zip(pts, pts[1:]) if math.dist(a, b) > 0.05}
        # one straight stroke is a hatch line or a dash as often as an "I" or a "1"
        self.letter = len(directions) >= 2 and not (len(rows) == 1 and _rectangle(rows[0]))
        self.shape = tuple(sorted(tuple((round((p[0] - x0) / 0.15), round((p[1] - y0) / 0.15)) for p in pts)
                                  for pts in rows))

    def span(self, upright):
        """(along, across) ranges of the reading direction."""
        x0, y0, x1, y1 = self.box
        return ((x0, x1), (y0, y1)) if upright else ((y0, y1), (x0, x1))


def _labels(glyphs, upright):
    """Glyph indices of every line of text running in one direction."""
    usable = []
    for i, g in enumerate(glyphs):
        (a0, a1), (c0, c1) = g.span(upright)
        if len(g.members) <= MAX_STROKES and MIN_HEIGHT <= c1 - c0 <= MAX_HEIGHT and a1 - a0 <= 6 * (c1 - c0):
            usable.append(i)
    groups = _Groups(len(usable))
    for m, n in _neighbours([glyphs[i].box for i in usable], MAX_HEIGHT * MAX_GAP):
        (a0, a1), (c0, c1) = glyphs[usable[m]].span(upright)
        (b0, b1), (d0, d1) = glyphs[usable[n]].span(upright)
        height = max(c1 - c0, d1 - d0)
        if (abs(c0 - d0) <= SAME_HEIGHT * height and abs(c1 - d1) <= SAME_HEIGHT * height
                and max(a0, b0) - min(a1, b1) <= MAX_GAP * height):
            groups.join(m, n)
    out = []
    for row in groups.rows():
        ids = [usable[k] for k in row]
        # a row of identical shapes is a pattern of the part (rungs, bolts, slots), not a word
        if (len(ids) >= 2 and any(glyphs[i].letter for i in ids)
                and sum(glyphs[i].free for i in ids) >= 0.5 * len(ids)
                and len({glyphs[i].shape for i in ids}) >= 2):
            out.append(ids)
    return out


def mark(entities: list[dict]) -> int:
    """Give stroked lettering its own style; returns the number of labels found."""
    rows, long = [], []
    for e in entities:
        if e["t"] not in ("L", "P", "C", "A"):
            continue
        pts = _points(e)
        if len(pts) < 2:
            continue
        b = _box(pts)
        if max(b[2] - b[0], b[3] - b[1]) > MAX_SIZE:
            long += [(p, q) for p, q in zip(pts, pts[1:]) if p != q]
        elif e["s"] in ("v", "d"):
            rows.append((e, pts, b))
    strokes, boxes = [r[1] for r in rows], [r[2] for r in rows]
    groups = _Groups(len(rows))
    for i, j in _neighbours(boxes, 0.03):
        if abs(rows[i][0].get("w", 0) - rows[j][0].get("w", 0)) < 0.02:
            groups.join(i, j)
    glyphs = [_Glyph(ids, strokes, boxes) for ids in groups.rows()]
    glyphs = [g for g in glyphs if max(g.box[2] - g.box[0], g.box[3] - g.box[1]) <= 6 * MAX_HEIGHT]
    for g in glyphs:
        x0, y0, x1, y1 = g.box
        g.free = not any(max(a[0], b[0]) >= x0 and min(a[0], b[0]) <= x1 and max(a[1], b[1]) >= y0
                         and min(a[1], b[1]) <= y1 and _crosses(a, b, g.box) for a, b in long)

    found = [(ids, upright) for upright in (True, False) for ids in _labels(glyphs, upright)]
    if len(found) < MIN_LABELS:
        return 0
    # the letters of a table line up in columns too: each one belongs to its longest label
    labels, taken = [], {}
    for ids, upright in sorted(found, key=lambda row: -len(row[0])):
        ids = [i for i in ids if i not in taken]
        if len(ids) >= 2:
            taken.update((i, len(labels)) for i in ids)
            labels.append((ids, upright))
    lettering = set()
    sizes = defaultdict(int)
    areas = []
    for ids, upright in labels:
        lettering.update(ids)
        box = _union([glyphs[i].box for i in ids])
        height = box[3] - box[1] if upright else box[2] - box[0]
        weight = rows[glyphs[ids[0]].members[0]][0].get("w", 0)
        sizes[round(height, 1), weight] += 1
        along, across = (0.7 * height, 0.3 * height) if upright else (0.3 * height, 0.7 * height)
        areas.append((box[0] - along, box[1] - across, box[2] + along, box[3] + across, 1.6 * height))
    # single characters: a letter shape of a size this sheet's labels use
    common = [key for key, n in sizes.items() if n >= 3]
    for i, g in enumerate(glyphs):
        if i in lettering or not g.letter or not g.free or len(g.members) > MAX_STROKES:
            continue
        weight = rows[g.members[0]][0].get("w", 0)
        w, h = g.box[2] - g.box[0], g.box[3] - g.box[1]
        if any(abs(size - height) <= 0.06 * height and weight == pen and 0.25 * height <= other <= 1.2 * height
               for height, pen in common for size, other in ((h, w), (w, h))):
            lettering.add(i)
    # commas, minus signs, small letters and brackets lie inside the line of text they belong to
    for i, g in enumerate(glyphs):
        if i in taken or not (g.free or i in lettering):
            continue
        near = [(math.dist(((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((g.box[0] + g.box[2]) / 2, (g.box[1] + g.box[3]) / 2)), n)
                for n, a in enumerate(areas) if a[0] <= g.box[0] and a[1] <= g.box[1] and g.box[2] <= a[2]
                and g.box[3] <= a[3] and max(g.box[2] - g.box[0], g.box[3] - g.box[1]) <= a[4]]
        if near:
            lettering.add(i)
            taken[i] = min(near)[1]
    for i in lettering:
        for k in glyphs[i].members:
            rows[k][0]["s"] = STYLE
            if i in taken:
                rows[k][0]["label"] = [taken[i], 0 if labels[taken[i]][1] else 90]
    return len(labels)


def pictures(entities: list[dict], height: int = 30) -> list[tuple[list[float], int, object]]:
    """(box in sheet coordinates, turn in degrees, upright picture) of every label."""
    from PIL import Image, ImageDraw

    groups = defaultdict(list)
    for e in entities:
        if e.get("s") == STYLE and e.get("label"):
            groups[tuple(e["label"])].append(_points(e))
    out = []
    for (_, turn), strokes in sorted(groups.items()):
        x0, y0, x1, y1 = _union([_box(pts) for pts in strokes])
        # vertical text on a drawing reads from the bottom to the top
        flat = [[(p[0] - x0, y1 - p[1]) if not turn else (p[1] - y0, p[0] - x0) for p in pts] for pts in strokes]
        w, h = (x1 - x0, y1 - y0) if not turn else (y1 - y0, x1 - x0)
        if h <= 0 or w / h > 60:
            continue
        k, pad = height / h, 10
        image = Image.new("RGB", (int(w * k) + 2 * pad, height + 2 * pad), "white")
        draw = ImageDraw.Draw(image)
        for pts in flat:
            draw.line([(pad + x * k, pad + y * k) for x, y in pts], fill="black", width=3, joint="curve")
        out.append(([x0, y0, x1, y1], turn, image))
    return out


DASH_MAX = 16.0           # paper mm: the longest dash of a chain line
DASH_GAP = (0.2, 2.2)
MIN_DASHES = 4


def join_dashes(entities: list[dict]) -> list[dict]:
    """Rebuild dashed and chain lines that were exported as loose segments.

    Four or more collinear strokes of one pen with even gaps are one line, provided their
    ends are free: the ends of a row of bars line up in the same way, but there every end
    meets the side of its bar. Equal dashes give a hidden line, mixed ones a centre line.
    """
    rows = [e for e in entities if e["t"] == "L" and e["s"] in ("v", "d")
            and 0.3 <= math.dist(e["p"][:2], e["p"][2:]) <= DASH_MAX]
    if len(rows) < MIN_DASHES:
        return entities
    ends = defaultdict(int)
    for e in entities:
        if e["t"] in ("L", "P") and e["s"] != STYLE:
            for x, y in _points(e):
                ends[round(x / 0.1), round(y / 0.1)] += 1

    def free(point):
        x, y = round(point[0] / 0.1), round(point[1] / 0.1)
        return sum(ends[x + i, y + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) <= 1

    groups = _Groups(len(rows))
    for i, j in _neighbours([_box(_points(e)) for e in rows], DASH_GAP[1]):
        if abs(rows[i].get("w", 0) - rows[j].get("w", 0)) >= 0.02:
            continue
        points = _points(rows[i]) + _points(rows[j])
        a, b = max(((p, q) for p in points for q in points), key=lambda pq: math.dist(*pq))
        length = math.dist(a, b)
        off = max(abs((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / length for p in points)
        gap = length - sum(math.dist(*_points(rows[k])) for k in (i, j))
        if off <= 0.04 and DASH_GAP[0] <= gap <= DASH_GAP[1]:
            groups.join(i, j)
    drop, joined = set(), []
    for ids in groups.rows():
        if len(ids) < MIN_DASHES:
            continue
        points = [p for i in ids for p in _points(rows[i])]
        a, b = max(((p, q) for p in points for q in points), key=lambda pq: math.dist(*pq))
        ux, uy = (b[0] - a[0]) / math.dist(a, b), (b[1] - a[1]) / math.dist(a, b)
        spans = sorted(tuple(sorted((p[0] - a[0]) * ux + (p[1] - a[1]) * uy for p in _points(rows[i]))) for i in ids)
        gaps = sorted(n[0] - m[1] for m, n in zip(spans, spans[1:]))
        middle = gaps[len(gaps) // 2]
        if gaps[0] <= 0 or sum(abs(g - middle) <= 0.35 * middle + 0.1 for g in gaps) < 0.75 * len(gaps):
            continue
        if sum(free(p) for p in points) < 0.75 * len(points):
            continue
        inner = sorted(n - m for m, n in spans[1:-1])
        chain = inner[-1] > 1.8 * inner[0] and sum(v < 0.6 * inner[-1] for v in inner) >= 0.25 * len(inner)
        first = min(ids, key=lambda i: entities.index(rows[i]))
        drop.update(id(rows[i]) for i in ids if i != first)
        rows[first].update(p=[*a, *b], s="c" if chain else "h", dashes=len(ids))
        joined.append(rows[first])
    return [e for e in entities if id(e) not in drop] if joined else entities
