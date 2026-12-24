"""What the picture of a view shows about one outline: is it drawn, what shape has it, where is it repeated.

Only the drawn lines are looked at. Nothing here knows what the item is, and every tolerance is a few widths of a
line or a share of the thing that is measured, so it holds for a bracket as for a ship and for every scale.
"""
from __future__ import annotations

import math

NEAR = 2                  # pixels a line may lie beside the place where it is expected
DRAWN = 0.8               # share of an outline that has to be on a line; dashes count half


def _np():
    import numpy as np
    return np


def joined(dark, near=None):
    """(level, upright) lines with the gaps of dashes closed, each in its own direction only.

    Only strokes are joined, to each other and to the line they lead to: two upright lines close together must
    not grow into a level one.
    """
    import cv2
    np = _np()
    gap, dash = max(9, round(0.007 * max(dark.shape if near is None else near))) | 1, 9
    out = []
    for grid in (dark, dark.T):
        grid = np.ascontiguousarray(grid)
        strokes = cv2.morphologyEx(grid, cv2.MORPH_OPEN, np.ones((1, dash), np.uint8))
        # room at the border, or a stroke that ends there would be joined to it
        wide = cv2.copyMakeBorder(grid, 0, 0, gap, gap, cv2.BORDER_CONSTANT, value=0)
        filled = cv2.morphologyEx(wide, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))[:, gap:-gap]
        # keep the runs that hold a stroke
        flat = np.pad(filled, ((0, 0), (1, 1))).ravel().astype(np.int8)
        run = np.cumsum(np.diff(flat, prepend=0) == 1)
        held = np.zeros(run[-1] + 1, bool)
        held[run[np.pad(strokes, ((0, 0), (1, 1))).ravel() > 0]] = True
        kept = (held[run] & (flat > 0)).reshape(grid.shape[0], -1)[:, 1:-1].astype(np.uint8)
        out.append(np.ascontiguousarray(kept if len(out) == 0 else kept.T))
    return out


class Ink:
    """The dark pixels of a sheet, prepared for asking whether something is drawn at a place."""

    def __init__(self, dark):
        import cv2
        np = _np()
        self.dark = dark
        self.high, self.wide = dark.shape
        near = cv2.dilate(dark, np.ones((2 * NEAR + 1, 2 * NEAR + 1), np.uint8))
        # a dashed line is a line
        level, upright = (cv2.dilate(g, np.ones((2 * NEAR + 1, 2 * NEAR + 1), np.uint8)) | near for g in joined(dark))
        self.near, self.level, self.upright = near, level, upright

    def along(self, axis, at, lo, hi):
        """Share of the straight line at *at* from *lo* to *hi* that is drawn. axis 0: a level line, 1: an upright one."""
        np = _np()
        at, lo, hi = round(at), round(min(lo, hi)), round(max(lo, hi))
        grid = self.level if axis == 0 else self.upright
        limit, long = (self.high, self.wide) if axis == 0 else (self.wide, self.high)
        if not 0 <= at < limit:
            return 0.0
        lo, hi = max(0, lo), min(long - 1, hi)
        if hi - lo < 1:
            return float(self.near[(at, lo) if axis == 0 else (lo, at)]) if hi >= lo else 0.0
        row = grid[at, lo:hi + 1] if axis == 0 else grid[lo:hi + 1, at]
        return float(np.mean(row))

    def path(self, points):
        """Share of a closed line through *points* that is drawn."""
        np = _np()
        hit = total = 0.0
        for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
            long = math.dist((x0, y0), (x1, y1))
            if long < 1:
                continue
            if abs(y1 - y0) < 0.02 * long:
                share = self.along(0, (y0 + y1) / 2, x0, x1)
            elif abs(x1 - x0) < 0.02 * long:
                share = self.along(1, (x0 + x1) / 2, y0, y1)
            else:
                n = max(2, int(long))
                xs = np.clip(np.linspace(x0, x1, n).round().astype(int), 0, self.wide - 1)
                ys = np.clip(np.linspace(y0, y1, n).round().astype(int), 0, self.high - 1)
                share = float(self.near[ys, xs].mean())
            hit, total = hit + share * long, total + long
        return hit / total if total else 0.0

    def ring(self, x, y, r):
        """Share of a circle that is drawn."""
        np = _np()
        turn = np.linspace(0, 2 * math.pi, max(60, int(4 * r)), endpoint=False)
        xs, ys = (x + r * np.cos(turn)).round().astype(int), (y + r * np.sin(turn)).round().astype(int)
        fair = (xs >= 0) & (xs < self.wide) & (ys >= 0) & (ys < self.high)
        return float((self.near[ys.clip(0, self.high - 1), xs.clip(0, self.wide - 1)] * fair).mean())

    def box(self, b):
        return self.path([(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])


# ------------------------------------------------------------------ the shape inside a box
def outline(ink, box):
    """The outline that fills a box when it is no plain rectangle: corner points in pixels, or None.

    Seen from outside, everything that can be reached from the edge of the box without crossing a line does not
    belong to the part. What is left is its shape. It counts only when nearly all of it is really drawn.
    """
    import cv2
    np = _np()
    x0, y0, x1, y1 = (round(v) for v in box)
    # a little more than the box, so that the lines it stands on are inside as a whole
    x0, y0, x1, y1 = max(x0 - 4, 0), max(y0 - 4, 0), min(x1 + 4, ink.wide - 1), min(y1 + 4, ink.high - 1)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if min(w, h) < 20:
        return None
    best = None
    bare = ink.dark[y0:y1 + 1, x0:x1 + 1]
    # the lines of a part end at the part: what runs on beyond the box belongs to something else
    clear = bare.copy()
    for n, grid in enumerate((ink.dark, ink.dark.T)):
        a0, b0, a1, b1 = (x0, y0, x1, y1) if n == 0 else (y0, x0, y1, x1)
        for at in range(b0 + 10, b1 - 9):
            row = grid[at]
            if a0 - 10 < 0 or a1 + 10 >= len(row):
                break
            for inner, outer in ((slice(a0, a0 + 24), slice(a0 - 10, a0)), (slice(a1 - 23, a1 + 1), slice(a1 + 1, a1 + 11))):
                if row[inner].all() and row[outer].all():
                    # follow it to where it ends inside
                    whole = row[a0:a1 + 1]
                    stop = np.flatnonzero(whole == 0)
                    lo, hi = (0, stop[0] if len(stop) else len(whole)) if inner.start == a0 else (stop[-1] + 1 if len(stop) else 0, len(whole))
                    (clear if n == 0 else clear.T)[at - b0, lo:hi] = 0
    walls = [bare]
    for base in ([bare, clear] if (clear != bare).any() else [bare]):
        level, upright = joined(base, ink.dark.shape)
        rest = cv2.dilate(base & ~(cv2.dilate(level | upright, np.ones((3, 3), np.uint8))), np.ones((2, 2), np.uint8))
        gap = max(9, round(0.007 * max(ink.high, ink.wide)))
        # slanted and round dashes: whatever is no straight stroke is joined with a round brush
        rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))
        whole = base | level | upright | rest
        # the last pixels between a slanted dash and the corner it leads to
        walls += [whole, cv2.morphologyEx(whole, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))]
    for wall in walls:
        for part in _faces(wall):
            found, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ring = max(found, key=cv2.contourArea)
            area = cv2.contourArea(ring)
            a, b, c, d = cv2.boundingRect(ring)
            slack = 12 + 0.02 * max(w, h)
            if area > 0.96 * (w - 8) * (h - 8) or c < w - slack or d < h - slack or area < 0.03 * w * h:
                continue
            points = [(float(p[0][0]), float(p[0][1])) for p in cv2.approxPolyDP(ring, max(3.0, 0.008 * max(w, h)), True)]
            points = _square([(px + x0, py + y0) for px, py in points], max(3.0, 0.012 * max(w, h)))
            if len(points) < 3:
                continue
            share = ink.path(points)
            if best is None or share > best[0] + 0.03:
                best = (share, points)
    return best[1] if best and best[0] >= DRAWN else None


def _faces(wall):
    """Shapes that may be the part in a box: the one surface that reaches all its sides, and all that is not outside."""
    import cv2
    np = _np()
    h, w = wall.shape
    room = np.zeros((h + 2, w + 2), np.uint8)               # one ring of free pixels round the box
    room[1:-1, 1:-1] = wall
    cv2.floodFill(room, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    inside = (room[1:-1, 1:-1] != 2).astype(np.uint8)
    pen = max(3, min(9, min(w, h) // 6)) | 1
    grow = np.ones((3, 3), np.uint8)
    # a surface: the paper between its lines, seen from the front nothing divides it
    n, label, stats, _ = cv2.connectedComponentsWithStats(((wall == 0) & (inside > 0)).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_WIDTH] >= w - 24 and stats[i, cv2.CC_STAT_HEIGHT] >= h - 24:
            yield cv2.dilate((label == i).astype(np.uint8), grow, iterations=2)
    # everything inside; a line that merely runs through an empty corner is thin and goes away
    shape = cv2.morphologyEx(inside, cv2.MORPH_OPEN, np.ones((pen, pen), np.uint8))
    n, label, stats, _ = cv2.connectedComponentsWithStats(shape, connectivity=4)
    if n > 1:
        yield (label == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def _square(points, slack):
    """Nearly level and nearly upright sides made exactly so; corners that lie on one line dropped."""
    pts = [list(p) for p in points]
    for axis in (0, 1):
        n = len(pts)
        for i in range(n):
            p, q = pts[i], pts[(i + 1) % n]
            if abs(p[axis] - q[axis]) <= slack and abs(p[1 - axis] - q[1 - axis]) > 2 * abs(p[axis] - q[axis]):
                p[axis] = q[axis] = (p[axis] + q[axis]) / 2
    out = []
    for i, p in enumerate(pts):
        a, b = pts[i - 1], pts[(i + 1) % len(pts)]
        cross = abs((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
        if cross > slack * max(math.dist(a, b), 1) * 0.5 and math.dist(a, p) > 1:
            out.append((p[0], p[1]))
    return out


# ------------------------------------------------------------------ the same thing again
def again(ink, box, view, most, *, circle=False, points=None):
    """Other places of a view where the same outline is drawn: [(dx, dy, how well)] in pixels; there may be more than the *most* wanted.

    The whole outline has to be there again and has to end there: a rectangle between two long lines is not a copy.
    """
    import cv2
    np = _np()
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 2 and h < 2 or most < 1:
        return []
    pad = 6
    size = (round(h) + 2 * pad + 1, round(w) + 2 * pad + 1)
    line, out = np.zeros(size, np.float32), np.zeros(size, np.float32)
    shift = lambda x, y: (round(x - x0) + pad, round(y - y0) + pad)
    if circle:
        middle, r = shift((x0 + x1) / 2, (y0 + y1) / 2), round((w + h) / 4)
        cv2.circle(line, middle, r, 1.0, 1)
        cv2.circle(out, middle, r + 5, 1.0, 1)
        cv2.circle(out, middle, max(r - 5, 1), 1.0, 1)
    else:
        corners = np.array([shift(*p) for p in (points or [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])], np.int32)
        cv2.polylines(line, [corners], True, 1.0, 1)
        cv2.rectangle(out, (pad - 5, pad - 5), (pad + round(w) + 5, pad + round(h) + 5), 1.0, 1)
        if points is None and min(w, h) > 14:
            cv2.rectangle(out, (pad + 5, pad + 5), (pad + round(w) - 5, pad + round(h) - 5), 1.0, 1)
    a, b, c, d = (round(v) for v in (max(view[0] - pad, 0), max(view[1] - pad, 0), min(view[2] + pad, ink.wide - 1), min(view[3] + pad, ink.high - 1)))
    area = ink.near[b:d + 1, a:c + 1].astype(np.float32)
    bare = ink.dark[b:d + 1, a:c + 1].astype(np.float32)
    if area.shape[0] < size[0] or area.shape[1] < size[1]:
        return []
    hit = cv2.matchTemplate(area, line / line.sum(), cv2.TM_CCORR)
    stray = cv2.matchTemplate(bare, out / max(out.sum(), 1), cv2.TM_CCORR)
    ox, oy = round(x0) - pad - a, round(y0) - pad - b
    if not (0 <= oy < hit.shape[0] and 0 <= ox < hit.shape[1]):
        return []
    own = float(stray[max(oy - 1, 0):oy + 2, max(ox - 1, 0):ox + 2].min())
    score = hit - 1.2 * np.maximum(0, stray - own)
    mine = float(hit[max(oy - 2, 0):oy + 3, max(ox - 2, 0):ox + 3].max())
    if mine < 0.5:
        return []                                               # the first one is hardly drawn: nothing to compare with
    need = mine - 0.12                                          # the others are drawn the way the first one is
    good = np.argwhere(score >= need)
    if not len(good):
        return []
    good = good[np.argsort(-score[good[:, 0], good[:, 1]])][:200000]
    # one line away in both directions is still the same piece
    apart = lambda dx, dy: abs(dx) >= max(0.8 * w, 3 * pad) or abs(dy) >= max(0.8 * h, 3 * pad)

    def middle(x, y):
        """The middle of the plateau of equal scores round a place."""
        m = score[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
        ys, xs = np.nonzero(m >= m.max() - 0.01)
        return max(x - 3, 0) + float(xs.mean()) - ox, max(y - 3, 0) + float(ys.mean()) - oy, float(m.max())

    def pick(rows, room, taken):
        """The best places of a list that are not one and the same."""
        for y, x in rows:
            if len(taken) >= room:
                break
            at = middle(int(x), int(y))
            if apart(*at[:2]) and all(apart(at[0] - q[0], at[1] - q[1]) for q in taken):
                taken.append(at)
        return taken

    # equal parts stand in line with each other: first those level with or below the known one, then those that close
    # the rows and columns these make, and only then whatever else looks the same
    dx, dy = good[:, 1] - ox, good[:, 0] - oy
    inline = (np.abs(dx) <= 3) | (np.abs(dy) <= 3)
    found = pick(good[inline], 400, [])
    cols, rows = [q[0] for q in found if abs(q[1]) <= 4], [q[1] for q in found if abs(q[0]) <= 4]
    if cols and rows:
        grid = np.isin(dx, [round(c) + e for c in cols for e in (-2, -1, 0, 1, 2)]) & np.isin(dy, [round(r) + e for r in rows for e in (-2, -1, 0, 1, 2)])
        found = pick(good[grid], 400, found)
    if len(found) < most:
        found = pick(good, 4 * most, found)
    return [(x if abs(x) > 1.5 else 0.0, y if abs(y) > 1.5 else 0.0, z) for x, y, z in found]


def even(found, most):
    """The part of the places that makes, with the first one at (0, 0), a full grid of most + 1 pieces; None when none does, or when
    several do equally well."""
    from itertools import combinations
    level = lambda v: sorted({0.0, *(round(q[v] / 6) * 6.0 for q in found if abs(q[1 - v]) <= 4)})
    cols, rows = level(0), level(1)
    fits = []
    has = lambda x, y: next((q for q in found if abs(q[0] - x) <= 8 and abs(q[1] - y) <= 8), None)
    for nx in range(1, most + 2):
        if (most + 1) % nx or nx > len(cols) or (most + 1) // nx > len(rows):
            continue
        ny = (most + 1) // nx
        if math.comb(len(cols) - 1, nx - 1) * math.comb(len(rows) - 1, ny - 1) > 3000:
            continue
        for xs in combinations([c for c in cols if c], nx - 1):
            for ys in combinations([r for r in rows if r], ny - 1):
                xs_, ys_ = sorted((0.0, *xs)), sorted((0.0, *ys))
                spots = [has(x, y) for x in xs_ for y in ys_ if x or y]
                if None in spots:
                    continue
                uneven = sum(max(g) / min(g) - 1 for r in (xs_, ys_) for g in [[b - a for a, b in zip(r, r[1:])]] if g)
                fits.append((round(uneven, 1) * 0.5 - sum(q[2] for q in spots) / len(spots), spots))
    fits.sort(key=lambda f: f[0])
    return fits[0][1] if fits and (len(fits) == 1 or fits[1][0] - fits[0][0] > 0.015) else None


def bore(ink, x, y, r):
    """The radius of the one circle inside a circle with the same centre, or None when there is none or more than one."""
    rows = [(q, ink.ring(x, y, q)) for q in range(max(4, round(0.15 * r)), round(r - max(4, 0.03 * r)))]
    good, last = [], None
    for q, share in rows:
        if share >= 0.9:
            if last is not None and q - last <= 2:
                good[-1].append(q)
            else:
                good.append([q])
            last = q
    return sum(good[0]) / len(good[0]) if len(good) == 1 and len(good[0]) <= 3 * (2 * NEAR + 2) else None
