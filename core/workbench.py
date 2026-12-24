"""What an AI needs to model a drawing by itself: look closer, measure, build, compare. No model is called here.

The bench knows the picture, its lines and its scale, and it keeps the parts the AI has handed in. It decides
nothing about the item: where to look, what a thing is and which shape it gets is up to the AI. What it does is
arithmetic: pixels to millimetres, a line to its exact place, the model back onto the drawing.
Coordinates of the item: X to the right, Y to the back, Z up, millimetres.
"""
from __future__ import annotations

import base64
import io
import math

from . import compare, plan as planlib, ruler, shapes, trace

LOOKS = {"front": "从前往后看（主视图）", "back": "从后往前看", "top": "从上往下看（俯视图）", "bottom": "从下往上看", "side": "从侧面看（左视图、右视图、侧面的剖视图）"}
# what goes to the right and what goes up on the paper, as (axis, sign)
FACING = {"front": ((0, 1), (2, 1)), "back": ((0, -1), (2, 1)), "top": ((0, 1), (1, 1)), "bottom": ((0, 1), (1, -1)), "left": ((1, -1), (2, 1)), "right": ((1, 1), (2, 1))}
PICTURE = 1300            # pixels of the longer side of what the AI is shown: models scale down whatever is larger
NEAR = 3                  # pixels an edge may lie beside its line
SNAP = 0.012              # share of a view a place that is pointed at may lie beside the line that is meant
SLIP = 0.003              # share of a view a coordinate handed in may be off to be put onto the line beside it
EXTRA = 0.5               # an edge nobody drew counts half: hidden edges and joints are often left out
POOR = 0.6                # share of its edges a part should have on lines in the view that shows it best
GREY, GREEN, RED, ORANGE = (150, 150, 150), (0, 150, 60), (225, 30, 30), (255, 140, 0)


class BenchError(ValueError):
    """A request that makes no sense; the text goes to the AI."""


def _np():
    import numpy as np
    return np


class View:
    """One view of the item on the sheet: where a coordinate of the item is on the picture."""

    def __init__(self, name, looks, box, right, up, k):
        self.name, self.looks, self.box, self.right, self.up, self.k = name, looks, box, right, up, k
        self.at = {right[0]: box[0], up[0]: box[3]}                             # the pixel where the coordinate is 0

    @property
    def axes(self):
        return self.right[0], self.up[0]

    def pixel(self, a, v):
        return self.at[a] + self.right[1] * v / self.k if a == self.right[0] else self.at[a] - self.up[1] * v / self.k

    def value(self, a, p):
        return (p - self.at[a]) * self.k * self.right[1] if a == self.right[0] else (self.at[a] - p) * self.k * self.up[1]

    def point(self, u, v):
        """The pixel of a point given in the order (lower axis number, higher axis number)."""
        x, y = (u, v) if self.right[0] < self.up[0] else (v, u)
        return self.pixel(self.right[0], x), self.pixel(self.up[0], y)

    def pixels(self, lo, hi):
        """[x0, y0, x1, y1] of the corners lo = [right, up], hi = [right, up]."""
        xs = sorted(self.pixel(self.right[0], v) for v in (lo[0], hi[0]))
        ys = sorted(self.pixel(self.up[0], v) for v in (lo[1], hi[1]))
        return [xs[0], ys[0], xs[1], ys[1]]


class Bench:
    def __init__(self, path, texts, *, k=None, page_mm=None):
        np = _np()
        self.path = path
        self.dark = ruler.binary(path)
        self.high, self.wide = self.dark.shape
        self.texts = [t for t in texts if t.get("box_px") and str(t.get("text") or "").strip()]
        self.ink = trace.Ink(self.dark)
        level, upright = ruler.strokes(self.dark)
        self.pen = max(1.0, float(np.median([r[3] for r in level + upright]))) if level or upright else 2.0
        self.gap = max(9, round(0.007 * max(self.high, self.wide)))
        self.level, self.upright = self._merged(level), self._merged(upright)
        self.spans = ruler.spans(self.texts, level, upright)
        found, self.fit = ruler.calibrate(self.texts, level, upright)
        self.how = f"按 {len(self.fit)} 个标注尺寸算出" if found else ""
        if k:
            self.fit, self.how = ruler.fitting(self.spans, k), "由图纸的矢量数据算出"
        elif not found:
            ratio = ruler.declared(self.texts)
            if ratio and page_mm:
                k, self.how = ratio * page_mm / self.wide, f"按图上写的比例 1:{ratio:g}，没有尺寸可以校核"
        self.k = k or found
        self.numbers = {float(n) for t in self.texts for n in ruler.numbers(t.get("text"))}
        self.views, self.parts, self.plan, self.of, self.ignored = {}, [], None, {}, []
        self.k = self.k or 1.0
        self.scaled = bool(self.how)

    # ------------------------------------------------------------------ lines
    def _merged(self, rows):
        """Strokes with the pieces of one dashed line put together: [at, from, to, thickness, share that is solid]."""
        out = []
        for at, lo, hi, thick in sorted(rows, key=lambda r: (round(r[0] / 2), r[1])):
            for r in reversed(out[-60:]):
                if abs(r[0] - at) <= 1.6 and -2 <= lo - r[2] <= self.gap:
                    r[4] += hi - lo
                    r[2] = max(r[2], hi)
                    break
            else:
                out.append([at, lo, hi, thick, hi - lo])
        return sorted([r[0], r[1], r[2], r[3], r[4] / max(r[2] - r[1], 1)] for r in out)

    def digits(self, k):
        return max(0, -math.floor(math.log10(k))) if k < 1 else 0

    def tidy(self, v, view=None):
        n = self.digits(view.k if view else self.k)
        v = round(float(v), n)
        return int(v) if n == 0 else v

    # ------------------------------------------------------------------ views and scale
    def view(self, name):
        if name in self.views:
            return self.views[name]
        raise BenchError(f"没有叫「{name}」的视图，现在有：{'、'.join(self.views) or '一个都没有，请先用 set_views'}")

    def set_views(self, rows):
        """Take the views the AI names, with boxes in percent of the sheet; lines that say how they were lined up."""
        if not isinstance(rows, list) or not rows:
            raise BenchError("views 要写成列表，每个视图一项")
        fresh, notes = {}, []
        for row in rows[:12]:
            name, looks = str(row.get("name") or "").strip(), str(row.get("looks") or "")
            if not name or looks not in LOOKS or name in fresh:
                raise BenchError(f"每个视图要有不重复的 name，looks 只能是 {'、'.join(LOOKS)}")
            if looks == "side":
                # the names "left view" and "right view" are easily mixed up; where the front of the item is drawn is not
                if row.get("front_at") not in ("left", "right"):
                    raise BenchError(f"侧面的视图「{name}」要写 front_at：主视图里朝着你的那一面，在「{name}」里画在左边（left）还是右边（right）。"
                                     "找一个只在正面凸出来的东西，看它在这个视图的哪一边")
                looks = "right" if row["front_at"] == "left" else "left"
            b = row.get("box")
            if not isinstance(b, (list, tuple)) or len(b) != 4 or not all(isinstance(v, (int, float)) for v in b) or b[2] - b[0] < 1 or b[3] - b[1] < 1:
                raise BenchError(f"视图「{name}」的 box 要写成 [左, 上, 右, 下]，单位是整张图宽高的百分比，左上角是 0,0")
            box = [min(max(v, 0), 100) / 100 * (self.wide, self.high)[n % 2] for n, v in enumerate(b)]
            view = View(name, looks, box, *FACING[looks], self.k)
            self._own_scale(view, notes)
            self._start(view)
            for a in view.axes:
                known = next((v for v in fresh.values() if a in v.axes), None)
                if known:
                    notes.append(self._line_up(view, known, a))
            fresh[name] = view
        self.views, self.ignored = fresh, []
        self._answers()
        self.rebuild()
        return notes

    def _own_scale(self, view, notes):
        b = view.box
        pad = 0.05 * max(self.high, self.wide)
        inside = lambda x, y: b[0] - pad <= x <= b[2] + pad and b[1] - pad <= y <= b[3] + pad
        texts = [t for t in self.texts if inside((t["box_px"][0] + t["box_px"][2]) / 2, (t["box_px"][1] + t["box_px"][3]) / 2)]
        level, upright = [r[:4] for r in self.level], [r[:4] for r in self.upright]
        k, fit = ruler.calibrate(texts, level, upright)
        here = sum(inside(*(((r[3] + r[4]) / 2, r[2]) if r[1] == 0 else (r[2], (r[3] + r[4]) / 2))) for r in self.fit)
        if self.scaled and k and abs(k / self.k - 1) > 0.03 and len({r[0] for r in fit}) >= 3 and len(fit) > 2 * here:
            view.k = k
            self.fit += [r for r in fit if r not in self.fit]
            notes.append(f"「{view.name}」的比例和整张图不同，已按它自己的 {len(fit)} 个标注尺寸计算")

    def _long(self, view, a, share=0.12):
        """Drawn lines across axis *a* inside a view, that are not dimension lines: [(pixel, length)]."""
        n = 0 if a == view.right[0] else 1
        x0, y0, x1, y1 = view.box
        lo, hi, p, q = (x0, x1, y0, y1) if n == 0 else (y0, y1, x0, x1)
        rows = self.upright if n == 0 else self.level
        ruled = [(r[2], r[3], r[4]) for r in self.fit if r[1] != n]
        out = []
        for at, a0, a1, *_ in rows:
            size = min(a1, q) - max(a0, p)
            if lo <= at <= hi and size > share * (q - p) and not any(abs(at - w) < 3 and a0 <= v and a1 >= u for w, u, v in ruled):
                out.append((at, size))
        return out

    def _start(self, view):
        """Coordinates start at the first long line of the item, so that they are small positive numbers."""
        for a in view.axes:
            rows = self._long(view, a, 0.3) or self._long(view, a, 0.1)
            first = view.right[1] > 0 if a == view.right[0] else view.up[1] < 0
            if rows:
                view.at[a] = (min if first else max)(r[0] for r in rows)
            else:
                view.at[a] = view.box[0 if first else 2] if a == view.right[0] else view.box[1 if first else 3]

    def _line_up(self, view, known, a):
        """Give a view the coordinates of a view that shows the same direction: from the lines both have."""
        new = [(view.value(a, p), n / max(view.box[3] - view.box[1], view.box[2] - view.box[0])) for p, n in self._long(view, a, 0.04)]
        old = [(known.value(a, p), n / max(known.box[3] - known.box[1], known.box[2] - known.box[0])) for p, n in self._long(known, a, 0.04)]
        near = 3 * max(view.k, known.k)

        def worth(shift):
            return sum(min(n, max((m for w, m in old if abs(v + shift - w) <= near), default=0)) for v, n in new)
        tries = {round((w - v) / near) * near: None for v, _ in new for w, _ in old}
        best = max(((worth(s), s) for s in tries), default=(0, 0))
        # views on one sheet mostly stand in line with each other
        same = (a == view.right[0]) == (a == known.right[0]) and abs(view.k / known.k - 1) < 0.01
        straight = None
        if same:
            sign = (view.right[1], known.right[1]) if a == view.right[0] else (view.up[1], known.up[1])
            if sign[0] == sign[1]:
                straight = known.value(a, view.at[a])
        axis = "XYZ"[a]
        if straight is not None and worth(straight) >= 0.5 * best[0]:
            shift, how = straight, "按图面位置"
        elif best[0] > 0:
            pairs = [(w - v, min(n, m)) for v, n in new for w, m in old if abs(v + best[1] - w) <= near]
            shift = sum(d * n for d, n in pairs) / sum(n for _, n in pairs)
            how = "按共同的图线"
        else:
            shift, how = 0.0, "没有共同的图线，暂时按外形的一端"
        self._shift(view, a, shift)
        return f"{axis} 方向：「{view.name}」和「{known.name}」{how}对齐"

    def _shift(self, view, a, by):
        """Add *by* to all coordinates of a view along an axis."""
        view.at[a] -= by / view.k * (view.right[1] if a == view.right[0] else -view.up[1])

    def align(self, name, axis, at, value, mirror=False):
        """Say which coordinate a drawn line of a view has."""
        view = self.view(name)
        a = "xyz".find(str(axis).lower())
        if a not in view.axes:
            raise BenchError(f"「{name}」里只能看到 {'、'.join('xyz'[n] for n in view.axes)} 方向")
        pixel = view.pixel(a, float(at))
        rows = self._long(view, a, 0.02)
        near = min(rows, key=lambda r: abs(r[0] - pixel), default=None)
        if near and abs(near[0] - pixel) <= SNAP * self._size(view):
            pixel = near[0]
        if mirror:
            if a == view.right[0]:
                view.right = (a, -view.right[1])
            else:
                view.up = (a, -view.up[1])
        self._shift(view, a, float(value) - view.value(a, pixel))
        self._answers()
        self.rebuild()
        return f"「{name}」的 {'xyz'[a]} 方向已调整，那条线现在是 {'xyz'[a]}={self.tidy(value)}" + ("，方向已左右翻转" if mirror else "")

    def set_scale(self, name, axis, lo, hi, size):
        """The scale from one printed size: the distance between two places is *size* millimetres."""
        size = float(size)
        if name in ("", None, "sheet"):
            n = 0 if str(axis).lower() in ("x", "h", "水平") else 1
            a, b = (float(v) / 100 * (self.wide, self.high)[n] for v in (lo, hi))
            views = list(self.views.values())
        else:
            view = self.view(name)
            a_ = "xyz".find(str(axis).lower())
            if a_ not in view.axes:
                raise BenchError(f"「{name}」里没有 {axis} 方向")
            n = 0 if a_ == view.right[0] else 1
            a, b, views = view.pixel(a_, float(lo)), view.pixel(a_, float(hi)), [view]
        rows = [r[0] for r in (self.upright if n == 0 else self.level)]
        reach = SNAP * max(self.wide, self.high) / 2
        a, b = (min((r for r in rows if abs(r - v) <= reach), key=lambda r: abs(r - v), default=v) for v in (a, b))
        if abs(b - a) < 10 or size <= 0:
            raise BenchError("两条线离得太近，或者尺寸不对，请选一个长一点的标注")
        k = size / abs(b - a)
        if len(views) != 1 or not self.scaled:
            self.k, self.scaled, self.how = k, True, f"按标注 {size:g} 算出"
            self.fit = ruler.fitting(self.spans, k)
            views = list(self.views.values())
        for v in views:
            v.k = k
        self._answers()
        self.rebuild()
        return f"比例已设定：1 像素 = {k:.4g} mm。坐标都变了，请重新看尺子上的数。"

    def _size(self, view):
        return max(view.box[2] - view.box[0], view.box[3] - view.box[1])

    # ------------------------------------------------------------------ what the AI is shown
    def _axis(self, a):
        return "xyz"[a]

    def _region(self, view, box):
        if box is None:
            pad = 0.03 * self._size(view)
            b = [view.box[0] - pad, view.box[1] - pad, view.box[2] + pad, view.box[3] + pad]
        else:
            if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box):
                raise BenchError(f"box 要写成 [{self._axis(view.axes[0])}起, {self._axis(view.axes[1])}起, {self._axis(view.axes[0])}止, {self._axis(view.axes[1])}止]")
            b = view.pixels(box[:2], box[2:])
        b = [max(0, b[0]), max(0, b[1]), min(self.wide, b[2]), min(self.high, b[3])]
        for n in (0, 1):                                                        # never a sliver
            if b[n + 2] - b[n] < 60:
                mid = (b[n] + b[n + 2]) / 2
                b[n], b[n + 2] = max(0, mid - 30), min((self.wide, self.high)[n], mid + 30)
        if b[2] - b[0] < 20 or b[3] - b[1] < 20:
            raise BenchError("这个范围在图纸外面")
        return b

    def sheet_picture(self, box=None):
        """The sheet, or a part of it, with a ruler in percent of the sheet."""
        if box is None:
            box = [0, 0, 100, 100]
        if not isinstance(box, (list, tuple)) or len(box) != 4 or box[2] - box[0] < 0.5 or box[3] - box[1] < 0.5:
            raise BenchError("整张图的 box 要写成 [左, 上, 右, 下]，单位是百分比")
        b = [min(max(float(v), 0), 100) / 100 * (self.wide, self.high)[n % 2] for n, v in enumerate(box)]
        return self._draw(b, lambda p: p / self.wide * 100, lambda p: p / self.high * 100)

    def picture(self, name, box=None, *, model=False):
        """A view, or a part of it, with a ruler in coordinates of the item; with the model laid on top."""
        view = self.view(name)
        b = self._region(view, box)
        return self._draw(b, lambda p: view.value(view.right[0], p), lambda p: view.value(view.up[0], p), view if model else None)

    def _draw(self, b, to_x, to_y, view=None):
        import cv2
        np = _np()
        from PIL import Image, ImageDraw, ImageFont
        x0, y0, x1, y1 = (round(v) for v in b)
        margin = 46
        f = min(6.0, (PICTURE - 2 * margin) / max(x1 - x0, y1 - y0))
        size = (max(1, round((x1 - x0) * f)), max(1, round((y1 - y0) * f)))
        with Image.open(self.path) as im:
            page = im.convert("L").crop([x0, y0, x1, y1]).resize(size, Image.LANCZOS if f < 1 else Image.BICUBIC)
        page = np.repeat(np.asarray(page)[:, :, None], 3, 2).copy()
        if view is not None:
            page = (255 - (255 - page.astype(np.int32)) * 0.45).astype(np.uint8)
            left = self._left(view)
            if left is not None:                                                # lines of the item nothing stands for
                ox, oy = self.area[view.name][:2]
                spot = np.zeros((y1 - y0, x1 - x0), np.uint8)
                a, c = max(x0, ox), max(y0, oy)
                d, e = min(x1, ox + left.shape[1]), min(y1, oy + left.shape[0])
                if d > a and e > c:
                    spot[c - y0:e - y0, a - x0:d - x0] = left[c - oy:e - oy, a - ox:d - ox]
                spot = cv2.resize(cv2.dilate(spot, np.ones((3, 3), np.uint8)), size, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_NEAREST)
                page[spot > 0] = ORANGE
            for p in (self.plan or {"primitives": []})["primitives"]:
                for line in self._lines(view, p):
                    for (xa, ya), (xb, yb) in zip(line, line[1:]):
                        good = self._drawn(xa, ya, xb, yb) >= 0.5
                        cv2.line(page, (round((xa - x0) * f), round((ya - y0) * f)), (round((xb - x0) * f), round((yb - y0) * f)), GREEN if good else RED, 2, cv2.LINE_AA)
        out = Image.new("RGB", (size[0] + 2 * margin, size[1] + 2 * margin), "white")
        out.paste(Image.fromarray(page), (margin, margin))
        d, font = ImageDraw.Draw(out, "RGBA"), ImageFont.load_default(16)
        for upright, conv, lo, hi, long in ((True, to_x, x0, x1, size[0]), (False, to_y, y0, y1, size[1])):
            a, c = conv(lo), conv(hi)
            whole = abs(c - a)
            step = next((s * 10.0 ** e for e in range(-3, 6) for s in (1, 2, 5) if whole / (s * 10.0 ** e) <= max(4, long / 90)), whole)
            for n in range(math.ceil(min(a, c) / step), math.floor(max(a, c) / step) + 1):
                at = margin + (n * step - a) / (c - a) * long
                line = [at, margin - 7, at, out.height - margin + 7] if upright else [margin - 7, at, out.width - margin + 7, at]
                d.line(line, fill=(230, 90, 0, 60) if upright else (0, 90, 220, 60), width=1)
                for q in ((margin - 18, out.height - margin + 18) if upright else (margin - 24, out.width - margin + 24)):
                    d.text((at, q) if upright else (q, at), f"{n * step:g}", fill=(190, 60, 0, 255) if upright else (0, 60, 190, 255), font=font, anchor="mm")
        if view is not None:
            named = {}
            for p in (self.plan or {"primitives": []})["primitives"]:
                key = self.of.get(p["id"], p["id"])
                lo, hi = planlib.bounds(p)
                i, j = view.axes
                mid = view.pixel(i, (lo[i] + hi[i]) / 2), view.pixel(j, (lo[j] + hi[j]) / 2)
                if key not in named and x0 < mid[0] < x1 and y0 < mid[1] < y1:
                    named[key] = mid
            for key, (x, y) in list(named.items())[:60]:
                d.text((margin + (x - x0) * f, margin + (y - y0) * f), key, fill=(120, 0, 160, 255), font=font, anchor="mm", stroke_width=2, stroke_fill="white")
        return _payload(out)

    def solid_picture(self):
        """The model as a body, seen from the front left above."""
        import cv2
        np = _np()
        from PIL import Image

        from . import mesh_export
        rows = [p for p in (self.plan or {"primitives": []})["primitives"] if not p["negative"]]
        if not rows:
            raise BenchError("还没有零件")
        e, h = math.radians(28), math.radians(-35)
        right = np.array([math.cos(h), math.sin(h), 0])
        away = np.array([-math.sin(h) * math.cos(e), math.cos(h) * math.cos(e), -math.sin(e)])
        up = np.cross(right, away)
        light = np.array([0.35, -0.55, 0.76])
        faces, colours = [], [(183, 197, 219), (124, 195, 230), (154, 174, 232), (240, 190, 130), (150, 210, 170), (225, 170, 190), (200, 200, 140), (170, 170, 170)]
        names = list(dict.fromkeys(self.of.get(p["id"], p["id"]) for p in rows))
        for p in rows:
            verts, tris = mesh_export.primitive_mesh(p)
            v, t = np.array(verts, float), np.array(tris, int)
            normal = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            size = np.linalg.norm(normal, axis=1)
            t, normal = t[size > 1e-9], normal[size > 1e-9] / size[size > 1e-9][:, None]
            shade = 0.45 + 0.55 * np.abs(normal @ light)
            base = np.array(colours[names.index(self.of.get(p["id"], p["id"])) % len(colours)])
            faces += [(q @ np.stack([right, up, away], 1), base * s) for q, s in zip(v[t], shade)]
        flat = np.concatenate([q for q, _ in faces])
        lo, hi = flat[:, :2].min(0), flat[:, :2].max(0)
        f = 860 / max(hi - lo)
        size = ((hi - lo) * f + 40).astype(int)
        page, depth = np.full((size[1], size[0], 3), 255, np.uint8), np.full((size[1], size[0]), 1e18)
        for q, colour in faces:
            xy = np.stack([(q[:, 0] - lo[0]) * f + 20, (hi[1] - q[:, 1]) * f + 20], 1)
            a, b = np.floor(xy.min(0)).astype(int), np.ceil(xy.max(0)).astype(int) + 1
            a, b = np.maximum(a, 0), np.minimum(b, size)
            if (b <= a).any():
                continue
            mask = np.zeros((b[1] - a[1], b[0] - a[0]), np.uint8)
            cv2.fillConvexPoly(mask, np.round(xy - a).astype(np.int32), 1)
            m = np.stack([xy[1] - xy[0], xy[2] - xy[0]], 1)
            if abs(np.linalg.det(m)) < 1e-6:
                continue
            gy, gx = np.nonzero(mask)
            w = np.linalg.solve(m, np.stack([gx + a[0] - xy[0, 0], gy + a[1] - xy[0, 1]]))
            z = q[0, 2] + w[0] * (q[1, 2] - q[0, 2]) + w[1] * (q[2, 2] - q[0, 2])
            z = np.clip(z, q[:, 2].min(), q[:, 2].max())
            near = z < depth[gy + a[1], gx + a[0]] - 1e-6
            depth[gy[near] + a[1], gx[near] + a[0]] = z[near]
            page[gy[near] + a[1], gx[near] + a[0]] = colour
        return _payload(Image.fromarray(page))

    # ------------------------------------------------------------------ measuring
    def measure(self, name, box=None, most=40, notes=True):
        """Everything that is drawn in a region, in exact coordinates."""
        view = self.view(name)
        x0, y0, x1, y1 = self._region(view, box)
        i, j = view.axes
        t = lambda a, p: self.tidy(view.value(a, p), view)
        least = max(8, 0.012 * max(x1 - x0, y1 - y0))
        carried = {}
        for value, n, at, a, b in self.fit:
            carried.setdefault((n, round(at)), []).append((value, a, b))
        out = {}
        for key, rows, n, across, along, lo, hi, p, q in (("upright", self.upright, 1, i, j, x0, x1, y0, y1), ("level", self.level, 0, j, i, y0, y1, x0, x1)):
            found = []
            for at, a, b, thick, solid in rows:
                if not (lo - 2 <= at <= hi + 2) or min(b, q) - max(a, p) < least:
                    continue
                kind = "尺寸线" if any(abs(at - w) < 3 and m == n for m, w in carried) else "虚线" if solid < 0.8 and b - a > 40 else "粗线" if thick > 1.6 * self.pen else ""
                found.append((min(b, q) - max(a, p), t(across, at), sorted((t(along, a), t(along, b))), kind))
            found.sort(key=lambda r: -r[0])
            out[key] = (across, along, sorted(found[:most], key=lambda r: r[1]), max(0, len(found) - most))
        lines = []
        for key, word in (("upright", "竖直线"), ("level", "水平线")):
            across, along, rows, more = out[key]
            text = "；".join(f"{self._axis(across)}={v:g}（{self._axis(along)} {s[0]:g}～{s[1]:g}{'，' + kind if kind else ''}）" for _, v, s, kind in rows)
            lines.append(f"{word}：{text or '没有'}" + (f"；另有 {more} 条较短的没有列出" if more else ""))
        rings = self._rings((x0, y0, x1, y1))
        if rings:
            lines.append("圆（线条密的地方可能认错，请和图片核对）：" + "；".join(f"圆心 {self._axis(i)}={t(i, x):g} {self._axis(j)}={t(j, y):g}，直径 {self.tidy(2 * r * view.k, view):g}" for x, y, r in rings[:30]))
        slopes = self._slopes((x0, y0, x1, y1), least)
        if slopes:
            lines.append("斜线：" + "；".join(f"({t(i, a):g}, {t(j, b):g})→({t(i, c):g}, {t(j, d):g})" for a, b, c, d in slopes[:20]))
        printed = notes and self.printed(view, (x0, y0, x1, y1))
        if printed:
            lines.append("标注尺寸（程序按长度配对，供核对）：" + "；".join(printed[:40]))
        texts = notes and [str(q["text"]).strip() for q in self.texts if x0 <= (q["box_px"][0] + q["box_px"][2]) / 2 <= x1 and y0 <= (q["box_px"][1] + q["box_px"][3]) / 2 <= y1]
        if texts:
            lines.append("这一块的文字（自动识别，可能有错）：" + " | ".join(texts[:60]))
        return "\n".join(lines)

    def printed(self, view, region=None):
        """Printed sizes with the two places they stand between."""
        x0, y0, x1, y1 = region or self._region(view, None)
        pad = 0 if region else 0.06 * self._size(view)
        i, j = view.axes
        out = []
        for value, n, at, a, b in sorted(self.fit, key=lambda r: -r[0]):
            x, y = ((a + b) / 2, at) if n == 0 else (at, (a + b) / 2)
            if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
                axis = i if n == 0 else j
                p, q = sorted(self.tidy(view.value(axis, v), view) for v in (a, b))
                out.append(f"{value:g}：{self._axis(axis)} 从 {p:g} 到 {q:g}")
        return list(dict.fromkeys(out))

    def _rings(self, region):
        import cv2
        np = _np()
        x0, y0, x1, y1 = (round(v) for v in region)
        crop = self.dark[y0:y1, x0:x1]
        f = min(1.0, 1000 / max(crop.shape))
        small = cv2.resize(crop * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        found = cv2.HoughCircles(cv2.GaussianBlur(small, (3, 3), 0), cv2.HOUGH_GRADIENT, 1.2, 8, param1=120, param2=32, minRadius=6, maxRadius=int(0.6 * max(small.shape)))
        out = []

        ink = cv2.dilate(self.dark, np.ones((3, 3), np.uint8))
        wide = self.pen + 3                                                     # this far from the middle of a line there is paper

        def on(grid, x, y, r):
            turn = np.linspace(0, 2 * math.pi, max(48, int(3 * r)), endpoint=False)
            xs, ys = (x + r * np.cos(turn)).round().astype(int), (y + r * np.sin(turn)).round().astype(int)
            fair = (xs >= 0) & (xs < self.wide) & (ys >= 0) & (ys < self.high)
            return float((grid[ys.clip(0, self.high - 1), xs.clip(0, self.wide - 1)] * fair).mean())

        def line(x, y, r):
            """Is this circle a line: drawn itself, with paper on both sides of it?"""
            least, most = (0.82, 0.5) if r > 20 * self.pen else (0.88, 0.42)     # a small one is easily made up of other lines
            return r > 1.5 * wide and on(ink, x, y, r) >= least and max(on(self.dark, x, y, r - wide), on(self.dark, x, y, r + wide)) <= most

        def middle(x, y, r):
            """The place nearby where most of the circle is drawn, in the middle of its line."""
            reach = max(3, round(0.6 / f + 0.05 * r))
            for step in (max(1, reach // 3), 1):
                near = [(x + a * step, y + b * step, r + c * step) for a in range(-3, 4) for b in range(-3, 4) for c in range(-3, 4)]
                x, y, r = max(near, key=lambda q: on(self.dark, *q) - 0.5 * on(self.dark, q[0], q[1], q[2] - wide) - 0.5 * on(self.dark, q[0], q[1], q[2] + wide) if q[2] > wide else -9)
            return x, y, r

        def add(x, y, r):
            if all(math.dist((x, y), q[:2]) > 5 or abs(r - q[2]) > max(5, 0.05 * q[2]) for q in out):
                out.append((x, y, r))
        for x, y, r in (found.reshape(-1, 3)[:60] if found is not None else []):
            x, y, r = x / f + x0, y / f + y0, r / f
            if on(ink, x, y, r) >= 0.4 and line(*(best := middle(x, y, r))):
                add(*best)
        for x, y, r in list(out):                                               # round things have circles in circles
            good = [q for q in range(6, round(1.6 * r)) if line(x, y, q)] if len(out) < 40 else []
            runs = [[q for q in good if q == g or 0 <= q - g <= 2 * NEAR + 2 * self.pen] for g in good if g - 1 not in good]
            for run in runs:
                add(x, y, sum(run) / len(run))
        return sorted(out, key=lambda r: -r[2])

    def _slopes(self, region, least):
        import cv2
        np = _np()
        x0, y0, x1, y1 = (round(v) for v in region)
        crop = self.dark[y0:y1, x0:x1]
        long = max(crop.shape)
        k = np.ones((1, max(9, round(4 * self.pen))), np.uint8)
        rest = crop & ~cv2.dilate(cv2.morphologyEx(crop, cv2.MORPH_OPEN, k) | cv2.morphologyEx(crop, cv2.MORPH_OPEN, k.T), np.ones((3, 3), np.uint8))
        found = cv2.HoughLinesP(rest * 255, 1, math.pi / 360, 40, minLineLength=max(30, 2.5 * least, 0.04 * long), maxLineGap=8)
        out = []
        for a, b, c, d in sorted((tuple(int(v) for v in r) for r in (found.reshape(-1, 4) if found is not None else [])[:400]), key=lambda r: -math.dist(r[:2], r[2:])):
            angle = math.degrees(math.atan2(d - b, c - a)) % 180
            if min(angle % 90, 90 - angle % 90) < 3:
                continue
            here = lambda x, y, r: abs((r[2] - r[0]) * (y - r[1]) - (r[3] - r[1]) * (x - r[0])) / math.dist(r[:2], r[2:]) < 3 * self.pen
            if not any(here(a, b, r) and here(c, d, r) for r in out):
                out.append((a, b, c, d))
        return [(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in out]

    # ------------------------------------------------------------------ the model
    def build(self, parts, remove=()):
        """Take parts, new or in place of one with the same id: what was corrected and what was refused, one line each."""
        said = []
        gone = {str(r) for r in remove or []}
        kept = [p for p in self.parts if p["id"] not in gone]
        missing = gone - {p["id"] for p in self.parts}
        if missing:
            said.append(f"没有这些编号，没法删除：{'、'.join(sorted(missing))}")
        for raw in parts or []:
            if not isinstance(raw, dict):
                said.append("parts 的每一项都要是一个对象")
                continue
            part = {**shapes.complete(raw), "id": str(raw.get("id") or "").strip()[:24], "name": str(raw.get("name") or "").strip()[:40]}
            try:
                if not part["id"]:
                    raise shapes.ShapeError("缺少 id")
                part["name"] = part["name"] or part["id"]
                shapes.compile_part(part)
                for note in self._settle(part):
                    said.append(f"{part['id']}：{note}")
                shapes.compile_part(part)
            except (shapes.ShapeError, planlib.PlanError, TypeError, ValueError) as exc:
                said.append(f"{part['id'] or '?'}「{part['name']}」没有收下：{exc}")
                continue
            at = next((n for n, p in enumerate(kept) if p["id"] == part["id"]), None)
            if at is None:
                kept.append(part)
            else:
                kept[at] = part
        self.parts = kept[:400]
        return said + self.rebuild()

    def rebuild(self):
        self.plan, self.of, notes = shapes.to_plan(self.parts, "model") if self.parts else (None, {}, [])
        return notes

    def _settle(self, part):
        """Coordinates that lie a little beside a drawn line are put onto it; lines that say so."""
        if part.get("exact") or part["shape"] not in ("box", "cylinder", "cone", "plate"):
            return []
        notes, rows = [], shapes.compile_part({**part, "copies": None, "ring": None, "inner": None})
        low, high = planlib.bounds(rows[0])
        for a, name in enumerate("xyz"):
            v = part.get(name)
            ends = v if isinstance(v, (list, tuple)) else None
            if ends is None and (part["shape"] != "cylinder" or v is None):
                continue
            lo, hi = low[a], high[a]
            on = [self._line_near(a, q, low, high) for q in (lo, hi)]
            moved = [q + (d or 0) for q, d in zip((lo, hi), on)]
            if not any(on) or None in on and ends is None:
                continue
            size, new = hi - lo, moved[1] - moved[0]
            if new <= 0.3 * size:
                continue
            # a size that is printed on the sheet stays as it is
            if any(abs(size - n) < 1e-6 for n in self.numbers) and abs(new - size) <= max(0.02 * size, 4 * self.k):
                mid = sum(moved) / 2 if None not in on else moved[0] + size / 2 if on[0] is not None else moved[1] - size / 2
                moved = [mid - size / 2, mid + size / 2]
            moved = [self.tidy(q) if abs(q - round(q, 1)) > 1e-6 or self.digits(self.k) == 0 else round(q, 3) for q in moved]
            if max(abs(moved[0] - lo), abs(moved[1] - hi)) <= self.k * NEAR:
                continue
            if ends is not None:
                part[name] = moved
                notes.append(f"{name} {lo:g}～{hi:g} 按图线改为 {moved[0]:g}～{moved[1]:g}")
            else:
                mid = round(sum(moved) / 2, 3)
                d = round(moved[1] - moved[0], 3)
                if abs(mid - v) > self.k * NEAR:
                    part[name] = mid
                    notes.append(f"圆心 {name} {v:g} 按图线改为 {mid:g}")
                if abs(d - part["d"]) > 2 * self.k * NEAR and not any(abs(part["d"] - n) < 1e-6 for n in self.numbers):
                    notes.append(f"直径 {part['d']:g} 按图线改为 {d:g}")
                    part["d"] = d
        return notes

    def _line_near(self, a, v, low, high):
        """How far (in millimetres) the drawn line lies from an edge at *v*: 0 when the edge is drawn where it is, None when there is no line near.

        What is drawn as it was handed in is never touched, and only a line as long as the edge can be the one that was meant.
        """
        best = None
        for view in self.views.values():
            if a in view.axes:
                b = next(n for n in view.axes if n != a)
                p, (lo, hi) = view.pixel(a, v), sorted((view.pixel(b, low[b]), view.pixel(b, high[b])))
                if self._drawn(*((p, lo, p, hi) if a == view.right[0] else (lo, p, hi, p))) >= 0.6:
                    return 0.0
        for view in self.views.values():
            if a not in view.axes:
                continue
            b = next(n for n in view.axes if n != a)
            p, (lo, hi) = view.pixel(a, v), sorted((view.pixel(b, low[b]), view.pixel(b, high[b])))
            size = max(hi - lo, 1)
            reach = min(max(NEAR + 1, SLIP * self._size(view)), max(NEAR + 1, 0.35 * (high[a] - low[a]) / view.k))
            for at, q, r, *_ in (self.upright if a == view.right[0] else self.level):
                if abs(at - p) <= reach and min(r, hi) - max(q, lo) >= 0.6 * size and (best is None or abs(at - p) < best[0]):
                    best = (abs(at - p), 0.0 if abs(at - p) <= NEAR else view.value(a, at) - v)
        return best[1] if best else None

    # ------------------------------------------------------------------ the answer: the drawing itself
    def _answers(self):
        """The lines of the item in every view, without texts and dimension lines."""
        clean = self.dark.copy()
        for t in self.texts:
            x0, y0, x1, y1 = (round(v) for v in t["box_px"])
            clean[max(y0 - 2, 0):y1 + 3, max(x0 - 2, 0):x1 + 3] = 0
        wide = round(self.pen) + 2
        for _, n, at, a, b in self.fit:
            at, a, b = round(at), round(a), round(b)
            if n == 0:
                clean[max(at - wide, 0):at + wide + 1, max(a, 0):b + 1] = 0
            else:
                clean[max(a, 0):b + 1, max(at - wide, 0):at + wide + 1] = 0
        self.area, self.want = {}, {}
        for name, view in self.views.items():
            x0, y0, x1, y1 = (round(v) for v in (max(0, view.box[0]), max(0, view.box[1]), min(self.wide, view.box[2]), min(self.high, view.box[3])))
            self.area[name] = (x0, y0, x1, y1)
            self.want[name] = clean[y0:y1, x0:x1].copy()
        for name, box in self.ignored:
            if name in self.views:
                self._forget(self.views[name], box)

    def ignore(self, name, box):
        """Lines in a region that are none of the item (centre lines, leaders, dimension lines, neighbours)."""
        view = self.view(name)
        self._region(view, box)
        self.ignored.append((name, list(box)))
        self._forget(view, box)

    def _forget(self, view, box):
        x0, y0, x1, y1 = (round(v) for v in view.pixels(box[:2], box[2:]))
        ox, oy, _, _ = self.area[view.name]
        self.want[view.name][max(y0 - oy, 0):max(y1 - oy + 1, 0), max(x0 - ox, 0):max(x1 - ox + 1, 0)] = 0

    def _lines(self, view, p):
        i, j = sorted(view.axes)
        return [[view.point(u, v) for u, v in line] for line in compare.edges(p, i, j)]

    def _drawn(self, xa, ya, xb, yb):
        """Share of a straight piece that lies on a drawn line."""
        np = _np()
        long, ink = math.dist((xa, ya), (xb, yb)), self.ink
        n = max(2, int(long / 2))
        xs, ys = np.linspace(xa, xb, n).round().astype(int), np.linspace(ya, yb, n).round().astype(int)
        fair = (xs >= 0) & (xs < ink.wide) & (ys >= 0) & (ys < ink.high)
        grid = ink.level if abs(yb - ya) < 0.02 * long else ink.upright if abs(xb - xa) < 0.02 * long else ink.near
        return float((grid[ys.clip(0, ink.high - 1), xs.clip(0, ink.wide - 1)] * fair).mean())

    def _mask(self, view, primitives):
        import cv2
        np = _np()
        x0, y0, _, _ = self.area[view.name]
        out = np.zeros(self.want[view.name].shape, np.uint8)
        for p in primitives:
            for line in self._lines(view, p):
                pts = np.array([[round(x - x0), round(y - y0)] for x, y in line], np.int64).clip(-30000, 30000).astype(np.int32)
                cv2.polylines(out, [pts], False, 1, 2 * NEAR + round(self.pen))
        return out

    def _left(self, view):
        """Lines of a view the model has nothing for."""
        if view.name not in self.want:
            return None
        return self.want[view.name] & (1 - self._mask(view, (self.plan or {"primitives": []})["primitives"]))

    def _missing(self, view, least=0.05):
        """[(length in pixels, [x0, y0, x1, y1])] of lines without a part, the longest first."""
        import cv2
        np = _np()
        left = cv2.morphologyEx(self._left(view), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        size = self._size(view)
        join = max(5, round(0.012 * size)) | 1
        n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(left, np.ones((join, join), np.uint8)), connectivity=8)
        x0, y0, _, _ = self.area[view.name]
        out = []
        for m in range(1, n):
            x, y, w, h, _ = stats[m]
            piece = left[y:y + h, x:x + w] * (label[y:y + h, x:x + w] == m)
            long = float(piece.sum()) / self.pen
            if long >= least * size:
                ys, xs = np.nonzero(piece)
                out.append((long, [int(v) for v in (x0 + x + xs.min(), y0 + y + ys.min(), x0 + x + xs.max(), y0 + y + ys.max())]))
        return sorted(out, key=lambda r: -r[0])

    def judge(self):
        """How the model fits the drawing: {score, views: {name: share}, parts: {id: {view: share}}, missing: {name: [...]}}."""
        rows = (self.plan or {"primitives": []})["primitives"]
        held = extra = total = 0.0
        shares, parts, missing = {}, {}, {}
        for name, view in self.views.items():
            want = self.want[name]
            whole = float(want.sum())
            got = float((want & self._mask(view, rows)).sum())
            shares[name] = got / whole if whole else 1.0
            held, total = held + got / self.pen, total + whole / self.pen
            for p in rows:
                here = long = 0.0
                for line in self._lines(view, p):
                    for (xa, ya), (xb, yb) in zip(line, line[1:]):
                        n = math.dist((xa, ya), (xb, yb))
                        here, long = here + n * self._drawn(xa, ya, xb, yb), long + n
                extra += long - here
                row = parts.setdefault(self.of.get(p["id"], p["id"]), {}).setdefault(name, [0.0, 0.0])
                row[0], row[1] = row[0] + here, row[1] + long
            missing[name] = self._missing(view)
        parts = {key: {name: (h / n if n else 0.0) for name, (h, n) in row.items()} for key, row in parts.items()}
        return {"score": (held - EXTRA * extra) / total if total else 0.0, "views": shares, "parts": parts, "missing": missing}

    def poor_edges(self, key, name):
        """Edges of a part that are on no line in a view, each with the drawn lines nearest to it."""
        view, out = self.view(name), []
        for p in (self.plan or {"primitives": []})["primitives"]:
            if self.of.get(p["id"]) != key:
                continue
            for line in self._lines(view, p):
                if len(line) > 60:
                    x, y = sum(q[0] for q in line[:-1]) / (len(line) - 1), sum(q[1] for q in line[:-1]) / (len(line) - 1)
                    r = math.dist(line[0], (x, y))
                    near = ruler.circle([x - r, y - r, x + r, y + r], self.dark, max(6, SNAP * self._size(view)))
                    if self.ink.ring(x, y, r) < 0.6 and near and near[3] > 0.75:
                        i, j = view.axes
                        out.append(f"圆不在图线上，附近画着的圆：圆心 {self._axis(i)}={self.tidy(view.value(i, near[0]), view):g} {self._axis(j)}={self.tidy(view.value(j, near[1]), view):g}，直径 {self.tidy(2 * near[2] * view.k, view):g}")
                    continue
                for (xa, ya), (xb, yb) in zip(line, line[1:]):
                    long = math.dist((xa, ya), (xb, yb))
                    if long < 8 or self._drawn(xa, ya, xb, yb) >= 0.5:
                        continue
                    upright = abs(xb - xa) < 0.02 * long
                    if not upright and abs(yb - ya) >= 0.02 * long:
                        continue
                    a = view.right[0] if upright else view.up[0]
                    at, (lo, hi) = (xa, sorted((ya, yb))) if upright else (ya, sorted((xa, xb)))
                    beside = sorted((r for r in (self.upright if upright else self.level) if abs(r[0] - at) > NEAR and min(r[2], hi) - max(r[1], lo) >= 0.6 * (hi - lo)),
                                    key=lambda r: abs(r[0] - at))[:2]
                    hint = "、".join(f"{self.tidy(view.value(a, r[0]), view):g}" for r in beside)
                    out.append(f"{self._axis(a)}={self.tidy(view.value(a, at), view):g} 这条边图上没有画（或只画了一小段）" + (f"，最近的整条线在 {self._axis(a)}={hint}" if hint else ""))
        return list(dict.fromkeys(out))

    def comparable(self, shift):
        """The printed sizes the scale was taken from in coordinates of the plan: views for plan_review."""
        out, roles = [], {(0, 2): "front", (0, 1): "top", (1, 2): "side"}
        for name, view in self.views.items():
            rows, (x0, y0, x1, y1) = [], view.box
            pad, axes = 0.03 * max(self.wide, self.high), sorted(view.axes)
            for value, n, at, a, b in self.fit:
                x, y = ((a + b) / 2, at) if n == 0 else (at, (a + b) / 2)
                if not (x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad):
                    continue
                axis = view.right[0] if n == 0 else view.up[0]
                ends = [round(view.value(axis, v) + shift[axis], 2) for v in (a, b)]
                point = lambda v: [v, 0.0] if axis == axes[0] else [0.0, v]
                rows.append({"ok": True, "axis": "h" if axis == axes[0] else "v", "text": f"{value:g}", "value": value, "from": point(ends[0]), "to": point(ends[1])})
            out.append({"label": name, "role": roles[tuple(axes)], "shapes": {}, "contours": [], "dims": rows})
        return out

    def region(self, view, b):
        """A box in pixels in coordinates of the item: [right from, up from, right to, up to]."""
        i, j = view.axes
        xs, ys = sorted(self.tidy(view.value(i, v), view) for v in (b[0], b[2])), sorted(self.tidy(view.value(j, v), view) for v in (b[1], b[3]))
        return [xs[0], ys[0], xs[1], ys[1]]


def _payload(image):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PNG", compress_level=6)
    return {"media_type": "image/png", "data": base64.b64encode(buffer.getvalue()).decode("ascii"), "size": image.size}
