"""Measure any sheet, also a scanned one, so that a rough answer of the AI is enough.

The AI is shown every view with a ruler in real millimetres drawn over it and says roughly where a part is.
This module makes that ruler: it finds the scale of the picture from the printed dimensions and the lines
they stand on, and it pulls a rough edge onto the drawn line that is really there. No model is called here.
"""
from __future__ import annotations

import base64
import io
import math
import re

DARK = 150
NUMBER = re.compile(r"^[(（]?\s*[ØøΦφ中]?\s*(\d{2,5}(?:[.,]\d{1,2})?)\s*(?:mm)?\s*(?:±\s*[\d.]+)?\s*[)）]?$", re.I)
RATIO = re.compile(r"(?<![\d:：/])(\d{1,2})\s*[:：]\s*(\d{1,4})(?![\d:：])")


def binary(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return (np.asarray(im.convert("L")) < DARK).astype("uint8")


def strokes(dark, least=14):
    """(level lines, upright lines) of a binary picture: [position, from, to, thickness] in pixels."""
    import cv2
    import numpy as np
    out = []
    for level in (True, False):
        kernel = np.ones((1, least) if level else (least, 1), np.uint8)
        kept = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
        n, _, stats, centres = cv2.connectedComponentsWithStats(kept, connectivity=8)
        rows = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            long, thick = (w, h) if level else (h, w)
            if long < least or thick > max(14, 0.2 * long):
                continue
            at = float(centres[i][1 if level else 0])
            rows.append([at, x if level else y, (x + w if level else y + h) - 1, area / long])
        out.append(sorted(rows))
    return out


def numbers(text):
    """Every number in a text, as strings."""
    return re.findall(r"(?<![\d.])\d{1,5}(?:\.\d{1,2})?(?![\d.])", str(text or ""))


CALLOUT = re.compile(r"(?<![\d.])(\d{1,3})\s*[-–xX×]\s*([ØøΦφ中])?\s*(\d{1,4}(?:\.\d)?)\s*([ØøΦφ°])?")


def callout(texts, count, d):
    """The diameter printed for *count* equal round things ("6-23ø", "4×Φ18") that a measured one can be, or None."""
    found = set()
    for t in texts:
        for m in CALLOUT.finditer(str(t.get("text") or "")):
            if int(m.group(1)) != count or not float(m.group(3)):
                continue
            # the sign for the diameter is often read as a nought at the end of the number
            values = [float(m.group(3))] + ([float(m.group(3)[:-1])] if not (m.group(2) or m.group(4)) and re.fullmatch(r"\d{2,}0", m.group(3)) else [])
            found |= {v for v in values if abs(v / d - 1) <= 0.35}
    return found.pop() if len(found) == 1 else None


def declared(texts):
    """Millimetres of the item per millimetre of paper from the one scale written on the sheet, or None."""
    found = set()
    for t in texts:
        text = str(t.get("text") or "")
        for m in RATIO.finditer(text):
            a, b = int(m.group(1)), int(m.group(2))
            if a and b and 1 in (a, b) and (len(text) <= len(m.group(0)) + 2 or re.search(r"SCALE|比例|尺度", text, re.I)):
                found.add(b / a)
    return found.pop() if len(found) == 1 else None


def _crossings(line, others, reach=3):
    """Where lines of the other direction end at or cross a line."""
    at, lo, hi, _ = line
    return sorted(o[0] for o in others if lo - reach <= o[0] <= hi + reach and o[1] - reach <= at <= o[2] + reach)


def spans(texts, level, upright):
    """Printed numbers with the piece of dimension line each may stand on: (value, axis, at, from, to)."""
    out = []
    for t in texts:
        m = NUMBER.match(str(t.get("text") or "").strip())
        b = t.get("box_px")
        if not m or not b:
            continue
        value, w, h = float(m.group(1).replace(",", ".")), b[2] - b[0], b[3] - b[1]
        if value <= 0:
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for axis, rows, others, near, along, size in ((0, level, upright, lambda r: r[0] - b[3], cx, h), (1, upright, level, lambda r: r[0] - b[2], cy, w)):
            # a number may also stand in a gap of its line: then the two pieces are one line
            start, stop, b0, b1 = (b[0], b[2], b[1], b[3]) if axis == 0 else (b[1], b[3], b[0], b[2])
            here = [r for r in rows if b0 - 4 <= r[0] <= b1 + 4]
            split = [[r[0], r[1], q[2], r[3]] for r in here for q in here if abs(r[0] - q[0]) <= 2 and
                     -3 <= start - r[2] <= h + 6 and -3 <= q[1] - stop <= h + 6]
            for r in rows + split:
                if r in split:
                    pass
                elif not -0.5 * size <= near(r) <= 1.4 * size or not r[1] - 3 <= along <= r[2] + 3:
                    continue
                marks = _crossings(r, others) or []
                marks = sorted({r[1], r[2], *marks})
                left, right = [x for x in marks if x < along - 2][-3:], [x for x in marks if x > along + 2][:3]
                out += [(value, axis, r[0], a, c) for a in left for c in right if c - a >= 12]
    return out


def calibrate(texts, level, upright, width=0.012):
    """Millimetres per pixel that most printed numbers agree on: (k, dimensions that fit) or (None, []).

    An outline drawing is often not quite to scale; then a wider agreement has to do.
    """
    rows = spans(texts, level, upright)
    if not rows:
        return None, []
    ratio = sorted((math.log(v / (b - a)), v, axis, round(at), b - a) for v, axis, at, a, b in rows)
    best = None
    for i, r in enumerate(ratio):
        group = [q for q in ratio[i:] if q[0] <= r[0] + width]
        # one number counts once, and a long distance is measured better than a short one
        worth = sum({(q[1], q[2], q[3]): q[4] ** 0.25 for q in group}.values())
        if best is None or worth > best[0]:
            best = (worth, group)
    group = best[1]
    # two numbers may agree by chance; when they agree to half a percent over long distances they do not
    close = [q for q in group if abs(q[0] - sorted(g[0] for g in group)[len(group) // 2]) <= 0.005 and q[4] > 100]
    if len({q[1] for q in group}) < 3 and not (len({q[1] for q in close}) == 2 and {q[2] for q in close} == {0, 1}):
        return calibrate(texts, level, upright, 0.05) if width < 0.05 else (None, [])
    middle = sorted(q[0] for q in group)[len(group) // 2]
    fit = [r for r in rows if abs(math.log(r[0] / (r[4] - r[3])) - middle) <= width]
    long = sorted(fit, key=lambda r: -(r[4] - r[3]))[:5]
    k = sum(r[0] for r in long) / sum(r[4] - r[3] for r in long)
    return k, fitting(fit, k, width)


def fitting(rows, k, width=0.012):
    """The printed numbers that agree with a scale, each with the piece of its line that agrees best."""
    kept = {}
    for r in rows:
        key = (r[0], r[1], round(r[2]))
        gap = abs(r[0] / (r[4] - r[3]) / k - 1)
        if gap <= max(width, 2.5 / (r[4] - r[3])) and (key not in kept or gap < kept[key][0]):
            kept[key] = (gap, r)
    return [r for _, r in kept.values()]


# ------------------------------------------------------------------ pulling a rough answer onto the drawing
def snap(box, level, upright, reach, partial=False):
    """A rough box [x0, y0, x1, y1] (pixels) with every edge on the drawn line it most likely means.

    Returns (box, [edge found?] * 4). An edge without a line near it stays where the AI put it.
    ``partial``: the outline is no rectangle, so a short piece of an edge may be all there is of it.
    """
    out, sure = list(box), [False] * 4
    edges = ((upright, 1, 3), (level, 0, 2), (upright, 1, 3), (level, 0, 2))
    # twice: how long a line has to be is known better once the other sides are in place
    for n, (rows, a, b) in [*enumerate(edges), *enumerate(edges)]:
        lo, hi = out[a], out[b]
        size = max(hi - lo, 1.0)
        span = box[2] - box[0] if n % 2 == 0 else box[3] - box[1]
        near = min(reach, max(0.45 * span, 4.0))
        best = None
        for at, p, q, _ in rows:
            gap = abs(at - box[n])
            if gap > near:
                continue
            shared = max(0.0, min(hi, q) - max(lo, p)) / size
            if shared < (0.06 if partial else 0.3):
                continue
            outside = max(0.0, (q - p) - size) / size            # rather a line that ends with the part
            cost = 1.2 * gap / near - (0.3 if partial else 0.8) * min(shared, 1.0) + 0.05 * min(outside, 3.0)
            if best is None or cost < best[0]:
                best = (cost, at)
        if best:
            out[n], sure[n] = best[1], True
    if out[2] - out[0] < 2 or out[3] - out[1] < 2:                 # both edges fell on one line
        return list(box), [False] * 4
    return out, sure


def circle(box, dark, reach):
    """(centre x, centre y, radius, share of the circle that is drawn) near a rough box, in pixels."""
    import cv2
    import numpy as np
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = (box[2] - box[0] + box[3] - box[1]) / 4
    if r < 5:
        return None
    # only the surroundings are needed
    x0, y0 = max(0, int(x - 2 * r - reach - 8)), max(0, int(y - 2 * r - reach - 8))
    ink = cv2.dilate(dark[y0:int(y + 2 * r + reach + 8), x0:int(x + 2 * r + reach + 8)], np.ones((3, 3), np.uint8))
    x, y = x - x0, y - y0
    turn = np.linspace(0, 2 * math.pi, 120, endpoint=False)
    c, s = np.cos(turn), np.sin(turn)
    h, w = ink.shape
    best = None
    reach = min(reach, 0.35 * r + 4)
    for step, around in ((3.0, reach), (1.0, 4.0)):
        base = (x, y, r) if best is None else best[1:]
        side = np.arange(-around, around + 0.1, step)
        for dr in side:
            radius = base[2] + dr
            if radius < 4:
                continue
            # a short arc fits somewhere by chance: a size close to the one that was read counts for something
            off = 0.4 * abs(radius - r) / r
            for dx in side:
                px = np.clip((base[0] + dx + radius * c).round().astype(int), 0, w - 1)
                for dy in side:
                    py = np.clip((base[1] + dy + radius * s).round().astype(int), 0, h - 1)
                    hit = float(ink[py, px].mean()) - 0.002 * (abs(dx) + abs(dy)) - off
                    if best is None or hit > best[0]:
                        best = (hit, base[0] + dx, base[1] + dy, radius)
    return best[1] + x0, best[2] + y0, best[3], best[0] + 0.4 * abs(best[3] - r) / r


# ------------------------------------------------------------------ the pictures
def _step(length):
    return next((s for s in (10, 20, 50, 100, 200, 500, 1000, 2000) if length / s <= 14), 5000)


def ruled(path, box, k, edge=1500, frames=()):
    """A view of the sheet with a ruler in millimetres over it; (0, 0) is its lower left corner.

    ``frames`` are (name, box in sheet pixels) drawn on top in colour, to have them checked."""
    from PIL import Image, ImageDraw, ImageFont
    with Image.open(path) as im:
        crop = im.convert("RGB").crop([round(v) for v in box])
    f = min(3.0, edge / max(crop.size))
    crop = crop.resize((max(1, round(crop.width * f)), max(1, round(crop.height * f))), Image.LANCZOS)
    margin = 64
    out = Image.new("RGB", (crop.width + 2 * margin, crop.height + 2 * margin), "white")
    out.paste(crop, (margin, margin))
    d, font = ImageDraw.Draw(out, "RGBA"), ImageFont.load_default(22)
    wide, high = (box[2] - box[0]) * k, (box[3] - box[1]) * k
    step = _step(max(wide, high))
    for n in range(int(wide // step) + 1):
        x = margin + n * step / k * f
        d.line([x, margin - 8, x, out.height - margin + 8], fill=(230, 90, 0, 120 if n % 5 else 210), width=1 if n % 5 else 2)
        for y in (margin - 26, out.height - margin + 24):
            d.text((x, y), str(n * step), fill=(200, 60, 0, 255), font=font, anchor="mm")
    for n in range(int(high // step) + 1):
        y = out.height - margin - n * step / k * f
        d.line([margin - 8, y, out.width - margin + 8, y], fill=(0, 90, 220, 120 if n % 5 else 210), width=1 if n % 5 else 2)
        for x in (margin - 34, out.width - margin + 34):
            d.text((x, y), str(n * step), fill=(0, 60, 190, 255), font=font, anchor="mm")
    colours = [(200, 30, 30), (15, 123, 63), (126, 34, 206), (190, 24, 93), (14, 116, 144), (180, 83, 9), (77, 93, 0), (30, 64, 175)]
    for n, (name, b) in enumerate(frames):
        c = colours[n % len(colours)]
        x0, y0, x1, y1 = (margin + (v - box[i % 2]) * f for i, v in enumerate(b))
        d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=c + (255,), width=4)
        at = (x0 + 4 + (n % 3) * 0.3 * max(x1 - x0, 1), y0 - 14 if n % 2 else y1 + 14)
        size = d.textbbox(at, name, font=font, anchor="lm")
        d.rectangle([size[0] - 3, size[1] - 2, size[2] + 3, size[3] + 2], fill=(255, 255, 255, 235), outline=c + (255,))
        d.text(at, name, fill=c + (255,), font=font, anchor="lm")
    return _payload(out), (wide, high, step)


def gridded(path, edge=1400):
    """The whole sheet with a grid in percent of its width and height; the origin is the upper left corner."""
    from PIL import Image, ImageDraw, ImageFont
    with Image.open(path) as im:
        page = im.convert("RGB")
    f = min(1.0, edge / max(page.size))
    page = page.resize((round(page.width * f), round(page.height * f)), Image.LANCZOS)
    margin = 40
    out = Image.new("RGB", (page.width + 2 * margin, page.height + 2 * margin), "white")
    out.paste(page, (margin, margin))
    d, font = ImageDraw.Draw(out, "RGBA"), ImageFont.load_default(20)
    for n in range(0, 101, 10):
        x, y = margin + n / 100 * page.width, margin + n / 100 * page.height
        d.line([x, margin, x, out.height - margin], fill=(230, 90, 0, 130))
        d.line([margin, y, out.width - margin, y], fill=(0, 90, 220, 130))
        for at in (margin - 16, out.height - margin + 16):
            d.text((x, at), str(n), fill=(200, 60, 0, 255), font=font, anchor="mm")
        for at in (margin - 20, out.width - margin + 20):
            d.text((at, y), str(n), fill=(0, 60, 190, 255), font=font, anchor="mm")
    return _payload(out)


def plain(path, box, edge=1100):
    from PIL import Image
    with Image.open(path) as im:
        crop = im.convert("RGB").crop([round(v) for v in box])
    f = min(2.0, edge / max(crop.size))
    return _payload(crop.resize((max(1, round(crop.width * f)), max(1, round(crop.height * f))), Image.LANCZOS))


def _payload(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=4)
    return {"media_type": "image/png", "data": base64.b64encode(buffer.getvalue()).decode("ascii"), "size": image.size}
