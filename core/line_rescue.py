"""Lines of the item that the lettering reader took for characters."""
from __future__ import annotations

import math

from . import prep_geom as G, stroke_text


def rescue(entities: list[dict]) -> list[dict]:
    """Lines that were taken for lettering although an equal shape beside them was not.

    A small hatched rectangle or a row of dashes looks like a character to the lettering reader. What has the
    same size and pen as recognised geometry, or continues its line, is geometry.
    """
    taken = [e for e in entities if e.get("s") == stroke_text.STYLE]
    if not taken:
        return entities
    size = lambda e: (round(e.get("w") or 0, 2), len(e["pts"]), *(b - a for a, b in zip(G.bbox_of(e["pts"])[:2], G.bbox_of(e["pts"])[2:])))
    closed = lambda e: e["t"] == "P" and 4 <= len(e["pts"]) <= 5 and (e.get("closed") or math.dist(e["pts"][0], e["pts"][-1]) < 0.05)
    known = {}
    for e in entities:
        if e.get("s") in ("v", "d") and closed(e):
            known.setdefault(size(e)[:2], []).append((size(e)[2:], e["s"]))
    pens = sorted({round(e.get("w") or 0, 2) for e in entities if e["t"] == "L" and e.get("s") in ("v", "h")})
    thick = [e for e in entities if e["t"] == "L" and e.get("s") in ("v", "h") and pens and (e.get("w") or 0) >= 0.9 * pens[-1]]

    def style(e):
        if closed(e):
            w, n, *box = size(e)
            if min(box) < 0.6:
                return None
            return next((s for other, s in known.get((w, n), []) if all(abs(a - b) <= 0.06 for a, b in zip(box, other))), None)
        if e["t"] != "L" or not thick or (e.get("w") or 0) < 0.9 * pens[-1]:
            return None
        x0, y0, x1, y1 = e["p"]
        for i, j in ((0, 1), (1, 0)):                     # along x, along y
            p, q = (x0, y0), (x1, y1)
            if abs(p[j] - q[j]) > 0.02 or abs(p[i] - q[i]) < 1.2:
                continue
            row = [o for o in thick if abs(o["p"][j] - p[j]) <= 0.03 and abs(o["p"][2 + j] - p[j]) <= 0.03]
            low, high = sorted((p[i], q[i]))
            before = any(max(o["p"][i], o["p"][2 + i]) <= low + 0.05 for o in row)
            after = any(min(o["p"][i], o["p"][2 + i]) >= high - 0.05 for o in row)
            if before and after:
                return max(row, key=lambda o: abs(o["p"][i] - o["p"][2 + i]))["s"]
        return None

    found = {id(e): s for e in taken for s in [style(e)] if s}
    return [{**e, "s": found[id(e)]} if id(e) in found else e for e in entities] if found else entities
