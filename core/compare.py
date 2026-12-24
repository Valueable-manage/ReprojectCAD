"""The model drawn back into a view: which lines a primitive of the plan leaves on a drawing.

Every drawing is its own answer. A model is right when its edges lie on drawn lines and the drawn lines lie on its
edges. Nothing here knows what is drawn.
"""
from __future__ import annotations

import math

from .plan import FRAMES, bounds

SMOOTH = 25               # an outline that turns less than this many degrees at a corner is a curve given by points: no edge there
TURN = [n * math.pi / 60 for n in range(121)]


def _world(p, u, v, w):
    x, y, z = FRAMES[p["axis"]]
    return [p["pos"][n] + u * x[n] + v * y[n] + w * z[n] for n in range(3)]


def edges(p, i, j):
    """[open or closed lines] of a primitive in world coordinates (axis i, axis j), seen along the third axis; round edges as polygons."""
    low, high = bounds(p)
    frame = [(low[i], low[j]), (high[i], low[j]), (high[i], high[j]), (low[i], high[j]), (low[i], low[j])]
    along = "XYZ".index(p["axis"]) not in (i, j)
    pick = lambda q: (q[i], q[j])
    if p["kind"] == "CYLINDER" and along:
        return [_ring(p, p["diameter"] / 2, i, j)]
    if p["kind"] == "CONE":
        if along:
            return [_ring(p, d / 2, i, j) for d in {p["diameter"], p["top"]} if d]
        half, a = p["height"] / 2, "XYZ".index(p["axis"])
        side = next(n for n in (i, j) if n != a)
        out = []
        for w, d in ((-half, p["diameter"]), (half, p["top"]), (half, -p["top"]), (-half, -p["diameter"])):
            q = _world(p, 0, 0, w)
            q[side] += d / 2
            out.append(pick(q))
        return [out + out[:1]]
    if p["kind"] == "TORUS" and along:
        r, big = p["diameter"] / 2, p["radius"]
        steps = [math.radians(p["start"] + p["angle"] * n / 30) for n in range(31)]
        arcs = [[pick(_world(p, q * math.cos(a), q * math.sin(a), 0)) for a in steps] for q in (big - r, big + r)]
        return arcs + [[arcs[0][n], arcs[1][n]] for n in (0, -1)]
    if p["kind"] == "EXTRUSION":
        ends = [[pick(_world(p, u, v, w)) for u, v in p["verts"]] for w in (0, p["height"])]
        if along:
            return [ends[0] + ends[0][:1]]
        # every sharp corner of the outline is an edge when the plate is seen from its side
        a = "XYZ".index(p["axis"])
        n = 1 if a == i else 0                                                  # the coordinate that changes from corner to corner
        ring = p["verts"]
        sharp = [m for m in range(len(ring)) if _turn(ring[m - 1], ring[m], ring[(m + 1) % len(ring)]) > SMOOTH]
        inner = {round(ends[0][m][n], 6) for m in sharp} - {round(frame[0][n], 6), round(frame[2][n], 6)}
        return [frame] + [[(low[i], v), (high[i], v)] if n else [(v, low[j]), (v, high[j])] for v in sorted(inner)]
    return [frame]


def _turn(a, b, c):
    """How many degrees an outline turns at b."""
    return abs((math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0])) + 180) % 360 - 180)


def _ring(p, r, i, j):
    return [(p["pos"][i] + r * math.cos(a), p["pos"][j] + r * math.sin(a)) for a in TURN]
