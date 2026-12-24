"""Deterministic geometry helpers for the preprocessing stage (core/prep.py).

Nothing in here calls a model: every function is plain arithmetic on the entities
that core/pdf_reader.py and core/dxf_reader.py already produced. The goal is to
turn a pile of stroked paths into a small number of clean closed contours made
of straight lines and fitted arcs.
"""
from __future__ import annotations

import math

Point = tuple[float, float]


# ------------------------------------------------------------------ flattening
def _arc_points(c, r, a0, a1, step_deg: float = 3.0) -> list[Point]:
    sweep = (a1 - a0) % 360.0
    if sweep < 1e-6:
        sweep = 360.0
    n = max(6, min(240, int(math.ceil(sweep / step_deg))))
    out: list[Point] = []
    for i in range(n + 1):
        ang = math.radians(a0 + sweep * i / n)
        out.append((c[0] + r * math.cos(ang), c[1] + r * math.sin(ang)))
    return out


def _is_curved(pts: list[Point], lo: float = 0.3, hi: float = 40.0) -> bool:
    """A polyline is curved when it has a run of small, steady turns (a fillet or
    an arc drawn as bezier pieces). A rectangle only has 90 degree corners."""
    if len(pts) < 4:
        return False
    run = 0
    for i in range(1, len(pts) - 1):
        a = math.atan2(pts[i][1] - pts[i - 1][1], pts[i][0] - pts[i - 1][0])
        b = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
        d = abs((b - a + math.pi) % (2 * math.pi) - math.pi)
        deg = math.degrees(d)
        if lo < deg < hi:
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def entity_points(e: dict) -> tuple[list[Point], bool]:
    """Polyline of one entity plus a flag telling whether it is a curve."""
    t = e.get("t")
    if t == "L":
        p = e["p"]
        return [(p[0], p[1]), (p[2], p[3])], False
    if t == "A":
        return _arc_points(e["c"], e["r"], e["a"][0], e["a"][1]), True
    if t == "C":
        return _arc_points(e["c"], e["r"], 0.0, 360.0), True
    pts = [(float(x), float(y)) for x, y in (e.get("pts") or [])]
    if e.get("closed") and len(pts) > 2 and pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts, _is_curved(pts)


def _turn_deg(p0: Point, p1: Point, p2: Point) -> float:
    a = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    b = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    return math.degrees(abs((b - a + math.pi) % (2 * math.pi) - math.pi))


def entity_segments(entities) -> list[dict]:
    """Flatten entities into straight pieces: {a, b, curved, id}.

    Curvature is decided per piece, not per entity: a path that starts with a
    long straight run and ends in a fillet must still let the straight part join
    the other pieces of the same line.
    """
    out: list[dict] = []
    for e in entities:
        pts, entity_curved = entity_points(e)
        eid = e.get("id")
        n = len(pts)
        turns = [0.0] + [_turn_deg(pts[i - 1], pts[i], pts[i + 1]) for i in range(1, n - 1)] + [0.0]
        for i in range(n - 1):
            a, b = pts[i], pts[i + 1]
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if length < 1e-9:
                continue
            curved = False
            if entity_curved:
                s0 = 0.3 < turns[i] < 40.0
                s1 = 0.3 < turns[i + 1] < 40.0
                # both ends turn smoothly, or it is a short piece next to a smooth
                # turn (the first and last piece of an arc have no turn on one side)
                curved = (s0 and s1) or (length < 2.0 and (s0 or s1)) or length < 0.8
            out.append({"a": a, "b": b, "curved": curved, "id": eid})
    return out


# ------------------------------------------------------------------ collinear merge
def merge_collinear(segs: list[dict], tol: float = 0.06, gap_tol: float = 1.6) -> list[dict]:
    """Join pieces that lie on one line and overlap or nearly touch.

    Two things fall out of this: a hidden line drawn as a dash pattern becomes one
    logical line (flagged dashed), and a long line that other lines butt into
    stays one line instead of being cut into pieces at every T junction.

    A flattened curve is already a connected chain of short pieces that turn by a
    fraction of a degree. Where the curve runs almost straight, two of those
    pieces are parallel and lie within *tol* of the same line, so they used to be
    joined into one chord: the curve was cut short, a stub appeared on the outline
    and the pieces in between were thrown away as "dashed". Curved pieces are
    therefore never joined; a dashed arc is recognised from the dash pattern the
    reader already put on the entity.
    """
    lines: list[dict] = []
    for s in segs:
        a, b = s["a"], s["b"]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        ux, uy = dx / length, dy / length
        if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0):
            ux, uy = -ux, -uy
        off = -uy * a[0] + ux * a[1]
        ta = a[0] * ux + a[1] * uy
        tb = b[0] * ux + b[1] * uy
        t0, t1 = (ta, tb) if ta <= tb else (tb, ta)
        curved = bool(s.get("curved"))
        merged = False
        if not curved:
            for ln in lines:
                if ln["curved"]:
                    continue
                if abs(ln["ux"] * uy - ln["uy"] * ux) > 1e-6:
                    continue
                if abs(ln["off"] - off) > tol:
                    continue
                if t0 > ln["t1"] + gap_tol or t1 < ln["t0"] - gap_tol:
                    continue
                gap = max(t0, ln["t0"]) - min(t1, ln["t1"])
                if gap > tol:
                    ln["gap"] = max(ln["gap"], gap)
                ln["t0"] = min(ln["t0"], t0)
                ln["t1"] = max(ln["t1"], t1)
                ln["ids"].add(s.get("id"))
                merged = True
                break
        if not merged:
            lines.append({"ux": ux, "uy": uy, "off": off, "t0": t0, "t1": t1,
                          "curved": curved, "gap": 0.0, "ids": {s.get("id")}})
    out: list[dict] = []
    for ln in lines:
        ux, uy, off = ln["ux"], ln["uy"], ln["off"]
        p0 = (-uy * off + ux * ln["t0"], ux * off + uy * ln["t0"])
        p1 = (-uy * off + ux * ln["t1"], ux * off + uy * ln["t1"])
        out.append({"a": p0, "b": p1, "curved": ln["curved"],
                    "dashed": ln["gap"] > tol, "gap": ln["gap"],
                    "ids": sorted(i for i in ln["ids"] if i is not None)})
    return out


# ------------------------------------------------------------------ planar graph
def _intersection(a1: Point, a2: Point, b1: Point, b2: Point, tol: float):
    d1 = (a2[0] - a1[0], a2[1] - a1[1])
    d2 = (b2[0] - b1[0], b2[1] - b1[1])
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    ta = ((b1[0] - a1[0]) * d2[1] - (b1[1] - a1[1]) * d2[0]) / den
    tb = ((b1[0] - a1[0]) * d1[1] - (b1[1] - a1[1]) * d1[0]) / den
    la = math.hypot(*d1)
    lb = math.hypot(*d2)
    ea = tol / la if la > 0 else 0.0
    eb = tol / lb if lb > 0 else 0.0
    if not (-ea <= ta <= 1 + ea and -eb <= tb <= 1 + eb):
        return None
    # A crossing that lies just past the end of the piece belongs to the piece
    # next to it. Left where it is, the point is sorted into the wrong place and
    # the walk takes a step backwards along the outline.
    ta = min(1.0, max(0.0, ta))
    return (a1[0] + ta * d1[0], a1[1] + ta * d1[1])


def build_graph(lines: list[dict], tol: float = 0.06):
    """Split every line at the points where other lines cross or butt into it,
    then weld the pieces into nodes. Returns (nodes, edges).

    nodes: {node_id: (x, y)}; edges: {(u, v): {"curved", "dashed", "ids"}} with u < v.
    """
    cuts: list[list[Point]] = [[] for _ in lines]
    n = len(lines)
    for i in range(n):
        ai, bi = lines[i]["a"], lines[i]["b"]
        for j in range(i + 1, n):
            p = _intersection(ai, bi, lines[j]["a"], lines[j]["b"], tol)
            if p is not None:
                cuts[i].append(p)
                cuts[j].append(p)
    pieces: list[dict] = []
    for i, ln in enumerate(lines):
        a, b = ln["a"], ln["b"]
        key = lambda q: (q[0] - a[0]) * (b[0] - a[0]) + (q[1] - a[1]) * (b[1] - a[1])
        pts = [a] + sorted(cuts[i], key=key) + [b]
        for k in range(len(pts) - 1):
            p, q = pts[k], pts[k + 1]
            if math.hypot(q[0] - p[0], q[1] - p[1]) < tol * 0.5:
                continue
            pieces.append({"a": p, "b": q, "curved": ln["curved"],
                           "dashed": ln["dashed"], "ids": list(ln["ids"])})
    # weld endpoints
    parent: list[int] = list(range(len(pieces) * 2))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    coords = []
    for pc in pieces:
        coords.append(pc["a"])
        coords.append(pc["b"])
    # sweep along x and compare every pair that is close enough in x; comparing
    # only neighbours in the sorted order would miss points that are close in x
    # but separated by a far-away point in y.
    order = sorted(range(len(coords)), key=lambda i: coords[i][0])
    for ii, i in enumerate(order):
        xi, yi = coords[i]
        for jj in range(ii + 1, len(order)):
            j = order[jj]
            if coords[j][0] - xi > tol:
                break
            if math.hypot(coords[j][0] - xi, coords[j][1] - yi) <= tol:
                union(i, j)
    root_node: dict[int, int] = {}
    nodes: dict[int, Point] = {}
    node_of: list[int] = []
    for i, c in enumerate(coords):
        r = find(i)
        if r not in root_node:
            root_node[r] = len(nodes)
            nodes[root_node[r]] = c
        node_of.append(root_node[r])
    edges: dict[tuple[int, int], dict] = {}
    for k, pc in enumerate(pieces):
        u, v = node_of[2 * k], node_of[2 * k + 1]
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        e = edges.get(key)
        if e is None:
            edges[key] = {"curved": pc["curved"], "dashed": pc["dashed"], "ids": list(pc["ids"])}
        else:
            e["curved"] = e["curved"] or pc["curved"]
            e["dashed"] = e["dashed"] and pc["dashed"]
            e["ids"] = sorted(set(e["ids"]) | set(pc["ids"]))
    return nodes, edges


def faces(nodes: dict[int, Point], edges: dict[tuple[int, int], dict]) -> list[list[int]]:
    """Minimal faces of the planar subdivision, each a closed ring of node ids."""
    adj: dict[int, list[int]] = {nid: [] for nid in nodes}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for nid, nb in adj.items():
        x, y = nodes[nid]
        nb.sort(key=lambda v: math.atan2(nodes[v][1] - y, nodes[v][0] - x))
    pos = {nid: {v: i for i, v in enumerate(nb)} for nid, nb in adj.items()}
    seen: set[tuple[int, int]] = set()
    out: list[list[int]] = []
    for u in adj:
        for v in adj[u]:
            if (u, v) in seen:
                continue
            ring: list[int] = []
            a, b = u, v
            guard = 0
            while (a, b) not in seen and guard < 10000:
                seen.add((a, b))
                ring.append(a)
                nb = adj[b]
                i = pos[b][a]
                nxt = nb[(i - 1) % len(nb)]
                a, b = b, nxt
                guard += 1
            if len(ring) >= 3:
                out.append(ring)
    return out


def prune_dangling(nodes: dict[int, Point], edges: dict[tuple[int, int], dict]):
    """Drop edges that end in a dead end, again and again.

    A dimension line, a leader or the tail of a centre line leaves stubs that
    would otherwise be walked as part of the outer face and destroy its area.
    """
    edges = dict(edges)
    changed = True
    while changed:
        changed = False
        deg: dict[int, int] = {}
        for u, v in edges:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        for key in list(edges):
            u, v = key
            if deg.get(u, 0) <= 1 or deg.get(v, 0) <= 1:
                del edges[key]
                changed = True
    used = {n for key in edges for n in key}
    return {n: p for n, p in nodes.items() if n in used}, edges


def outer_rings(nodes: dict[int, Point], edges: dict[tuple[int, int], dict]) -> list[list[int]]:
    """One outer boundary per connected component of the pruned graph."""
    adj: dict[int, list[int]] = {n: [] for n in nodes}
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    comp: dict[int, int] = {}
    cid = 0
    for start in adj:
        if start in comp:
            continue
        stack = [start]
        comp[start] = cid
        while stack:
            n = stack.pop()
            for m in adj[n]:
                if m not in comp:
                    comp[m] = cid
                    stack.append(m)
        cid += 1
    best: dict[int, tuple[float, list[int]]] = {}
    for ring in faces(nodes, edges):
        pts = [nodes[n] for n in ring]
        area = abs(ring_area(pts))
        c = comp.get(ring[0])
        if c is None:
            continue
        if c not in best or area > best[c][0]:
            best[c] = (area, ring)
    return [best[c][1] for c in sorted(best)]


# ------------------------------------------------------------------ measuring
def ring_area(pts: list[Point]) -> float:
    s = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        s += x0 * y1 - x1 * y0
    return s / 2.0


def point_in_ring(p: Point, ring: list[Point]) -> bool:
    x, y = p
    inside = False
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if xi > x:
                inside = not inside
    return inside


def fit_circle(pts: list[Point]):
    """Least-squares circle through a run of points: (cx, cy, r, residual)."""
    n = len(pts)
    if n < 3:
        return None
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    us = [p[0] - mx for p in pts]
    vs = [p[1] - my for p in pts]
    suu = sum(u * u for u in us)
    svv = sum(v * v for v in vs)
    suv = sum(u * v for u, v in zip(us, vs))
    suuu = sum(u ** 3 for u in us)
    svvv = sum(v ** 3 for v in vs)
    suvv = sum(u * v * v for u, v in zip(us, vs))
    svuu = sum(v * u * u for u, v in zip(us, vs))
    det = suu * svv - suv * suv
    if abs(det) < 1e-12:
        return None
    a = ((suuu + suvv) * svv - (svuu + svvv) * suv) / det
    b = (suu * (svuu + svvv) - suv * (suuu + suvv)) / det
    c = (suu + svv) / n
    r2 = c + a * a / 4 + b * b / 4
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    cx, cy = mx + a / 2, my + b / 2
    res = max(abs(math.hypot(p[0] - cx, p[1] - cy) - r) for p in pts) / r
    return cx, cy, r, res


def bbox_of(pts: list[Point]) -> list[float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _angle_deg(c, p) -> float:
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0])) % 360.0


def _arc_edge(pts: list[Point]) -> dict | None:
    """Fit a circle through a run of points; None when the run is not an arc."""
    fit = fit_circle(pts)
    if fit is None:
        return None
    cx, cy, r, res = fit
    if r <= 0:
        return None
    # A short piece of a large circle is noisy in relative terms - the sagitta of
    # three points 0.2 mm apart on a 20 mm circle is 0.0003 mm, far below the
    # 0.03 mm the sheet itself carries - so the fit is also judged in millimetres.
    dev = max(abs(math.hypot(p[0] - cx, p[1] - cy) - r) for p in pts)
    if res > 0.02 and dev > 0.05:
        return None
    c = (cx, cy)
    a0 = _angle_deg(c, pts[0])
    a1 = _angle_deg(c, pts[-1])
    sweep = (a1 - a0) % 360.0
    mid = _angle_deg(c, pts[len(pts) // 2])
    if not ((mid - a0) % 360.0 <= sweep + 1e-6):
        sweep -= 360.0
    return {"type": "arc", "c": [round(cx, 4), round(cy, 4)], "r": round(r, 4),
            "a0": round(a0, 3), "sweep": round(sweep, 3), "residual": round(res, 5)}


def _split_at(pts: list[Point]) -> int:
    """Where a run stops following one circle: the point furthest from the best fit."""
    fit = fit_circle(pts)
    worst, best = -1.0, len(pts) // 2
    if fit is not None:
        cx, cy, r, _ = fit
        for i in range(1, len(pts) - 1):
            d = abs(math.hypot(pts[i][0] - cx, pts[i][1] - cy) - r)
            if d > worst:
                worst, best = d, i
    return max(1, min(len(pts) - 2, best))


def _curved_edges(pts: list[Point]) -> list[dict]:
    """Describe a run of curved points as the arcs it is made of.

    Two arcs that meet - a fillet after a large radius, the eye of a hook after
    the shank - arrive here as one run. One circle does not fit both, so the run
    used to be handed over as a single long polyline and the second arc was lost.
    The run is therefore tried as a whole and cut where it stops following a
    circle. Growing a window from its first three points does not work: on a
    large radius those three points carry less curvature than the sheet carries
    noise, so the fit answers with a radius of the wrong order and then refuses
    to grow.
    """
    if len(pts) < 2:
        return []
    if all(_turn_deg(pts[i], pts[i + 1], pts[i + 2]) < 0.5 for i in range(len(pts) - 2)):
        return [{"type": "line",
                 "a": [round(pts[0][0], 4), round(pts[0][1], 4)],
                 "b": [round(pts[-1][0], 4), round(pts[-1][1], 4)]}]
    arc = _arc_edge(pts)
    if arc is not None:
        arc["from"] = [round(pts[0][0], 4), round(pts[0][1], 4)]
        arc["to"] = [round(pts[-1][0], 4), round(pts[-1][1], 4)]
        return [arc]
    if len(pts) <= 3 or math.dist(pts[0], pts[-1]) < 0.5:
        # too short to tell an arc from a corner: keep the points as they are
        return [{"type": "poly", "pts": [[round(x, 4), round(y, 4)] for x, y in pts]}]
    cut = _split_at(pts)
    return _curved_edges(pts[:cut + 1]) + _curved_edges(pts[cut:])


def ring_primitives(nodes: dict[int, Point], edges: dict[tuple[int, int], dict], ring: list[int]) -> dict:
    """Describe a closed ring as a short list of straight lines and fitted arcs."""
    n = len(ring)
    attrs = []
    source_ids = set()
    for i in range(n):
        u, v = ring[i], ring[(i + 1) % n]
        key = (u, v) if u < v else (v, u)
        attrs.append(bool(edges.get(key, {}).get("curved")))
        source_ids.update(edges.get(key, {}).get("ids", []))
    groups: list[list] = []
    for i in range(n):
        flag = attrs[i]
        a = nodes[ring[i]]
        b = nodes[ring[(i + 1) % n]]
        if groups and groups[-1][0] == flag:
            groups[-1][1].append(b)
        else:
            groups.append([flag, [a, b]])
    if len(groups) > 1 and groups[0][0] == groups[-1][0]:
        last = groups.pop()
        groups[0][1] = last[1][:-1] + groups[0][1]
    out: list[dict] = []
    for flag, pts in groups:
        if flag:
            out.extend(_curved_edges(pts))
            continue
        # straight run: keep the corners, drop the points in between
        cur = [pts[0]]
        for i in range(1, len(pts) - 1):
            p0, p1, p2 = cur[-1], pts[i], pts[i + 1]
            cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
            dot = (p1[0] - p0[0]) * (p2[0] - p1[0]) + (p1[1] - p0[1]) * (p2[1] - p1[1])
            if abs(cross) > 1e-6 or dot <= 0:
                cur.append(pts[i])
        cur.append(pts[-1])
        for i in range(len(cur) - 1):
            out.append({"type": "line", "a": [round(cur[i][0], 4), round(cur[i][1], 4)],
                        "b": [round(cur[i + 1][0], 4), round(cur[i + 1][1], 4)]})
    pts = [nodes[i] for i in ring]
    verts = []
    for e in out:
        v = e.get("a") or e.get("from") or (e.get("pts") or [None])[0]
        if v is not None:
            verts.append(v)
    return {"closed": True, "edges": out, "verts": verts, "entity_ids": sorted(source_ids),
            "bbox": [round(v, 4) for v in bbox_of(pts)],
            "area": round(abs(ring_area(pts)), 4),
            "perimeter": round(sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                                  for i in range(n)), 4)}


def point_seg_dist(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2
    t = min(1.0, max(0.0, t))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))
