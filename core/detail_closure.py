"""Conservative closure of a nearly closed sheet-metal detail outline.

Only a single small gap in the largest connected visible-line component can be
closed.  The gap is bounded by the explicitly printed sheet thickness and the
view scale; disconnected centre-line dashes never participate in the graph.
"""
from __future__ import annotations

import math

from . import prep_geom as G, prep_sheet


def _components(nodes, edges):
    adjacency = {node: set() for node in nodes}
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    unseen = set(nodes)
    result = []
    while unseen:
        stack = [unseen.pop()]
        members = set(stack)
        while stack:
            for other in adjacency[stack.pop()] - members:
                members.add(other)
                unseen.discard(other)
                stack.append(other)
        component_edges = {key: value for key, value in edges.items() if key[0] in members}
        length = sum(math.dist(nodes[u], nodes[v]) for u, v in component_edges)
        result.append((length, members, component_edges))
    return sorted(result, key=lambda row: -row[0])


def _sample(contour):
    points = []
    for edge in contour.get("edges") or []:
        if edge.get("type") == "line" and edge.get("a") and edge.get("b"):
            if not points:
                points.append(tuple(edge["a"]))
            points.append(tuple(edge["b"]))
        elif edge.get("type") == "arc" and edge.get("c") and edge.get("r") and edge.get("from"):
            a0, sweep = edge.get("a0"), edge.get("sweep")
            if a0 is None or sweep is None:
                return None
            if not points:
                points.append(tuple(edge["from"]))
            count = max(1, math.ceil(abs(sweep) / 10))
            for index in range(1, count + 1):
                angle = math.radians(a0 + sweep * index / count)
                points.append((edge["c"][0] + edge["r"] * math.cos(angle),
                               edge["c"][1] + edge["r"] * math.sin(angle)))
            if edge.get("to"):
                points[-1] = tuple(edge["to"])
        else:
            return None
    if len(points) < 4 or math.dist(points[0], points[-1]) > 1e-4:
        return None
    return points if abs(G.ring_area(points)) > 1e-6 else None


def _simple_ring(points):
    """Reject crossings between non-adjacent pieces of a sampled boundary."""
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def intersects(a, b, c, d):
        ab_c, ab_d = cross(a, b, c), cross(a, b, d)
        cd_a, cd_b = cross(c, d, a), cross(c, d, b)
        if ((ab_c > 1e-9 and ab_d < -1e-9) or (ab_c < -1e-9 and ab_d > 1e-9)) and \
                ((cd_a > 1e-9 and cd_b < -1e-9) or (cd_a < -1e-9 and cd_b > 1e-9)):
            return True
        # The contour builder already welds adjacent graph nodes.  Treating
        # collinear tolerance contacts between arc samples as crossings rejects
        # valid tightly curved sheet details, so only proper crossings count.
        return False

    segments = list(zip(points, points[1:]))
    for i, (a, b) in enumerate(segments):
        for j in range(i + 1, len(segments)):
            if j == i + 1 or (i == 0 and j == len(segments) - 1):
                continue
            if intersects(a, b, *segments[j]):
                return False
    return True


def close_small_gap(entities, *, thickness_mm, source_to_model_mm, contour_id, thickness_evidence_ids):
    """Return one evidenced derived outer contour, or ``None`` when unsafe.

    ``entities`` are original drawing entities.  The temporary closing edge is
    deliberately not included in ``entity_ids``: it is a derivation, not an
    original drawing observation.
    """
    if not isinstance(thickness_mm, (int, float)) or not isinstance(source_to_model_mm, (int, float)) \
            or thickness_mm <= 0 or source_to_model_mm <= 0:
        return None
    visible = [entity for entity in entities if entity.get("s") != "d"]
    lines = G.merge_collinear(G.entity_segments(visible))
    solid = [line for line in lines if not line["dashed"]]
    nodes, edges = G.build_graph(solid)
    components = _components(nodes, edges)
    if not components:
        return None
    _, members, main_edges = components[0]
    degrees = {node: 0 for node in members}
    for u, v in main_edges:
        degrees[u] += 1
        degrees[v] += 1
    endpoints = sorted((node for node, degree in degrees.items() if degree == 1),
                       key=lambda node: nodes[node])
    if len(endpoints) == 0:
        existing = prep_sheet.build_contours(visible)
        if existing.get("degraded") or len(existing.get("outer") or []) != 1:
            return None
        contour = existing["outer"][0]
        samples = _sample(contour)
        if not samples or not _simple_ring(samples):
            return None
        source_ids = sorted({eid for edge in main_edges.values() for eid in edge.get("ids") or []
                             if isinstance(eid, (int, float)) and not isinstance(eid, bool)})
        contour.update({"id": contour_id, "kind": "outer", "closed": True,
                        "derived": "connected_sheet_outline", "entity_ids": source_ids,
                        "thickness_evidence_ids": list(thickness_evidence_ids or []),
                        "closure": {"gap_source": 0, "thickness_mm": thickness_mm,
                                    "source_to_model_mm": source_to_model_mm}})
        return contour
    if len(endpoints) != 2:
        return None
    # A second open component is another unexplained gap, not harmless decoration.
    for _, other_nodes, other_edges in components[1:]:
        other_degrees = {node: 0 for node in other_nodes}
        for u, v in other_edges:
            other_degrees[u] += 1
            other_degrees[v] += 1
        if any(degree == 1 for degree in other_degrees.values()):
            return None
    a, b = (nodes[node] for node in endpoints)
    gap = math.dist(a, b)
    points = [nodes[node] for node in members]
    box = G.bbox_of(points)
    span = max(box[2] - box[0], box[3] - box[1])
    thickness_source = thickness_mm / source_to_model_mm
    if not (0 < gap <= min(2 * thickness_source, .05 * span)):
        return None
    numeric_ids = [entity.get("id") for entity in visible if isinstance(entity.get("id"), int)
                   and not isinstance(entity.get("id"), bool)]
    temporary_id = max(numeric_ids, default=-1) + 1
    closing = {"id": temporary_id, "t": "L", "p": [*a, *b], "s": "v"}
    result = prep_sheet.build_contours([*visible, closing])
    if result.get("degraded") or len(result.get("outer") or []) != 1:
        return None
    contour = result["outer"][0]
    samples = _sample(contour)
    if not samples or not _simple_ring(samples):
        return None
    # A bridge enclosing almost no area is not a plausible sheet cross-section.
    if abs(G.ring_area(samples)) < max(2 * gap * thickness_source, 1e-4):
        return None
    source_ids = sorted({eid for edge in main_edges.values() for eid in edge.get("ids") or []
                         if isinstance(eid, (int, float)) and not isinstance(eid, bool)})
    # IDs remain numeric here; the caller maps them to its global evidence IDs.
    contour.update({"id": contour_id, "kind": "outer", "closed": True,
                    "derived": "small_gap_sheet_closure", "entity_ids": source_ids,
                    "thickness_evidence_ids": list(thickness_evidence_ids or []),
                    "closure": {"gap_source": gap, "thickness_mm": thickness_mm,
                                "source_to_model_mm": source_to_model_mm}})
    return contour
