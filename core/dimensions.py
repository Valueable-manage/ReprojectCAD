"""Bind printed dimensions to same-page observations before compiling constraints."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
import re

from . import detail_closure, dimension_solver, prep_geom


FILES = {"dimensions": "dimensions.json", "constraints": "constraints.json", "solution": "solution.json"}
SCHEMA_VERSION = "2.0"
VIEW_AXES = {"front": ("x", "z"), "top": ("x", "y"), "side": ("y", "z"), "side_left": ("y", "z"),
             "bottom": ("x", "y")}
UNIT_TO_MM = {"mm": 1, "cm": 10, "m": 1000, "inch": 25.4, "in": 25.4, "ft": 304.8,
              "毫米": 1, "厘米": 10, "米": 1000, "英寸": 25.4}
UNIT = re.compile(r"(?:\d)\s*(mm|cm|m|inch|in|ft|毫米|厘米|英寸|米|°|deg)\s*$", re.I)
PAGE_UNIT = re.compile(r"\s*(?:(?:所有)?尺寸单位(?:为|[:：])?\s*|(?:ALL )?DIMENSIONS (?:ARE )?IN )"
                       r"(mm|cm|m|inches|ft|毫米|厘米|英寸|米)\s*[。.]?\s*", re.I)
THICKNESS = re.compile(r"^\s*(?:板厚|厚度|THICKNESS)\s*[:：=]?\s*(\d+(?:\.\d+)?)\s*"
                       r"(mm|cm|m|inch|in|ft|毫米|厘米|英寸|米)?\s*$", re.I)
MATERIAL_THICKNESS = re.compile(r"(?:^|[^A-Za-z])t\s*=\s*(\d+(?:\.\d+)?)\s*"
                                r"(mm|cm|m|inch|in|ft|毫米|厘米|英寸|米)\b", re.I)
OVERALL_SPEC = re.compile(r"^\s*R\s*(\d+(?:\.\d+)?)\s*[X×]\s*(\d+(?:\.\d+)?)\s*[X×]\s*(\d+(?:\.\d+)?)\s*$", re.I)
SYM_TEXT = re.compile(r"孔(?:阵列|组)?\s*关于(?:两条|水平和竖直)中心线对称|HOLES\s+SYMMETRIC\s+ABOUT\s+BOTH\s+CENTERLINES", re.I)
DATUM_TEXT = re.compile(r"(?:两条)?中心线交点(?:为|是)原点|CENTERLINE\s+INTERSECTION\s+(?:IS\s+)?(?:THE\s+)?ORIGIN", re.I)
NON_NOMINAL = re.compile(r"[±<>~≈]|\d\s*[+−-]\s*\d|\b(?:MAX|MIN|REF|TYP)\b|最大|最小|参考|公差", re.I)
CAD_NUMBER = re.compile(r"\s*(?:[ØøΦ⌀R]\s*)?(\d+(?:\.\d+)?)\s*(?:mm|cm|m|inch|in|ft|毫米|厘米|英寸|米|°|deg)?\s*", re.I)


@dataclass
class DimensionBinding:
    id: str
    source: str
    raw_text: str | None
    printed_value: float | None
    view_id: str | None
    kind: str
    endpoints: list | None
    evidence_ids: list[str]
    status: str = "unresolved"
    reason: str = ""
    unit: str | None = None
    value: float | None = None
    result_unit: str | None = None
    part_id: str | None = None
    feature_ids: list[str] = field(default_factory=list)
    endpoint_refs: list[str] = field(default_factory=list)
    source_coordinates: list[float] = field(default_factory=list)


def _role(view):
    if view.get("role_source") in ("label", "legacy_label", "geometry_projection", "ai_projection"):
        return VIEW_AXES.get(view["role"])
    return None


def _projection_context(evidence, structure):
    """Derive scoped orthographic views from evidence-mapped S02 observations."""
    views = {view["id"]: view for view in evidence["views"]}
    projections = structure.get("projection_candidates") or []
    if not projections:
        return views, structure
    scoped = {**structure, "parts": [{**part, "view_ids": list(part["view_ids"])} for part in structure["parts"]],
              "feature_candidates": [{**feature, "view_ids": list(feature["view_ids"])}
                                     for feature in structure["feature_candidates"]]}
    geometry = {item["id"]: item for item in evidence["geometry"]}
    for projection in projections:
        parent = views[projection["parent_view_id"]]
        parent_box = parent.get("solid_bbox") or parent["bbox"]
        box = projection["source_bbox"]
        overlap = [max(0, min(box[2], parent_box[2])-max(box[0], parent_box[0])),
                   max(0, min(box[3], parent_box[3])-max(box[1], parent_box[1]))]
        projection_area = max(0, box[2]-box[0])*max(0, box[3]-box[1])
        parent_area = max(1e-9, (parent_box[2]-parent_box[0])*(parent_box[3]-parent_box[1]))
        if (projection["role"] == parent.get("role") and projection_area >= .6*parent_area and
                overlap[0]*overlap[1] >= .85*projection_area):
            continue
        refs = set(projection["evidence_ids"])
        contours = [contour for contour in parent["contours"] if contour["id"] in refs]
        entity_ids = list(dict.fromkeys([*(ref for ref in refs if ref in geometry),
                                         *(eid for contour in contours for eid in contour.get("entity_ids") or [])]))
        if not any(contour.get("closed") and contour.get("kind") == "outer" for contour in contours):
            row = next((row for row in structure.get("bill_of_materials") or []
                        if row["id"] == next((part.get("bom_id") for part in structure["parts"]
                                              if part["id"] == projection["part_id"]), None)), None)
            match = MATERIAL_THICKNESS.search((row or {}).get("material") or "")
            parent_scale = parent.get("scale") or {}
            scale_value = parent_scale.get("source_to_model_mm") or parent_scale.get("declared_factor")
            if match and scale_value and row.get("cells", {}).get("material"):
                source_entities = sorted((geometry[eid]["entity"] for eid in entity_ids if eid in geometry),
                                         key=lambda entity: entity.get("id") if isinstance(entity.get("id"), int) else -1)
                derived = detail_closure.close_small_gap(
                    source_entities, thickness_mm=float(match[1])*UNIT_TO_MM[match[2].lower()],
                    source_to_model_mm=scale_value, contour_id=f"{projection['id']}:derived-outline",
                    thickness_evidence_ids=[row["cells"]["material"], row["cells"]["name"]])
                if derived:
                    numeric_to_evidence = {item["entity"].get("id"): eid for eid, item in geometry.items()}
                    derived["entity_ids"] = [numeric_to_evidence[eid] for eid in derived["entity_ids"]
                                             if eid in numeric_to_evidence]
                    if derived["entity_ids"]:
                        contours.append(derived)
                        scoped_part = next(part for part in scoped["parts"] if part["id"] == projection["part_id"])
                        scoped_part["evidence_ids"] = list(dict.fromkeys([
                            *scoped_part["evidence_ids"], derived["id"]]))
        scale = dict(parent.get("scale") or {})
        if scale.get("status") == "conflict":
            scale = {"status": "unknown", "source_to_model_mm": None}
        view = {"id": projection["id"], "role": projection["role"], "role_source": "ai_projection",
                "label": f"{parent['label']} / {projection['role']}", "bbox": projection["source_bbox"],
                "solid_bbox": projection["source_bbox"], "entity_ids": entity_ids, "text_ids": [],
                "contours": contours, "scale": scale, "parent_view_id": parent["id"]}
        views[view["id"]] = view
        members = refs | set(entity_ids)
        for part in scoped["parts"]:
            if part["id"] == projection["part_id"] and view["id"] not in part["view_ids"]:
                part["view_ids"].append(view["id"])
        for feature in scoped["feature_candidates"]:
            if members.intersection(feature["evidence_ids"]) and view["id"] not in feature["view_ids"]:
                feature["view_ids"].append(view["id"])
    return views, scoped


def _projection_dimension_view(candidate, projections, views):
    if candidate.get("kind") != "linear" or not candidate.get("endpoints") or len(candidate["endpoints"]) != 2:
        return None
    points = candidate["endpoints"]
    direction = candidate.get("measurement_direction")
    if direction:
        axis = 0 if abs(direction[0]) > abs(direction[1]) else 1
    else:
        delta = [points[1][i]-points[0][i] for i in (0, 1)]
        axis = 0 if abs(delta[0]) > abs(delta[1]) else 1
    other = 1-axis
    anchors = [point[axis] for point in points]
    measured = sum(point[other] for point in points)/2
    options = []
    for projection in projections:
        if projection["id"] not in views:
            continue
        parent = views[projection["parent_view_id"]]
        parent_box = parent["bbox"]
        if any(not (parent_box[i]-8 <= point[i] <= parent_box[i+2]+8) for point in points for i in (0, 1)):
            continue
        box = projection["source_bbox"]
        anchor_margin = max(1, .1*(box[axis+2]-box[axis]))
        measure_margin = max(8, .35*(box[other+2]-box[other]))
        if (min(anchors) < box[axis]-anchor_margin or max(anchors) > box[axis+2]+anchor_margin or
                not box[other]-measure_margin <= measured <= box[other+2]+measure_margin):
            continue
        distance = (max(0, box[axis]-min(anchors), max(anchors)-box[axis+2]) +
                    max(0, box[other]-measured, measured-box[other+2]))
        options.append((distance, projection["id"]))
    if len(options) == 1:
        return options[0][1]
    if options:
        nearest = min(distance for distance, _ in options)
        closest = [vid for distance, vid in options if math.isclose(distance, nearest, abs_tol=1e-9)]
        if len(closest) == 1:
            return closest[0]
    return None


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _tol(view, source_space):
    box = view["bbox"]
    span = max(box[2] - box[0], box[3] - box[1])
    return min(.25, max(.015, span * .0005)) if source_space == "paper_mm" else min(.15, max(.004, span * .00001))


def _declared_units(evidence):
    result = set()
    for text in evidence["texts"]:
        if text["source"] == "ocr":
            continue
        match = PAGE_UNIT.fullmatch(text["raw_text"])
        if match:
            result.add("inch" if match[1].lower() == "inches" else match[1].lower())
    return result


def _unit(binding, candidate, page, declared, view, user_unit=None):
    label = candidate.get("rendered_text") or binding.raw_text or ""
    nominal_label = re.sub(r"^\s*\d+\s*-\s*(?=[ØøΦ⌀O0])", "", label)
    if NON_NOMINAL.search(nominal_label.replace("<>", "")):
        return None, "上限、下限、参考值或含公差标注需确认其约束含义。"
    if binding.source == "cad_dimension" and label and label != "<>" and not CAD_NUMBER.fullmatch(label):
        return None, "CAD 标注包含未确认的数字格式或附加说明。"
    if binding.source == "ocr" and (candidate.get("scale_check") or {}).get("status") not in (
            "cross_checked", "location_verified"):
        radial_check = (binding.kind in ("radius", "diameter") and not candidate.get("endpoints") and
                        view and view.get("scale", {}).get("source_to_model_mm"))
        if not radial_check:
            return None, "OCR 标注未通过同视图多标注比例交叉核对，需人工确认。"
    if view and view.get("scale", {}).get("status") == "conflict" and binding.source != "user_input":
        return None, "此视图比例与标注存在冲突。"
    explicit = UNIT.search(label)
    source_unit = explicit[1].lower() if explicit else candidate.get("printed_unit")
    if binding.kind == "angle":
        return (source_unit or "deg", "") if source_unit in (None, "°", "deg") else (None, "角度标注的单位不明。")
    if source_unit in UNIT_TO_MM:
        return source_unit, ""
    if binding.source == "cad_dimension" and candidate.get("measurement_factor") == 1.0:
        if page.get("cad_units") in UNIT_TO_MM:
            if declared and {UNIT_TO_MM[u] for u in declared} != {UNIT_TO_MM[page["cad_units"]]}:
                return None, "图纸声明的尺寸单位与 CAD 原生单位冲突。"
            return page["cad_units"], ""
    if len(declared) == 1:
        return next(iter(declared)), ""
    if user_unit in UNIT_TO_MM:
        return user_unit, ""
    return None, "标注缺少可确认的工程单位。"


def _rectangle(points, tolerance):
    if len(points) == 5 and math.dist(points[0], points[-1]) <= tolerance:
        points = points[:-1]
    if len(points) != 4:
        return None
    x0, y0, x1, y1 = prep_geom.bbox_of(points)
    if x1 - x0 <= tolerance or y1 - y0 <= tolerance:
        return None
    corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]
    if all(any(math.dist(p, corner) <= tolerance for p in points) for corner in corners):
        return [x0, y0, x1, y1]
    return None


def _contour_circle(contour, tolerance):
    edges = contour.get("edges") or []
    if contour.get("kind") == "outer" or not contour.get("closed") or not edges or any(
            edge.get("type") != "arc" for edge in edges):
        return None
    first = edges[0]
    center, radius = first.get("c"), first.get("r")
    if not center or not radius or abs(sum(edge.get("sweep", 0) for edge in edges)) < 350:
        return None
    if any(math.dist(center, edge["c"]) > tolerance or abs(radius-edge["r"]) > tolerance for edge in edges[1:]):
        return None
    return tuple(center)


def _observations(evidence, structure, views):
    geometry = {g["id"]: g for g in evidence["geometry"]}
    contours = {c["id"]: c for v in views.values() for c in v["contours"]}
    members = {view_id: set(view["entity_ids"]) | {c["id"] for c in view["contours"]} for view_id, view in views.items()}
    parts, holes = {}, {}
    for part in structure["parts"]:
        for vid in part["view_ids"]:
            if vid not in views or _role(views[vid]) is None:
                continue
            boxes = {}
            tolerance = _tol(views[vid], evidence["page"]["source_space"])
            for ref in part["evidence_ids"]:
                if ref not in members[vid]:
                    continue
                entity = geometry.get(ref, {}).get("entity", {})
                contour = contours.get(ref, {})
                points = []
                box = None
                if entity.get("t") == "P" and entity.get("closed") and geometry[ref]["line_kind"] == "visible":
                    points = entity.get("pts", [])
                elif entity.get("t") == "C" and geometry[ref]["line_kind"] == "visible":
                    cx, cy = entity["c"]
                    radius = entity["r"]
                    box = [cx-radius, cy-radius, cx+radius, cy+radius]
                elif contour.get("closed"):
                    box = contour.get("bbox")
                    if not box:
                        points = [point for edge in contour["edges"] for point in
                                  (edge.get("a"), edge.get("from")) if point is not None]
                if not box and points:
                    box = prep_geom.bbox_of(points)
                if box and box[2]-box[0] > tolerance and box[3]-box[1] > tolerance:
                    boxes.setdefault(tuple(box), []).append(ref)
            if boxes:
                # A part may cite an assembly silhouette and a face contour in another
                # projection.  Keep the outer silhouette as the primary observation,
                # but retain the smaller faces as separately named dimension surfaces.
                outer = [(box, refs) for box, refs in boxes.items()
                         if any(contours.get(ref, {}).get("kind") == "outer" for ref in refs)]
                choices = outer or list(boxes.items())
                box, refs = max(choices, key=lambda item: (item[0][2]-item[0][0]) * (item[0][3]-item[0][1]))
                surfaces = {box: {"surface_id": next((ref for ref in refs if ref in contours), refs[0]),
                                  "box": box, "evidence_ids": refs}}
                for contour in views[vid]["contours"]:
                    inner_box = contour.get("bbox")
                    if (not contour.get("closed") or not inner_box or tuple(inner_box) in surfaces or
                            inner_box[0] < box[0]-tolerance or inner_box[1] < box[1]-tolerance or
                            inner_box[2] > box[2]+tolerance or inner_box[3] > box[3]+tolerance or
                            inner_box[2]-inner_box[0] <= tolerance or inner_box[3]-inner_box[1] <= tolerance):
                        continue
                    equivalent = next((key for key in surfaces
                                       if max(abs(a-b) for a, b in zip(key, inner_box)) <= tolerance), None)
                    if equivalent is not None:
                        surfaces[equivalent]["evidence_ids"] = list(dict.fromkeys(
                            [*surfaces[equivalent]["evidence_ids"], contour["id"]]))
                        continue
                    area = (inner_box[2]-inner_box[0]) * (inner_box[3]-inner_box[1])
                    outer_area = (box[2]-box[0]) * (box[3]-box[1])
                    if area < .01 * outer_area:
                        continue
                    surfaces[tuple(inner_box)] = {"surface_id": contour["id"], "box": tuple(inner_box),
                                                  "evidence_ids": [contour["id"]]}
                datums = []
                for eid in views[vid]["entity_ids"]:
                    item = geometry.get(eid, {})
                    entity = item.get("entity", {})
                    if item.get("line_kind") != "center" or entity.get("t") != "L":
                        continue
                    start, end = entity["p"][:2], entity["p"][2:]
                    for axis in (0, 1):
                        other = 1-axis
                        if abs(start[axis]-end[axis]) > tolerance:
                            continue
                        coordinate = (start[axis]+end[axis])/2
                        low, high = sorted((start[other], end[other]))
                        if (box[axis]+tolerance < coordinate < box[axis+2]-tolerance and
                                low <= box[other]+.25*(box[other+2]-box[other]) and
                                high >= box[other+2]-.25*(box[other+2]-box[other])):
                            datums.append({"axis": axis, "coordinate": coordinate, "evidence_ids": [eid]})
                # Scanned/vector PDF centre lines are frequently exported as many
                # short visible dashes instead of one CAD centre-line entity.
                dash_groups = {}
                for eid in views[vid]["entity_ids"]:
                    item = geometry.get(eid, {})
                    entity = item.get("entity", {})
                    if item.get("line_kind") != "visible" or entity.get("t") != "L":
                        continue
                    start, end = entity["p"][:2], entity["p"][2:]
                    for axis in (0, 1):
                        other = 1-axis
                        if abs(start[axis]-end[axis]) > tolerance:
                            continue
                        coordinate = (start[axis]+end[axis])/2
                        if not box[axis]+tolerance < coordinate < box[axis+2]-tolerance:
                            continue
                        key = (axis, round(coordinate, 3))
                        dash_groups.setdefault(key, []).append((eid, *sorted((start[other], end[other]))))
                for (axis, coordinate), segments in dash_groups.items():
                    if len(segments) < 5:
                        continue
                    other = 1-axis
                    low, high = min(row[1] for row in segments), max(row[2] for row in segments)
                    if (low <= box[other]+.1*(box[other+2]-box[other]) and
                            high >= box[other+2]-.1*(box[other+2]-box[other])):
                        datums.append({"axis": axis, "coordinate": coordinate,
                                       "evidence_ids": [row[0] for row in segments]})
                unique_datums = []
                for axis in (0, 1):
                    options = [row for row in datums if row["axis"] == axis]
                    coordinates = {round(row["coordinate"], 5) for row in options}
                    if len(coordinates) == 1 and options:
                        unique_datums.append(options[0])
                parts[(part["id"], vid)] = {"part_id": part["id"], "box": box, "evidence_ids": refs,
                                            "surfaces": list(surfaces.values()), "datums": unique_datums,
                                            "contours": [contour for contour in views[vid]["contours"]
                                                         if contour["id"] in part["evidence_ids"]],
                                            "local_projection": views[vid].get("role_source") == "ai_projection"}
    for feature in structure["feature_candidates"]:
        if feature["kind"] != "hole" or feature["part_id"] is None:
            continue
        for vid in feature["view_ids"]:
            if vid not in members:
                continue
            points = {}
            for ref in feature["evidence_ids"]:
                if ref not in members[vid]:
                    continue
                contour = contours.get(ref, {})
                refs = [ref, *contour.get("entity_ids", [])]
                contour_center = _contour_circle(contour, _tol(views[vid], evidence["page"]["source_space"]))
                circle_refs = []
                if contour_center is None and contour.get("kind") == "opening_candidate":
                    # Prefer an original full-circle entity when PDF tracing also
                    # supplies redundant quadrant arcs for the same hole.
                    arcs = [edge for edge in contour.get("edges", []) if edge.get("type") == "arc" and edge.get("c")]
                    if arcs:
                        first = arcs[0]
                        matching = []
                        for other in views[vid]["contours"]:
                            if other.get("kind") != "opening_candidate":
                                continue
                            for edge in other.get("edges", []):
                                if (edge.get("type") == "arc" and edge.get("c") and
                                        math.dist(first["c"], edge["c"]) <= tolerance and
                                        abs(first.get("r", 0)-edge.get("r", 0)) <= tolerance):
                                    matching.append((other, edge))
                        full = [(other, edge) for other, edge in matching if abs(edge.get("sweep", 0)) >= 350]
                        if len(full) == 1:
                            other, edge = full[0]
                            contour_center = tuple(edge["c"])
                            circle_refs = [other["id"], *other.get("entity_ids", [])]
                        else:
                            unique = {edge.get("entity_id") or (tuple(edge["c"]), edge.get("a0"), edge.get("sweep")): edge
                                      for _, edge in matching}
                            contour_center = _contour_circle({"kind": "opening_candidate", "closed": True,
                                                              "edges": list(unique.values())}, tolerance)
                for item in refs:
                    entity = geometry.get(item, {}).get("entity", {})
                    if entity.get("t") == "C" and item in members[vid]:
                        points.setdefault(tuple(entity["c"]), set()).update((ref, item))
                if contour_center is not None and not points:
                    points.setdefault(contour_center, set()).update((ref, *contour.get("entity_ids", []), *circle_refs))
            if len(points) == 1:
                center, source = next(iter(points.items()))
                holes[(feature["id"], vid)] = {"feature_id": feature["id"], "part_id": feature["part_id"],
                                                "center": center, "evidence_ids": sorted(source)}
    for (fid, vid), hole in holes.items():
        tolerance = _tol(views[vid], evidence["page"]["source_space"])
        radii = []
        for contour in views[vid]["contours"]:
            for edge in contour.get("edges", []):
                if (edge.get("type") == "arc" and edge.get("c") and edge.get("r") and
                        math.dist(edge["c"], hole["center"]) <= tolerance):
                    radii.append(edge["r"])
        for eid in views[vid]["entity_ids"]:
            entity = geometry.get(eid, {}).get("entity", {})
            if entity.get("t") == "C" and math.dist(entity["c"], hole["center"]) <= tolerance:
                radii.append(entity["r"])
        if radii and max(radii)-min(radii) <= tolerance:
            hole["radius_source"] = sum(radii)/len(radii)
    return parts, holes, geometry


def _contour_axis_hit(point, axis, contour, tolerance, margin):
    """Snap a dimension extension anchor to the nearest point on a closed contour."""
    other = 1-axis
    best = None
    for edge in contour.get("edges") or []:
        if edge.get("type") == "line" and edge.get("a") and edge.get("b"):
            start, end = edge["a"], edge["b"]
            pieces = [(start, end)]
        elif edge.get("type") == "arc" and edge.get("c") and edge.get("r") and edge.get("from") \
                and edge.get("a0") is not None and edge.get("sweep") is not None:
            count = max(2, math.ceil(abs(edge["sweep"])/5))
            samples = [edge["from"]]
            for index in range(1, count+1):
                angle = math.radians(edge["a0"]+edge["sweep"]*index/count)
                samples.append([edge["c"][0]+edge["r"]*math.cos(angle),
                                edge["c"][1]+edge["r"]*math.sin(angle)])
            if edge.get("to"):
                samples[-1] = edge["to"]
            pieces = list(zip(samples, samples[1:]))
        else:
            continue
        for start, end in pieces:
            delta = end[axis]-start[axis]
            if abs(delta) <= tolerance:
                if abs(point[axis]-start[axis]) > tolerance:
                    continue
                low, high = sorted((start[other], end[other]))
                projected = min(high, max(low, point[other]))
            else:
                ratio = (point[axis]-start[axis])/delta
                snap = max(4*tolerance, min(.5, .05*margin))
                if not -1e-9 <= ratio <= 1+1e-9:
                    nearest_ratio = min(1, max(0, ratio))
                    nearest = start if nearest_ratio == 0 else end
                    if abs(point[axis]-nearest[axis]) > snap:
                        continue
                    ratio = nearest_ratio
                ratio = min(1, max(0, ratio))
                projected = start[other]+ratio*(end[other]-start[other])
            measured_coordinate = start[axis]+ratio*(end[axis]-start[axis]) if abs(delta) > tolerance else point[axis]
            distance = abs(point[other]-projected)
            if distance <= margin and (best is None or distance < best[0]-tolerance):
                best = (distance, measured_coordinate)
            elif best is not None and abs(distance-best[0]) <= tolerance:
                # A whole straight edge or several samples at the same nearest
                # location are one hit; their measured coordinate is unchanged.
                best = (best[0], best[1])
    if best is None:
        return None
    coordinate = best[1]
    anchor_id = f"{contour['id']}:axis-{axis}:{coordinate:.6f}"
    return {"kind": "coordinate", "part_id": None, "coordinate": coordinate,
            "surface_id": anchor_id,
            "evidence_ids": list(contour.get("entity_ids") or [contour["id"]])}


def _endpoint_hits(point, axis, vid, parts, holes, tolerance):
    hits = []
    direct_holes = []
    projected_holes = []
    for (_, view_id), hole in holes.items():
        if view_id != vid:
            continue
        if math.dist(point, hole["center"]) <= tolerance:
            direct_holes.append({"kind": "center", **hole})
        elif abs(point[axis]-hole["center"][axis]) <= tolerance:
            projected_holes.append({"kind": "center", **hole})
    hits.extend(direct_holes or projected_holes)
    for (_, view_id), part in parts.items():
        if view_id != vid:
            continue
        for surface in part.get("surfaces") or [{"box": part["box"], "evidence_ids": part["evidence_ids"]}]:
            box = surface["box"]
            other = 1-axis
            margin = max(tolerance, .1*(box[other+2]-box[other]))
            if part.get("local_projection"):
                margin = max(margin, 2, .35*(box[other+2]-box[other]))
            if not box[other]-margin <= point[other] <= box[other+2]+margin:
                continue
            for side, i in (("min", axis), ("max", axis+2)):
                if abs(box[i]-point[axis]) <= tolerance:
                    hits.append({"kind": "edge", "side": side, "part_id": part["part_id"],
                                 **surface})
        datum_hit = any(datum["axis"] == axis and abs(point[axis]-datum["coordinate"]) <= tolerance
                        for datum in part.get("datums") or [])
        if part.get("contours") and (part.get("local_projection") or (not hits and not datum_hit)):
            occupied = [hit["box"][axis+(2 if hit.get("side") == "max" else 0)] for hit in hits
                        if hit.get("part_id") == part["part_id"] and hit["kind"] == "edge"]
            exact_edge = any(hit.get("part_id") == part["part_id"] and hit["kind"] == "edge" and
                             abs(hit["box"][axis+(2 if hit.get("side") == "max" else 0)]-point[axis]) <= tolerance
                             for hit in hits)
            for contour in part.get("contours") or []:
                if exact_edge:
                    continue
                hit = _contour_axis_hit(point, axis, contour, tolerance, margin)
                if hit and not any(abs(hit["coordinate"]-value) <= tolerance for value in occupied):
                    hit["part_id"] = part["part_id"]
                    hits.append(hit)
                    occupied.append(hit["coordinate"])
        for datum in part.get("datums") or []:
            if (not direct_holes and datum["axis"] == axis and
                    abs(point[axis]-datum["coordinate"]) <= tolerance):
                hits.append({"kind": "datum", "part_id": part["part_id"], **datum})
    unique = {}
    for hit in hits:
        key = (hit["part_id"], hit.get("feature_id"), hit.get("surface_id"), hit["kind"],
               hit.get("side"), hit.get("coordinate"))
        unique.setdefault(key, hit)
    return list(unique.values())


def _dimension_axis(candidate, endpoints, tolerance):
    direction = candidate.get("measurement_direction")
    dx, dy = direction if direction else (endpoints[1][0]-endpoints[0][0], endpoints[1][1]-endpoints[0][1])
    threshold = 1e-5 if direction else tolerance
    if abs(dx) > threshold and abs(dy) <= threshold:
        return 0
    if abs(dy) > threshold and abs(dx) <= threshold:
        return 1
    return None


class Compiler:
    def __init__(self):
        self.variables = {}
        self.equations = []
        self.frames = {}
        self.sizes = set()

    def variable(self, part, feature, vid, axis, kind, surface=None):
        key = ":".join((part, surface or feature or "part", vid or "part", axis or "scalar", kind))
        self.variables[key] = {"part_id": part, "feature_id": feature, "view_id": vid, "axis": axis, "kind": kind,
                               "surface_id": surface, "unit": "deg" if kind == "angle" else "mm"}
        return key

    def add(self, terms, value, sources, kind, *, op="eq"):
        self.equations.append({"id": f"C{len(self.equations)+1}", "terms": terms, "value": value, "op": op,
                               "kind": kind, "source_ids": list(dict.fromkeys(sources))})

    def endpoint(self, hit, vid, axis):
        kind = (hit["side"] if hit["kind"] == "edge" else "datum" if hit["kind"] == "datum" else
                "coordinate" if hit["kind"] == "coordinate" else "center")
        return self.variable(hit["part_id"], hit.get("feature_id"), vid, axis, kind, hit.get("surface_id"))

    def extent(self, part, vid, axis, sources, surface=None, shared=False):
        key = (part, vid, axis, surface)
        if key in self.sizes:
            return
        self.sizes.add(key)
        size = self.variable(part, None, None, axis, "extent", None if shared else surface)
        lo = self.variable(part, None, vid, axis, "min", surface)
        hi = self.variable(part, None, vid, axis, "max", surface)
        self.add({size: 1, hi: -1, lo: 1}, 0, sources, "extent_definition")
        self.add({size: 1}, 0, sources, "nonnegative_extent", op="ge")


def _bind_linear(binding, candidate, view, parts, holes, compiler, tolerance):
    points = binding.endpoints
    axes = _role(view)
    if not axes or not points or len(points) != 2:
        return "缺少可确认的正投影视图或两端标注定位。"
    i = _dimension_axis(candidate, points, tolerance)
    if i is None or abs(points[1][i] - points[0][i]) <= tolerance:
        return "斜向或零跨度尺寸没有可解的轴向端点。"
    axis = axes[i]
    vid = view["id"]
    ordered = sorted(points, key=lambda p: p[i])
    hits = [_endpoint_hits(p, i, vid, parts, holes, tolerance) for p in ordered]
    pairs = []
    for left in hits[0]:
        for right in hits[1]:
            if left["part_id"] != right["part_id"]:
                continue
            if left["kind"] == right["kind"] == "datum":
                continue
            pairs.append((left, right))
    if any(a["kind"] == b["kind"] == "edge" and a.get("surface_id") == b.get("surface_id")
           for a, b in pairs):
        pairs = [(a, b) for a, b in pairs if not (a["kind"] == b["kind"] == "edge" and
                                                  a.get("surface_id") != b.get("surface_id"))]
    unique = {((a["part_id"], a.get("feature_id"), a.get("surface_id"), a["kind"], a.get("side")),
               (b["part_id"], b.get("feature_id"), b.get("surface_id"), b["kind"], b.get("side"))): (a, b)
              for a, b in pairs}
    if len(unique) != 1:
        return "尺寸端点有多个候选或无法定位到同一部件轮廓、中心线或孔中心。"
    left, right = next(iter(unique.values()))
    a, b = compiler.endpoint(left, vid, axis), compiler.endpoint(right, vid, axis)
    if a == b:
        return "两个量测端点引用了同一个参数。"
    binding.endpoint_refs = [a, b]
    binding.source_coordinates = [
        hit["box"][i+(2 if hit.get("side") == "max" else 0)] if hit["kind"] == "edge" else
        hit["center"][i] if hit["kind"] == "center" else hit["coordinate"]
        for hit in (left, right)]
    binding.part_id = left["part_id"]
    binding.feature_ids = [hit["feature_id"] for hit in (left, right) if hit["kind"] == "center"]
    binding.evidence_ids = list(dict.fromkeys(binding.evidence_ids + left["evidence_ids"] + right["evidence_ids"]))
    same_surface = left.get("surface_id") == right.get("surface_id")
    binding.kind = ("center_distance" if all(h["kind"] == "center" for h in (left, right)) else
                    "overall_extent" if all(h["kind"] == "edge" for h in (left, right)) and same_surface
                    else "edge_distance")
    if binding.kind != "center_distance":
        surface = (left.get("surface_id") if left["kind"] == "edge" and
                   (right["kind"] != "edge" or same_surface) else
                   right.get("surface_id") if right["kind"] == "edge" and
                   (left["kind"] != "edge" or same_surface) else None)
        if surface is not None:
            primary = parts.get((binding.part_id, vid), {})
            primary_surface = next((row.get("surface_id") for row in primary.get("surfaces") or []
                                    if row["box"] == primary.get("box")), None)
            compiler.extent(binding.part_id, vid, axis, [binding.id], surface, shared=surface == primary_surface)
    compiler.add({b: 1, a: -1}, binding.value, [binding.id], binding.kind)
    return ""


def _verify_unlinked_radial(binding, candidate, view, parts, evidence):
    """Verify an OCR radius/diameter against geometry without inventing a feature."""
    scale = (view.get("scale") or {}).get("source_to_model_mm")
    text = next((row for row in evidence["texts"] if row["id"] == candidate.get("text_id")), None)
    if not scale or not text or candidate.get("center_candidates") or candidate.get("leader_candidates"):
        return False
    factor = 2 if binding.kind == "diameter" else 1
    expected = binding.value/(scale*factor)
    tolerance = max(.0001, expected*.03)
    text_box = text["bbox"]
    text_center = [(text_box[0]+text_box[2])/2, (text_box[1]+text_box[3])/2]
    matches = {}
    for contour in view["contours"]:
        for edge in contour.get("edges") or []:
            if (edge.get("type") != "arc" or not edge.get("c") or not edge.get("r") or
                    abs(edge["r"]-expected) > tolerance):
                continue
            sweep = abs(edge.get("sweep", 0))
            if (binding.kind == "diameter" and sweep < 350) or (binding.kind == "radius" and not 20 <= sweep < 350):
                continue
            center = tuple(edge["c"])
            key = tuple(round(value, 4) for value in center)
            row = matches.setdefault(key, {"center": center, "refs": set(), "owners": set()})
            row["refs"].update([contour["id"], *contour.get("entity_ids", [])])
            for (part_id, vid), observation in parts.items():
                if vid != view["id"]:
                    continue
                if contour["id"] in {item["id"] for item in observation.get("contours") or []}:
                    row["owners"].add(part_id)
                elif ((binding.kind == "diameter" and contour.get("kind") == "opening_candidate") or
                      binding.kind == "radius"):
                    # S02 may cite only the containing silhouette while the printed
                    # radius belongs to one of its interior contour arcs.  Position
                    # establishes ownership here; overlapping owners stay ambiguous.
                    box = observation["box"]
                    if box[0] <= center[0] <= box[2] and box[1] <= center[1] <= box[3]:
                        row["owners"].add(part_id)
    if not matches:
        return False
    ordered = sorted(matches.values(), key=lambda row: (math.dist(text_center, row["center"]), row["center"]))
    chosen = ordered[0]
    if len(chosen["owners"]) != 1:
        return False
    if binding.kind == "diameter":
        if len(ordered) != 1:
            return False
    elif len(ordered) > 1:
        nearest = math.dist(text_center, chosen["center"])
        second = math.dist(text_center, ordered[1]["center"])
        # Several equally near arcs of the printed radius on one part corroborate
        # the contour measurement.  Ambiguity across different owners remains
        # unresolved, and no new hole or radial feature is created here.
        shared_owner = set.intersection(*(set(row["owners"]) for row in ordered)) if ordered else set()
        if second < nearest*1.5 and len(shared_owner) != 1:
            return False
    binding.status = "verified"
    binding.kind = "circle_diameter" if binding.kind == "diameter" else "contour_radius"
    binding.part_id = next(iter(chosen["owners"]))
    binding.evidence_ids = list(dict.fromkeys([*binding.evidence_ids, *sorted(chosen["refs"])]))
    return True


def _bind_radial(binding, candidate, view, holes, compiler, tolerance, parts=None, evidence=None):
    center = candidate.get("radial_center")
    options = [h for (_, vid), h in holes.items() if vid == view["id"]]
    if center is not None:
        matches = [h for h in options if math.dist(center, h["center"]) <= tolerance]
    else:
        anchored = {c["entity_id"] for c in candidate.get("center_candidates", []) if c.get("leader_entity_ids")}
        matches = [h for h in options if anchored.intersection(h["evidence_ids"])]
    count = candidate.get("count", 1)
    if count > 1 and center is None and len(options) == count:
        matches = options
    if len(matches) != count:
        if not matches and parts is not None and evidence is not None and _verify_unlinked_radial(
                binding, candidate, view, parts, evidence):
            return ""
        return "圆径缺少唯一孔心或引线定位，或标注数量与可定位孔组不一致。"
    if binding.source == "ocr" and (candidate.get("scale_check") or {}).get("status") not in (
            "cross_checked", "location_verified"):
        scale = view.get("scale", {}).get("source_to_model_mm")
        factor = 2 if binding.kind == "diameter" else 1
        if not scale or any(not match.get("radius_source") or not math.isclose(
                match["radius_source"]*scale*factor, binding.value, rel_tol=.03) for match in matches):
            return "圆径文字与已标定视图中的圆弧大小不能交叉核对。"
    binding.part_id = matches[0]["part_id"]
    binding.feature_ids = [match["feature_id"] for match in matches]
    binding.evidence_ids = list(dict.fromkeys(binding.evidence_ids +
                                               [ref for match in matches for ref in match["evidence_ids"]]))
    for match in matches:
        key = compiler.variable(binding.part_id, match["feature_id"], None, None, "diameter")
        binding.endpoint_refs.append(key)
        compiler.add({key: 1}, binding.value * (2 if binding.kind == "radius" else 1), [binding.id], binding.kind)
    return ""


def _mirrors(points, lines, coordinate, tolerance):
    other = 1 - coordinate
    low, high = min(p[other] for p in points.values()), max(p[other] for p in points.values())
    accepted = {}
    for eid, line in lines:
        start, end = line[:2], line[2:]
        if abs(start[coordinate] - end[coordinate]) > tolerance:
            continue
        if min(start[other], end[other]) > low + tolerance or max(start[other], end[other]) < high - tolerance:
            continue
        datum = (start[coordinate] + end[coordinate]) / 2
        pairs = set()
        for fid, point in points.items():
            reflection = list(point)
            reflection[coordinate] = 2 * datum - point[coordinate]
            hits = [other_id for other_id, other_point in points.items() if math.dist(other_point, reflection) <= tolerance]
            if len(hits) != 1:
                break
            pairs.add(tuple(sorted((fid, hits[0]))))
        else:
            accepted.setdefault(round(datum, 5), (eid, sorted(pairs)))
    return next(iter(accepted.values())) if len(accepted) == 1 else None


def _array_symmetry(evidence, structure, views, holes, geometry, compiler, issues):
    for vid, view in views.items():
        axes = _role(view)
        if not axes or len(structure["parts"]) != 1:
            continue
        texts = [t for t in evidence["texts"] if t["id"] in view["text_ids"] and t["source"] != "ocr"]
        symmetry = [t["id"] for t in texts if SYM_TEXT.search(t["raw_text"])]
        if not symmetry:
            continue
        datum = [t["id"] for t in texts if DATUM_TEXT.search(t["raw_text"])]
        scoped = {fid: h for (fid, view_id), h in holes.items() if view_id == vid}
        points = {fid: hole["center"] for fid, hole in scoped.items()}
        lines = [(eid, geometry[eid]["entity"]["p"]) for eid in view["entity_ids"]
                 if eid in geometry and geometry[eid]["line_kind"] == "center" and geometry[eid]["entity"]["t"] == "L"]
        matches = [_mirrors(points, lines, i, _tol(view, evidence["page"]["source_space"])) for i in (0, 1)] if points else []
        if not datum or len(scoped) < 2 or not matches or any(match is None for match in matches):
            issues.append({"kind": "datum_unresolved", "view_id": vid, "evidence_ids": symmetry + datum,
                           "message": "孔阵列的对称中心线或原点无法唯一确定。"})
            continue
        authored = []
        for i, (line_id, pairs) in enumerate(matches):
            for left, right in pairs:
                a = compiler.endpoint({"kind": "center", **scoped[left]}, vid, axes[i])
                b = compiler.endpoint({"kind": "center", **scoped[right]}, vid, axes[i])
                sources = symmetry + datum + [line_id] + scoped[left]["evidence_ids"] + scoped[right]["evidence_ids"]
                compiler.add({a: 1} if a == b else {a: 1, b: 1}, 0, sources,
                             "datum_centerline" if a == b else "symmetry_about_datum")
                if left != right:
                    parallel = axes[1 - i]
                    c = compiler.endpoint({"kind": "center", **scoped[left]}, vid, parallel)
                    d = compiler.endpoint({"kind": "center", **scoped[right]}, vid, parallel)
                    compiler.add({c: 1, d: -1}, 0, sources, "symmetry_parallel_coordinate")
                authored.append(sources[-1])
        compiler.frames[vid] = {"axes": list(axes), "origin": "labelled_centerline_intersection",
                                "evidence_ids": list(dict.fromkeys(symmetry + datum + [m[0] for m in matches] + authored))}


def _thickness(evidence, structure, views, user_value, declared, compiler, bindings, issues, user_unit=None):
    if len(structure["parts"]) != 1:
        if user_value is not None:
            issues.append({"kind": "thickness_owner_unresolved", "message": "给定厚度无法唯一归属到单个部件。"})
        elif len(views) == 1:
            view = next(iter(views.values()))
            if _role(view) and not any(THICKNESS.fullmatch(t["raw_text"]) and t["source"] != "ocr"
                                      for t in evidence["texts"] if t["id"] in view["text_ids"]):
                issues.append({"kind": "thickness_required", "view_id": view["id"],
                               "message": "单一正投影视图缺少可确认的厚度，部件或厚度归属仍待核对。"})
        return None
    part = structure["parts"][0]
    part_views = [views[vid] for vid in part["view_ids"] if vid in views]
    # A labelled single view has one unobserved direction. Unlabelled views do not name that axis.
    primary = (part_views[0] if len(part_views) == 1 else
               next((v for v in part_views if v["role"] == "top"), None) if part["id"] == "declared-plate" else None)
    axes = _role(primary) if primary else None
    if axes is None:
        if user_value is not None:
            issues.append({"kind": "thickness_axis_unresolved", "message": "给定厚度没有可确认的单视图厚度轴。"})
        return None
    axis = (set("xyz") - set(axes)).pop()
    vid = primary["id"]
    measurements = []
    for item in evidence["texts"]:
        match = THICKNESS.fullmatch(item["raw_text"])
        if match and item["id"] in primary["text_ids"] and item["source"] != "ocr":
            measurements.append((item["id"], item["raw_text"], float(match[1]), "native_text", match[2]))
    if user_value is not None:
        measurements.append((f"{evidence['page']['id']}:user-thickness", None, user_value, "user_input", "mm"))
    current = compiler.variable(part["id"], None, None, axis, "extent")
    for bid, label, amount, source, explicit_unit in measurements:
        binding = DimensionBinding(bid, source, label, amount, vid, "thickness", None, [bid],
                                   part_id=part["id"], endpoint_refs=[current])
        unit, reason = _unit(binding, {"printed_unit": explicit_unit.lower() if explicit_unit else None},
                             evidence["page"], declared, None, user_unit)
        if unit and _finite(amount) and 0 < amount <= 100000:
            binding.unit, binding.result_unit, binding.value, binding.status = unit, "mm", amount * UNIT_TO_MM[unit], "bound"
            compiler.add({current: 1}, binding.value, [bid], "thickness")
        else:
            binding.reason = reason or "厚度必须是有限正数。"
        bindings.append(binding)
    return {"part_id": part["id"], "axis": axis, "variable_id": current}


def _bom_thicknesses(evidence, structure, compiler, bindings):
    """Read explicit per-row material thickness without assigning it to another part."""
    rows = {row["id"]: row for row in structure.get("bill_of_materials", [])}
    output = []
    for part in structure["parts"]:
        row = rows.get(part.get("bom_id"))
        if not row:
            continue
        match = MATERIAL_THICKNESS.search(row.get("material") or "")
        source = (row.get("cells") or {}).get("material")
        if not match or not source:
            continue
        amount, unit = float(match[1]), match[2].lower()
        key = compiler.variable(part["id"], None, None, None, "wall_thickness")
        binding = DimensionBinding(f"{source}:thickness", "native_text" if source else "bom", row["material"],
                                   amount, None, "wall_thickness", None, [source, row["cells"]["name"]],
                                   status="bound", unit=unit, value=amount*UNIT_TO_MM[unit], result_unit="mm",
                                   part_id=part["id"], endpoint_refs=[key])
        bindings.append(binding)
        compiler.add({key: 1}, binding.value, binding.evidence_ids, "wall_thickness")
        output.append({"part_id": part["id"], "axis": None, "variable_id": key})
    return output


def _overall_spec(evidence, structure, views, parts, compiler, bindings, declared, user_unit):
    """Bind R×height×depth title specifications only after two-view verification."""
    unit = user_unit if user_unit in UNIT_TO_MM else next(iter(declared)) if len(declared) == 1 else None
    if not unit:
        return
    for text in evidence["texts"]:
        match = OVERALL_SPEC.fullmatch(text["raw_text"])
        if not match:
            continue
        radius, height, depth = (float(value)*UNIT_TO_MM[unit] for value in match.groups())
        for part in structure["parts"]:
            if part["kind"] != "box":
                continue
            front = next((views[vid] for vid in part["view_ids"] if vid in views and views[vid]["role"] == "front"), None)
            top = next((views[vid] for vid in part["view_ids"] if vid in views and views[vid]["role"] == "top"), None)
            if not front or not top or (part["id"], front["id"]) not in parts or (part["id"], top["id"]) not in parts:
                continue
            height_binding = next((b for b in bindings if b.status == "bound" and b.part_id == part["id"] and
                                   b.view_id == front["id"] and b.kind == "overall_extent" and
                                   math.isclose(b.value, height, rel_tol=.005)), None)
            top_scale = top.get("scale", {}).get("source_to_model_mm")
            front_scale = front.get("scale", {}).get("source_to_model_mm")
            if not height_binding or not top_scale or not front_scale:
                continue
            top_observation = parts[(part["id"], top["id"])]
            measured_depth = (top_observation["box"][3]-top_observation["box"][1])*top_scale
            if not math.isclose(measured_depth, depth, rel_tol=.01, abs_tol=.5):
                continue
            front_observation = parts[(part["id"], front["id"])]
            front_refs = set(front_observation["evidence_ids"])
            arcs = [edge for contour in front["contours"] if contour["id"] in front_refs
                    for edge in contour.get("edges", []) if edge.get("type") == "arc" and edge.get("r")]
            if not any(math.isclose(edge["r"]*front_scale, radius, rel_tol=.015) for edge in arcs):
                continue
            primary_surface = next((row.get("surface_id") for row in top_observation.get("surfaces", [])
                                    if row["box"] == top_observation["box"]), None)
            compiler.extent(part["id"], top["id"], "y", [text["id"], height_binding.id], primary_surface, shared=True)
            low = compiler.variable(part["id"], None, top["id"], "y", "min", primary_surface)
            high = compiler.variable(part["id"], None, top["id"], "y", "max", primary_surface)
            binding = DimensionBinding(f"{text['id']}:overall-depth", "ocr_cross_checked", text["raw_text"], depth,
                                       top["id"], "overall_extent", [[top_observation["box"][0], top_observation["box"][1]],
                                                                    [top_observation["box"][0], top_observation["box"][3]]],
                                       [text["id"], height_binding.id, *front_observation["evidence_ids"],
                                        *top_observation["evidence_ids"]], status="bound", unit="mm", value=depth,
                                       result_unit="mm", part_id=part["id"], endpoint_refs=[low, high])
            bindings.append(binding)
            compiler.add({high: 1, low: -1}, depth, binding.evidence_ids, "overall_extent")
            return


def build(evidence: dict, structure: dict, *, user_thickness: float | None = None, user_unit: str | None = None):
    page = evidence["page"]
    user_unit = user_unit if user_unit in UNIT_TO_MM else None
    if structure["page_id"] != page["id"]:
        raise ValueError("尺寸求解的结构和图纸不是同一个证据页。")
    views, structure = _projection_context(evidence, structure)
    projections = structure.get("projection_candidates") or []
    declared = _declared_units(evidence)
    parts, holes, geometry = _observations(evidence, structure, views)
    bindings = []
    compiler = Compiler()
    issues = []
    for (fid, vid), hole in holes.items():
        axes = _role(views[vid])
        if axes:
            for axis in axes:
                compiler.endpoint({"kind": "center", **hole}, vid, axis)
            compiler.frames[vid] = {"axes": list(axes), "origin": "unlocated", "evidence_ids": []}
    for candidate in evidence["dimension_candidates"]:
        original_vid = candidate.get("view_id")
        vid = _projection_dimension_view(candidate, projections, views) or original_vid
        if (vid != original_vid and (candidate.get("scale_check") or {}).get("status") == "outlier" and
                (candidate.get("confidence") or 0) >= .75):
            # A parent detail can contain several non-uniform projections. Its
            # shared outlier group is not a reason to discard a confident value
            # after the endpoints have found one unique local projection.
            candidate = {**candidate, "scale_check": {**candidate["scale_check"],
                         "status": "location_verified", "source": "unique_projection_reassignment"}}
        binding = DimensionBinding(candidate["id"], candidate["source"],
                                   candidate.get("raw_text") or candidate.get("rendered_text"),
                                   candidate.get("printed_value"), vid, candidate["kind"], candidate.get("endpoints"),
                                   [candidate["id"], *candidate["entity_ids"]])
        bindings.append(binding)
        if candidate.get("text_id"):
            binding.evidence_ids.append(candidate["text_id"])
        if candidate.get("usage") == "excluded":
            binding.status, binding.reason = "excluded", "标题栏或其他排除区域。"
            continue
        if candidate.get("text_suppressed"):
            binding.status, binding.reason = "excluded", "CAD 尺寸设置为隐藏标注值。"
            continue
        if candidate.get("status") == "unread" and not candidate.get("printed_value"):
            binding.status, binding.reason = "excluded", "未读到该尺寸线的印刷数值，不作为数值约束。"
            continue
        if (candidate.get("scale_check") or {}).get("status") == "outlier":
            binding.status, binding.reason = "excluded", "OCR 数值未通过同视图比例核对，已排除错误读数。"
            continue
        view = views.get(vid)
        unit, reason = _unit(binding, candidate, page, declared, view, user_unit)
        amount = binding.printed_value
        binding.unit = unit
        if not _finite(amount) or amount <= 0 or not unit or not view:
            binding.reason = reason or "缺少正的明确标注值或可归属的视图。"
            continue
        binding.result_unit = "deg" if unit in ("deg", "°") else "mm"
        binding.value = amount * UNIT_TO_MM.get(unit, 1)
        tolerance = _tol(view, page["source_space"])
        if binding.kind == "linear":
            reason = _bind_linear(binding, candidate, view, parts, holes, compiler, tolerance)
        elif binding.kind in ("radius", "diameter"):
            reason = _bind_radial(binding, candidate, view, holes, compiler, tolerance, parts, evidence)
        else:
            reason = "此类角度、坐标或组合标注暂缺可靠的顶点/基准关联。"
        binding.reason = reason
        if not reason:
            if binding.status != "verified":
                binding.status = "bound"
    _overall_spec(evidence, structure, views, parts, compiler, bindings, declared, user_unit)
    _array_symmetry(evidence, structure, views, holes, geometry, compiler, issues)
    thicknesses = _bom_thicknesses(evidence, structure, compiler, bindings) if len(structure["parts"]) > 1 else []
    thickness = _thickness(evidence, structure, views, user_thickness, declared, compiler, bindings, issues, user_unit)
    result = dimension_solver.solve(compiler.variables, compiler.equations)
    values = {row["id"]: row for row in result["values"]}
    resolved_thicknesses = []
    for item in thicknesses:
        extent = values[item["variable_id"]]
        resolved_thicknesses.append({**item, "value_mm": extent["value"], "status": extent["status"]})
    if thickness:
        extent = values[thickness["variable_id"]]
        thickness = {**thickness, "value_mm": extent["value"], "status": extent["status"]}
        if thickness["status"] == "free":
            issues.append({"kind": "thickness_required", "axis": thickness["axis"], "part_id": thickness["part_id"],
                           "message": "缺少厚度方向的明确尺寸，请提供零件厚度后重新核对。"})
    issues.extend(result.pop("issues"))
    if any(b.status == "unresolved" for b in bindings):
        issues.append({"kind": "unbound_dimensions", "dimension_ids": [b.id for b in bindings if b.status == "unresolved"],
                       "message": "存在未归属或不能作为精确约束的标注。"})
    if not compiler.equations:
        issues.append({"kind": "no_equations", "message": "本次没有可求解的工程尺寸约束。"})
    status = "conflict" if any(i["kind"] == "constraint_conflict" for i in issues) else (
        "needs_confirmation" if issues or result["remaining_dof"] or structure["status"] != "candidates" else "solved")
    header = {"schema_version": SCHEMA_VERSION, "page_id": page["id"], "assembly_id": structure["assembly"]["id"]}
    return {"dimensions": {**header, "bindings": [asdict(b) for b in bindings]},
            "constraints": {**header, "variables": compiler.variables, "constraints": compiler.equations},
            "solution": {**header, **result, "status": status, "issues": issues, "frames": compiler.frames,
                         "thickness": thickness, "thicknesses": resolved_thicknesses,
                         "unit_confirmation": {"unit": user_unit, "source": "user_input"} if user_unit else None}}
