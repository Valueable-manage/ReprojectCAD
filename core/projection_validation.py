"""Compare deterministic CAD projections with evidence from the original sheet."""
from __future__ import annotations

import json
import math
import re
from zipfile import BadZipFile

from shapely.errors import ShapelyError
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from . import projection_kernel as kernel
from .dimension_solver import ABS_TOLERANCE as DIM_TOL

FILES = {"projections": "projections.json", "validation_report": "validation_report.json"}
VERSION = "2.0"
MAX_VIEWS = 12
MAX_POINTS = 75_000
DATUM = re.compile(r"(?:两条)?中心线交点(?:为|是)原点|CENTERLINE INTERSECTION (?:IS )?(?:THE )?ORIGIN", re.I)
SECTION = re.compile(r"剖切\s*([XYZ])\s*=\s*(-?\d+(?:\.\d+)?)\s*mm", re.I)


def _dump(folder, files):
    for key, data in files.items():
        (folder / FILES[key]).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                                         encoding="utf-8")


def unfinished(folder, *, code, message, page_id=None):
    report = {"schema_version": VERSION, "page_id": page_id, "status": "not_verified",
              "checks": [{"id": "S06:unavailable", "kind": code, "status": "not_run", "severity": "critical",
                          "message": message, "source_ids": [], "projection_ids": [], "suspected_stage": "S06"}],
              "views": [], "summary": {"passed": 0, "failed": 0, "not_run": 1}}
    _dump(folder, {"validation_report": report, "projections": {"schema_version": VERSION, "page_id": page_id,
                                                               "unit": "mm", "views": []}})
    return report


def _scale(evidence, view, bindings):
    scale = view["scale"]
    value = scale.get("source_to_model_mm")
    if not value or scale["status"] == "conflict" or not math.isfinite(value) or value <= 0:
        return None
    if scale["status"] == "declared":
        return value, scale["source"]
    # DXF model-space units also need independent evidence that this view is drawn to size.
    if evidence["page"]["source_space"] == "cad_units" and scale["source"] == "cad_units":
        native = {c["id"]: c for c in evidence["dimension_candidates"] if c["source"] == "cad_dimension"}
        for binding in bindings:
            row = native.get(binding["id"])
            if binding["view_id"] == view["id"] and binding["status"] == "bound" and row:
                length = row.get("measured")
                if length and row.get("measurement_factor") == 1 and abs(length * value - binding["value"]) <= DIM_TOL:
                    return value, "cad_units_verified_by_native_dimension"
        if any(t["id"] in view["text_ids"] and t["source"] == "native_cad" and
               re.fullmatch(r"按原尺寸绘制|DRAWN AT 1:1", t["raw_text"].strip(), re.I) for t in evidence["texts"]):
            return value, "native_1_to_1_note"
    return None


def _alignment(evidence, view, model, cad, bindings, members):
    role = view["role"]
    if role == "side_left":
        role = "left"
    elif role == "side":
        title = next((t["raw_text"] for t in evidence["texts"] if t["id"] == view.get("label_text_id")), "")
        if re.search(r"右|\bRIGHT\b", title, re.I):
            role = "right"
        elif re.search(r"左|\bLEFT\b", title, re.I):
            role = "left"
        else:
            # A layout candidate alone does not establish which direction is being viewed.
            return None, "侧视方向未明确标注。"
    notes = [t for t in evidence["texts"] if t["id"] in view["text_ids"] and t["source"] != "ocr"]
    section = None
    parameters = {p["id"]: p["value"] for p in model["parameters"]}
    datum = [parameters[a] if isinstance(a, str) else a for a in model["assembly"]["origin"]]
    model_datum = [a + b for a, b in zip(datum, cad["output_translation_mm"])]
    if role == "section":
        defined = [(t["id"], m) for t in notes if (m := SECTION.fullmatch(t["raw_text"].strip()))]
        if len(defined) != 1:
            return None, "剖视缺少唯一的原生剖切平面定义。"
        section_id, cut = defined[0]
        axis = "XYZ".index(cut[1].upper())
        role = ("right", "front", "top")[axis]
        section = list(model_datum)
        section[axis] += float(cut[2])
    elif view["role_source"] not in ("label", "legacy_label") or role not in kernel.AXES:
        return None, "缺少明确的正投影视图方向。"
    scale = _scale(evidence, view, bindings)
    if scale is None:
        return None, "视图比例未确认或存在冲突。"
    evidence_ids = [t["id"] for t in notes if DATUM.search(t["raw_text"])]
    origin = None
    if evidence_ids:
        horizontal, vertical = [], []
        for row in members:
            e = row["entity"]
            if row["line_kind"] == "center" and e["t"] == "L":
                x, y, xx, yy = e["p"]
                if abs(y - yy) <= 1e-6 and abs(x - xx) > 1e-6:
                    horizontal.append((y, min(x, xx), max(x, xx), row["id"]))
                elif abs(x - xx) <= 1e-6 and abs(y - yy) > 1e-6:
                    vertical.append((x, min(y, yy), max(y, yy), row["id"]))
        crossings = {(x, y): (a, b) for y, xmin, xmax, a in horizontal for x, ymin, ymax, b in vertical
                     if xmin <= x <= xmax and ymin <= y <= ymax}
        if len(crossings) == 1:
            origin, lines = next(iter(crossings.items()))
            evidence_ids.extend(lines)
    elif len(model["parts"]) == 1:
        outer = [c for c in view["contours"] if c["kind"] == "outer" and all(e["type"] == "line" for e in c["edges"])]
        native = [t["id"] for t in notes if re.fullmatch(r"外形中心为原点|OUTLINE CENTER IS ORIGIN", t["raw_text"].strip(), re.I)]
        if len(outer) == 1 and native:
            points = [edge["a"] for edge in outer[0]["edges"]]
            origin = [(min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in range(2)]
            evidence_ids = [*native, outer[0]["id"]]
    if origin is None:
        return None, "缺少可唯一定位的图纸原点。"
    if section:
        evidence_ids.append(section_id)
    return {"role": role, "axes": kernel.AXES[role], "source_origin": origin, "model_datum_mm": model_datum,
            "source_to_mm": scale[0], "scale_basis": scale[1], "section_plane_mm": section,
            "projection_method": view.get("projection", {}), "source_ids": evidence_ids}, ""


def _curved_points(center, radius, start=0, angle=360):
    # Fixed chord-error budget serves both source circles and source arcs.
    step = 2 * math.acos(max(-1, 1 - kernel.DEFLECTION / radius))
    count = max(8, math.ceil(math.radians(angle) / max(step, 1e-9)))
    if count > 1600:
        raise kernel.ProjectionLimit("图纸圆弧超过采样上限。")
    return [[center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)]
            for i in range(count + 1) for a in [math.radians(start + angle * i / count)]]


def _source_paths(members, alignment, annotation_ids):
    x, y = alignment["source_origin"]
    scale = alignment["source_to_mm"]

    def point(p):
        return [(p[0] - x) * scale, (p[1] - y) * scale]

    paths = []
    for row in members:
        visibility, e = row["line_kind"], row["entity"]
        if (row["id"] in annotation_ids or visibility not in ("visible", "hidden") or e.get("line_role") == "leader" or
                re.search(r"LEADER|引出线|引线|HATCH|剖面线", e.get("ly", ""), re.I)):
            continue
        item = {"id": row["id"], "visibility": visibility, "kind": "line"}
        if e["t"] == "L":
            points = [point(e["p"][:2]), point(e["p"][2:])]
        elif e["t"] == "P":
            points = [point(p) for p in e["pts"]]
            if e.get("closed") and points:
                points.append(points[0])
                item["closed"] = True
        elif e["t"] in ("C", "A"):
            center, radius = point(e["c"]), e["r"] * scale
            if radius <= 0:
                continue
            a0, a1 = e.get("a", (0, 360))
            item.update(kind="circle" if e["t"] == "C" else "arc", center=center, radius=radius)
            points = _curved_points(center, radius, a0 if e["t"] == "A" else 0,
                                   ((a1 - a0) % 360 or 360) if e["t"] == "A" else 360)
        elif e["t"] == "T":
            continue
        else:
            raise kernel.ProjectionLimit("存在尚未支持的原图几何类型。")
        if len(set(map(tuple, points))) > 1:
            paths.append({**item, "points": points})
    return paths


def _tolerance(evidence, alignment):
    scale = alignment["source_to_mm"]
    if evidence["page"]["source_space"] == "cad_units":
        return .05
    preview = evidence["page"].get("preview")
    pixels = 2 * max(abs(preview["px_to_source"][i]) for i in (0, 3)) if preview else 0
    return max(.20, pixels) * scale


def _paths_for(items, visibility):
    subset = [item for item in items if item["visibility"] == visibility]
    return subset, [LineString(item["points"]) for item in subset]


def _compare_paths(source, actual, tolerance, emit):
    for visibility in ("visible", "hidden"):
        expected, expected_lines = _paths_for(source, visibility)
        observed, observed_lines = _paths_for(actual, visibility)
        if visibility == "visible" and not expected:
            emit("visible_paths", None, "没有可比对的原图可见轮廓。")
            continue
        if not expected:
            continue  # drawing conventions may omit hidden lines
        a, b = unary_union(expected_lines), unary_union(observed_lines)
        tree = STRtree(observed_lines) if observed_lines else None
        cover = b.buffer(tolerance)
        excess = a.buffer(tolerance)
        good = True
        for item, line in zip(expected, expected_lines):
            delta = line.difference(cover).length
            if delta > tolerance:
                good = False
                candidates = [observed[i] for i in tree.query(line.buffer(tolerance))] if tree is not None else []
                emit(f"{visibility}_path_missing", False, "原图路径有未匹配的投影段。", [item["id"]], candidates,
                     expected=round(line.length, 6), actual=round(line.length - delta, 6),
                     residual=round(delta, 6), tolerance=tolerance, unit="mm", suspected_stage="S05/S06")
        # Extra visible edges matter. Unprinted hidden edges remain visible in the overlay.
        if visibility == "visible":
            for item, line in zip(observed, observed_lines):
                delta = line.difference(excess).length
                if delta > tolerance:
                    good = False
                    emit("visible_path_extra", False, "投影含原图未对应的可见段。", [], [item],
                         expected=0, actual=round(delta, 6), residual=round(delta, 6), tolerance=tolerance, unit="mm",
                         suspected_stage="S04/S05")
        if good:
            emit(f"{visibility}_paths", True, "逐路径轮廓落在规定容差内。", [p["id"] for p in expected],
                 observed, tolerance=tolerance, unit="mm", expected=len(expected), actual=len(observed))


def _index_features(actual, alignment, cad, model):
    frames = {p["part_id"]: p for p in cad["placements"]}
    feature_types = {f["id"]: f["kind"] for f in model["features"]}
    index = {}
    for op in cad["operations"]:
        geom = op["local_geometry"]
        if op["kind"] != "cut" or geom.get("kind") != "cylinder" or feature_types.get(op["feature_id"]) != "hole":
            continue
        frame = frames[op["part_id"]]
        pos = [x + kernel.dot(axis, geom["center"]) for x, axis in zip(frame["origin_mm"], zip(*frame["axes"]))]
        center = kernel.project_point(pos, alignment["model_datum_mm"], alignment["axes"])
        matches = [item for item in actual if item["kind"] == "circle" and item["body_id"] == op["body_id"]
                   and math.dist(item["center"], center) <= DIM_TOL
                   and abs(item["radius"] * 2 - geom["diameter"]) <= DIM_TOL]
        if matches:
            for item in matches:
                item.setdefault("feature_ids", []).append(op["feature_id"])
            index[op["feature_id"]] = matches
    # Do not assign multiple operations to the same indistinguishable projected circle.
    return {fid: paths for fid, paths in index.items() if all(len(p["feature_ids"]) == 1 for p in paths)}


def _geometry_checks(view, alignment, source, actual, evidence, structure, model, cad, emit):
    part_refs = {p["id"]: set(p["evidence_ids"]) for p in structure["parts"]}
    actual_parts = {b["part_id"] for b in cad["bodies"]}
    missing_parts = set(part_refs) - actual_parts
    extra_parts = actual_parts - set(part_refs)
    for pid in sorted(missing_parts):
        observed = next(p for p in structure["parts"] if p["id"] == pid)
        if view["id"] in observed["view_ids"]:
            emit("part_missing", False, "原图已识别的部件没有对应 CAD 实体。", sorted(part_refs[pid]), [], part_ids=[pid],
                 expected=1, actual=0, residual=-1, suspected_stage="S04/S05")
    for pid in sorted(extra_parts):
        body_ids = {row["body_id"] for row in cad["bodies"] if row["part_id"] == pid}
        paths = [p for p in actual if p["body_id"] in body_ids]
        if paths:
            emit("part_extra", False, "投影包含原图结构中没有的 CAD 部件。", [], paths, part_ids=[pid],
                 expected=0, actual=1, residual=1, suspected_stage="S04")
    contour_refs = {c["id"]: c["entity_ids"] for c in view["contours"]}
    tol = _tolerance(evidence, alignment)
    for pid in sorted(set(part_refs) & actual_parts):
        refs = part_refs[pid]
        source_ids = refs | {id for ref in refs for id in contour_refs.get(ref, ())}
        perimeter = [item for item in source if item["id"] in source_ids and item.get("closed")]
        observed = [p for p in actual if p["part_id"] == pid]
        if len(perimeter) != 1 or not observed or alignment["section_plane_mm"] is not None:
            continue
        original = LineString(perimeter[0]["points"]).bounds
        projected = unary_union([LineString(p["points"]) for p in observed]).bounds
        expected_center = [(original[i] + original[i + 2]) / 2 for i in range(2)]
        actual_center = [(projected[i] + projected[i + 2]) / 2 for i in range(2)]
        delta = [b - a for a, b in zip(expected_center, actual_center)]
        emit("part_placement", math.hypot(*delta) <= tol, "用同一图纸原点核对部件在视图中的位置。",
             [perimeter[0]["id"]], observed, expected=expected_center, actual=actual_center, residual=delta,
             tolerance=tol, unit="mm", part_ids=[pid], suspected_stage="S04")
    holes = _index_features(actual, alignment, cad, model)
    opening_refs = {c["id"]: set(c["entity_ids"]) for c in view["contours"] if c["kind"] == "opening_candidate"}
    expected_holes = [f for f in structure["feature_candidates"] if f["kind"] == "hole" and view["id"] in f["view_ids"]]
    by_source = {p["id"]: p for p in source if p["kind"] == "circle"}
    visible_hole_ids = set()
    ambiguous_holes = False
    for f in expected_holes:
        refs = set(f["evidence_ids"])
        for ref in f["evidence_ids"]:
            refs.update(opening_refs.get(ref, ()))
        matches = [by_source[ref] for ref in sorted(refs) if ref in by_source]
        if len(matches) != 1:
            emit("hole_source", None, "孔候选缺少唯一的原图圆边。", sorted(refs), [], feature_ids=[f["id"]])
            continue
        visible_hole_ids.add(f["id"])
        predicted = holes.get(f["id"], [])
        if not predicted:
            # Preserve uncertainty when an unassigned circular edge exists at the exact same location.
            ambiguous = any(p["kind"] == "circle" and math.dist(p["center"], matches[0]["center"]) <= DIM_TOL
                            for p in actual)
            ambiguous_holes |= ambiguous
            emit("hole_missing", None if ambiguous else False, "孔缺少可核对的 CAD 对应边。", sorted(refs), [],
                 feature_ids=[f["id"]], part_ids=[f["part_id"]] if f["part_id"] else [],
                 expected=1, actual=None if ambiguous else 0, suspected_stage="S04/S05")
        else:
            point_error = math.dist(matches[0]["center"], predicted[0]["center"])
            emit("hole_position", point_error <= _tolerance(evidence, alignment), "核对原图孔心和 CAD 孔心。",
                 sorted(refs), predicted, feature_ids=[f["id"]], part_ids=[f["part_id"]] if f["part_id"] else [],
                 expected=matches[0]["center"], actual=predicted[0]["center"], residual=point_error,
                 tolerance=_tolerance(evidence, alignment), unit="mm", suspected_stage="S03/S04/S05")
    if visible_hole_ids:
        mapped = {fid for fid, paths in holes.items() if any(p["visibility"] == "visible" for p in paths)}
        emit("hole_count", None if ambiguous_holes else len(visible_hole_ids) == len(mapped), "核对图纸与 CAD 可定位通孔数量。",
             [e for f in expected_holes for e in f["evidence_ids"]],
             [p for fid in mapped for p in holes[fid]], expected=len(visible_hole_ids), actual=len(mapped),
             residual=len(mapped) - len(visible_hole_ids), feature_ids=sorted(visible_hole_ids | mapped),
             suspected_stage="S02/S04/S05")
    return holes


def _openings(view, source, actual, structure, tolerance, emit):
    indexed = {p["id"]: p for p in source if p["visibility"] == "visible"}
    for contour in view["contours"]:
        if contour["kind"] != "opening_candidate" or not all(edge["type"] == "line" for edge in contour["edges"]):
            continue
        refs = set(contour["entity_ids"]) | {contour["id"]}
        raw = [indexed[id] for id in sorted(refs & indexed.keys())]
        if not raw:
            emit("opening_contour", None, "开口候选缺少可核对的矢量边。", sorted(refs))
            continue
        owner = next((f for f in structure["feature_candidates"] if f["kind"] in ("slot", "opening") and
                      refs.intersection(f["evidence_ids"])), None)
        expected = unary_union([LineString(p["points"]) for p in raw])
        near = expected.buffer(tolerance)
        observed = [p for p in actual if p["visibility"] == "visible" and p["kind"] != "circle"
                    and (not owner or not owner["part_id"] or p["part_id"] == owner["part_id"])
                    and near.intersects(LineString(p["points"]))]
        loops = list(polygonize(unary_union([LineString(p["points"]) for p in observed])))
        matched = [loop for loop in loops if expected.hausdorff_distance(loop.boundary) <= tolerance]
        emit("opening_contour", bool(matched), "核对原图内部开口或槽的闭合边界。", sorted(refs), observed,
             expected=1, actual=len(matched), residual=len(matched) - 1, tolerance=tolerance,
             feature_ids=[owner["id"]] if owner else [], suspected_stage="S04/S05")


def _dimension_checks(bindings, variables, geometry, view_id, alignment, holes, cad, emit):
    for binding in bindings:
        if binding["view_id"] != view_id or binding["status"] != "bound":
            continue
        refs = [variables.get(key, {}) for key in binding["endpoint_refs"]]
        kind = binding["kind"]
        local_axis = next((ref["axis"] for ref in refs if ref.get("axis")), None)
        axis_index = "xyz".index(local_axis) if local_axis in ("x", "y", "z") else None
        projected = [path for fid in binding["feature_ids"] for path in holes.get(fid, [])]
        bodies = [row for row in cad["bodies"] if row["part_id"] == binding["part_id"]]
        actual = None
        source_ids = list(dict.fromkeys([binding["id"], *binding["evidence_ids"]]))
        if kind in ("diameter", "radius") and projected:
            actual = projected[0]["radius"] * (2 if kind == "diameter" else 1)
        elif kind in ("overall_extent", "thickness") and bodies and axis_index is not None:
            actual = max(row["bounds_mm"][1][axis_index] for row in bodies) - min(row["bounds_mm"][0][axis_index] for row in bodies)
        elif kind in ("edge_distance", "center_distance") and bodies and axis_index is not None:
            direction = next(((i, basis[axis_index]) for i, basis in enumerate(alignment["axes"][:2]) if basis[axis_index]), None)
            if direction:
                i, sign = direction
                coordinates = []
                for ref in refs:
                    fid = ref.get("feature_id")
                    if fid and holes.get(fid):
                        coordinates.append(holes[fid][0]["center"][i] * sign)
                    elif ref.get("kind") in ("min", "max"):
                        end = 0 if ref["kind"] == "min" else 1
                        func = min if end == 0 else max
                        coordinates.append(func(row["bounds_mm"][end][axis_index] for row in bodies)
                                           - alignment["model_datum_mm"][axis_index])
                if len(coordinates) == 2:
                    actual = abs(coordinates[1] - coordinates[0])
        value = binding["value"]
        delta = actual - value if actual is not None else None
        related = projected or [path for path in geometry if path.get("part_id") == binding["part_id"]
                                and path["visibility"] == "visible"]
        emit(kind, abs(delta) <= DIM_TOL if delta is not None else None, "明确工程标注与实际 CAD 几何核对。",
             source_ids, related, feature_ids=binding["feature_ids"],
             part_ids=[binding["part_id"]] if binding["part_id"] else [], expected=value,
             actual=actual, residual=delta, tolerance=DIM_TOL, unit="mm", axis=local_axis,
             suspected_stage="S03/S04/S05")


def verify(cq, folder, evidence, structure, dimensions_record, constraints, model, cad):
    page_id = evidence["page"]["id"]
    if (cad.get("status") != "verified" or any(record.get("page_id") != page_id for record in
            (structure, dimensions_record, constraints, model, cad)) or any(
                record["assembly_id"] != model["assembly"]["id"] for record in (dimensions_record, constraints, cad)) or
            structure["assembly"]["id"] != model["assembly"]["id"]):
        return unfinished(folder, code="snapshot_mismatch", message="原图证据、建模方案与 CAD 实体快照不一致。", page_id=page_id)
    if evidence["page"]["geometry_status"] != "read":
        return unfinished(folder, code="source_geometry_unverified",
                          message="扫描噪声或源图图元缺失，不能执行关键矢量检查。", page_id=page_id)
    if len(evidence["views"]) > MAX_VIEWS:
        return unfinished(folder, code="view_limit", message="图纸视图数量超过离线核对上限。", page_id=page_id)
    bodies = kernel.load_bodies(cq, folder, cad)
    parts_by_body = {b["body_id"]: b["part_id"] for b in cad["bodies"]}
    raw_geometry = {row["id"]: row for row in evidence["geometry"]}
    bindings, variables = dimensions_record["bindings"], constraints["variables"]
    annotation_ids = {id for candidate in evidence["dimension_candidates"] for id in candidate["entity_ids"]}
    checks, projected_views, roles = [], [], set()
    view = None

    def emit(kind, result, message, source_ids=(), paths=(), **fields):
        record = {"id": f"S06:check:{len(checks) + 1}", "kind": kind, "view_id": view["id"] if view else None,
                  "status": "pass" if result is True else "fail" if result is False else "not_run",
                  "severity": "critical", "message": message, "source_ids": list(dict.fromkeys(source_ids)),
                  "projection_ids": list(dict.fromkeys(p["id"] for p in paths)),
                  "part_ids": sorted({p["part_id"] for p in paths if p.get("part_id")}),
                  "feature_ids": sorted({f for p in paths for f in p.get("feature_ids", [])}),
                  "suspected_stage": "S06" if result is not True else None}
        checks.append({**record, **fields})

    for view in evidence["views"]:
        members = [raw_geometry[key] for key in view["entity_ids"] if key in raw_geometry]
        alignment, reason = _alignment(evidence, view, model, cad, bindings, members)
        if alignment is None:
            emit("view_unverified", None, reason, [view["id"]])
            projected_views.append({"id": view["id"], "label": view["label"], "status": "not_verified",
                                    "source": [], "cad": [], "reason": reason})
            continue
        try:
            source = _source_paths(members, alignment, annotation_ids)
            actual = kernel.make_view(cq, bodies, view["id"], alignment["model_datum_mm"], alignment["axes"],
                                      alignment["section_plane_mm"])
            if sum(len(p["points"]) for p in source + actual) > MAX_POINTS:
                raise kernel.ProjectionLimit("投影或图纸路径超过离线采样点上限。")
            for path in actual:
                path["part_id"] = parts_by_body[path["body_id"]]
            start = len(checks)
            holes = _geometry_checks(view, alignment, source, actual, evidence, structure, model, cad, emit)
            tolerance = _tolerance(evidence, alignment)
            _compare_paths(source, actual, tolerance, emit)
            _openings(view, source, actual, structure, tolerance, emit)
            _dimension_checks(bindings, variables, actual, view["id"], alignment, holes, cad, emit)
            for binding in bindings:
                if binding["view_id"] == view["id"] and binding["status"] == "unresolved":
                    emit("dimension_unverified", None, binding.get("reason") or "有标注未能核对。", [binding["id"]])
            statuses = {row["status"] for row in checks[start:]}
            status = "failed" if "fail" in statuses else "not_verified" if "not_run" in statuses else "passed"
            if alignment["section_plane_mm"] is None:
                roles.add("side" if alignment["role"] in ("left", "right") else alignment["role"])
            bad = [row for row in checks[start:] if row["status"] == "fail"]
            projected_views.append({"id": view["id"], "label": view["label"], "status": status, "alignment": alignment,
                                    "contour_tolerance_mm": tolerance, "source": source, "cad": actual,
                                    "hidden_comparison": "checked" if any(p["visibility"] == "hidden" for p in source)
                                    else "not_drawn",
                                    "difference_source_ids": sorted({id for row in bad for id in row["source_ids"]}),
                                    "difference_projection_ids": sorted({id for row in bad for id in row["projection_ids"]})})
        except (kernel.ProjectionLimit, RuntimeError, ShapelyError) as exc:
            emit("projection_unverified", None, str(exc), [view["id"]])
            projected_views.append({"id": view["id"], "label": view["label"], "status": "not_verified",
                                    "source": [], "cad": [], "reason": str(exc)})
    view = None
    known_views = {v["id"] for v in evidence["views"]}
    for binding in bindings:
        if binding["view_id"] not in known_views and binding["status"] != "excluded":
            emit("dimension_unverified", None, "工程标注缺少可核对的视图归属。", [binding["id"]])
    shared = {}
    for row in checks:
        if row["kind"] == "overall_extent" and len(row["part_ids"]) == 1 and row.get("axis"):
            shared.setdefault((row["part_ids"][0], row["axis"]), []).append(row)
    for (part, axis), rows in shared.items():
        if len({row["view_id"] for row in rows}) < 2:
            continue
        values = [row["expected"] for row in rows]
        spread = max(values) - min(values)
        emit("multiview_extent", False if spread > DIM_TOL else all(row["status"] == "pass" for row in rows)
             if all(row["status"] != "not_run" for row in rows) else None,
             "同一部件的工程外形尺寸跨视图一致性。", [id for row in rows for id in row["source_ids"]],
             part_ids=[part], axis=axis, view_ids=[row["view_id"] for row in rows], expected=values,
             actual=[row["actual"] for row in rows], residual=spread, tolerance=DIM_TOL, unit="mm",
             projection_ids=list(dict.fromkeys(id for row in rows for id in row["projection_ids"])),
             suspected_stage="S03/S04/S05")
    for role in sorted({"front", "top", "side"} - roles):
        emit("required_view", None, f"缺少可核对的{ {'front': '主视图', 'top': '俯视图', 'side': '侧视图'}[role]}。", expected=role)
    for limitation in evidence["limitations"]:
        emit("source_limit", None, limitation)
    summary = {name: sum(row["status"] == key for row in checks) for name, key in
               (("passed", "pass"), ("failed", "fail"), ("not_run", "not_run"))}
    report = {"schema_version": VERSION, "page_id": page_id, "assembly_id": model["assembly"]["id"],
              "status": "failed" if summary["failed"] else "not_verified" if summary["not_run"] else "passed",
              "summary": summary, "checks": checks, "views": [{k: v[k] for k in ("id", "label", "status")} for v in projected_views]}
    _dump(folder, {"validation_report": report, "projections": {"schema_version": VERSION, "page_id": page_id,
                                                               "unit": "mm", "views": projected_views}})
    return report


def run(cq, folder, evidence_dir, model, cad):
    try:
        snapshots = [json.loads((evidence_dir / name).read_text(encoding="utf-8")) for name in
                     ("drawing_evidence.json", "semantics.json", "dimensions.json", "constraints.json")]
        if snapshots[0].get("route") == "reviewed":
            from . import review_route
            return review_route.verify(cq, folder, snapshots[0], model, cad, _dump, VERSION)
        return verify(cq, folder, *snapshots, model, cad)
    except (BadZipFile, KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError, ShapelyError) as exc:
        return unfinished(folder, code="projection_error", message=f"投影无法完成：{exc}", page_id=model.get("page_id"))
