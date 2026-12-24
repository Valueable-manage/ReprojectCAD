"""Compile an evidenced S03 solution into S04 operations."""
from __future__ import annotations

import math
import re
from bisect import bisect_left

from . import dimensions, modeling_plan


def _note(evidence, view, pattern):
    return [item["id"] for item in evidence["texts"]
            if item["id"] in view["text_ids"] and item["source"] != "ocr"
            and not item.get("region_ids") and re.fullmatch(pattern, item["raw_text"].strip(), re.I)]


def compile_plan(evidence, structure, artifacts):
    page = evidence["page"]["id"]
    assembly = structure["assembly"]
    solution = artifacts["solution"]
    if (structure["page_id"] != page or any(data["page_id"] != page or data["assembly_id"] != assembly["id"]
                                           for data in artifacts.values())):
        raise modeling_plan.PlanError("装配计划输入来自不同图纸页或不同装配。")
    views, structure = dimensions._projection_context(evidence, structure)
    parts = structure["parts"]
    model = {"schema_version": "2.0", "page_id": page, "unit": "mm", "world_frame": "X-East/Y-North/Z-Up",
             "assembly": {**assembly, "origin": [0, 0, 0], "source_ids": [page]},
             "parts": [{key: p[key] for key in ("id", "name", "kind")} | {"source_ids": p["evidence_ids"]}
                       for p in parts], "placements": [], "bodies": [], "features": [], "parameters": [],
             "constraints": [], "operations": [], "source_issues": []}

    def pending(code, message, *refs, invalid=False):
        model["source_issues"].append({"code": code, "message": message, "refs": list(refs), "invalid": invalid})

    for issue in solution["issues"]:
        pending(issue["kind"], issue["message"],
                *(issue.get("dimension_ids") or issue.get("constraint_ids") or []),
                invalid=issue["kind"] == "constraint_conflict")
    if not parts:
        pending("no_parts", "缺少可定位的部件。")
    elif len(parts) != 1:
        _compile_multi_parts(evidence, structure, artifacts, model, views, pending)
    else:
        _compile_single_plate(evidence, structure, artifacts, model, views, pending)
    for connection in structure["connections"]:
        pending("connection_unresolved", "连接候选缺少可验证的配合基准或方向。", connection["id"])
    model["precheck"] = modeling_plan.check(model)
    return model


def _sample_contour(contour):
    points = []
    for edge in contour.get("edges") or []:
        if edge.get("type") == "line" and edge.get("a") and edge.get("b"):
            start, end = edge["a"], edge["b"]
            if not points:
                points.append(start)
            points.append(end)
        elif edge.get("type") == "arc" and edge.get("c") and edge.get("r") and edge.get("from"):
            start, center, radius = edge["from"], edge["c"], edge["r"]
            a0, sweep = edge.get("a0"), edge.get("sweep")
            if a0 is None or sweep is None:
                return None
            if not points:
                points.append(start)
            count = max(1, int(math.ceil(abs(sweep)/10)))
            for index in range(1, count+1):
                angle = math.radians(a0+sweep*index/count)
                points.append([center[0]+radius*math.cos(angle), center[1]+radius*math.sin(angle)])
            if edge.get("to"):
                points[-1] = edge["to"]
        else:
            return None
    if len(points) < 4 or math.dist(points[0], points[-1]) > 1e-4:
        return None
    output = []
    for point in points:
        if not output or math.dist(point, output[-1]) > 1e-7:
            output.append(point)
    output[-1] = output[0]
    return output if len(output) >= 4 else None


def _view_scale(view, evidence, artifacts):
    """Calibrate a local projection only when all its bound dimensions agree."""
    scale = (view.get("scale") or {}).get("source_to_model_mm")
    if scale and view["scale"].get("status") == "calibrated":
        sources = [row["id"] for row in evidence["dimension_candidates"]
                   if row.get("view_id") == view["id"] and
                   (row.get("scale_check") or {}).get("status") == "cross_checked"]
        return scale, sources
    if view.get("role_source") != "ai_projection":
        return None, []
    candidates = {row["id"]: row for row in evidence["dimension_candidates"]}
    rows = []
    for binding in artifacts["dimensions"]["bindings"]:
        candidate = candidates.get(binding["id"])
        if (binding["status"] == "bound" and binding["view_id"] == view["id"] and
                binding["kind"] in ("overall_extent", "edge_distance") and candidate and
                candidate.get("measured_source_length", 0) > 0):
            rows.append((binding["value"]/candidate["measured_source_length"], binding["id"]))
    if len(rows) < 2:
        return None, []
    ratios = [row[0] for row in rows]
    scale = sorted(ratios)[len(ratios)//2]
    if any(abs(ratio-scale)/scale > .02 for ratio in ratios):
        return None, []
    return scale, [row[1] for row in rows]


def _piecewise_axis(rows, span):
    """Fit positive segment lengths to all printed endpoint-distance constraints."""
    source = sorted({coordinate for row in rows for coordinate in row["source_coordinates"]})
    tolerance = max(1e-7, span * 1e-6)
    merged = []
    for coordinate in source:
        if not merged or coordinate-merged[-1] > tolerance:
            merged.append(coordinate)
        else:
            merged[-1] = (merged[-1]+coordinate)/2
    if len(merged) < 3:
        return None

    def index(coordinate):
        at = bisect_left(merged, coordinate)
        options = [i for i in (at-1, at) if 0 <= i < len(merged)]
        nearest = min(options, key=lambda i: abs(merged[i]-coordinate))
        return nearest if abs(merged[nearest]-coordinate) <= tolerance else None

    constraints = []
    ratios = []
    for row in rows:
        left, right = (index(value) for value in row["source_coordinates"])
        if left is None or right is None or right <= left or row["value"] <= 0:
            return None
        constraints.append((left, right, row["value"]))
        ratios.append(row["value"]/(row["source_coordinates"][1]-row["source_coordinates"][0]))
    initial_scale = sorted(ratios)[len(ratios)//2]
    gaps = [(b-a)*initial_scale for a, b in zip(merged, merged[1:])]
    # Iterative proportional fitting keeps every interval positive.  A feasible
    # nested dimension chain converges; contradictory or collapsing chains do not.
    for _ in range(2000):
        for left, right, value in constraints:
            current = sum(gaps[left:right])
            if current <= 1e-12:
                return None
            factor = value/current
            for i in range(left, right):
                gaps[i] *= factor
        residual = max(abs(sum(gaps[left:right])-value) for left, right, value in constraints)
        if residual <= 1e-7:
            break
    else:
        return None
    if any(not math.isfinite(gap) or gap <= 1e-5 for gap in gaps):
        return None
    target = [0.0]
    for gap in gaps:
        target.append(target[-1]+gap)
    if target[-1] <= modeling_plan.TOL or target[-1] > 1000000:
        return None
    if any(abs((target[right]-target[left])-value) > max(.001, value*1e-6)
           for left, right, value in constraints):
        return None
    return merged, target


def _dimensioned_profile(profile, view, part, axes, artifacts):
    """Transform a non-uniform detail using its bound dimensions, never its title scale."""
    if view.get("role_source") != "ai_projection":
        return None
    variables = artifacts["constraints"]["variables"]
    grouped = {axis: [] for axis in axes}
    for row in artifacts["dimensions"]["bindings"]:
        refs = row.get("endpoint_refs") or []
        coordinates = row.get("source_coordinates") or []
        if (row["status"] != "bound" or row["part_id"] != part["id"] or row["view_id"] != view["id"] or
                row["kind"] not in ("overall_extent", "edge_distance") or len(refs) != 2 or
                len(coordinates) != 2 or refs[0] not in variables):
            continue
        axis = variables[refs[0]]["axis"]
        if axis in grouped and coordinates[1] > coordinates[0]:
            grouped[axis].append(row)
    if any(len(grouped[axis]) < 2 for axis in axes):
        return None
    mappings = {}
    for i, axis in enumerate(axes):
        low = min(point[i] for point in profile)
        high = max(point[i] for point in profile)
        span = max(1e-6, high-low)
        rows = grouped[axis]
        repeated_overall = set()
        for row in rows:
            coordinates = row["source_coordinates"]
            measured = coordinates[1]-coordinates[0]
            if measured < .88*span:
                continue
            duplicates = [other for other in rows if other is not row and
                          math.isclose(other["value"], row["value"], rel_tol=.001) and
                          other["source_coordinates"][1]-other["source_coordinates"][0] >= .88*span and
                          math.isclose(other["source_coordinates"][1]-other["source_coordinates"][0],
                                       measured, rel_tol=.1)]
            if duplicates:
                repeated_overall.add(row["id"])
        rows = [{**row, "source_coordinates": [low, high]} if row["id"] in repeated_overall else row
                for row in rows]
        mapping = _piecewise_axis(rows, span)
        if mapping is None:
            return None
        mappings[i] = mapping

    def convert(value, axis):
        source, target = mappings[axis]
        at = bisect_left(source, value)
        if at <= 0:
            segment = 0
        elif at >= len(source):
            segment = len(source)-2
        elif abs(source[at]-value) <= 1e-7:
            return target[at]
        else:
            segment = at-1
        factor = (target[segment+1]-target[segment])/(source[segment+1]-source[segment])
        return target[segment]+(value-source[segment])*factor

    transformed = [[convert(point[i], i) for i in (0, 1)] for point in profile]
    polygon = modeling_plan.Polygon(transformed)
    if not polygon.is_valid or polygon.area <= modeling_plan.TOL**2:
        return None
    sources = list(dict.fromkeys(row["id"] for axis in axes for row in grouped[axis]))
    return transformed, sources


def _compile_multi_parts(evidence, structure, artifacts, model, views, pending):
    """Compile evidenced orthogonal profiles; underdetermined parts stay explicit."""
    solution = artifacts["solution"]
    values = [value for value in solution["values"] if value["status"] == "determined" and value["unit"] == "mm"]
    constraint_sources = {row["id"]: row["source_ids"] for row in artifacts["constraints"]["constraints"]}
    for part in structure["parts"]:
        choices = []
        for vid in part["view_ids"]:
            view = views.get(vid)
            axes = dimensions._role(view) if view else None
            scale, scale_sources = _view_scale(view, evidence, artifacts) if view else (None, [])
            if not axes or (not scale and (not view or view.get("role_source") != "ai_projection")):
                continue
            depth_axis = (set("xyz")-set(axes)).pop()
            depth = next((value for value in values if value["part_id"] == part["id"] and
                          value["feature_id"] is None and value["view_id"] is None and
                          value["axis"] == depth_axis and value["kind"] == "extent" and
                          not value.get("surface_id") and value["value"] > modeling_plan.TOL), None)
            if not depth:
                continue
            for contour in view["contours"]:
                if contour["id"] in part["evidence_ids"] and contour.get("closed") and contour.get("kind") == "outer":
                    profile = _sample_contour(contour)
                    if profile:
                        local_sources = scale_sources
                        local_scale = scale
                        if not local_scale:
                            transformed = _dimensioned_profile(profile, view, part, axes, artifacts)
                            if transformed is None:
                                continue
                            profile, local_sources = transformed
                            local_scale = 1.0
                        choices.append((view, contour, profile, depth_axis, depth, axes, local_scale, local_sources))
        if not choices:
            pending("placement_unresolved", "缺少唯一闭合正投影轮廓、已标定比例或明确拉伸深度。", part["id"])
            continue
        # Several orthogonal projections can describe the same solid.  They are
        # alternatives, not competing parts: use a stable drawing-view priority,
        # while still rejecting multiple candidate outlines within that view.
        priority = {"front": 0, "top": 1, "side": 2, "side_left": 2, "bottom": 3}
        best_priority = min(priority[view["role"]] for view, *_ in choices)
        choices = [choice for choice in choices if priority[choice[0]["role"]] == best_priority]
        if len(choices) != 1:
            pending("placement_unresolved", "同一优先视图存在多个可选拉伸轮廓，无法唯一确定实体。", part["id"])
            continue
        view, contour, source_profile, depth_axis, depth, axes, scale, scale_sources = choices[0]
        depth_sources = list(dict.fromkeys(source for cid in depth["constraint_ids"]
                                           for source in constraint_sources.get(cid, [])))
        contour_sources = [*contour.get("entity_ids", []), *contour.get("thickness_evidence_ids", [])]
        if not contour.get("derived"):
            contour_sources = [contour["id"]]
        sources = list(dict.fromkeys([*contour_sources, *depth_sources, *scale_sources]))
        if not depth_sources or not scale_sources:
            pending("datum_unresolved", "拉伸轮廓或深度缺少可追溯的标注依据。", part["id"])
            continue
        cx = (min(point[0] for point in source_profile)+max(point[0] for point in source_profile))/2
        cy = min(point[1] for point in source_profile)
        parameters = {}

        def scalar(ref, value, source_ids):
            parameters[ref] = {"id": ref, "value": value, "unit": "mm", "source_ids": list(dict.fromkeys(source_ids))}
            return ref

        profile = [[scalar(f"{part['id']}:profile:{len(parameters)}:u", (point[0]-cx)*scale, sources),
                    scalar(f"{part['id']}:profile:{len(parameters)}:v", (point[1]-cy)*scale, sources)]
                   for point in source_profile]
        depth_ref = scalar(depth["id"], depth["value"], depth_sources)
        center = [0, 0, 0]
        index = "xyz".index(depth_axis)
        center[index] = depth_ref if depth_axis == "y" else f"{part['id']}:depth-origin"
        if depth_axis != "y":
            scalar(center[index], -depth["value"]/2, depth_sources)
        else:
            # Y-frame extrusion runs toward negative Y: offset by +depth/2 to centre it.
            center[index] = f"{part['id']}:depth-origin"
            scalar(center[index], depth["value"]/2, depth_sources)
        base = f"{part['id']}"
        model["placements"].append({"id": f"{base}:placement", "part_id": part["id"], "origin": [0, 0, 0],
                                    "axes": modeling_plan.IDENTITY, "source_ids": sources})
        model["bodies"].append({"id": f"{base}:body", "part_id": part["id"], "source_ids": sources})
        model["features"].append({"id": f"{base}:solid", "part_id": part["id"], "body_id": f"{base}:body",
                                  "kind": "body", "source_ids": sources})
        model["operations"].append({"id": f"{base}:create", "kind": "create", "feature_id": f"{base}:solid",
                                    "body_id": f"{base}:body", "depends_on": [], "source_ids": sources,
                                    "geometry": {"kind": "extrude", "axis": depth_axis.upper(), "center": center,
                                                 "height": depth_ref, "profile": profile}})
        model["parameters"].extend(parameters.values())


def _compile_single_plate(evidence, structure, artifacts, model, views, pending):
    part = structure["parts"][0]
    part_id = part["id"]
    solution = artifacts["solution"]
    candidates = structure["feature_candidates"]
    observations, holes, _ = dimensions._observations(evidence, structure, views)
    primary = (part["view_ids"][0] if len(part["view_ids"]) == 1 else
               next((vid for vid in part["view_ids"] if views[vid]["role"] == "top"), None)
               if part_id == "declared-plate" else None)
    if primary is None or (part_id, primary) not in observations:
        pending("placement_unresolved", "需要唯一矩形板轮廓及可确认的坐标基准。", part_id)
        return
    vid = primary
    view = views[vid]
    axes = dimensions._role(view)
    plate_note = _note(evidence, view, r"(?:单件矩形板|SINGLE RECTANGULAR PLATE)[。.]?")
    if not plate_note or part["kind"] not in ("plate", "unknown"):
        pending("part_unresolved", "缺少该轮廓对应单件矩形板的图纸依据。", part_id)
        return
    for issue in structure["unresolved"]:
        resolved_single_view = part_id == "single-view" and issue["part_ids"] == [part_id] and (
            (issue["kind"] == "identity" and issue["evidence_ids"] == part["evidence_ids"]) or
            (issue["kind"] == "unsupported" and not issue["evidence_ids"]))
        if not resolved_single_view:
            pending(issue["kind"], issue["message"], *(issue["part_ids"] or issue["evidence_ids"]))
    bounds = solution["thickness"]
    if not bounds or bounds["status"] != "determined" or bounds["axis"] in axes:
        pending("thickness_unresolved", "矩形板缺少可确定的厚度或厚度轴。", part_id)
        return
    expected_openings = {c["id"] for c in view["contours"] if c["kind"] == "opening_candidate"}
    if (sum(c["kind"] == "outer" for c in view["contours"]) != 1 or
            expected_openings - {ref for f in candidates for ref in f["evidence_ids"]} -
            {c["id"] for c in view["contours"] if any(
                set(c["entity_ids"]).intersection(f["evidence_ids"]) for f in candidates)}):
        pending("coverage_unresolved", "存在未匹配的轮廓或开口。", part_id)
    centered = _note(evidence, view, r"(?:外形中心为原点|OUTLINE CENTER IS ORIGIN)[。.]?")
    frame = solution["frames"].get(vid, {})
    s03_datum = frame.get("origin") == "labelled_centerline_intersection"
    if (candidates and not s03_datum) or (not centered and not s03_datum):
        pending("datum_unresolved", "缺少可以同时定位外形和特征的图纸原点。", part_id)
        return
    datum_ids = frame["evidence_ids"] if s03_datum else centered
    constraint_sources = {c["id"]: c["source_ids"] for c in artifacts["constraints"]["constraints"]}
    values = {(v["part_id"], v["feature_id"], v["view_id"], v["axis"], v["kind"]): v
              for v in solution["values"] if v["status"] == "determined" and v["unit"] == "mm"}
    parameters = {}

    def parameter(axis, kind, *, feature=None, view_id=None):
        v = values.get((part_id, feature, view_id, axis, kind))
        if v is None:
            raise modeling_plan.PlanError(f"缺少 {axis or ''} {kind} 的已求解参数。")
        sources = list(dict.fromkeys(s for cid in v["constraint_ids"] for s in constraint_sources.get(cid, [])))
        if not sources:
            raise modeling_plan.PlanError("已求解参数缺少可追溯的尺寸依据。")
        ref = v["id"]
        parameters[ref] = {"id": ref, "value": v["value"], "unit": "mm", "source_ids": sources}
        return ref

    def record(key, suffix, source_ids, **fields):
        identity = f"{fields.pop('of', part_id)}:{suffix}"
        model[key].append({"id": identity, "source_ids": list(dict.fromkeys(source_ids)), **fields})
        return identity

    center = dict.fromkeys("xyz", 0)
    try:
        size = {a: parameter(a, "extent") for a in "xyz"}
        if s03_datum and centered:
            for a in axes:
                edges = [values.get((part_id, None, vid, a, kind)) for kind in ("min", "max")]
                if all(edges) and abs(sum(edge["value"] for edge in edges)) > 2 * modeling_plan.TOL:
                    pending("datum_conflict", "已解的边缘坐标与外形中心原点说明矛盾。", part_id, invalid=True)
        elif s03_datum:
            for a in axes:
                lo, hi = (parameter(a, kind, view_id=vid) for kind in ("min", "max"))
                lo_param, hi_param = parameters[lo], parameters[hi]
                ref = f"{part_id}:body-center:{a}"
                parameters[ref] = {"id": ref, "unit": "mm", "value": (lo_param["value"] + hi_param["value"]) / 2,
                                   "source_ids": lo_param["source_ids"] + hi_param["source_ids"]}
                center[a] = ref
    except modeling_plan.PlanError as exc:
        pending("part_dimensions", str(exc), part_id)
        return
    other_datums = [ref for other in part["view_ids"] if other != vid
                    for ref in _note(evidence, views[other], r"(?:外形中心为原点|OUTLINE CENTER IS ORIGIN)[。.]?")]
    sources = [*part["evidence_ids"], *plate_note, *datum_ids, *centered, *other_datums]
    model["parts"][0]["kind"] = "plate"
    record("placements", "placement", sources, part_id=part_id, origin=[0, 0, 0], axes=modeling_plan.IDENTITY)
    body = record("bodies", "body", sources, part_id=part_id)
    feature = record("features", "solid", sources, part_id=part_id, body_id=body, kind="body")
    previous = record("operations", "create", sources, feature_id=feature, body_id=body, kind="create",
                      depends_on=[], geometry={"kind": "box", "center": list(center.values()),
                                               "size": list(size.values())})
    through = _note(evidence, view, r"(?:所有孔(?:均)?为通孔|ALL HOLES (?:ARE )?THROUGH)[。.]?")
    for candidate in candidates:
        fid = candidate["id"]
        if (candidate["kind"] != "hole" or candidate["part_id"] != part_id or
                (fid, vid) not in holes or not through):
            pending("feature_unresolved", "特征缺少唯一宿主、支持的轮廓或通孔依据。", fid)
            continue
        try:
            position = [parameter(a, "center", feature=fid, view_id=vid) if a in axes else center[a] for a in "xyz"]
            diameter = parameter(None, "diameter", feature=fid)
        except modeling_plan.PlanError as exc:
            pending("feature_dimensions", str(exc), fid)
            continue
        sources = [*candidate["evidence_ids"], *through]
        model["features"].append({"id": fid, "part_id": part_id, "body_id": body,
                                  "kind": "hole", "source_ids": sources})
        previous = record("operations", "cut", sources, of=fid, kind="cut", feature_id=fid, body_id=body,
                          depends_on=[previous], geometry={"kind": "cylinder", "center": position,
                          "axis": bounds["axis"].upper(), "height": size[bounds["axis"]], "diameter": diameter})
    model["parameters"] = list(parameters.values())
