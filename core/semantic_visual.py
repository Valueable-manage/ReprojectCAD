"""Per-view visual observations mapped to source evidence by program code.

The model describes what it sees in normalized image coordinates.  It never
invents internal evidence IDs: this module turns its boxes into traceable S02
candidates using the crop transform and the parsed vector observations.
"""
from __future__ import annotations

import json
import math
import re

from . import prep_geom as G, prep_sheet, semantics

SYSTEM = """你正在查看工程图纸的一个局部视图。只报告图片中实际可见的部件和几何特征。
输出一个 JSON 对象，格式为：
{"parts":[{"name":"部件名称","kind":"plate|profile|column|pipe|flange|bracket|stiffener|box|unknown",
"quantity":1或null,"box_norm":[x0,y0,x1,y1],
"features":[{"kind":"hole|slot|opening|unknown","box_norm":[x0,y0,x1,y1]}],
"projections":[{"role":"front|top|side|side_left|bottom","box_norm":[x0,y0,x1,y1]}]}],
"unresolved":["简短说明"]}
box_norm 使用图片归一化坐标，左上角为 0,0，右下角为 1000,1000。框住对应图形，不要框住整张图片。
同一视图中的同一物理件只报告一次。零件表、标题栏、引出序号和技术要求不是独立部件。
圆孔、槽和开口放在所属部件的 features 中，不要当作正实体部件。无法确定的名称或类别用 unknown。
若详图把同一零件画成多个分离的正投影图形，在 projections 中分别框出每个图形并标明投影角色；
例如弯折薄板截面和旁边的矩形视图应分别给出 side 与 front。只框图形本身，不包含尺寸文字。
不要计算尺寸、厚度、三维坐标或跨视图数量，不要编造图中不存在的内容。只输出 JSON。
"""

USER = """识别这张局部工程图。视图标签：{label}。
视图附近可辨认的印刷文字（仅供定位与命名）：{local_text}
本页零件表可供核对名称，但不要求每个表列部件都出现在当前视图中：{bom}
若标签明确写着某个支架或详图名称，只识别该详图所属部件，不要把其他视图的主体或箱体并入。
请给出每个可见部件及孔的 box_norm。若无法可靠定位部件，返回空 parts 并说明原因。
详图中同一零件的多个分离正投影图形必须逐一填入 projections，不要把整个详图当成一个投影。"""


def messages(view, bom):
    names = [{"name": row["name"], "quantity": row.get("stated_quantity")} for row in bom]
    local_text = "、".join(view.get("local_texts") or []) or "无"
    return SYSTEM, USER.format(label=view.get("label") or view["role"], local_text=local_text,
                               bom=json.dumps(names, ensure_ascii=False))


def _box(raw):
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        values = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in values):
        return None
    x0, x1 = sorted((max(0, min(1000, values[0])), max(0, min(1000, values[2]))))
    y0, y1 = sorted((max(0, min(1000, values[1])), max(0, min(1000, values[3]))))
    return [x0, y0, x1, y1] if x1 - x0 >= 2 and y1 - y0 >= 2 else None


def parse_response(raw):
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("parts"), list):
        raise ValueError("视觉结构响应缺少 parts 数组。")
    parts = []
    for item in data["parts"][:40]:
        if not isinstance(item, dict):
            continue
        box = _box(item.get("box_norm") or item.get("bbox") or item.get("box"))
        name = str(item.get("name") or "未分类部件").strip()[:120]
        if not box:
            continue
        kind = item.get("kind") if item.get("kind") in (
            "plate", "profile", "column", "pipe", "flange", "bracket", "stiffener", "box", "unknown") else "unknown"
        features = []
        for feature in (item.get("features") or [])[:80]:
            if not isinstance(feature, dict):
                continue
            fbox = _box(feature.get("box_norm") or feature.get("bbox") or feature.get("box"))
            fkind = feature.get("kind") if feature.get("kind") in ("hole", "slot", "opening", "unknown") else "unknown"
            if fbox:
                features.append({"kind": fkind, "box_norm": fbox})
        projections = []
        for projection in (item.get("projections") or [])[:12]:
            if not isinstance(projection, dict):
                continue
            pbox = _box(projection.get("box_norm") or projection.get("bbox") or projection.get("box"))
            prole = projection.get("role")
            if pbox and prole in ("front", "top", "side", "side_left", "bottom"):
                projections.append({"role": prole, "box_norm": pbox})
        parts.append({"name": name, "kind": kind, "quantity": 1 if item.get("quantity") == 1 else None,
                      "box_norm": box, "features": features, "projections": projections})
    notes = [str(item).strip()[:240] for item in (data.get("unresolved") or [])[:40] if str(item).strip()]
    return {"parts": parts, "unresolved": notes}


def _source_box(view, normalized):
    crop = view["crop"]
    matrix = crop["px_to_source"]
    width, height = crop["size_px"]
    x0, y0, x1, y1 = normalized
    pixels = [(x0 * width / 1000, y0 * height / 1000), (x1 * width / 1000, y1 * height / 1000)]
    a, b, c, d, e, f = matrix
    points = [(a*x + c*y + e, b*x + d*y + f) for x, y in pixels]
    return G.bbox_of(points)


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _inside(point, box, tolerance=0):
    return box[0] - tolerance <= point[0] <= box[2] + tolerance and box[1] - tolerance <= point[1] <= box[3] + tolerance


def _overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def _contour_box(contour):
    if contour.get("bbox"):
        return contour["bbox"]
    points = []
    for edge in contour.get("edges") or []:
        for key in ("a", "b", "c", "from", "to"):
            if key in edge:
                points.append(edge[key])
        points.extend(edge.get("pts") or [])
    return G.bbox_of(points) if points else None


def _view_observations(evidence, view):
    geometry = {item["id"]: item for item in evidence["geometry"]}
    entities = []
    for eid in view.get("entity_ids") or []:
        item = geometry.get(eid)
        if not item or item["line_kind"] not in ("visible", "hidden"):
            continue
        points, _ = G.entity_points(item["entity"])
        if points:
            entities.append({"id": eid, "box": G.bbox_of(points), "kind": "entity",
                             "entity_type": item["entity"].get("t")})
    contours = []
    for contour in view.get("contours") or []:
        box = _contour_box(contour)
        if box:
            contours.append({"id": contour["id"], "box": box, "kind": contour["kind"],
                             "entity_ids": contour.get("entity_ids") or []})
    return entities, contours


def _part_refs(box, entities, contours):
    def coverage(row):
        contour_area = max(1e-9, (row["box"][2]-row["box"][0]) * (row["box"][3]-row["box"][1]))
        box_area = max(1e-9, (box[2]-box[0]) * (box[3]-box[1]))
        overlap = _overlap(row["box"], box)
        return overlap / contour_area, overlap / box_area

    outer = []
    for row in contours:
        if row["kind"] != "outer":
            continue
        contour_coverage, box_coverage = coverage(row)
        # A tiny bracket box may touch the main enclosure's contour.  That is not
        # enough evidence to turn the whole enclosure into the bracket.
        if _inside(_center(row["box"]), box) or (contour_coverage >= .65 and box_coverage >= .25):
            outer.append(row)
    outer.sort(key=lambda row: _overlap(row["box"], box), reverse=True)
    if outer:
        return [outer[0]["id"]]
    local = [row for row in entities if _inside(_center(row["box"]), box)]
    local.sort(key=lambda row: _overlap(row["box"], box), reverse=True)
    return [row["id"] for row in local[:24]]


def _projection_refs(box, entities, contours):
    """Map one AI-marked projection to its own outlines, not the whole detail crop."""
    local = []
    for row in contours:
        area = max(1e-9, (row["box"][2]-row["box"][0]) * (row["box"][3]-row["box"][1]))
        if _inside(_center(row["box"]), box) and _overlap(row["box"], box) / area >= .8:
            local.append(row)
    outer = [row for row in local if row["kind"] == "outer"]
    if outer:
        return [row["id"] for row in outer]
    # An open sheet-metal profile has no outer ring yet. Keep its original curves
    # and lines so S03 can examine the end gaps instead of inventing a rectangle.
    local_entities = [row for row in entities if _inside(_center(row["box"]), box)]
    return [row["id"] for row in local_entities[:64]]


def _feature_refs(box, entities, contours):
    # Vision boxes are approximate and can sit just beside a small hole even when
    # their centre is still aligned with it.  Permit a half-box margin, then let
    # the nearest actual contour decide; never manufacture or move the circle.
    margin = .5 * max(box[2]-box[0], box[3]-box[1])
    rings = [row for row in contours if row["kind"] != "outer" and
             (_inside(_center(row["box"]), box, margin) or _inside(_center(box), row["box"]))]
    rings.sort(key=lambda row: math.dist(_center(row["box"]), _center(box)))
    if rings:
        return [rings[0]["id"], *rings[0]["entity_ids"][:2]]
    # Do not attach a hole to an arbitrary nearby straight edge.  A circular
    # entity is useful evidence; an ambiguous line remains an unresolved feature.
    circles = [row for row in entities if row.get("entity_type") == "C" and
               (_inside(_center(row["box"]), box) or _inside(_center(box), row["box"]))]
    circles.sort(key=lambda row: math.dist(_center(row["box"]), _center(box)))
    return [circles[0]["id"]] if circles else []


def _matching_bom(name, bom, view=None):
    if view:
        printed = " ".join([view.get("label") or "", *(view.get("local_texts") or [])])
        titled = [row for row in bom if semantics._name_key(row["name"]) and
                  semantics._name_key(row["name"]) in semantics._name_key(printed)]
        if len(titled) == 1:
            return titled[0]
        if view.get("role") not in ("detail", "section"):
            # A hallucinated BOM name on a primary view must not merge distant
            # silhouettes before the printed item leaders have been reconciled.
            return None
    key = semantics._name_key(name)
    exact = [row for row in bom if semantics._name_key(row["name"]) == key]
    if len(exact) == 1:
        return exact[0]
    partial = [row for row in bom if key and (key in semantics._name_key(row["name"]) or semantics._name_key(row["name"]) in key)]
    return partial[0] if len(partial) == 1 else None


def _point_segment_distance(point, start, end):
    dx, dy = end[0]-start[0], end[1]-start[1]
    length2 = dx*dx + dy*dy
    if length2 <= 1e-12:
        return math.dist(point, start)
    t = max(0, min(1, ((point[0]-start[0])*dx + (point[1]-start[1])*dy) / length2))
    return math.dist(point, (start[0]+t*dx, start[1]+t*dy))


def _contour_distance(point, contour):
    distances = []
    for edge in contour.get("edges") or []:
        if edge.get("type") == "line" and edge.get("a") and edge.get("b"):
            distances.append(_point_segment_distance(point, edge["a"], edge["b"]))
        elif edge.get("type") == "arc" and edge.get("from") and edge.get("to"):
            center, radius = edge.get("c"), edge.get("r")
            start, sweep = edge.get("a0"), edge.get("sweep")
            if center and radius and start is not None and sweep is not None:
                count = max(2, int(abs(sweep) / 10) + 1)
                points = [[center[0]+radius*math.cos(math.radians(start+sweep*i/count)),
                           center[1]+radius*math.sin(math.radians(start+sweep*i/count))]
                          for i in range(count+1)]
                distances.extend(_point_segment_distance(point, a, b) for a, b in zip(points, points[1:]))
            else:
                distances.append(_point_segment_distance(point, edge["from"], edge["to"]))
    return min(distances, default=math.inf)


def callout_targets(evidence, bom):
    """Resolve numeric BOM leaders to source contours, never to model-made IDs."""
    rows = {str(row.get("item_number")): row for row in bom if str(row.get("item_number", "")).isdigit()}
    texts = [text for text in evidence["texts"] if not text.get("region_ids") and text["raw_text"].strip() in rows]
    leaders = []
    for item in evidence["geometry"]:
        entity = item["entity"]
        if not prep_sheet._is_leader(entity):
            continue
        points, curved = G.entity_points(entity)
        if curved or len(points) < 2:
            continue
        leaders.append({"id": item["id"], "target": points[0], "tail": points[-1]})
    for leader in leaders:
        candidates = []
        for text in texts:
            distance = math.dist(leader["tail"], _center(text["bbox"]))
            if distance <= 7:
                candidates.append((distance, text["raw_text"].strip()))
        if candidates:
            distance, number = min(candidates)
            if sum(number == n for _, n in candidates) == 1:
                leader["number"] = number
    # A parallel set of balloon tails is ordered even when OCR misses one digit.
    # Fill only a complete consecutive set whose known labels agree with that order.
    tail_groups = {}
    for leader in leaders:
        tail_groups.setdefault(round(leader["tail"][0], 1), []).append(leader)
    for group in tail_groups.values():
        ordered = sorted(group, key=lambda row: row["tail"][1], reverse=True)
        numbers = sorted(int(value) for value in rows)
        if len(ordered) != len(rows) or numbers != list(range(1, len(rows)+1)):
            continue
        expected = [str(value) for value in numbers]
        if all(row.get("number") in (None, number) for row, number in zip(ordered, expected)):
            for row, number in zip(ordered, expected):
                row["number"] = number
    result = []
    tolerance = max(8, .02*(evidence["page"]["bbox"][2]-evidence["page"]["bbox"][0]))
    for leader in leaders:
        if "number" not in leader:
            continue
        candidates = []
        for view in evidence["views"]:
            for contour in view.get("contours") or []:
                if not contour.get("closed"):
                    continue
                distance = _contour_distance(leader["target"], contour)
                if distance <= tolerance:
                    candidates.append({"distance": distance, "view_id": view["id"], "contour_id": contour["id"],
                                       "kind": contour["kind"], "box": _contour_box(contour)})
        if candidates:
            result.append({"row": rows[leader["number"]], "leader_id": leader["id"],
                           "target": leader["target"], "candidates": sorted(candidates, key=lambda row: row["distance"])})
    return result


def _refs_box(evidence, refs):
    geometry = {item["id"]: item for item in evidence["geometry"]}
    contours = {contour["id"]: contour for view in evidence["views"] for contour in view["contours"]}
    boxes = []
    for ref in refs:
        if ref in geometry:
            points, _ = G.entity_points(geometry[ref]["entity"])
            if points:
                boxes.append(G.bbox_of(points))
        elif ref in contours:
            box = _contour_box(contours[ref])
            if box:
                boxes.append(box)
    if not boxes:
        return None
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]


def _next_part_id(parts):
    numbers = [int(part["id"].split("-")[-1]) for part in parts
               if part["id"].startswith("visual-") and part["id"].split("-")[-1].isdigit()]
    return f"visual-{max(numbers, default=0)+1}"


def _reconcile_callouts(evidence, bom, parts, features, issues, mapped, projections=None):
    """Use printed item leaders to repair visual names and cross-view duplicates."""
    links = callout_targets(evidence, bom)
    if not links:
        return parts, features, issues
    by_bom = {part.get("bom_id"): part for part in parts if part.get("bom_id")}
    removed = {}
    contours = {contour["id"]: (view, contour) for view in evidence["views"] for contour in view["contours"]}

    def merge(source, target):
        if source is target:
            return
        removed[source["id"]] = target["id"]
        for key in ("view_ids", "evidence_ids"):
            target[key] = list(dict.fromkeys([*target[key], *source[key]]))[:64]
        if target.get("quantity") is None:
            target["quantity"] = source.get("quantity")
        for feature in features:
            if feature["part_id"] == source["id"]:
                feature["part_id"] = target["id"]
        for row in [*mapped, *(projections or [])]:
            if row["part_id"] == source["id"]:
                row["part_id"] = target["id"]

    selected = {}
    for link in links:
        row = link["row"]
        kind = semantics._kind(row["name"])
        candidates = link["candidates"]
        if not candidates:
            continue
        best_distance = min(item["distance"] for item in candidates)
        near = [item for item in candidates if item["distance"] <= best_distance + .05]
        # a leader that ends on a line two outlines share means the smaller one
        chosen = min(near, key=lambda item: (item["box"][2]-item["box"][0]) * (item["box"][3]-item["box"][1]))
        selected[row["id"]] = chosen
        part = by_bom.get(row["id"])
        if part is None:
            aliases = [candidate for candidate in parts if not candidate.get("bom_id") and
                       chosen["contour_id"] in candidate["evidence_ids"] and candidate["id"] not in removed]
            if len(aliases) == 1:
                part = aliases[0]
                part.update(name=row["name"], kind=kind, bom_id=row["id"])
                part["evidence_ids"].append(row["cells"]["name"])
                by_bom[row["id"]] = part
        if part is None:
            part = {"id": _next_part_id(parts), "name": row["name"], "kind": kind,
                    "quantity": None, "bom_id": row["id"], "view_ids": [], "evidence_ids": [row["cells"]["name"]]}
            parts.append(part)
            by_bom[row["id"]] = part
        part["evidence_ids"] = list(dict.fromkeys([*part["evidence_ids"], link["leader_id"], chosen["contour_id"]]))[:64]
        if chosen["view_id"] not in part["view_ids"]:
            part["view_ids"].append(chosen["view_id"])
        if row.get("stated_quantity") == 1:
            part["quantity"] = 1

    # Merge congruent primary silhouettes (for example a repeated auxiliary view)
    # into the called-out enclosure, then add a projection-aligned top view.
    for row_id, chosen in selected.items():
        target_part = by_bom.get(row_id)
        if not target_part or target_part["kind"] != "box":
            continue
        primary_box = chosen["box"]
        for source in list(parts):
            if source is target_part or source.get("bom_id") or source["id"] in removed:
                continue
            source_outers = [contours[ref] for ref in source["evidence_ids"] if ref in contours and
                             contours[ref][1]["kind"] == "outer"]
            for view, contour in source_outers:
                box = _contour_box(contour)
                if (box and abs((box[2]-box[0])-(primary_box[2]-primary_box[0])) <= .15 and
                        abs((box[3]-box[1])-(primary_box[3]-primary_box[1])) <= .15):
                    merge(source, target_part)
                    break
        front_view, front_contour = contours[chosen["contour_id"]]
        for view in evidence["views"]:
            if view["role"] != "top":
                continue
            for contour in view["contours"]:
                if contour["kind"] != "outer":
                    continue
                box = _contour_box(contour)
                if box and abs(box[0]-primary_box[0]) <= .2 and abs(box[2]-primary_box[2]) <= .2:
                    target_part["evidence_ids"] = list(dict.fromkeys([*target_part["evidence_ids"], contour["id"]]))[:64]
                    if view["id"] not in target_part["view_ids"]:
                        target_part["view_ids"].append(view["id"])

    # Small unnamed protrusions are matched by their left/right source position to
    # a uniquely called-out BOM bracket. Broad faces belong to the enclosing box.
    available = [part for part in parts if not part.get("bom_id") and part["id"] not in removed]
    box_parts = [part for part in by_bom.values() if part["kind"] == "box"]
    for source in available:
        source_box = _refs_box(evidence, source["evidence_ids"])
        if not source_box:
            continue
        owner = None
        for box_part in box_parts:
            for ref in box_part["evidence_ids"]:
                if ref not in contours:
                    continue
                view, outer = contours[ref]
                if view["id"] not in source["view_ids"] or outer["kind"] != "outer":
                    continue
                outer_box = _contour_box(outer)
                if (outer_box and _inside(_center(source_box), outer_box) and
                        source_box[2]-source_box[0] >= .5*(outer_box[2]-outer_box[0])):
                    owner = box_part
        if owner is None:
            positional = []
            for row_id, chosen in selected.items():
                part = by_bom.get(row_id)
                if not part:
                    continue
                same_side = ((source_box[0]+source_box[2])-(chosen["box"][0]+chosen["box"][2]))/2
                positional.append((abs(same_side), part))
            if positional:
                distance, candidate = min(positional, key=lambda row: row[0])
                if distance <= 12 and sum(other is candidate for _, other in positional) == 1:
                    owner = candidate
        if owner is not None:
            merge(source, owner)

    id_map = {part["id"]: removed.get(part["id"], part["id"]) for part in parts}
    parts[:] = [part for part in parts if part["id"] not in removed]
    for issue in issues:
        issue["part_ids"] = list(dict.fromkeys(id_map.get(pid, pid) for pid in issue.get("part_ids", [])))
    return parts, features, issues


def _merge_integral_parts(bom, parts, features, issues, mapped, projections):
    """Attach explicitly integral, same-material BOM geometry to its unique host."""
    rows = {row["id"]: row for row in bom}
    removed = {}
    for source in list(parts):
        row = rows.get(source.get("bom_id"))
        if not row or "一体成型" not in (row.get("material") or "") or source["id"] in removed:
            continue
        material = re.split(r"\s*t\s*=", row["material"], flags=re.I)[0].replace("一体成型", "").strip()
        hosts = []
        for target in parts:
            target_row = rows.get(target.get("bom_id"))
            if target is source or target["id"] in removed or not target_row or "一体成型" in target_row["material"]:
                continue
            target_material = re.split(r"\s*t\s*=", target_row["material"], flags=re.I)[0].strip()
            if target_material == material:
                hosts.append(target)
        if len(hosts) != 1:
            continue
        target = hosts[0]
        removed[source["id"]] = target["id"]
        for key in ("view_ids", "evidence_ids"):
            target[key] = list(dict.fromkeys([*target[key], *source[key]]))[:64]
        if target.get("quantity") is None:
            target["quantity"] = source.get("quantity")
        for feature in features:
            if feature["part_id"] == source["id"]:
                feature["part_id"] = target["id"]
        for item in [*mapped, *projections]:
            if item["part_id"] == source["id"]:
                item["part_id"] = target["id"]
    parts[:] = [part for part in parts if part["id"] not in removed]
    for issue in issues:
        issue["part_ids"] = list(dict.fromkeys(removed.get(pid, pid) for pid in issue.get("part_ids", [])))
    return parts, features, issues


def build_candidates(evidence, bom, responses):
    """Map parsed per-view responses and preserve unlocated BOM identities."""
    parts, features, issues, mapped = [], [], [], []
    projection_observations = []
    by_key = {}
    feature_keys = {}
    views = {view["id"]: view for view in evidence["views"]}
    for response in responses:
        view = views[response["view_id"]]
        entities, contours = _view_observations(evidence, view)
        for note in response["data"].get("unresolved") or []:
            issues.append({"kind": "identity", "message": note, "evidence_ids": [view["crop"]["id"]]})
        for index, observed in enumerate(response["data"]["parts"], 1):
            source_box = _source_box(view, observed["box_norm"])
            refs = _part_refs(source_box, entities, contours)
            row = _matching_bom(observed["name"], bom, view)
            name = row["name"] if row else observed["name"]
            if not refs and not row:
                # A visual note without geometry or a BOM identity is not a part
                # candidate.  Preserve the unresolved observation and its crop,
                # but do not give it a modelling ID or shift subsequent part IDs.
                issues.append({"kind": "missing_evidence", "message": f"{name} 的视觉位置未能映射到已有图元。",
                               "part_ids": [], "evidence_ids": [view["crop"]["id"]]})
                continue
            key = ("bom", row["id"]) if row else ("view", view["id"], semantics._name_key(name))
            if key not in by_key:
                pid = _next_part_id(parts)
                part = {"id": pid, "name": name, "kind": observed["kind"], "quantity": observed["quantity"],
                        "bom_id": row["id"] if row else None, "view_ids": [], "evidence_ids": []}
                if row:
                    part["evidence_ids"].append(row["cells"]["name"])
                by_key[key] = part
                parts.append(part)
            part = by_key[key]
            if refs:
                if view["id"] not in part["view_ids"]:
                    part["view_ids"].append(view["id"])
                part["evidence_ids"].extend(refs)
                if row and row.get("stated_quantity") == 1:
                    part["quantity"] = 1
            else:
                issues.append({"kind": "missing_evidence", "message": f"{name} 的视觉位置未能映射到已有图元。",
                               "part_ids": [part["id"]], "evidence_ids": [view["crop"]["id"]]})
            part["evidence_ids"] = list(dict.fromkeys(part["evidence_ids"]))[:64]
            mapped.append({"part_id": part["id"], "view_id": view["id"], "source_bbox": source_box,
                           "box_norm": observed["box_norm"], "name": name})
            for pobs in observed.get("projections") or []:
                projection_box = _source_box(view, pobs["box_norm"])
                projection_refs = _projection_refs(projection_box, entities, contours)
                if not projection_refs:
                    issues.append({"kind": "missing_evidence", "message": f"{name} 的局部投影未能映射到已有图元。",
                                   "part_ids": [part["id"]], "evidence_ids": [view["crop"]["id"]]})
                    continue
                projection_observations.append({"part_id": part["id"], "parent_view_id": view["id"],
                                                "role": pobs["role"], "source_bbox": projection_box,
                                                "evidence_ids": projection_refs})
                part["evidence_ids"] = list(dict.fromkeys([*part["evidence_ids"], *projection_refs]))[:64]
                if view["id"] not in part["view_ids"]:
                    part["view_ids"].append(view["id"])
            for fobs in observed["features"]:
                fbox = _source_box(view, fobs["box_norm"])
                frefs = _feature_refs(fbox, entities, contours)
                fid = f"visual-feature-{len(features) + 1}"
                if not frefs:
                    issues.append({"kind": "ownership", "message": f"{name} 的一个几何特征未能映射到圆孔或闭合开口。",
                                   "part_ids": [part["id"]], "evidence_ids": [view["crop"]["id"]]})
                    continue
                feature_key = (part["id"], view["id"], frefs[0], fobs["kind"])
                if feature_key in feature_keys:
                    continue
                feature_keys[feature_key] = True
                feature_kind = fobs["kind"]
                contour = next((row for row in view.get("contours") or [] if row["id"] == frefs[0]), None)
                entity = next((row["entity"] for row in evidence["geometry"] if row["id"] == frefs[0]), None)
                circular_entity = entity and entity.get("t") == "C"
                circular_contour = contour and contour.get("edges") and all(
                    edge.get("type") == "arc" for edge in contour["edges"]) and abs(sum(
                        edge.get("sweep", 0) for edge in contour["edges"])) >= 350
                if feature_kind != "hole" and (circular_entity or circular_contour):
                    feature_kind = "hole"
                features.append({"id": fid, "kind": feature_kind, "part_id": part["id"],
                                 "view_ids": [view["id"]], "evidence_ids": list(dict.fromkeys(frefs))[:64]})
    parts, features, issues = _reconcile_callouts(evidence, bom, parts, features, issues, mapped,
                                                   projection_observations)
    projections = [{"id": f"visual-projection-{index}", **row}
                   for index, row in enumerate(projection_observations, 1)]
    by_key = {("bom", part["bom_id"]): part for part in parts if part.get("bom_id")}
    # A BOM establishes names even when geometry localization remains unresolved.
    # Keep those identities visible instead of turning the whole sheet into zero candidates.
    for row in bom:
        key = ("bom", row["id"])
        if key in by_key:
            continue
        pid = _next_part_id(parts)
        part = {"id": pid, "name": row["name"], "kind": semantics._kind(row["name"]), "quantity": None,
                "bom_id": row["id"], "view_ids": [], "evidence_ids": [row["cells"]["name"]]}
        parts.append(part)
        by_key[key] = part
        issues.append({"kind": "identity", "message": f"零件表中的{row['name']}尚未定位到具体视图。",
                       "part_ids": [pid], "evidence_ids": [row["cells"]["name"]]})
    parts, features, issues = _merge_integral_parts(bom, parts, features, issues, mapped, projections)
    candidates = semantics.validate_candidates({"parts": parts, "feature_candidates": features,
                                                 "connections": [], "unresolved": issues,
                                                 "projection_candidates": projections}, evidence, bom,
                                                retain_unconfirmed_views=True)
    return candidates, mapped
