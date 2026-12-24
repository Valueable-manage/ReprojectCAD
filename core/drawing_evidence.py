"""Local drawing observations for S02/S03, expressed in the original sheet frame."""
from __future__ import annotations

import math
import re
from pathlib import Path

from PIL import Image

from . import analyzer, image_reader, ocr, prep_geom as G, prep_orient, prep_scan, prep_sheet as S
from .dxf_reader import DrawingError, FRAME_RE

SCHEMA_VERSION = "2.0"
EVIDENCE_REVISION = 15
FILENAME = "drawing_evidence.json"
MAX_PARSE_GEOMETRY = 2500
MAX_VIEW_SEGMENTS = 1800
MAX_CROPS = 12
MAX_OCR_CROPS = MAX_CROPS
SPECIAL_LABEL = re.compile(r"详图|局部(?:放大|视图)|DETAIL|剖视|剖面|SECTION|^([A-Z]{1,2})\s*[-–]\s*\1(?:\s|$)", re.I)
SECTION_LABEL = re.compile(r"剖视|剖面|SECTION|^([A-Z]{1,2})\s*[-–]\s*\1(?:\s|$)", re.I)
RATIO = re.compile(r"(\d+(?:\.\d+)?)\s*[:：]\s*(\d+(?:\.\d+)?)")
LINE_KINDS = {"v": "visible", "h": "hidden", "c": "center", "d": "annotation", "f": "frame"}


def _box_at(entity):
    if entity.get("bounds") is not None:
        return entity["bounds"]
    x, y = entity["p"]
    return [x, y, x, y]


def _box_transform(box, point):
    x0, y0, x1, y1 = box
    return G.bbox_of([point((x, y)) for x in (x0, x1) for y in (y0, y1)])


def _apply(matrix, point):
    a, b, c, d, e, f = matrix
    x, y = point
    return [a*x + c*y + e, b*x + d*y + f]


def _text_kind(raw):
    if SPECIAL_LABEL.search(raw):
        return "detail"
    if re.match(r"\s*(比例|图号|SCALE|DRAWING\s*(NO|NUMBER))\b|\s*(比例|图号)\s*[:：]", raw, re.I):
        return "title"
    kind = S.classify_text(raw)
    return kind


def _text(source, raw, box, *, confidence=None, **extra):
    return {"source": source, "raw_text": raw, "bbox": list(box), "confidence": confidence,
            "kind": _text_kind(raw), **extra}


def _ocr_texts(read, frame, raster_id, page_height=None):
    rows = []
    for entry in read["texts"]:
        if page_height is not None and entry.get("box_mm"):
            # Full-sheet OCR uses paper millimetres with Y down.  In particular,
            # prep_orient.apply updates box_mm, not the now stale source box_px.
            x0, y0, x1, y1 = entry["box_mm"]
            box = [x0, page_height - y1, x1, page_height - y0]
        else:
            box = _box_transform(entry["box_px"], lambda p: _apply(frame, p))
        rows.append(_text("ocr", entry["text"], box, confidence=entry.get("score"),
                          raster_id=raster_id, box_px=entry["box_px"]))
    return rows


def _vertical_dimension_ocr(path, angle):
    """Read upright numerals from a rotated crop, returning original pixel boxes."""
    with Image.open(path) as image:
        width, height = image.size
    read = ocr.read_sheet(path, evidence=True, angle=angle)
    rows = []
    for entry in read.get("texts") or []:
        x0, y0, x1, y1 = entry["box_px"]
        corners = [(x, y) for x in (x0, x1) for y in (y0, y1)]
        if angle == 90:
            points = [(width-y, x) for x, y in corners]
        elif angle == 270:
            points = [(y, height-x) for x, y in corners]
        else:
            raise ValueError("竖排 OCR 仅支持 90 或 270 度。")
        box = G.bbox_of(points)
        if (box[3]-box[1] > 1.15*max(1, box[2]-box[0]) and
                S.parse_dim(entry.get("text") or "")):
            rows.append({**entry, "box_px": box, "box_mm": None})
    return {"status": read.get("status"), "texts": rows}


def _merge_vertical_texts(texts, rows):
    """Prefer a complete, confident rotated numeral over a partial flat OCR read."""
    unmatched = []
    def match(old, new):
        if old.get("source") != "ocr" or not S.parse_dim(old.get("raw_text") or ""):
            return False
        a, b = old["bbox"], new["bbox"]
        overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
        smaller = min(max(1e-9, (a[2]-a[0])*(a[3]-a[1])), max(1e-9, (b[2]-b[0])*(b[3]-b[1])))
        return math.dist(S._center(a), S._center(b)) <= 1.5 or overlap / smaller >= .25

    for row in sorted(rows, key=lambda item: ((item.get("confidence") or 0),
                                              len(re.sub(r"\D", "", item["raw_text"]))), reverse=True):
        hits = [old for old in texts if match(old, row)]
        if hits:
            old = min(hits, key=lambda item: math.dist(S._center(item["bbox"]), S._center(row["bbox"])))
            old_value = S.parse_dim(old["raw_text"])
            new_value = S.parse_dim(row["raw_text"])
            # Never replace a better-supported read with a shorter or weaker one.
            if ((row.get("confidence") or 0) < (old.get("confidence") or 0) or
                    len(str(new_value[1])) < len(str(old_value[1]))):
                continue
            preserved = {key: old[key] for key in ("id", "region_ids") if key in old}
            old.clear()
            old.update(row, **preserved)
        else:
            unmatched.append(row)
    return unmatched


def _preview_record(key, path, page_box):
    with Image.open(path) as info:
        pw, ph = info.size
    return {"id": f"{key}:preview", "file": path.name, "size_px": [pw, ph],
            "px_to_source": [(page_box[2] - page_box[0])/pw, 0, 0,
                             -(page_box[3] - page_box[1])/ph, page_box[0], page_box[3]]}


def _orient_sheet(drawing, read, preview, key):
    """Return upright geometry/OCR and a preview in exactly the same frame."""
    report = prep_orient.detect(drawing, read)
    if not report["applied"]:
        return drawing, read, preview, report
    rotated, rotated_read = prep_orient.apply(drawing, read, report["angle"])
    target = preview.parent / "evidence_preview.png"
    with Image.open(preview) as source:
        upright = source.convert("RGB").rotate(report["angle"], expand=True, fillcolor=(255, 255, 255))
        upright.save(target, "PNG", compress_level=3)
    return rotated, rotated_read, target, report


def _local_ratio(label):
    match = RATIO.search(label)
    if not match:
        return None
    a, b = map(float, match.groups())
    return b / a if a > 0 and .0001 <= b / a <= 100000 else None


def _analysis_frame(drawing):
    if "pdf" in drawing:
        return drawing, lambda p: list(p), lambda p: list(p)
    x0, y0, x1, y1 = drawing["bbox"]
    k = 400 / max(x1 - x0, y1 - y0, 1e-6)

    def scene(p):
        return [(p[0] - x0) * k + 12, (p[1] - y0) * k + 12]

    def source(p):
        return [(p[0] - 12) / k + x0, (p[1] - 12) / k + y0]

    items = []
    for original in drawing["entities"]:
        if original["t"] == "T":
            continue
        item = original.copy()
        if "pts" in item:
            item["pts"] = [scene(p) for p in item["pts"]]
        if item["t"] == "L":
            item["p"] = scene(item["p"][:2]) + scene(item["p"][2:])
        if "c" in item:
            item["c"] = scene(item["c"])
            item["r"] *= k
        items.append(item)
    return {**drawing, "entities": items, "bbox": [0, 0, (x1 - x0)*k + 24, (y1 - y0)*k + 24]}, scene, source


def _view_for(box, views):
    if box is None:
        return None
    matched = [view for view in views if S._inside(box, view["bbox"])]
    return matched[0] if len(matched) == 1 else None


def _role_for(view, box, known, texts, scene):
    if "title_text" in view:
        return ("section" if SECTION_LABEL.search(view["label"]) else "detail", "label", view["title_text"]["evidence_id"])
    ids = set(view["entity_ids"])
    matches = [v for v in known if v.get("labelled") and
               len(ids.intersection(v["entity_ids"])) * 2 > len(v["entity_ids"])]
    labels = []
    local_box = _box_transform(box, scene)
    for text in texts:
        point = scene(S._center(text["bbox"]))
        dx = max(local_box[0] - point[0], 0, point[0] - local_box[2])
        dy = max(local_box[1] - point[1], 0, point[1] - local_box[3])
        if math.hypot(dx, dy) > 12:
            continue
        label = re.sub(r"(?:\s+VIEW|图)$", "", text["raw_text"].strip(), flags=re.I)
        labels.extend((role, "label", text["id"]) for role, pattern in analyzer.ROLE_PATTERNS.items()
                      if pattern.fullmatch(label))
    if len({role for role, _, _ in labels}) == 1:
        return labels[0]
    if len(matches) == 1:
        return matches[0]["role"], "legacy_label", None
    return view["role"], "layout_candidate", None


def _vector_views(drawing, known, texts, key, geom_ids, warnings):
    plane, scene, source = _analysis_frame(drawing)
    segmentation = S.segment(plane, {}, source_texts=[
        {"evidence_id": t["id"], "text": t["raw_text"], "kind": t["kind"],
         "box": _box_transform(t["bbox"], scene), "used": t.get("line_kind") == "frame",
         "score": t.get("confidence"), "source": t["source"]} for t in texts])
    regions = []
    for region in segmentation["regions"]:
        regions.append({**region, "id": f"{key}:region:{len(regions) + 1}",
                        "bbox": _box_transform(region["bbox"], source),
                        "entity_ids": [geom_ids[i] for i in region["entity_ids"]]})
    views, candidates = [], []
    for view in segmentation["views"] + segmentation["details"]:
        box = _box_transform(view["bbox"], source)
        if not view["entities"]:
            warnings.append(f"{view['label']} 没有检测到可连接的矢量轮廓")
        role, role_source, title_id = _role_for(view, box, known, texts, scene)
        record = {"id": f"{key}:view:{len(views) + 1}", "role": role, "role_source": role_source,
                  "label": analyzer.ROLE_LABEL.get(role, view["label"]), "label_text_id": title_id,
                  "bbox": box, "solid_bbox": _box_transform(view.get("solid_bbox", view["bbox"]), source),
                  "entity_ids": [geom_ids[e["id"]] for e in view["entities"]],
                  "contours": [], "scale": {"status": "unknown", "source_to_model_mm": None},
                  "projection": {"status": "unknown", "method": None}, "crop": None}
        label_ratio = _local_ratio(view["label"]) if role in ("section", "detail") else None
        if label_ratio:
            unit = 1 if "pdf" in drawing else drawing["unit_to_mm"] if drawing.get("declared_units") else None
            record["scale"] = {"status": "declared", "source_to_model_mm": label_ratio * unit if unit else None,
                               "declared_ratio": label_ratio, "source": "view_label"}
        elif role not in ("section", "detail", "aux") and drawing.get("pdf", {}).get("scale_detected"):
            record["scale"] = {"status": "declared", "source_to_model_mm": drawing["pdf"]["scale"], "source": "sheet_label"}
        elif role not in ("section", "detail", "aux") and drawing.get("declared_units"):
            record["scale"] = {"status": "candidate", "source_to_model_mm": drawing["unit_to_mm"], "source": "cad_units"}
        views.append(record)

        entities = view["entities"]
        if sum(len(e.get("pts", ())) + (122 if e["t"] in ("C", "A") else 2) for e in entities) > MAX_VIEW_SEGMENTS:
            warnings.append(f"{record['label']} 图元过密，保留原始图元，未重建轮廓和尺寸线")
            continue
        part_geometry, annot = S.split_annotation(entities)
        visible = [e for e in part_geometry if e["s"] == "v" and e.get("line_role") != "leader"
                   and not re.search(r"引出|引线|LEADER", e.get("ly", ""), re.I)]
        contours = S.build_contours(visible, limit=False)
        if contours["degraded"] and annot:
            visible = [e for e in entities if e["s"] == "v" and e.get("line_role") != "leader"
                       and not re.search(r"引出|引线|LEADER", e.get("ly", ""), re.I)]
            contours = S.build_contours(visible, limit=False)
        if contours["degraded"] and entities:
            warnings.append(f"{record['label']}：{contours['reason']}")
        for exterior, rings in ((True, contours["outer"]), (False, contours["inner"])):
            for ring in rings:
                edges = []
                for edge in ring["edges"]:
                    item = edge.copy()
                    for point in ("a", "b", "c", "from", "to"):
                        if point in edge:
                            item[point] = source(edge[point])
                    if "pts" in edge:
                        item["pts"] = [source(point) for point in edge["pts"]]
                    if "r" in edge:
                        length_scale = math.dist(source((0, 0)), source((1, 0)))
                        item["r"] = edge["r"] * length_scale
                        if "residual" in edge:
                            item["residual"] = edge["residual"] * length_scale
                    edges.append(item)
                record["contours"].append({"id": f"{record['id']}:contour:{len(record['contours']) + 1}",
                                          "kind": "outer" if exterior else "inner" if ring.get("face") else "opening_candidate",
                                          "closed": True, "bbox": _box_transform(ring["bbox"], source) if ring.get("bbox") else None, "edges": edges,
                                          "entity_ids": [geom_ids[i] for i in ring["entity_ids"]]})
        if "pdf" in drawing:
            dims, unread = S.view_dims(entities, view.get("solid_bbox", view["bbox"]), annot, view["texts"])
            for row in dims + unread:
                endpoints = [source(row["from"]), source(row["to"])]
                candidates.append({"kind": "linear", "status": "candidate" if row.get("raw") else "unread",
                                   "source": row.get("source", "vector_line"), "raw_text": row.get("raw"),
                                   "printed_value": row.get("value"), "endpoints": endpoints,
                                   "measured_source_length": row["measured_pt"],
                                   "measurement_direction": [1, 0] if row["axis"] == "h" else [0, 1],
                                   "view_id": record["id"], "text_id": row.get("text_id"),
                                   "confidence": row.get("confidence"),
                                   "entity_ids": [geom_ids[i] for i in row["entity_ids"]]})
    removed = {v["id"] for v in views if v["role_source"] == "layout_candidate" and
               not v["contours"] and len(v["entity_ids"]) < 20}
    if removed:
        views = [v for v in views if v["id"] not in removed]
        candidates = [d for d in candidates if d.get("view_id") not in removed]
        warnings.append("已排除没有闭合轮廓的少量跨页引线，不再用它们决定主视图方向。")
    geometric = [v for v in views if v["role_source"] == "layout_candidate"]
    if geometric:
        S._assign_roles(geometric)
        for view in geometric:
            if view["role"] != "aux":
                view["role_source"] = "geometry_projection"
    # English titles stand well above the view they name (SEAT TOP PLAN, A-A ELEV.)
    if "pdf" in drawing:
        titled = S.titled_views([v["solid_bbox"] for v in views], [(t["raw_text"], t["bbox"]) for t in texts])
        for i, view in enumerate(views if titled else []):
            role, title, n = titled.get(i, (None, None, None))
            if role:
                view.update(role=role, role_source="label", label=title, label_text_id=texts[n]["id"])
            elif view["role_source"] == "geometry_projection":
                view.update(role="aux", role_source="layout_candidate", label="辅助视图")
    return regions, views, candidates


def _raster_views(preview, frame, key):
    return [{"id": f"{key}:view:{i}", "role": "unknown", "role_source": "pixel_candidate",
             "label": label, "label_text_id": None, "bbox": _box_transform(box, lambda p: _apply(frame, p)),
             "entity_ids": [], "contours": [], "scale": {"status": "unknown", "source_to_model_mm": None},
             "projection": {"status": "unknown", "method": None}, "crop": None}
            for i, (box, label) in enumerate(prep_scan._boxes(preview, limit=None), 1)]


def _set_projection(views):
    fronts = [v for v in views if v["role"] == "front" and v["role_source"] in ("label", "legacy_label", "geometry_projection")]
    tops = [v for v in views if v["role"] == "top" and v["role_source"] in ("label", "legacy_label", "geometry_projection")]
    if len(fronts) != 1 or len(tops) != 1:
        return
    front, top = fronts[0]["bbox"], tops[0]["bbox"]
    if min(front[2], top[2]) <= max(front[0], top[0]):
        return
    projection = "first" if top[3] <= front[1] else "third" if top[1] >= front[3] else None
    if projection:
        for view in views:
            if view["role"] in ("front", "top", "side", "side_left"):
                view["projection"] = {"status": "candidate", "method": projection,
                                      "source_view_ids": [fronts[0]["id"], tops[0]["id"]]}


def _merge_texts(texts, additional, key):
    for text in additional:
        center = S._center(text["bbox"])
        if any(old["raw_text"] == text["raw_text"] and
               S._inside([*center, *center], old["bbox"], 0.75) for old in texts):
            continue
        text["id"] = f"{key}:text:{len(texts) + 1}"
        texts.append(text)


def _crop_preview(view, preview, record, folder, index):
    """Crop an upright derived preview without applying rotated coordinates to the PDF."""
    matrix = record["px_to_source"]
    a, b, c, d, e, f = matrix
    determinant = a*d - b*c
    if abs(determinant) < 1e-12:
        raise ValueError("预览坐标变换不可逆。")

    def pixel(point):
        x, y = point[0] - e, point[1] - f
        return [(d*x - c*y)/determinant, (-b*x + a*y)/determinant]

    box = view["bbox"]
    pad = .04 * max(box[2] - box[0], box[3] - box[1])
    corners = [pixel((x, y)) for x in (box[0] - pad, box[2] + pad)
               for y in (box[1] - pad, box[3] + pad)]
    xs, ys = zip(*corners)
    width, height = record["size_px"]
    left, top = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    right, bottom = min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))
    if right <= left or bottom <= top:
        return None
    name = f"view-{index}.png"
    with Image.open(preview) as source, source.crop((left, top, right, bottom)) as image:
        image.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
        image.save(folder / name, "PNG", compress_level=3)
        sx, sy = (right-left)/image.width, (bottom-top)/image.height
        # crop pixel -> full-preview pixel -> upright source coordinates
        px_to_source = [a*sx, b*sx, c*sy, d*sy, a*left + c*top + e, b*left + d*top + f]
        crop = {"size_px": list(image.size), "px_to_source": px_to_source}
    return {"file": name, "id": f"{view['id']}:raster", "source": "oriented_preview", **crop}


def _crop_view(view, number, pdf, path, folder, page_box, raster_image, index):
    bbox = view["bbox"]
    pad = 8.0 if view.get("role") in ("detail", "section") else 0.04 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    box = [max(page_box[0], bbox[0] - pad), max(page_box[1], bbox[1] - pad),
           min(page_box[2], bbox[2] + pad), min(page_box[3], bbox[3] + pad)]
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    name = f"view-{index}.png"
    target = folder / name
    if pdf:
        from .pdf_reader import render_region
        crop = render_region(path, number, box, target)
    else:
        height = raster_image.height
        x0, y0, x1, y1 = math.floor(box[0]), math.floor(height - box[3]), math.ceil(box[2]), math.ceil(height - box[1])
        with raster_image.crop((x0, y0, x1, y1)) as img:
            img.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
            img.save(target, "PNG", compress_level=3)
            crop = {"size_px": list(img.size),
                    "px_to_source": [(x1 - x0)/img.width, 0, 0, -(y1 - y0)/img.height, x0, height - y0]}
    return {"file": name, "id": f"{view['id']}:raster", "source": "pdf_region" if pdf else "image_region", **crop}


def _deduplicate_ocr_numerals(texts):
    """Keep overlapping OCR passes traceable without pairing the same print twice."""
    chosen = []
    ordered = sorted((text for text in texts if text.get("source") == "ocr" and
                      S.parse_dim(text.get("raw_text") or "")),
                     key=lambda text: ((text.get("confidence") or 0),
                                       len(re.sub(r"\D", "", text["raw_text"]))), reverse=True)
    for text in ordered:
        center = S._center(text["bbox"])
        duplicate = next((other for other in chosen if math.dist(center, S._center(other["bbox"])) <= 1.0), None)
        if duplicate is not None:
            text["duplicate_of"] = duplicate["id"]
        else:
            chosen.append(text)


def _refresh_pdf_dimensions(drawing, views, texts, candidates, geom_ids):
    """Re-run dimension pairing after detail-crop OCR has added its text boxes."""
    if "pdf" not in drawing:
        return
    plane, scene, source = _analysis_frame(drawing)
    by_id = {entity["id"]: entity for entity in plane["entities"]}
    evidence_to_source = {eid: i for i, eid in geom_ids.items()}
    refreshed = []
    for view in views:
        entities = [by_id[i] for eid in view["entity_ids"]
                    if (i := evidence_to_source.get(eid)) in by_id]
        if not entities:
            continue
        view_box = _box_transform(view["bbox"], scene)
        local_texts = []
        for text in texts:
            if text["kind"] not in ("dim", "number") or text.get("duplicate_of"):
                continue
            box = _box_transform(text["bbox"], scene)
            if S._inside(box, view_box, 8.0):
                local_texts.append({"evidence_id": text["id"], "text": text["raw_text"],
                                    "kind": text["kind"], "box": box, "source": text["source"],
                                    "score": text.get("confidence")})
        part_geometry, annot = S.split_annotation(entities)
        dims, unread = S.view_dims(entities, view.get("solid_bbox", view["bbox"]), annot, local_texts)
        for row in dims + unread:
            refreshed.append({"kind": "linear", "status": "candidate" if row.get("raw") else "unread",
                              "source": row.get("source", "vector_line"), "raw_text": row.get("raw"),
                              "printed_value": row.get("value"), "endpoints": [source(row["from"]), source(row["to"])],
                              "measured_source_length": row["measured_pt"],
                              "measurement_direction": [1, 0] if row["axis"] == "h" else [0, 1],
                              "view_id": view["id"], "text_id": row.get("text_id"),
                              "confidence": row.get("confidence"),
                              "entity_ids": [geom_ids[i] for i in row["entity_ids"] if i in geom_ids]})
    candidates[:] = [row for row in candidates if row.get("kind") != "linear"] + refreshed


def _native_dimensions(drawing, views, geom_ids):
    for dim in drawing.get("dimension_evidence", []):
        position = dim["position"]
        bbox = G.bbox_of(dim["endpoints"]) if dim["endpoints"] else [*position, *position] if position else None
        owner = _view_for(bbox, views)
        value = dim["printed_value"]
        yield {**dim, "printed_value": value, "source": "cad_dimension", "status": "candidate" if value else "unread",
               "view_id": owner["id"] if owner else None, "text_id": None,
               "entity_ids": [geom_ids[i] for i in dim["entity_ids"] if i in geom_ids],
               "usage": "excluded" if FRAME_RE.search(dim["layer"]) else "candidate"}


def _compare_view_scales(views, candidates, warnings):
    for view in views:
        rows = [d for d in candidates if d["view_id"] == view["id"] and d.get("printed_value")
                and d.get("measured_source_length") and d["kind"] == "linear"]
        native = [d for d in rows if d["source"] == "native_pdf"]
        optical = [d for d in rows if d["source"] == "ocr"]

        def calibration(items):
            return S.calibrate([{"kind": "linear", "value": d["printed_value"],
                                 "measured_pt": d["measured_source_length"]} for d in items])

        measured = calibration(native)
        expected = view["scale"].get("source_to_model_mm")
        reference = None
        if measured["k"]:
            if (expected and not math.isclose(expected, measured["k"], rel_tol=.02)) or measured["outliers"]:
                warnings.append(f"{view['label']} 的标注数值、绘制距离或声明比例不一致，需核对单位和标注")
                view["scale"] = {**view["scale"], "status": "conflict", "declared_factor": expected,
                                 "source_to_model_mm": None}
            else:
                reference = measured["k"]
            view["scale"]["printed_per_source"] = measured["k"]
            view["scale"]["sample_count"] = measured["samples"]

        if optical:
            ocr_measured = calibration(optical)
            inliers = [d for d in optical if ocr_measured["k"] and math.isclose(
                d["printed_value"] / d["measured_source_length"], ocr_measured["k"], rel_tol=.02)]
            distinct_values = {d["printed_value"] for d in inliers}
            reliable = len(inliers) >= 2 and len(distinct_values) >= 2 and ocr_measured["spread"] <= .02
            if reference is None and view["scale"].get("status") != "conflict" and reliable:
                k = ocr_measured["k"]
                if expected and not math.isclose(expected, k, rel_tol=.02):
                    warnings.append(f"{view['label']} 的 OCR 标注与声明比例不一致，图形不用于按比例量取")
                    if view.get("role") in ("detail", "section"):
                        # Printed values can still be usable on a not-to-scale detail;
                        # its pixels/vector lengths must not become model dimensions.
                        reference = k
                        view["scale"] = {**view["scale"], "status": "unscaled", "source_to_model_mm": None,
                                         "declared_factor": expected, "printed_per_source": k}
                    else:
                        view["scale"] = {**view["scale"], "status": "conflict", "source_to_model_mm": None}
                else:
                    reference = k
                    view["scale"] = {**view["scale"], "status": "calibrated", "source_to_model_mm": k,
                                     "source": "ocr_cross_check", "printed_per_source": k,
                                     "sample_count": len(inliers), "outlier_count": len(optical)-len(inliers)}
            for candidate in optical:
                ratio = candidate["printed_value"] / candidate["measured_source_length"]
                checked = reference is not None and math.isclose(ratio, reference, rel_tol=.02)
                located = (reference is None and view.get("role") in ("detail", "section") and
                           candidate.get("endpoints") and (candidate.get("confidence") or 0) >= .85)
                candidate["scale_check"] = {"status": "cross_checked" if checked else
                                            "location_verified" if located else
                                            "outlier" if reliable or reference is not None else "unchecked",
                                            "printed_per_source": round(ratio, 8),
                                            "reference_printed_per_source": reference}
            if reliable and len(inliers) < len(optical):
                warnings.append(f"{view['label']} 有 {len(optical)-len(inliers)} 个 OCR 标注未通过比例交叉核对，未作为精确尺寸。")
    for view in views:
        if view["scale"].get("source_to_model_mm") or view.get("role") not in ("top", "bottom", "side", "side_left"):
            continue
        if any(d.get("view_id") == view["id"] and d.get("printed_value") and d.get("measured_source_length")
               for d in candidates):
            continue
        front = next((v for v in views if v["role"] == "front" and
                      v["scale"].get("status") == "calibrated" and v["scale"].get("source_to_model_mm")), None)
        if front:
            view["scale"] = {**view["scale"], "status": "calibrated",
                             "source_to_model_mm": front["scale"]["source_to_model_mm"],
                             "source": "projection_peer", "source_view_id": front["id"]}


def _radial_links(text, view, geom, kind, value):
    scale = view["scale"]["source_to_model_mm"]
    nearby = []
    circles = []
    tolerance = max(view["bbox"][2] - view["bbox"][0], view["bbox"][3] - view["bbox"][1]) * .04
    for eid in view["entity_ids"]:
        item = geom[eid]
        entity = item["entity"]
        if entity["t"] in ("C", "A"):
            circles.append(item)
        elif item["line_kind"] == "leader" or (entity["t"] == "L" and item["line_kind"] == "annotation"
                                               and entity.get("w") is not None and S._is_leader(entity)):
            points, _ = G.entity_points(entity)
            if points:
                start, end = points[0], points[-1]
                midpoint = S._center(text["bbox"])
                if math.dist(midpoint, end) < math.dist(midpoint, start):
                    start, end = end, start
                if math.dist(midpoint, start) <= tolerance:
                    nearby.append({"entity_id": eid, "text_end": list(start), "target_end": list(end)})
    matches = []
    for circle in circles:
        entity = circle["entity"]
        radius = entity["r"]
        links = []
        for leader in nearby:
            distance = math.dist(leader["target_end"], entity["c"])
            if min(distance, abs(distance - radius)) <= tolerance:
                links.append(leader["entity_id"])
        size_matches = bool(scale and math.isclose(radius * scale * (2 if kind == "diameter" else 1),
                                                    value, rel_tol=.03))
        if size_matches or links:
            matches.append({"entity_id": circle["id"], "center": entity["c"], "size_matches": size_matches,
                            "leader_entity_ids": links})
    return nearby, matches


def _unlinked_dimensions(texts, views, regions, candidates, geom):
    seen = {d.get("text_id") for d in candidates}
    native_texts = {i for d in candidates if d["source"] == "cad_dimension" for i in d["entity_ids"]}
    for text in texts:
        hits = [r for r in regions if S._inside(text["bbox"], r["bbox"], .1)]
        if hits:
            text["region_ids"] = [r["id"] for r in hits]
        if text["id"] in seen or text.get("geometry_id") in native_texts or text["kind"] not in ("dim", "number"):
            continue
        if hits or text.get("line_kind") == "frame":
            continue
        parsed = S.parse_dim(text["raw_text"])
        if not parsed or not math.isfinite(parsed[1]):
            continue
        owner = _view_for(text["bbox"], views)
        if not owner:
            continue
        kind, value, count = parsed
        leaders, circles = _radial_links(text, owner, geom, kind, value) if kind in ("diameter", "radius") else ([], [])
        candidates.append({"kind": kind, "printed_value": value, "count": count, "raw_text": text["raw_text"],
                           "source": text["source"], "status": "candidate" if circles else "unlinked",
                           "endpoints": None, "center_candidates": circles, "leader_candidates": leaders, "text_id": text["id"],
                           "entity_ids": [item["entity_id"] for item in circles + leaders], "view_id": owner["id"]})


def _line_kind(entity):
    if entity.get("line_role") == "leader" or re.search(r"引出|引线|LEADER", entity.get("ly", ""), re.I):
        return "leader"
    return LINE_KINDS.get(entity["s"], "text")


def build(meta: dict, drawing: dict, original: Path, folder: Path) -> dict:
    key = meta["file_id"]
    pdf, image = drawing.get("pdf"), drawing.get("image")
    number = pdf["page"] if pdf else 1
    source_space = "paper_mm" if pdf else "image_px" if image else "cad_units"
    page_box = drawing["bbox"]
    raster_only = bool((pdf or image or {}).get("scanned"))
    preview = folder / "preview.png"
    preview_record = None
    if preview.is_file() and (pdf or image):
        preview_record = _preview_record(key, preview, page_box)

    warnings = []
    if drawing.get("source_reparse_unavailable"):
        warnings.append("原图暂无法重新解析，保留历史缓存中已有的证据。")
    if drawing.get("unsupported_entities"):
        warnings.append(f"CAD 包含未解析或无效的实体：{drawing['unsupported_entities']}")
    if pdf and pdf.get("geometry_limited"):
        warnings.append("当前页超过 PDF 矢量读取上限或读取异常，没有完整图元。")
    elif pdf and pdf.get("dense"):
        warnings.append("当前页线条过密，按图片保留证据，没有重建矢量轮廓。")
    if pdf and pdf.get("stroked_labels"):
        warnings.append(f"图上文字以线条形式导出，已从零件轮廓中分出 {pdf['stroked_labels']} 处文字，内容由 OCR 读取。")
    if pdf and pdf.get("text_limited"):
        warnings.append("当前页的原生文字有读取限制，文字证据可能不完整。")
    if raster_only:
        warnings.append("像素轮廓与 OCR 均为候选证据，图中没有可用的 CAD 矢量几何。")

    native_texts = [entity for entity in drawing["entities"] if entity["t"] == "T"]
    wants_ocr = bool(preview_record and (raster_only or not any(
        _text_kind(entity.get("txt", "")) in ("dim", "number") for entity in native_texts)))
    sheet_ocr = {"status": "not_needed", "texts": []}
    orientation = {"applied": False, "angle": 0.0, "reason": "无需自动摆正"}
    active_preview = preview
    if wants_ocr:
        strokes = {"entities": drawing["entities"]} if (pdf or {}).get("stroked_labels") else {}
        sheet_ocr = ocr.read_sheet(preview, page_mm=(page_box[2]-page_box[0], page_box[3]-page_box[1]),
                                   evidence=True, **strokes)
        if drawing.get("entities") and sheet_ocr.get("texts"):
            drawing, sheet_ocr, active_preview, orientation = _orient_sheet(drawing, sheet_ocr, preview, key)
            if orientation["applied"]:
                page_box = drawing["bbox"]
                preview_record = _preview_record(key, active_preview, page_box)
                warnings.append(f"已按图面文字和标题栏方向自动摆正 {orientation['angle']:g}°，后续证据使用摆正后的坐标。")

    geometry, geom_ids, texts = {}, {}, []
    for entity in drawing["entities"]:
        eid = f"{key}:entity:{entity['id']}"
        geom_ids[entity["id"]] = eid
        kind = _line_kind(entity)
        geometry[eid] = {"id": eid, "line_kind": kind, "entity": entity}
        if entity["t"] == "T":
            texts.append(_text("native_pdf" if pdf else "native_cad", entity["txt"], _box_at(entity),
                               geometry_id=eid, line_kind=kind, id=f"{key}:text:{len(texts) + 1}"))

    ocr_status = sheet_ocr["status"]
    if wants_ocr:
        _merge_texts(texts, _ocr_texts(sheet_ocr, preview_record["px_to_source"], preview_record["id"],
                                      page_height=page_box[3]), key)
        if ocr_status in ("unavailable", "failed"):
            warnings.append("本机 OCR 读取失败或组件不可用。")

    regions, views, candidates = [], [], []
    if raster_only and preview_record:
        views = _raster_views(preview, preview_record["px_to_source"], key)
        if not views:
            warnings.append("暂未从像素中分出独立视图，保留整页图片和文字位置。")
    elif 0 < sum(g["line_kind"] != "text" for g in geometry.values()) <= MAX_PARSE_GEOMETRY:
        regions, views, candidates = _vector_views(drawing, [] if orientation["applied"] else meta.get("analysis", {}).get("views", []),
                                                    texts, key, geom_ids, warnings)
    elif geometry:
        warnings.append("图元过密，保留原始证据，未重建视图和轮廓。")

    _set_projection(views)
    if views and preview_record:
        crop_folder = folder / "evidence_regions"
        crop_folder.mkdir(exist_ok=True)
        if len(views) > MAX_CROPS:
            warnings.append(f"局部裁图最多生成 {MAX_CROPS} 张，其他视图仍保留坐标和图元。")
        raster_image = image_reader.open_drawing_image(original) if image and not orientation["applied"] else None
        try:
            for index, view in enumerate(views[:MAX_CROPS], 1):
                try:
                    if orientation["applied"]:
                        view["crop"] = _crop_preview(view, active_preview, preview_record, crop_folder, index)
                    else:
                        view["crop"] = _crop_view(view, number, pdf, original, crop_folder, page_box, raster_image, index)
                except (OSError, RuntimeError, ValueError, DrawingError):
                    warnings.append(f"{view['label']} 的原图裁图无法生成。")
                crop = view["crop"]
                # stroked labels were already read one by one, better than any crop can show them
                if wants_ocr and crop and index <= MAX_OCR_CROPS and not (pdf or {}).get("stroked_labels"):
                    read = ocr.read_sheet(crop_folder / crop["file"], evidence=True)
                    crop["ocr_status"] = read["status"]
                    _merge_texts(texts, _ocr_texts(read, crop["px_to_source"], crop["id"]), key)
                    if view["role"] in ("detail", "section"):
                        vertical = []
                        primary = []
                        for angle in (270, 90):
                            rotated = _vertical_dimension_ocr(crop_folder / crop["file"], angle)
                            rows = _ocr_texts(rotated, crop["px_to_source"], crop["id"])
                            if angle == 270:
                                primary = rows
                            else:
                                rows = [row for row in rows if not any(
                                    math.dist(S._center(row["bbox"]), S._center(other["bbox"])) <= 1.0
                                    for other in primary)]
                            vertical.extend(rows)
                        unmatched = _merge_vertical_texts(texts, vertical)
                        _merge_texts(texts, unmatched, key)
                        crop["vertical_ocr_status"] = "read" if vertical else "empty"
                elif wants_ocr and crop:
                    crop["ocr_status"] = "not_run"
        finally:
            if raster_image is not None:
                raster_image.close()

    _deduplicate_ocr_numerals(texts)
    _refresh_pdf_dimensions(drawing, views, texts, candidates, geom_ids)
    candidates.extend(_native_dimensions(drawing, views, geom_ids))
    _compare_view_scales(views, candidates, warnings)
    _unlinked_dimensions(texts, views, regions, candidates, geometry)
    for i, candidate in enumerate(candidates, 1):
        candidate["id"] = f"{key}:dimension:{i}"
        candidate["printed_unit"] = None
        candidate["usage"] = candidate.get("usage", "candidate")
    for view in views:
        x, y = view["bbox"][:2]
        view["source_to_local"] = [1, 0, 0, 1, -x, -y]
        view["role_confidence"] = ("labelled" if view["role_source"] in ("label", "legacy_label") else
                                   "unknown" if view["role"] == "unknown" else "candidate")
        view["text_ids"] = [t["id"] for t in texts if _view_for(t["bbox"], views) is view and not t.get("region_ids")]
    legacy_source = bool(drawing.get("source_reparse_unavailable"))
    limited_geometry = (pdf or {}).get("geometry_limited") or drawing.get("unsupported_entities") or legacy_source
    geometry_status = "raster_only" if raster_only else "limited" if limited_geometry else "read"
    return {"schema_version": SCHEMA_VERSION, "evidence_revision": EVIDENCE_REVISION,
            "document": {"id": meta.get("pdf_source", key), "name": meta["name"], "format": drawing["format"]},
            "page": {"id": key, "number": number, "count": pdf["page_count"] if pdf else 1,
                     "source_space": source_space, "bbox": page_box, "axes": ["right", "up"],
                     "cad_units": drawing.get("declared_units"), "preview": preview_record,
                     "pdf_points_to_paper_mm": pdf.get("pdf_points_to_paper_mm") if pdf else None,
                     "geometry_status": geometry_status, "ocr_status": ocr_status, "orientation": orientation,
                     "source_status": "legacy_cache" if legacy_source else "parsed"},
            "geometry": list(geometry.values()), "texts": texts, "regions": regions, "views": views,
            "dimension_candidates": candidates, "limitations": warnings}
