"""S02 part identities and feature hypotheses, validated against the S01 snapshot."""
from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import prep_sheet

FILENAME = "semantics.json"
SCHEMA_VERSION = "2.0"
Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9:_-]*$", max_length=160)]
Label = Annotated[str, Field(min_length=1, max_length=120, pattern=r"\S")]
Refs = Annotated[list[Id], Field(max_length=64)]
PartKind = Literal["plate", "profile", "column", "pipe", "flange", "bracket", "stiffener", "box", "unknown"]
FeatureKind = Literal["hole", "slot", "opening", "unknown"]
RelationKind = Literal["contact", "support", "coaxial", "bolted", "welded", "symmetric", "unknown"]
IssueKind = Literal["identity", "quantity", "ownership", "unsupported", "missing_evidence", "coverage", "provider"]


class StructureError(ValueError):
    pass


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Assembly(Record):
    id: Id
    name: Annotated[str, Field(min_length=1, max_length=260)]


class Observation(Record):
    id: Id
    view_ids: Refs
    evidence_ids: Annotated[list[Id], Field(min_length=1, max_length=64)]


class Part(Observation):
    name: Label
    kind: PartKind
    quantity: Annotated[int, Field(ge=1, le=1)] | None = None
    bom_id: Id | None = None


class FeatureCandidate(Observation):
    kind: FeatureKind
    part_id: Id | None


class ConnectionCandidate(Observation):
    kind: RelationKind
    part_ids: Annotated[list[Id], Field(min_length=2, max_length=2)]


class ProjectionCandidate(Record):
    id: Id
    part_id: Id
    parent_view_id: Id
    role: Literal["front", "top", "side", "side_left", "bottom"]
    source_bbox: Annotated[list[float], Field(min_length=4, max_length=4)]
    evidence_ids: Annotated[list[Id], Field(min_length=1, max_length=64)]


class Unresolved(Record):
    kind: IssueKind
    message: Annotated[str, Field(min_length=1, max_length=240)]
    part_ids: Refs = Field(default_factory=list)
    evidence_ids: Refs = Field(default_factory=list)


class StructureCandidates(Record):
    parts: Annotated[list[Part], Field(max_length=180)]
    feature_candidates: Annotated[list[FeatureCandidate], Field(max_length=360)]
    connections: Annotated[list[ConnectionCandidate], Field(max_length=160)]
    unresolved: Annotated[list[Unresolved], Field(max_length=180)]
    projection_candidates: Annotated[list[ProjectionCandidate], Field(max_length=360)] = Field(default_factory=list)


def _name_key(value):
    return re.sub(r"[\s　_-]+", "", value).casefold()


_PART_NAMES = (
    ("stiffener", r"加强筋|加劲|加强材|纵骨|肋骨|STIFFENER"),
    ("bracket", r"肘板|三角支板|BRACKET|GUSSET"),
    ("flange", r"法兰|FLANGE"),
    ("pipe", r"管段|管路|支管|总管|直管|弯头|PIPE|ELBOW"),
    ("profile", r"型材|角钢|槽钢|工字钢|扁钢|PROFILE|CHANNEL"),
    ("column", r"立柱|支柱|系缆柱|COLUMN|POST"),
    ("box", r"箱体|箱壳|BOX|HOUSING"),
    ("plate", r"板|PLATE"),
)
_NAMES = {"plate": "板件候选", "column": "柱状件候选", "pipe": "管段候选", "unknown": "未分类部件"}
_FEATURE_NAME = re.compile(r"(?:\d+\s*[-x×]?\s*)?(?:通孔|盲孔|安装孔|螺栓孔|孔|槽|开口|holes?|slots?|openings?)"
                           r"(?:\s*[ØΦ]\s*\d+(?:\.\d+)?)?|(?:\d+\s*[-x×]?\s*)?[ØΦ]\s*\d+(?:\.\d+)?", re.I)


def _kind(name):
    return next((kind for kind, pattern in _PART_NAMES if re.search(pattern, name, re.I)), "unknown")


def material_rows(evidence):
    """Parse a local parts table with separate citations for item, name and count."""
    entities = {g["id"]: g["entity"] for g in evidence["geometry"]}
    page = evidence["page"]["bbox"]
    k = 400 / max(page[2] - page[0], page[3] - page[1], 1) if evidence["page"]["source_space"] != "paper_mm" else 1

    def box_in_sheet(box):
        return [(x - page[i % 2]) * k for i, x in enumerate(box)]

    texts, sources = [], {}
    for item in evidence["texts"]:
        bbox = box_in_sheet(item["bbox"])
        if bbox[1] == bbox[3]:
            # CAD text without an ink box still has a baseline and native text height.
            height = entities.get(item.get("geometry_id"), {}).get("h", 0) * k
            bbox[1] -= height / 2
            bbox[3] += height / 2
        texts.append({"text": item["raw_text"], "box": bbox, "kind": prep_sheet.classify_text(item["raw_text"]),
                      "evidence_id": item["id"]})
        sources[item["id"]] = item["source"]
    table = prep_sheet.find_parts_table(texts, cite_cells=True)
    if table is None:
        return []
    table_box, rows, _ = table
    output = []
    for i, row in enumerate(rows, 1):
        cells = dict(row["cells"])
        material = [item for item in texts if item["text"].strip() == row["material"].strip() and
                    prep_sheet._inside(item["box"], table_box, .1)]
        name_box = next((item["box"] for item in texts if item["evidence_id"] == row["cells"].get("name")), None)
        if name_box and len(material) > 1:
            name_y = prep_sheet._center(name_box)[1]
            material = [item for item in material if abs(prep_sheet._center(item["box"])[1]-name_y) <= 2.0]
        if len(material) == 1:
            cells["material"] = material[0]["evidence_id"]
        output.append({"id": f"{evidence['page']['id']}:bom:{i}", "item_number": row["no"], "name": row["name"],
                       "material": row["material"], "stated_quantity": row["qty"], "cells": cells,
                       "quantity_source": sources.get(row["cells"].get("qty"))})
    return output


def _evidence_index(evidence):
    index = {item["id"]: set() for field in ("geometry", "texts", "regions", "dimension_candidates")
             for item in evidence[field]}
    preview = evidence["page"].get("preview")
    if preview:
        index[preview["id"]] = set()
    for view in evidence["views"]:
        vid = view["id"]
        index[vid] = {vid}
        for item in view["entity_ids"] + view["text_ids"]:
            index[item].add(vid)
        for contour in view["contours"]:
            index[contour["id"]] = {vid}
        if view.get("crop"):
            index[view["crop"]["id"]] = {vid}
    for item in evidence["dimension_candidates"]:
        if item["view_id"]:
            index[item["id"]].add(item["view_id"])
    return index


def validate_candidates(raw, evidence, bom, *, supplied_ids=None, retain_unconfirmed_views=False):
    try:
        candidates = StructureCandidates.model_validate(raw)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        location = ".".join(str(v) for v in error["loc"])
        raise StructureError(f"结构 JSON 字段不合规（{location or '根对象'}）") from exc
    index = _evidence_index(evidence)
    if supplied_ids is not None:
        index = {key: scope for key, scope in index.items() if key in supplied_ids}
    part_ids = {part.id for part in candidates.parts}
    views = {item["id"] for item in evidence["views"]}
    if supplied_ids is not None:
        views.intersection_update(supplied_ids)
    rows = {row["id"]: row for row in bom}
    objects = [*candidates.parts, *candidates.feature_candidates, *candidates.connections]
    if len({item.id for item in objects}) != len(objects):
        raise StructureError("结构结果包含重复 ID")
    view_issues = []
    for item in objects:
        if set(item.evidence_ids) - index.keys() or len(set(item.evidence_ids)) != len(item.evidence_ids):
            raise StructureError("结构结果包含不存在或重复的图纸证据引用")
        supported = set().union(*(index[ref] for ref in item.evidence_ids))
        verified = list(dict.fromkeys(vid for vid in item.view_ids if vid in supported and vid in views))
        if item.view_ids != verified:
            if not retain_unconfirmed_views:
                raise StructureError("结构视图缺少同页证据")
            view_issues.append(item)
            item.view_ids = verified
    identities = set()
    shape_ids = ({g["id"] for g in evidence["geometry"] if g["line_kind"] in ("visible", "hidden")}
                 | {r["id"] for v in evidence["views"] for r in v["contours"]})
    locations = set()
    for part in candidates.parts:
        if _FEATURE_NAME.fullmatch(part.name.strip()):
            raise StructureError("孔、槽和开口只能登记为几何特征")
        identity = (_name_key(part.name), frozenset(part.evidence_ids))
        if identity in identities:
            raise StructureError("同一名称和证据重复登记为多个部件")
        identities.add(identity)
        location = frozenset(part.evidence_ids) & shape_ids
        if supplied_ids is not None and location:
            if location in locations:
                raise StructureError("同一组定位图元重复登记为多个部件")
            locations.add(location)
        if part.bom_id:
            row = rows.get(part.bom_id)
            if not row or _name_key(row["name"]) != _name_key(part.name) or row["cells"]["name"] not in part.evidence_ids:
                raise StructureError("零件表归属缺少可定位的同名记录")
    for feature in candidates.feature_candidates:
        if feature.part_id is not None and feature.part_id not in part_ids:
            raise StructureError("几何特征引用了不存在的零件")
    for connection in candidates.connections:
        if len(set(connection.part_ids)) != 2 or set(connection.part_ids) - part_ids:
            raise StructureError("连接候选必须关联两个已登记的不同零件")
    projection_ids = [item.id for item in candidates.projection_candidates]
    if len(set(projection_ids)) != len(projection_ids) or set(projection_ids) & {item.id for item in objects}:
        raise StructureError("局部投影包含重复 ID")
    for projection in candidates.projection_candidates:
        box = projection.source_bbox
        if (projection.part_id not in part_ids or projection.parent_view_id not in views or
                set(projection.evidence_ids) - index.keys() or len(set(projection.evidence_ids)) != len(projection.evidence_ids)):
            raise StructureError("局部投影的部件、父视图或证据引用无效")
        if not all(math.isfinite(value) for value in box) or box[0] >= box[2] or box[1] >= box[3]:
            raise StructureError("局部投影的源图框范围无效")
        supported = set().union(*(index[ref] for ref in projection.evidence_ids))
        if projection.parent_view_id not in supported or not set(projection.evidence_ids) & shape_ids:
            raise StructureError("局部投影必须引用父视图中的可定位图形")
    for issue in candidates.unresolved:
        if set(issue.part_ids) - part_ids or set(issue.evidence_ids) - index.keys():
            raise StructureError("待确认项包含不存在的引用")
    if view_issues:
        candidates.unresolved.insert(0, Unresolved(
            kind="coverage", part_ids=[item.id for item in view_issues if item.id in part_ids][:64],
            evidence_ids=list(dict.fromkeys(ref for item in view_issues for ref in item.evidence_ids))[:64],
            message=f"{len(view_issues)} 个候选的视图关联有缺少依据或重复的记录，现仅保留有证据的视图，关联待确认。",
        ))
    return candidates


def _matching_row(name, bom):
    hits = [row for row in bom if _name_key(row["name"]) == _name_key(name)]
    return hits[0] if len(hits) == 1 else None


def _declared_plate(evidence, bom):
    """Read the supported three-view single-plate declaration without guessing matches."""
    from .dimensions import _rectangle, _tol

    views = evidence["views"]
    if bom or evidence["page"]["geometry_status"] != "read" or len(views) != 3:
        return None
    roles = {v["role"]: v for v in views}
    if set(roles) not in ({"top", "front", "side"}, {"top", "front", "side_left"}):
        return None
    texts = {t["id"]: t for t in evidence["texts"] if t["source"] != "ocr"}
    top = roles["top"]
    if not any(texts[id]["raw_text"].strip() in ("单件矩形板", "SINGLE RECTANGULAR PLATE")
               for id in top["text_ids"] if id in texts):
        return None
    perimeters, openings = [], []
    for view in views:
        if view["role_source"] not in ("label", "legacy_label"):
            return None
        if not any(texts[id]["raw_text"].strip() in ("外形中心为原点", "OUTLINE CENTER IS ORIGIN")
                   for id in view["text_ids"] if id in texts):
            return None
        outer = [c for c in view["contours"] if c["kind"] == "outer"]
        if len(outer) != 1 or any(edge["type"] != "line" for edge in outer[0]["edges"]):
            return None
        if not _rectangle([edge["a"] for edge in outer[0]["edges"]], _tol(view, evidence["page"]["source_space"])):
            return None
        perimeters.append(outer[0]["id"])
        for contour in view["contours"]:
            if contour["kind"] != "outer":
                if view is not top or contour["kind"] != "opening_candidate" or len(contour["edges"]) != 1 or (
                        contour["edges"][0]["type"] != "arc"):
                    return None
                openings.append(contour["id"])
    return validate_candidates({
        "parts": [{"id": "declared-plate", "name": "矩形板", "kind": "plate", "quantity": 1,
                   "view_ids": [v["id"] for v in views], "evidence_ids": perimeters}],
        "feature_candidates": [{"id": f"plate-hole-{i}", "kind": "hole", "part_id": "declared-plate",
                               "view_ids": [top["id"]], "evidence_ids": [id]}
                               for i, id in enumerate(openings, 1)],
        "connections": [], "unresolved": [],
    }, evidence, bom)


def rule_candidates(evidence, analysis, bom):
    authored = _declared_plate(evidence, bom)
    if authored is not None:
        return authored
    index = _evidence_index(evidence)
    raw_ids = {g["entity"]["id"]: g["id"] for g in evidence["geometry"]}
    hints = (analysis or {}).get("structure_candidates", [])
    parts, features, issues = [], [], []
    seen = set()
    if len(hints) > 180:
        issues.append({"kind": "coverage", "message": "规则候选超过单页结构上限，请分图检查。"})
        hints = []
    for hint in hints:
        if hint["shape"] == "HOLE":
            continue
        ids = [raw_ids[i] for i in hint["entity_ids"] if i in raw_ids]
        if not ids:
            continue
        name_source = raw_ids.get(hint["name_id"])
        label = hint["name"] if name_source else None
        if name_source:
            ids.insert(0, name_source)
        kind = _kind(label or "")
        if kind == "unknown":
            kind = {"PL": "plate", "ELB": "pipe"}.get(hint["shape"], "unknown")
        name = label or _NAMES.get(kind, _NAMES["unknown"])
        row = _matching_row(name, bom)
        if row:
            ids.append(row["cells"]["name"])
        ids = list(dict.fromkeys(ids))[:64]
        identity = (_name_key(name), frozenset(ids))
        if identity in seen:
            if not any(issue.get("message") == "多项规则结果使用同一组部件证据，数量待确认。" for issue in issues):
                issues.append({"kind": "identity", "message": "多项规则结果使用同一组部件证据，数量待确认。"})
            continue
        seen.add(identity)
        view_ids = sorted(set().union(*(index[i] for i in ids)))
        parts.append({"id": hint["id"], "name": name, "kind": kind, "quantity": 1, "bom_id": row["id"] if row else None,
                      "view_ids": view_ids[:64], "evidence_ids": ids})
    known_parts = {part["id"] for part in parts}
    for hint in hints:
        if hint["shape"] != "HOLE":
            continue
        ids = [raw_ids[i] for i in hint["entity_ids"] if i in raw_ids][:64]
        if not ids:
            continue
        owners = sorted({pid for pid in hint["owner_ids"] if pid in known_parts})
        view_ids = sorted(set().union(*(index[i] for i in ids)))
        features.append({"id": hint["id"], "kind": "hole", "part_id": owners[0] if len(owners) == 1 else None,
                         "view_ids": view_ids, "evidence_ids": ids})
        if len(owners) != 1:
            issues.append({"kind": "ownership", "message": "孔的归属有多个候选或缺少定位证据。",
                           "part_ids": owners[:64], "evidence_ids": ids})

    # A single view can establish that an outer contour exists, but its physical quantity may be unknown.
    visible_views = [v for v in evidence["views"] if v["role"] in ("front", "top", "side", "bottom", "side_left")]
    if not parts and not hints and len(visible_views) == 1:
        view = visible_views[0]
        outer = [r for r in view["contours"] if r["kind"] == "outer"]
        if len(outer) == 1:
            parts.append({"id": "single-view", "name": "单视图部件候选", "kind": "unknown", "quantity": None,
                          "view_ids": [view["id"]], "evidence_ids": [outer[0]["id"]]})
            for i, ring in enumerate(view["contours"], 1):
                if ring["kind"] != "opening_candidate":
                    continue
                arc = len(ring["edges"]) == 1 and ring["edges"][0]["type"] == "arc"
                shape = "hole" if arc else "opening"
                features.append({"id": f"inner-{i}", "kind": shape, "part_id": "single-view",
                                 "view_ids": [view["id"]], "evidence_ids": [ring["id"]]})
            issues.append({"kind": "identity", "message": "单视图的轮廓只能提供部件候选，数量、类型及开口深度待确认。",
                           "part_ids": ["single-view"], "evidence_ids": [outer[0]["id"]]})
    if not parts:
        issues.append({"kind": "missing_evidence", "message": "规则没有足够证据分辨部件。请补充视图或使用获授权的 AI 结构识别。"})
    unknown = [part["id"] for part in parts if part["kind"] == "unknown"]
    if unknown:
        issues.append({"kind": "unsupported", "message": "部分几何候选缺少足够的零件类别证据。", "part_ids": unknown[:64]})
    return validate_candidates({"parts": parts, "feature_candidates": features, "connections": [], "unresolved": issues},
                               evidence, bom)


def report(evidence, bom, candidates, *, requested, engine, provider_status, diagnostic=None):
    result = candidates.model_dump(mode="json")
    pending = result["unresolved"]
    if diagnostic:
        pending.append({"kind": "provider", "message": diagnostic, "part_ids": [], "evidence_ids": []})
    for row in bom:
        selected = [p for p in result["parts"] if p["bom_id"] == row["id"]]
        counts = [p["quantity"] for p in selected]
        found = sum(counts) if counts and None not in counts else None
        stated = row["stated_quantity"]
        row["candidate_quantity"] = found
        if stated is None or (selected and found is None):
            row["count_check"] = "unknown"
        elif not selected:
            row["count_check"] = "unlocated"
        else:
            row["count_check"] = "matches" if found == stated else "mismatch"
        if row["count_check"] != "matches" or row["quantity_source"] == "ocr":
            pending.append({"kind": "quantity", "part_ids": [p["id"] for p in selected],
                          "evidence_ids": list(row["cells"].values()),
                          "message": f"零件表第 {row['item_number']} 项 {row['name']} 的数量或定位需核对。"})
    if evidence["limitations"]:
        pending.append({"kind": "coverage", "message": "图纸证据存在覆盖限制，详见原始图纸证据。",
                      "part_ids": [], "evidence_ids": []})
    if not result["parts"] and not any(i["kind"] == "missing_evidence" for i in pending):
        pending.append({"kind": "missing_evidence", "message": "没有取得可定位的部件候选。", "part_ids": [], "evidence_ids": []})
    orphans = [feature for feature in result["feature_candidates"] if feature["part_id"] is None]
    if orphans and not any(i["kind"] == "ownership" for i in pending):
        pending.append({"kind": "ownership", "message": "存在尚未定位到具体部件的特征。", "part_ids": [],
                        "evidence_ids": list(dict.fromkeys(ref for f in orphans for ref in f["evidence_ids"]))[:64]})
    uncertain = [p["id"] for p in result["parts"] if p["quantity"] is None or p["kind"] == "unknown"]
    if uncertain and not any(i["kind"] in ("identity", "unsupported") for i in pending):
        pending.append({"kind": "identity", "message": "部分部件的类别或数量待确认。", "part_ids": uncertain[:64], "evidence_ids": []})
    status = "needs_confirmation" if pending or provider_status in ("unavailable", "rejected") else "candidates"
    assembly = Assembly(id=f"{evidence['page']['id']}:assembly", name=evidence["document"]["name"])
    return {"schema_version": SCHEMA_VERSION, "page_id": evidence["page"]["id"],
            "assembly": assembly.model_dump(mode="json"),
            "source": {"requested_engine": requested, "used_engine": engine, "provider_status": provider_status},
            "status": status, "bill_of_materials": bom, **result}
