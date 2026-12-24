"""S07 evidence-based acceptance and delivery revision binding."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

from . import modeling_plan

REPORT = "acceptance_report.json"
HISTORY = "repair_history.json"
REQUIRED = (
    "drawing_evidence.json", "semantics.json", "dimensions.json", "constraints.json", "solution.json",
    "modeling_plan.json", "geometry_report.json", "model.brep", "cad_bodies.zip", "model.step",
    "cad_preview.json", "projections.json", "validation_report.json",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")
    temporary.replace(path)


def route(check):
    kind = check.get("kind", "")
    if kind in ("source_limit", "source_geometry_unverified", "hole_source"):
        stages, reason = ["S01", "S02"], "核对原图证据与部件或孔的识别。"
    elif kind in ("dimension_unverified", "center_distance", "edge_distance", "overall_extent",
                  "multiview_extent", "diameter", "radius", "thickness"):
        stages, reason = ["S03"], "先核对原图标注、归属和已求解参数。"
    elif kind in ("part_missing", "part_extra", "part_placement"):
        stages, reason = ["S04"], "核对部件实例与装配坐标。"
    elif kind in ("hole_missing", "opening_contour", "hole_count"):
        stages, reason = ["S02", "S04", "S05"], "核对原图特征、方案操作和实际切除。"
    elif kind in ("required_view", "view_unverified", "projection_unverified", "snapshot_mismatch",
                  "projection_error", "view_limit"):
        stages, reason = ["S06"], "核对视图覆盖、比例、基准与投影快照。"
    else:
        stages, reason = ["S04", "S05", "S06"], "对照原图差异与 CAD 实体，定位原因后再修正。"
    return {"check_id": check.get("id"), "kind": kind, "status": check.get("status"), "stages": stages,
            "reason": reason, "view_id": check.get("view_id"),
            "part_ids": check.get("part_ids", []), "feature_ids": check.get("feature_ids", []),
            "source_ids": check.get("source_ids", []), "projection_ids": check.get("projection_ids", [])}


def assess(folder, job_id, *, stop=None, attempt_count=0, diagnostic=None, tolerance=modeling_plan.TOL):
    checks = []

    def check(stage, status, message):
        checks.append({"stage": stage, "status": status, "severity": "critical", "message": message})

    def read_stage(name):
        try:
            data = read(folder / name)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    evidence, structure, dims, equations, solution, model, geo = map(read_stage, REQUIRED[:7])
    projection = read_stage("validation_report.json")
    views_json = read_stage("projections.json")
    try:
        page = evidence["page"]["id"] if evidence else None
        assembly = structure["assembly"]["id"] if structure else None
        check("S01", "pass" if evidence and evidence["page"]["geometry_status"] == "read" and
              not evidence["limitations"] else "not_run", "原图矢量证据与覆盖。")
        identified = structure and structure["status"] == "candidates" and structure["parts"] and not structure["unresolved"]
        check("S02", "pass" if identified else "not_run", "部件数量、特征及归属。")
        if not all((dims, equations, solution)):
            check("S03", "not_run", "未取得完整尺寸求解。")
        elif solution["status"] == "conflict" or any(x["status"] == "conflict" for x in solution["values"]):
            check("S03", "fail", "尺寸约束存在冲突。")
        elif (not any(b["status"] == "bound" for b in dims["bindings"]) or solution["issues"] or
              any(b["status"] == "unresolved" for b in dims["bindings"])):
            check("S03", "not_run", "存在未约束、未归属或缺少确认的工程标注。")
        else:
            check("S03", "pass", "已归属工程尺寸可供预检与 CAD 核对。")
        reviewed = bool(projection and projection.get("route") == "reviewed")
        if reviewed:
            check("S04", "not_run", "部件由 AI 识别，程序只核对了图线，装配关系待人工确认。")
        elif model and structure:
            tested = modeling_plan.check(model)
            source_parts = {p["id"] for p in structure["parts"]}
            source_features = {f["id"]: f["part_id"] for f in structure["feature_candidates"]}
            actual_features = {f["id"]: f["part_id"] for f in model["features"] if f["kind"] != "body"}
            same = source_parts == {p["id"] for p in model["parts"]} and source_features == actual_features
            check("S04", "fail" if tested["status"] == "invalid" else
                  ("pass" if same else "fail") if tested["status"] == "ready" else "not_run",
                  "独立复核建模方案与原图部件、特征、归属是否一致。")
        else:
            check("S04", "not_run", "还没有可复核的建模方案。")
        if reviewed:
            valid = geo and geo.get("status") == "verified" and geo["step_roundtrip"]["status"] == "verified"
            check("S05", "pass" if valid else "fail", "CAD 实体与 STEP 回读由 AI 方案生成。")
        elif geo and geo.get("status") == "verified" and model:
            planned = {b["id"]: b["part_id"] for b in model["bodies"]}
            built = {b["body_id"]: b["part_id"] for b in geo["bodies"]}
            planned_ops = {(op["id"], op["feature_id"], op["body_id"], op["kind"]) for op in model["operations"]}
            built_ops = {(op["operation_id"], op["feature_id"], op["body_id"], op["kind"]) for op in geo["operations"]}
            valid = planned == built and planned_ops == built_ops and geo["step_roundtrip"]["status"] == "verified"
            check("S05", "pass" if valid else "fail", "CAD 实体、操作与 STEP 回读由同一方案生成。")
        else:
            check("S05", "fail" if geo and geo.get("status") == "invalid" else "not_run", "CAD 实体核验。")
        present = set()
        compared = (projection or {}).get("checks", [])
        for view in (views_json or {}).get("views", []):
            if (view.get("status") == "passed" and view["alignment"]["section_plane_mm"] is None and
                    any(r["view_id"] == view["id"] and r["kind"] == "visible_paths" and r["status"] == "pass"
                        for r in compared)):
                role = view["alignment"]["role"]
                present.add("side" if role in ("left", "right") else role)
        covered = {"front", "top", "side"} <= present
        measured = {source_id for row in compared if row["status"] == "pass" and row.get("unit") == "mm"
                    and row.get("actual") is not None and row.get("tolerance") == modeling_plan.TOL
                    for source_id in row.get("source_ids", [])}
        bound = {row["id"] for row in (dims or {}).get("bindings", []) if row["status"] == "bound"}
        outside_tolerance = [r for r in compared if r["status"] == "pass" and r.get("unit") == "mm" and
                             r.get("tolerance") == modeling_plan.TOL and r.get("residual") is not None and
                             bound.intersection(r.get("source_ids", [])) and abs(r["residual"]) > tolerance]
        if outside_tolerance:
            check("S06", "fail", f"已绑定的尺寸超出本次设置的 {tolerance:g} mm 验收容差。")
        elif projection and (projection.get("status") == "failed" or any(r["status"] == "fail" for r in compared)):
            check("S06", "fail", "实体投影与原图存在差异。")
        elif reviewed:
            check("S06", "not_run", "图线核对没有发现差异，AI 的识别仍待人工确认。")
        elif (projection and projection.get("status") == "passed" and compared and
              all(r["status"] == "pass" for r in compared) and covered and bound <= measured and
              projection["summary"] == {"passed": len(compared), "failed": 0, "not_run": 0} and
              all(v.get("status") == "passed" for v in views_json["views"])):
            check("S06", "pass", "主、俯、侧视图及关键投影检查均通过。")
        else:
            check("S06", "not_run", "投影覆盖不足或存在未执行的关键检查。")
        evidence_chain = (dims, equations, solution, geo, projection)
        coherent = (page and assembly and model and views_json and all(
            data and data.get("page_id") == page and data.get("assembly_id") == assembly for data in evidence_chain)
            and model["page_id"] == page and model["assembly"]["id"] == assembly
            and structure["page_id"] == views_json["page_id"] == page)
        has_all = all((folder / name).is_file() for name in REQUIRED)
        check("revision", "pass" if coherent and has_all else "fail" if has_all else "not_run",
              "核对图纸页、装配身份和同轮产物完整性。")
    except (KeyError, TypeError, ValueError, IndexError):
        check("revision", "fail", "验收输入缺少必要字段或格式错误。")
    statuses = {c["status"] for c in checks}
    status = stop or ("failed" if "fail" in statuses else "not_verified" if "not_run" in statuses else "passed")
    if status == "not_verified" and solution and any(
            issue["kind"] in ("thickness_required", "unbound_dimensions") for issue in solution.get("issues", [])):
        status = "pending_input"
    if status == "not_verified" and {c["stage"] for c in checks if c["status"] == "not_run"} == {"confirm"}:
        status = "pending_input"
    return {"schema_version": "2.0", "job_id": job_id, "status": status, "dimension_tolerance_mm": tolerance,
            "checks": checks, "repair_rounds": attempt_count, "diagnostic": diagnostic,
            "routes": [route(row) for row in (projection or {}).get("checks", []) if row.get("status") != "pass"]}


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def proof(folder, extra=()):
    return {name: _digest(folder / name) for name in (*REQUIRED, *extra)}


def seal(folder, result, names, *, checked=None):
    """Bind acceptance to the actual saved plan, evidence, geometry and deliveries."""
    if result["status"] != "passed":
        raise ValueError("只有通过的验收记录能绑定正式产物。")
    filenames = sorted(set(REQUIRED) | set(names))
    evidence = {name: _digest(folder / name) for name in filenames}
    if checked is not None and any(evidence.get(name) != digest for name, digest in checked.items()):
        return {**result, "status": "stale", "diagnostic": "验收检查后，方案或实体产物发生变化，请重新核验。"}
    revision = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    return {**result, "revision": revision, "manifest": evidence}


def package(folder, name, names):
    target = folder / name
    pending = target.with_suffix(".writing")
    with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in dict.fromkeys(names):
            archive.write(folder / member, member)
    pending.replace(target)
    return {"name": name, "digest": _digest(target), "report_digest": _digest(folder / REPORT)}


def current(folder, record):
    if record.get("state") != "done" or (record.get("acceptance") or {}).get("status") != "passed":
        return False
    try:
        result = read(folder / REPORT)
        manifest = result["manifest"]
        revision = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        outputs = set(record["files"].values()) - {REPORT}
        package_info = record["acceptance"].get("package")
        if package_info is not None:
            archive = package_info["name"]
            if (archive != record["files"]["zip"] or Path(archive).name != archive or
                    package_info["digest"] != _digest(folder / archive) or
                    package_info["report_digest"] != _digest(folder / REPORT)):
                return False
            outputs.remove(archive)
        return (result["status"] == "passed" and record["id"] == result["job_id"] and
                revision == result["revision"] == record["acceptance"]["revision"] and
                set(REQUIRED).union(outputs) <= manifest.keys() and all(
                    Path(name).name == name and digest == _digest(folder / name) for name, digest in manifest.items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
