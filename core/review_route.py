"""A plan made by the AI as real solids, checked against the lines of the sheet.

``model`` turns the reviewed plan into the replayable S04 form, ``build`` runs the CAD kernel on it in
its own process, and ``verify`` (called there) writes the comparison. The result never counts as formally
accepted: an AI recognised the parts, so whatever the lines cannot prove is listed for the person.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from . import cad_runtime, modeling_plan, plan as planlib, plan_review

ROUTE = "reviewed"
AXES = {"X": 0, "Y": 1}


def model(plan, page, assembly):
    out = {"schema_version": "2.0", "page_id": page, "unit": "mm", "world_frame": "X-East/Y-North/Z-Up",
           "assembly": {"id": assembly["id"], "name": assembly.get("name") or plan.get("part_name") or "AI", "origin": [0.0, 0.0, 0.0],
                        "source_ids": [page]},
           "parts": [], "placements": [], "bodies": [], "features": [], "parameters": [], "constraints": [],
           "operations": [], "source_issues": []}
    last = {}

    def step(key, body, part, kind, operation, geometry):
        out["features"].append({"id": key, "part_id": part, "body_id": body, "kind": kind, "source_ids": [page]})
        out["operations"].append({"id": f"{key}:op", "kind": operation, "feature_id": key, "body_id": body,
                                  "depends_on": [last[body]] if body in last else [], "geometry": geometry, "source_ids": [page]})
        last[body] = f"{key}:op"

    for p in sorted(plan["primitives"], key=lambda p: p["negative"]):
        f = lambda key: float(p[key])
        geometry = {"center": [float(x) for x in p["pos"]], "axis": p["axis"]}
        if p["kind"] == "BOX":
            geometry.update(kind="box", axis="Z", size=[f("xlen"), f("ylen"), f("zlen")])
        elif p["kind"] == "CYLINDER":
            geometry.update(kind="cylinder", diameter=f("diameter"), height=f("height"))
        elif p["kind"] == "CONE":
            low, high, half = f("diameter") / 2, f("top") / 2, f("height") / 2
            ring = [[0.0, -half], [low, -half], [high, half], [0.0, half]]
            ring = [q for n, q in enumerate(ring) if q not in ring[:n]]                  # a tip is one point
            geometry.update(kind="revolve", profile=ring + ring[:1], angle=360.0, start=0.0)
        elif p["kind"] == "EXTRUSION":
            geometry.update(kind="extrude", profile=[[float(a), float(b)] for a, b in p["verts"] + p["verts"][:1]], height=f("height"))
        else:
            geometry.update(kind="sweep_pipe", radius=f("radius"), diameter=f("diameter"), angle=f("angle"), start=f("start"))
        if p["negative"]:
            step(p["id"], p["owner"], f"{p['owner']}:part", "opening", "cut", geometry)
            continue
        part, body = f"{p['id']}:part", p["id"]
        out["parts"].append({"id": part, "name": p.get("label") or body, "kind": "part", "source_ids": [page]})
        out["placements"].append({"id": f"{part}:place", "part_id": part, "origin": [0.0, 0.0, 0.0],
                                  "axes": modeling_plan.IDENTITY, "source_ids": [page]})
        out["bodies"].append({"id": body, "part_id": part, "source_ids": [page]})
        step(f"{body}:solid", body, part, "body", "create", geometry)
    out["precheck"] = modeling_plan.check(out)
    return out


def build(folder: Path, plan, evidence, assembly, views, k, settled, *, cancelled):
    """(CAD report, comparison report) with the files published into the job folder, or CadError."""
    page = evidence["page"]["id"]
    data = model(plan, page, assembly)
    if data["precheck"]["status"] != "ready":
        raise cad_runtime.CadError(data["precheck"]["issues"][0]["message"], code="precheck")
    keep = ("label", "role", "role_reason", "shapes", "contours", "dims")
    review = {"plan": plan, "k": k, "settled": settled, "views": [{key: v[key] for key in keep if key in v} for v in views]}
    with tempfile.TemporaryDirectory(dir=folder, prefix="reviewed-") as temporary:
        stage, out = Path(temporary) / "in", Path(temporary) / "out"
        stage.mkdir()
        out.mkdir()
        for name, content in ((modeling_plan.FILENAME, data), ("semantics.json", {}), ("dimensions.json", {}), ("constraints.json", {}),
                              ("drawing_evidence.json", {"route": ROUTE, "page": evidence["page"], "review": review})):
            (stage / name).write_text(json.dumps(content, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        try:
            cad = cad_runtime.run(stage / modeling_plan.FILENAME, out, origin="drawing", cancelled=cancelled, evidence_dir=stage,
                                  timeout=2 * cad_runtime.TIMEOUT, overlap=bool(plan.get("overlap")))
        except cad_runtime.CadError:
            if (out / cad_runtime.REPORT).is_file():
                shutil.copy2(out / cad_runtime.REPORT, folder / cad_runtime.REPORT)
            raise
        for path in out.iterdir():
            if path.is_file():
                path.replace(folder / path.name)
    from .projection_validation import FILES
    return cad, json.loads((folder / FILES["validation_report"]).read_text(encoding="utf-8"))


def verify(cq, folder, evidence, model, cad, dump, files_version):
    from . import projection_kernel as kernel

    review, page = evidence["review"], evidence["page"]["id"]
    plan, k, settled, views = review["plan"], review["k"], review["settled"], review["views"]
    passed, checks, out = [], [], []
    findings = plan_review.review(plan, views, k, passed)
    ids = {v["label"]: f"view:{n}" for n, v in enumerate(views, 1)}

    def emit(kind, status, message, view="", **more):
        checks.append({"id": f"S06:check:{len(checks) + 1}", "kind": kind, "view_id": ids.get(view), "status": status,
                       "severity": "critical", "message": message, "source_ids": [], "projection_ids": [], "part_ids": [],
                       "feature_ids": [], "suspected_stage": None if status == "pass" else "S02", **more})

    built = {b["body_id"]: b["bounds_mm"] for b in cad["bodies"]}
    cut = {p["owner"] for p in plan["primitives"] if p["negative"]}

    def differs(p):
        """A cut may take the outermost corner of a plate away; nothing may ever stick out of the plan."""
        (low, high), (a, b) = built[p["id"]], planlib.bounds(p)
        out = max(*(y - x for x, y in zip(low, a)), *(x - y for x, y in zip(high, b)))
        short = max(*(x - y for x, y in zip(low, a)), *(y - x for x, y in zip(high, b)))
        return out > 0.01 or short > (0.01 if p["id"] not in cut else 0.5 * max(y - x for x, y in zip(a, b)))

    wrong = [p["id"] for p in plan["primitives"] if not p["negative"] and
             (p["id"] not in built or p["kind"] != "TORUS" and differs(p))]
    emit("part_count", "fail" if wrong else "pass", f"{len(built)} 个 CAD 实体与建模方案一致" if not wrong else
         "CAD 实体与建模方案不一致：" + "、".join(wrong), part_ids=wrong)
    for row in passed:
        if row["message"]:
            emit(row["kind"], "pass", row["message"], row["view"])
    for f in findings:
        reason = settled.get(f["message"])
        emit(f["kind"], "not_run" if reason else "fail", f["message"] + (f"。{reason if reason.startswith('程序判断') else 'AI 认为：' + reason}，请人工确认" if reason else ""), f["view"])

    bodies = kernel.load_bodies(cq, folder, cad)
    owner = {b["body_id"]: b["part_id"] for b in cad["bodies"]}
    signs = {row["view"]: row["sign"] for row in passed if row["kind"] == "frame"}
    for view, i, j in plan_review.frames(views):
        axes = kernel.AXES["top" if (i, j) == (0, 1) else "front" if i == 0 else "right"]
        sign, name = signs.get(view["label"], 1), ids[view["label"]]
        # hull lines and notes far from the part would only shrink the picture
        (low, high), edge = planlib.plan_bounds({"primitives": [p for p in plan["primitives"] if not p["negative"]]}), 150
        near = lambda q: low[i] - edge <= q[0] <= high[i] + edge and low[j] - edge <= q[1] <= high[j] + edge
        source = []
        for n, (kind, points, note) in enumerate(plan_review.drawn(view)):
            row = {"id": f"{name}:line:{n}", "visibility": "hidden" if note == "虚线" else "visible", "kind": "line"}
            if kind == "circle":
                import math
                row["points"] = [[points[0] * sign + note / 2 * math.cos(a * math.pi / 18), points[1] + note / 2 * math.sin(a * math.pi / 18)]
                                 for a in range(37)]
            else:
                row["points"] = [[q[0] * sign, q[1]] for q in points]
            if all(near(q) for q in row["points"]):
                source.append(row)
        mine = [f for f in findings if f["view"] == view["label"]]
        try:
            actual = kernel.make_view(cq, bodies, name, [0, 0, 0], axes)
        except (kernel.ProjectionLimit, RuntimeError) as exc:
            emit("projection_unverified", "not_run", f"{view['label']}：{exc}", view["label"])
            actual = []
        for path in actual:
            path["part_id"] = owner[path["body_id"]]
        out.append({"id": name, "label": view["label"], "status": "failed" if any(f["message"] not in settled for f in mine) else
                    "not_verified" if mine else "passed",
                    "alignment": {"role": view["role"], "axes": [list(a) for a in axes], "model_datum_mm": [0, 0, 0], "source_to_mm": k,
                                  "section_plane_mm": None, "section_axis": None},
                    "contour_tolerance_mm": max(1.5, 0.12 * k), "source": source, "cad": actual, "hidden_comparison": "checked",
                    "difference_source_ids": [f"{name}:line:{f['drawn']}" for f in mine if f["drawn"] is not None],
                    "difference_projection_ids": []})
    if not out:
        emit("required_view", "not_run", "没有能和图线对照的视图。")
    count = {key: sum(c["status"] == s for c in checks) for key, s in (("passed", "pass"), ("failed", "fail"), ("not_run", "not_run"))}
    report = {"schema_version": files_version, "page_id": page, "assembly_id": model["assembly"]["id"], "route": ROUTE,
              "status": "failed" if count["failed"] else "not_verified" if count["not_run"] else "passed", "summary": count, "checks": checks,
              "views": [{key: v[key] for key in ("id", "label", "status")} for v in out]}
    dump(folder, {"validation_report": report, "projections": {"schema_version": files_version, "page_id": page, "unit": "mm", "views": out}})
    return report
