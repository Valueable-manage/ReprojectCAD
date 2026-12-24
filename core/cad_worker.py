"""Replay an S04 plan in OpenCASCADE and verify all S05 geometry outputs."""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile

from . import cad_runtime, mesh_export, modeling_plan, plan
from .cad_runtime import CadError, FILES

LENGTH_TOL = 1e-6
CONTACT_TOL = 1e-3
VOLUME_TOL = 1e-6
MESH_DEFLECTION = .025
MESH_ANGLE = .12
MAX_TRIANGLES = 500_000


def _offset(point, direction, amount):
    return [x + d * amount for x, d in zip(point, direction)]


def _primitive(cq, data):
    center = data["center"]
    xdir, ydir, zdir = plan.FRAMES[data["axis"]]
    kind = data["kind"]
    if kind == "box":
        start = [p - size / 2 for p, size in zip(center, data["size"])]
        return cq.Solid.makeBox(*data["size"], cq.Vector(start))
    if kind == "cylinder":
        base = _offset(center, zdir, -data["height"] / 2)
        return cq.Solid.makeCylinder(data["diameter"] / 2, data["height"], cq.Vector(base), cq.Vector(zdir))
    if kind == "extrude":
        points = [cq.Vector(_offset(_offset(center, xdir, u), ydir, v)) for u, v in data["profile"][:-1]]
        wire = cq.Wire.makePolygon(points, close=True)
        return cq.Solid.extrudeLinear(wire, [], cq.Vector(zdir) * data["height"])
    angle = math.radians(data["start"])
    radial = [math.cos(angle) * x + math.sin(angle) * y for x, y in zip(xdir, ydir)]
    if kind == "revolve":
        points = [cq.Vector(_offset(_offset(center, radial, r), zdir, z)) for r, z in data["profile"][:-1]]
        wire = cq.Wire.makePolygon(points, close=True)
        return cq.Solid.revolve(wire, [], data["angle"], cq.Vector(center), cq.Vector(_offset(center, zdir, 1)))
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    axis = gp_Ax2(gp_Pnt(*center), gp_Dir(*zdir), gp_Dir(*radial))
    torus = BRepPrimAPI_MakeTorus(axis, data["radius"], data["diameter"] / 2, math.radians(data["angle"]))
    return cq.Shape.cast(torus.Shape())


def _solid(shape):
    solids = shape.Solids()
    if len(solids) != 1 or not shape.isValid() or not all(shell.Closed() for shell in solids[0].Shells()):
        raise CadError("操作结果必须是一个有效、闭合的实体。", code="invalid_solid")
    result = solids[0]
    volume = result.Volume()
    if not math.isfinite(volume) or volume <= VOLUME_TOL:
        raise CadError("操作结果实体没有正体积。", code="invalid_volume")
    return result


def _size_limit(shape, share=1e-10):
    return max(VOLUME_TOL, shape.Volume() * share)


def _edge_finish(body, operation, data):
    ends = data["endpoints"]
    matches = []
    for line in body.Edges():
        if line.geomType() != "LINE":
            continue
        a, b = line.startPoint().toTuple(), line.endPoint().toTuple()
        if min(max(math.dist(a, p), math.dist(b, q)) for p, q in (ends, ends[::-1])) <= LENGTH_TOL:
            matches.append(line)
    if len(matches) != 1:
        raise CadError("无法通过两个端点唯一定位直边。", code="edge_not_found")
    if operation == "fillet":
        return body.fillet(data["size"], matches)
    return body.chamfer(data["size"], None, matches)


def _apply(cq, operation, data, previous, feature_kind):
    kind = operation.kind
    if kind == "create":
        return _solid(_primitive(cq, data))
    if kind in ("chamfer", "fillet"):
        result = _solid(_edge_finish(previous, kind, data))
    else:
        tool = _solid(_primitive(cq, data))
        if kind == "cut":
            if feature_kind == "hole":
                axis = "XYZ".index(data["axis"])
                low, high = _bounds(previous)
                tool_low, tool_high = _bounds(tool)
                if tool_low[axis] > low[axis] + LENGTH_TOL or tool_high[axis] < high[axis] - LENGTH_TOL:
                    raise CadError("通孔刀具体在 CAD 实体上留下了端面余料。", code="hole_not_through")
            removed = previous.intersect(tool).Volume()
            if removed <= _size_limit(previous):
                raise CadError("刀具体与目标实体没有有效体积交集。", code="no_cut")
            result = _solid(previous.cut(tool).clean())
            # where two round faces meet, the kernel itself is no more exact than this
            slack = _size_limit(previous, 1e-10 if feature_kind == "hole" else 1e-6)
            if abs(previous.Volume() - result.Volume() - removed) > slack or result.intersect(tool).Volume() > slack:
                raise CadError("实体切除量与刀具体的实际交集不一致。", code="cut_incomplete")
            if feature_kind == "hole":
                start, end = list(data["center"]), list(data["center"])
                start[axis], end[axis] = low[axis] - 1, high[axis] + 1
                bore = cq.Edge.makeLine(cq.Vector(start), cq.Vector(end))
                if sum(edge.Length() for edge in result.intersect(bore).Edges()) > LENGTH_TOL:
                    raise CadError("切除后仍有材料封住通孔轴线。", code="hole_not_through")
        elif kind == "union":
            result = _solid(previous.fuse(tool).clean())
            if result.Volume() - previous.Volume() <= _size_limit(previous):
                raise CadError("合并没有增加实体体积。", code="no_union")
            return result
        else:
            result = _solid(previous.intersect(tool).clean())
            if result.Volume() > min(previous.Volume(), tool.Volume()) + _size_limit(previous):
                raise CadError("求交结果超过操作数体积。", code="invalid_intersection")
            return result
    if previous.Volume() - result.Volume() <= _size_limit(previous):
        raise CadError("减材操作没有从目标实体去除材料。", code="no_change")
    return result


def _location(cq, frame):
    from OCP.gp import gp_Trsf

    center, axes = frame
    rows = [(*xyz, center[i]) for i, xyz in enumerate(zip(*axes))]
    transform = gp_Trsf()
    transform.SetValues(*(value for row in rows for value in row))
    return cq.Location(transform)


def _bounds(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    values = box.Get()
    return [list(values[:3]), list(values[3:])]


def _combine(bounds):
    return [[choose(box[i][j] for box in bounds) for j in range(3)] for i, choose in enumerate((min, max))]


def _verify_assembly(model, world, bounds, overlap=False):
    contacts = [c for c in model.constraints if c.kind in ("contact", "support", "bolted", "welded")]
    distinct = list(world)
    near_pairs = 0
    for i, name in enumerate(distinct):
        lo, hi = bounds[name]
        for other in distinct[i + 1:]:
            low, high = bounds[other]
            if not all(min(a, b) > max(c, d) for a, b, c, d in zip(hi, high, lo, low)):
                continue
            near_pairs += 1
            if overlap:
                continue                                    # built from basic shapes: a pipe may run into its vessel
            shared = world[name].intersect(world[other]).Volume()
            if not math.isfinite(shared) or shared > max(VOLUME_TOL, min(_size_limit(world[name], 1e-7), _size_limit(world[other], 1e-7))):
                raise CadError("两个独立实体发生了体积干涉。", code="interference",
                               context={"body_ids": [name, other], "overlap_mm3": shared if math.isfinite(shared) else None})
    verified = []
    for constraint in contacts:
        a, b = constraint.first.body_id, constraint.second.body_id
        gap = world[a].distance(world[b])
        if not math.isfinite(gap) or gap > CONTACT_TOL:
            raise CadError("已声明的装配接触存在间隙。", code="contact_gap",
                           context={"constraint_id": constraint.id, "body_ids": [a, b], "gap_mm": gap})
        verified.append({"constraint_id": constraint.id, "body_ids": [a, b], "kind": constraint.kind, "gap_mm": gap})
    return {"potential_overlap_pairs": near_pairs, "interference_pairs": [], "contacts": verified}


def _same_solid(expected, recovered):
    recovered = _solid(recovered)
    if (not math.isclose(recovered.Volume(), expected.Volume(), rel_tol=1e-8, abs_tol=1e-3) or
            not math.isclose(recovered.Area(), expected.Area(), rel_tol=1e-8, abs_tol=1e-3) or
            any(math.dist(a, b) > CONTACT_TOL for a, b in zip(_bounds(expected), _bounds(recovered)))):
        raise CadError("回读的实体属性与原 CAD 实体不一致。", code="geometry_mismatch")
    return recovered


def _export_step(cq, stage, assembly, named, expected_parts):
    step_path = stage / FILES["step"]
    # Keep the OCCT writer and reader on the same path, then verify the named hierarchy.
    assembly.export(str(step_path), exportType="STEP", mode="default", unit="MM", outputUnit="MM")
    loaded = cq.Assembly.importStep(str(step_path), unit="MM")
    parents = {node.name: node for node in loaded.children}
    if set(parents) != set(expected_parts):
        raise CadError("STEP 回读缺少零件名称或数量不符。", code="step_part_identity")
    for part_name, names in expected_parts.items():
        part = parents[part_name]
        children = {node.name: node for node in part.children}
        if set(children) != set(names):
            raise CadError("STEP 回读缺少实体名称或归属不符。", code="step_body_identity")
        for name, node in children.items():
            try:
                _same_solid(named[name], node.toCompound().moved(part.loc).moved(loaded.loc))
            except CadError as exc:
                raise CadError(f"{name} 的 STEP 回读几何不一致。", code="step_mismatch",
                               context={"step_part": part_name, "step_body": name}) from exc
    return {"parts": len(parents), "bodies": len(named), "status": "verified"}


def build(cq, raw, output, *, origin="drawing", overlap=False):
    try:
        model, frames, geometry = modeling_plan.resolve_for_execution(raw)
    except (ValueError, TypeError) as exc:
        report = modeling_plan.check(raw)
        raise CadError(report["issues"][0]["message"], code="precheck", context={"issues": report["issues"]}) from exc

    body_parts = {b.id: b.part_id for b in model.bodies}
    feature_kinds = {f.id: f.kind for f in model.features}
    local, history = {}, []
    for op in model.operations:
        before = local.get(op.body_id)
        body = {"operation_id": op.id, "feature_id": op.feature_id, "body_id": op.body_id,
                "part_id": body_parts[op.body_id], "kind": op.kind, "source_ids": op.source_ids}
        try:
            after = _apply(cq, op, geometry[op.id], before, feature_kinds[op.feature_id])
        except (RuntimeError, ValueError) as exc:
            raise CadError(f"{op.id}：{exc}", code=exc.code if isinstance(exc, CadError) else "boolean_failed",
                           context=body) from exc
        local[op.body_id] = after
        history.append({**body, "volume_before_mm3": before.Volume() if before else None,
                        "volume_after_mm3": after.Volume(), "local_geometry": geometry[op.id]})

    world = {id: shape.moved(_location(cq, frames[body_parts[id]])) for id, shape in local.items()}
    bounds = {id: _bounds(shape) for id, shape in world.items()}
    shift = [0, 0, 0]
    if origin == "bottom-center":
        low, high = _combine(list(bounds.values()))
        shift = [-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]]
        world = {id: shape.translate(cq.Vector(shift)) for id, shape in world.items()}
        bounds = {id: _bounds(shape) for id, shape in world.items()}
    assembly_check = _verify_assembly(model, world, bounds, overlap)

    assembly = cq.Assembly(name="ASSEMBLY")
    records, meshes, named, step_parts = [], [], {}, {}
    triangle_count = 0
    part_names = {p.id: f"PART_{i:04d}" for i, p in enumerate(model.parts, 1)}
    with tempfile.TemporaryDirectory(dir=output, prefix="verified-") as scratch:
        stage = Path(scratch)
        with zipfile.ZipFile(stage / FILES["cad_bodies"], "w", zipfile.ZIP_DEFLATED) as breps:
            for part in model.parts:
                part_name = part_names[part.id]
                group = cq.Assembly(name=part_name)
                step_parts[part_name] = []
                for body in (b for b in model.bodies if b.part_id == part.id):
                    id = body.id
                    shape = _solid(world[id])
                    name = f"BODY_{len(records) + 1:04d}"
                    group.add(shape, name=name)
                    step_parts[part_name].append(name)
                    named[name] = shape
                    volume, area = shape.Volume(), shape.Area()
                    points, faces = shape.tessellate(MESH_DEFLECTION, MESH_ANGLE)
                    try:
                        triangle_count += len(faces)
                        if triangle_count > MAX_TRIANGLES:
                            raise ValueError("CAD 预览网格超过三角形上限。")
                        vertices, triangles = mesh_export.weld_brep_mesh((p.toTuple() for p in points), faces)
                        mesh_volume = mesh_export.closed_mesh_volume(vertices, triangles)
                        if not math.isclose(volume, mesh_volume, rel_tol=.005, abs_tol=1e-3):
                            raise ValueError("CAD 网格的封闭体积与实体不一致。")
                    except ValueError as exc:
                        raise CadError(f"{id}：{exc}", code="mesh_invalid", context={"body_id": id}) from exc
                    brep_name = f"{name}.brep"
                    brep = io.BytesIO()
                    if not shape.exportBrep(brep):
                        raise CadError("不能写出独立 B-Rep 实体。", code="brep_write", context={"body_id": id})
                    _same_solid(shape, cq.Shape.importBrep(io.BytesIO(brep.getvalue())))
                    breps.writestr(brep_name, brep.getvalue())
                    meshes.append({"id": id, "part_id": body.part_id, "name": name,
                                   "vertices": vertices, "triangles": triangles})
                    records.append({"body_id": id, "part_id": body.part_id, "part_name": part.name,
                                    "step_part": part_name, "step_body": name, "brep": brep_name,
                                    "bounds_mm": bounds[id], "volume_mm3": volume, "area_mm2": area,
                                    "mesh_volume_mm3": mesh_volume, "triangles": len(triangles)})
                assembly.add(group)
        step = _export_step(cq, stage, assembly, named, step_parts)
        brep = io.BytesIO()
        if not assembly.toCompound().exportBrep(brep):
            raise CadError("不能写出装配 B-Rep。", code="brep_write")
        (stage / FILES["brep"]).write_bytes(brep.getvalue())
        mesh_export.write_brep_meshes(meshes, stage / FILES["obj"], stage / FILES["stl"])
        combined = _combine(list(bounds.values()))
        preview = {"unit": "mm", "world_frame": model.world_frame, "bounds_mm": combined, "bodies": meshes}
        (stage / FILES["cad_preview"]).write_text(json.dumps(preview, allow_nan=False, separators=(",", ":")),
                                                  encoding="utf-8")
        report = {"schema_version": "2.0", "status": "verified", "unit": "mm", "kernel": cad_runtime.availability(),
                  "assembly_id": model.assembly.id, "page_id": model.page_id, "origin": origin,
                  "output_translation_mm": shift, "bounds_mm": combined, "bodies": records, "operations": history,
                  "placements": [{"part_id": id, "axes": axes, "origin_mm": [x + d for x, d in zip(position, shift)]}
                                 for id, (position, axes) in frames.items()],
                  "assembly_check": assembly_check, "step_roundtrip": step, "mesh_triangles": triangle_count,
                  "mesh_deflection_mm": MESH_DEFLECTION, "mesh_angular_tolerance_rad": MESH_ANGLE}
        (stage / cad_runtime.REPORT).write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1),
                                               encoding="utf-8")
        cad_runtime.publish(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--origin", choices=("drawing", "bottom-center"), default="drawing")
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--overlap", action="store_true", help="bodies may run into each other")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("请选择一个空的 CAD 输出目录。")
    try:
        cq = cad_runtime.load()
        raw = json.loads(args.plan.read_text(encoding="utf-8"))
        progress = build(cq, raw, args.output, origin=args.origin, overlap=args.overlap)
        if args.evidence_dir is not None:
            from . import projection_validation

            projection_validation.run(cq, args.output, args.evidence_dir, raw, progress)
        print(f"{progress['status']}: {len(progress['bodies'])} bodies, {progress['mesh_triangles']} triangles")
    except (CadError, OSError, RuntimeError, ValueError) as exc:
        error = exc if isinstance(exc, CadError) else CadError(str(exc), code="kernel_failure")
        cad_runtime._failure(args.output, error)
        print(str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
