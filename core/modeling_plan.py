"""S04 replayable millimetre assembly and deterministic preflight."""
from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError
from shapely.geometry import Point as GeoPoint, Polygon

from . import plan as legacy
from .dimension_solver import ABS_TOLERANCE as TOL

FILENAME = "modeling_plan.json"
IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
Ref = Annotated[str, Field(min_length=1, max_length=640)]
Scalar = FiniteFloat | Ref
Axis = Literal["X", "Y", "Z"]
Vec = Annotated[list[Scalar], Field(min_length=3, max_length=3)]
UnitVector = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
Axes = Annotated[list[UnitVector], Field(min_length=3, max_length=3)]
Point = Annotated[list[Scalar], Field(min_length=2, max_length=2)]
Sources = Annotated[list[Ref], Field(min_length=1, max_length=1024)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Sourced(Record):
    id: Ref
    source_ids: Sources


class Assembly(Sourced):
    name: str
    origin: Vec


class Part(Sourced):
    name: str
    kind: str


class Placement(Sourced):
    part_id: Ref
    origin: Vec
    axes: Axes


class Body(Sourced):
    part_id: Ref


class Feature(Sourced):
    part_id: Ref
    body_id: Ref
    kind: Literal["body", "hole", "slot", "opening", "boolean", "edge_finish"]


class Datum(Record):
    body_id: Ref
    axis: Axis
    face: Literal[-1, 0, 1] = 0


class Constraint(Sourced):
    kind: Literal["contact", "support", "parallel", "perpendicular", "coaxial", "symmetric",
                  "equal_distance", "offset", "through", "bolted", "welded"]
    first: Datum
    second: Datum
    reference: Datum | None = None
    distance: Scalar | None = None


class Parameter(Sourced):
    value: FiniteFloat
    unit: Literal["mm", "deg"]


class Geometry(Record):
    kind: Literal["box", "cylinder", "extrude", "revolve", "sweep_pipe"]
    center: Vec
    axis: Axis = "Z"
    size: Vec | None = None
    diameter: Scalar | None = None
    height: Scalar | None = None
    profile: Annotated[list[Point], Field(max_length=4097)] | None = None
    radius: Scalar | None = None
    angle: Scalar | None = None
    start: Scalar | None = None


class EdgeFinish(Record):
    endpoints: Annotated[list[Vec], Field(min_length=2, max_length=2)]
    size: Scalar


class Operation(Sourced):
    kind: Literal["create", "cut", "union", "intersect", "chamfer", "fillet"]
    feature_id: Ref
    body_id: Ref
    depends_on: Annotated[list[Ref], Field(max_length=16)]
    geometry: Geometry | None = None
    edge_finish: EdgeFinish | None = None


class Issue(Record):
    code: str
    message: str
    refs: list[Ref] = Field(default_factory=list)
    invalid: bool = False


class ModelingPlan(Record):
    schema_version: Literal["2.0"]
    page_id: Ref
    unit: Literal["mm"]
    world_frame: Literal["X-East/Y-North/Z-Up"]
    assembly: Assembly
    parts: Annotated[list[Part], Field(max_length=1500)]
    placements: Annotated[list[Placement], Field(max_length=1500)]
    bodies: Annotated[list[Body], Field(max_length=1500)]
    features: Annotated[list[Feature], Field(max_length=4000)]
    parameters: Annotated[list[Parameter], Field(max_length=8192)]
    constraints: Annotated[list[Constraint], Field(max_length=720)]
    operations: Annotated[list[Operation], Field(max_length=4000)]
    source_issues: list[Issue]
    precheck: dict | None = None


class PlanError(ValueError):
    pass


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _vector(axes, local):
    return [_dot(axis, local) for axis in zip(*axes)]


def _point(frame, local):
    origin, axes = frame
    return [x + y for x, y in zip(origin, _vector(axes, local))]


def _resolve(value, parameters, unit="mm"):
    if isinstance(value, str):
        item = parameters.get(value)
        if item is None or item.unit != unit:
            raise PlanError(f"参数 {value} 缺失或单位应为 {unit}。")
        return item.value
    if value is None:
        raise PlanError("缺少必需的几何参数。")
    return value


def _numbers(values, parameters, unit="mm"):
    return [_resolve(value, parameters, unit) for value in values]


def _geometry(geometry, parameters):
    required = {
        "box": {"size"}, "cylinder": {"diameter", "height"}, "extrude": {"height", "profile"},
        "revolve": {"profile", "angle", "start"}, "sweep_pipe": {"diameter", "radius", "angle", "start"},
    }[geometry.kind]
    optional_fields = {"size", "diameter", "height", "profile", "radius", "angle", "start"}
    present = {key for key in optional_fields if getattr(geometry, key) is not None}
    if required != present:
        raise PlanError(f"{geometry.kind} 的参数必须为 {', '.join(sorted(required))}。")
    center = _numbers(geometry.center, parameters)
    g = {"kind": geometry.kind, "axis": geometry.axis, "center": center}
    for key in sorted(required - {"size", "profile"}):
        g[key] = _resolve(getattr(geometry, key), parameters, "deg" if key in ("angle", "start") else "mm")
    if "size" in required:
        g["size"] = _numbers(geometry.size, parameters)
    if "profile" in required:
        points = [_numbers(p, parameters) for p in geometry.profile]
        if len(points) < 4 or points[0] != points[-1] or len({tuple(p) for p in points[:-1]}) != len(points) - 1:
            raise PlanError("轮廓须显式闭合，并至少有三个不重复顶点。")
        poly = Polygon(points)
        if not poly.is_valid or poly.area <= TOL * TOL:
            raise PlanError("轮廓自交或面积不足。")
        if geometry.kind == "revolve" and min(p[0] for p in points) < 0:
            raise PlanError("旋转轮廓的径向坐标必须非负。")
        g["profile"] = points
    sizes = [g[key] for key in ("diameter", "height", "radius") if key in g] + g.get("size", [])
    if any(size <= TOL for size in sizes):
        raise PlanError("几何尺寸必须大于长度容差。")
    if "angle" in g and not 0 < g["angle"] <= 360:
        raise PlanError("旋转或扫掠角度必须大于 0 且不超过 360 度。")
    if "start" in g:
        g["start"] %= 360
    if geometry.kind == "sweep_pipe" and g["radius"] <= g["diameter"] / 2:
        raise PlanError("圆弧扫掠的弯曲半径必须大于截面半径。")
    return g


def _primitive(g):
    axis, center = g["axis"], g["center"]
    fields = {"axis": axis, "pos": center}
    if g["kind"] == "box":
        return dict(fields, kind="BOX", **dict(zip(("xlen", "ylen", "zlen"), g["size"])))
    if g["kind"] == "cylinder":
        return dict(fields, kind="CYLINDER", diameter=g["diameter"], height=g["height"])
    if g["kind"] == "extrude":
        return dict(fields, kind="EXTRUSION", verts=g["profile"][:-1], height=g["height"])
    if g["kind"] == "sweep_pipe":
        return dict(fields, kind="TORUS", **{key: g[key] for key in ("diameter", "radius", "angle", "start")})
    raise PlanError("旧 AM12 基元无法表达任意旋转轮廓。")


def _bounds(g):
    if g["kind"] != "revolve":
        return legacy.bounds(_primitive(g))
    radius = max(p[0] for p in g["profile"])
    low, high = min(p[1] for p in g["profile"]), max(p[1] for p in g["profile"])
    direction = legacy.FRAMES[g["axis"]][2]
    offsets = [sorted((low * d, high * d)) if d else [-radius, radius] for d in direction]
    return tuple([center + limits[i] for center, limits in zip(g["center"], offsets)] for i in (0, 1))


def _through_hole(host, cutter):
    if host["kind"] not in ("box", "cylinder", "extrude") or cutter["kind"] != "cylinder":
        raise PlanError("通孔需要受支持的宿主和圆柱刀具体。")
    axis = "XYZ".index(cutter["axis"])
    if host["kind"] != "box" and host["axis"] != cutter["axis"]:
        raise PlanError("通孔与宿主的厚度轴不一致。")
    hmin, hmax = legacy.bounds(_primitive(host))
    cmin, cmax = legacy.bounds(_primitive(cutter))
    if cmin[axis] > hmin[axis] + TOL or cmax[axis] < hmax[axis] - TOL:
        raise PlanError("通孔刀具体未覆盖目标实体的全厚。")
    radial = [i for i in range(3) if i != axis]
    if host["kind"] == "box":
        fits = all(hmin[i] + TOL < cmin[i] and cmax[i] < hmax[i] - TOL for i in radial)
    elif host["kind"] == "cylinder":
        separation = math.hypot(*(host["center"][i] - cutter["center"][i] for i in radial))
        fits = separation + cutter["diameter"] / 2 < host["diameter"] / 2 - TOL
    else:
        u, v, _ = legacy.FRAMES[host["axis"]]
        delta = _sub(cutter["center"], host["center"])
        point = GeoPoint(_dot(u, delta), _dot(v, delta))
        profile = Polygon(host["profile"])
        fits = profile.contains(point) and profile.boundary.distance(point) > cutter["diameter"] / 2 + TOL
    if not fits:
        raise PlanError("圆孔超出目标实体边缘或切不到所属实体。")


def _datum(ref, bodies, frames, solids):
    body = bodies.get(ref.body_id)
    if body is None or ref.body_id not in solids or body.part_id not in frames:
        raise PlanError("约束引用的实体或放置坐标缺失。")
    g = solids[ref.body_id]
    axis = "XYZ".index(ref.axis)
    center = list(g["center"])
    direction = list(IDENTITY[axis])
    if ref.face:
        if g["kind"] == "box":
            half = g["size"][axis] / 2
        elif g["kind"] == "cylinder" and ref.axis == g["axis"]:
            half = g["height"] / 2
        else:
            raise PlanError("该操作没有可核对的指定平面端面。")
        center[axis] += ref.face * half
        direction[axis] *= ref.face
    frame = frames[body.part_id]
    return _point(frame, center), _vector(frame[1], direction)


def _face_contact(first, second, holes):
    center_removed = False
    for ref, solid in (first, second):
        if not ref.face:
            return False
        axis = "XYZ".index(ref.axis)
        center = list(solid["center"])
        half = solid["size"][axis] / 2 if solid["kind"] == "box" else solid["height"] / 2
        center[axis] += ref.face * half
        for tool in holes.get(ref.body_id, ()):
            tool_axis = "XYZ".index(tool["axis"])
            offset = _sub(center, tool["center"])
            if (abs(offset[tool_axis]) <= tool["height"] / 2 + TOL and
                    math.hypot(*(d for i, d in enumerate(offset) if i != tool_axis)) <= tool["diameter"] / 2 + TOL):
                center_removed = True
    if not center_removed:
        return True
    rings = []
    for ref, solid in (first, second):
        tools = holes.get(ref.body_id, ())
        if solid["kind"] != "cylinder" or any(t["axis"] != ref.axis or
                any(abs(t["center"][i] - solid["center"][i]) > TOL for i in range(3) if i != "XYZ".index(ref.axis))
                for t in tools):
            return None
        rings.append((max((t["diameter"] / 2 for t in tools), default=0), solid["diameter"] / 2))
    return min(high for _, high in rings) - max(low for low, _ in rings) > TOL


def _relation(c, bodies, frames, solids, holes, parameters):
    a, da = _datum(c.first, bodies, frames, solids)
    b, db = _datum(c.second, bodies, frames, solids)
    delta = _sub(b, a)
    parallel = math.hypot(*_cross(da, db)) <= 1e-8
    facing = parallel and _dot(da, db) < 0
    if c.kind in ("contact", "support", "bolted", "welded"):
        if not facing or math.hypot(*delta) > TOL:
            return False
        return _face_contact((c.first, solids[c.first.body_id]), (c.second, solids[c.second.body_id]), holes)
    if c.kind == "parallel":
        return parallel
    if c.kind == "perpendicular":
        return abs(_dot(da, db)) <= 1e-8
    if c.kind == "coaxial":
        actual_axes = all(solids[ref.body_id]["kind"] in ("cylinder", "revolve") and
                          solids[ref.body_id]["axis"] == ref.axis for ref in (c.first, c.second))
        return actual_axes and parallel and math.hypot(*_cross(delta, da)) <= TOL
    if c.kind == "through":
        host = solids[c.first.body_id]
        cutter = solids[c.second.body_id]
        if c.first.face or c.second.face or cutter["kind"] != "cylinder" or c.second.axis != cutter["axis"]:
            return False
        host_axes = frames[bodies[c.first.body_id].part_id][1]
        transformed = dict(cutter, axis=c.first.axis,
                           center=[x + _dot(base, delta) for x, base in zip(host["center"], host_axes)])
        if not parallel:
            return False
        _through_hole(host, transformed)
        return True
    if c.kind == "offset":
        return parallel and abs(_dot(delta, da) - _resolve(c.distance, parameters)) <= TOL
    if c.reference is None:
        raise PlanError("对称或等距约束缺少参考基准。")
    r, dr = _datum(c.reference, bodies, frames, solids)
    if c.kind == "equal_distance":
        return abs(math.dist(a, r) - math.dist(b, r)) <= TOL
    projected = _dot(_sub(a, r), dr)
    reflected = [x - 2 * projected * d for x, d in zip(a, dr)]
    return math.dist(reflected, b) <= TOL


def _evaluate(model):
    issues = [issue.model_dump() for issue in model.source_issues]
    checked = []

    def error(code, message, *refs):
        issues.append(Issue(code=code, message=message, refs=list(refs), invalid=True).model_dump())

    groups = (model.parts, model.placements, model.bodies, model.features, model.parameters,
              model.constraints, model.operations)
    ids = [model.assembly.id, *(r.id for group in groups for r in group)]
    if len(ids) != len(set(ids)):
        error("duplicate_id", "计划中存在重复 ID。")
    parts = {p.id: p for p in model.parts}
    bodies = {b.id: b for b in model.bodies}
    features = {f.id: f for f in model.features}
    parameters = {p.id: p for p in model.parameters}
    frames = {}
    origin = _numbers(model.assembly.origin, parameters)
    if not model.parts and not issues:
        error("no_parts", "没有可建模的部件。")
    for p in model.placements:
        try:
            if p.part_id not in parts or p.part_id in frames:
                raise PlanError("部件放置重复或引用无效。")
            axes = p.axes
            if (any(abs(_dot(a, a) - 1) > 1e-8 for a in axes) or
                    math.dist(_cross(axes[0], axes[1]), axes[2]) > 1e-8):
                raise PlanError("部件坐标系必须为右手正交单位坐标系。")
            frames[p.part_id] = ([x + y for x, y in zip(origin, _numbers(p.origin, parameters))], axes)
        except PlanError as exc:
            error("placement", str(exc), p.id)
    for p in model.parts:
        if p.id not in frames or not any(b.part_id == p.id for b in model.bodies):
            if not any(p.id in issue["refs"] and not issue["invalid"] for issue in issues):
                error("incomplete_part", "部件缺少实体或唯一放置。", p.id)
    for body in model.bodies:
        if body.part_id not in parts:
            error("owner", "实体引用不存在的零件。", body.id)
    for feature in model.features:
        body = bodies.get(feature.body_id)
        if body is None or body.part_id != feature.part_id:
            error("owner", "特征目标实体与所属零件不一致。", feature.id)
    solids, last, geometries, envelopes, holes = {}, {}, {}, {}, {}
    used, modified, unfinished = set(), set(), set()
    feature_kinds = {"create": {"body"}, "cut": {"hole", "slot", "opening", "boolean"},
                     "union": {"boolean"}, "intersect": {"boolean"},
                     "chamfer": {"edge_finish"}, "fillet": {"edge_finish"}}
    for op in model.operations:
        try:
            body, feature = bodies.get(op.body_id), features.get(op.feature_id)
            if body is None or feature is None or feature.body_id != body.id or feature.part_id != body.part_id:
                raise PlanError("操作与特征的目标实体不一致。")
            if feature.kind not in feature_kinds[op.kind]:
                raise PlanError("特征类型与建模操作不匹配。")
            previous = last.get(body.id)
            if op.kind == "create":
                if previous is not None or op.depends_on or feature.kind != "body":
                    raise PlanError("创建操作必须是目标实体的第一步并且无依赖。")
            elif previous is None or op.depends_on != [previous] or feature.kind == "body":
                raise PlanError("操作须依赖同一实体的上一步，且不得前向引用或跨零件。")
            if feature.id in used:
                raise PlanError("同一特征重复执行。")
            if op.kind in ("chamfer", "fillet"):
                if op.geometry is not None:
                    raise PlanError("边缘处理只接受边定位及尺寸。")
                if op.edge_finish is None:
                    issues.append(Issue(code="unsupported_edge_finish", message="尚无可核对的 CAD 边引用。",
                                        refs=[op.id]).model_dump())
                    unfinished.add(body.id)
                    continue
                endpoints = [_numbers(point, parameters) for point in op.edge_finish.endpoints]
                size = _resolve(op.edge_finish.size, parameters)
                if math.dist(*endpoints) <= TOL or size <= TOL:
                    raise PlanError("边缘处理需要非零的边和正的处理尺寸。")
                geometries[op.id] = {"endpoints": endpoints, "size": size}
                last[body.id] = op.id
                used.add(feature.id)
                modified.add(body.id)
                continue
            if op.geometry is None or op.edge_finish is not None:
                raise PlanError("操作缺少几何参数。")
            g = _geometry(op.geometry, parameters)
            if op.kind == "create":
                solids[body.id] = g
                envelopes[body.id] = _bounds(g)
            elif feature.kind == "hole":
                if body.id in modified or body.id in unfinished:
                    raise PlanError("实体经合并或求交后，通孔宿主边界需由 CAD 内核核对。")
                _through_hole(solids[body.id], g)
                same_axis = [hole for hole in holes.get(body.id, ()) if hole["axis"] == g["axis"]]
                i = "XYZ".index(g["axis"])
                if any(math.hypot(*(_sub(hole["center"], g["center"])[j] for j in range(3) if i != j))
                       <= (hole["diameter"] + g["diameter"]) / 2 + TOL for hole in same_axis):
                    raise PlanError("同一实体的两个独立通孔重叠或相切。")
                holes.setdefault(body.id, []).append(g)
            else:
                lo, hi = envelopes[body.id]
                tool_lo, tool_hi = _bounds(g)
                overlap = ([max(a, b) for a, b in zip(lo, tool_lo)], [min(a, b) for a, b in zip(hi, tool_hi)])
                if any(upper - lower <= TOL for lower, upper in zip(*overlap)):
                    raise PlanError("布尔操作与目标实体没有可确认的包围盒重叠。")
                if op.kind == "union":
                    envelopes[body.id] = ([min(a, b) for a, b in zip(lo, tool_lo)],
                                          [max(a, b) for a, b in zip(hi, tool_hi)])
                elif op.kind == "intersect":
                    envelopes[body.id] = overlap
                modified.add(body.id)
            geometries[op.id] = g
            last[body.id] = op.id
            used.add(feature.id)
        except PlanError as exc:
            error("operation", str(exc), op.id, op.body_id)
    for body in model.bodies:
        if body.id not in solids:
            error("missing_body_operation", "实体缺少有效的创建操作。", body.id)
    for f in model.features:
        if f.id not in used and not any(op.feature_id == f.id for op in model.operations):
            error("missing_feature_operation", "特征缺少操作。", f.id)
    for c in model.constraints:
        try:
            if {c.first.body_id, c.second.body_id}.intersection(modified | unfinished):
                issues.append(Issue(code="datum_after_boolean", message="修改后的装配基准需由 CAD 内核复核。",
                                    refs=[c.id]).model_dump())
                continue
            result = False if c.first.body_id == c.second.body_id else _relation(c, bodies, frames, solids, holes, parameters)
            if result is None:
                issues.append(Issue(code="contact_after_cut", message="已切除接触基准点，剩余接触面需由 CAD 内核核对。",
                                    refs=[c.id]).model_dump())
                continue
            if not result:
                raise PlanError(f"装配约束 {c.kind} 不满足。")
            checked.append(c.id)
        except PlanError as exc:
            error("constraint", str(exc), c.id)
    status = "invalid" if any(issue["invalid"] for issue in issues) else "needs_confirmation" if issues else "ready"
    return {"status": status, "issues": issues, "checked_constraints": checked}, frames, geometries


def check(raw):
    """Validate the current content every time. Saved precheck is an evidence snapshot."""
    try:
        model = ModelingPlan.model_validate(raw)
        return _evaluate(model)[0]
    except ValidationError as exc:
        first = exc.errors(include_input=False)[0]
        path = ".".join(map(str, first["loc"]))
        message = f"建模计划格式错误 {path}，{first['msg']}。"
    except (PlanError, OverflowError) as exc:
        message = str(exc)
    return {"status": "invalid", "issues": [Issue(code="schema", message=message, invalid=True).model_dump()],
            "checked_constraints": []}


def resolve_for_execution(raw):
    """Return the checked hierarchy, world frames and resolved local operation geometry."""
    model = ModelingPlan.model_validate(raw)
    result, frames, geometries = _evaluate(model)
    if result["status"] != "ready":
        raise PlanError("需要通过建模前校验才能执行几何操作。")
    return model, frames, geometries


def to_legacy(raw, *, origin="drawing", translation=None):
    """Project a checked plan onto losslessly representable legacy PML primitives."""
    model, frames, geometries = resolve_for_execution(raw)
    by_body = {b.id: b for b in model.bodies}
    part_names = {p.id: p.name for p in model.parts}
    output = []
    for op in model.operations:
        if op.kind not in ("create", "cut"):
            raise PlanError(f"旧 AM12 基元无法表达 {op.kind}。")
        body = by_body[op.body_id]
        frame = frames[body.part_id]
        if frame[1] != IDENTITY:
            raise PlanError("旧 AM12 基元无法无损表达此零件旋转。")
        g = geometries[op.id]
        if op.kind == "cut" and g["kind"] == "sweep_pipe":
            raise PlanError("旧 AM12 兼容路径没有可核对的弯曲刀具体方向。")
        primitive = _primitive(g)
        primitive.update(pos=_point(frame, g["center"]), id=body.id if op.kind == "create" else op.feature_id,
                         owner=body.id if op.kind == "cut" else "", negative=op.kind == "cut",
                         label=part_names[body.part_id], source="S04")
        precise = [*primitive["pos"], *[primitive[key] for key in
                   ("xlen", "ylen", "zlen", "diameter", "height", "radius", "angle", "start") if key in primitive],
                   *[value for point in primitive.get("verts", []) for value in point]]
        if any(abs(value - round(value, 3)) > 1e-8 for value in precise):
            raise PlanError("旧 AM12 基元只能保留三位小数。")
        output.append(primitive)
    if translation is None and origin == "bottom-center":
        lo, hi = legacy.plan_bounds({"primitives": output})
        translation = [-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]]
    if translation is not None:
        for primitive in output:
            position = [coordinate + shift for coordinate, shift in zip(primitive["pos"], translation)]
            if any(abs(value - round(value, 3)) > 1e-8 for value in position):
                raise PlanError("旧 AM12 基元不能无损表示底面中心平移。")
            primitive["pos"] = position
    if len({p["id"] for p in output}) != len(output):
        raise PlanError("转换后基元 ID 冲突。")
    return legacy.normalize({"part_name": model.assembly.name, "equipment_name": model.assembly.name,
                             "primitives": output})
