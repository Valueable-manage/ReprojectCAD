"""Orthographic HLR and planar sections of the verified S05 B-Rep."""
from __future__ import annotations

import io
import math
import zipfile

MAX_EDGES = 10000
DEFLECTION = .005
AXES = {
    "top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "front": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "right": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "left": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
    "bottom": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
}


class ProjectionLimit(ValueError):
    pass


def load_bodies(cq, folder, report):
    from .cad_runtime import FILES

    with zipfile.ZipFile(folder / FILES["cad_bodies"]) as archive:
        bodies = {body["body_id"]: cq.Shape.importBrep(io.BytesIO(archive.read(body["brep"])))
                  for body in report["bodies"]}
    if not bodies or len(bodies) != len(report["bodies"]):
        raise ProjectionLimit("CAD 实体清单不完整或存在重复 ID。")
    return bodies


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def project_point(point, datum, axes):
    offset = [x - origin for x, origin in zip(point, datum)]
    return [dot(offset, axis) for axis in axes[:2]]


def _records(cq, projected, body_id, kind, mapper):
    from OCP.BRepLib import BRepLib
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection

    if projected.IsNull():
        return []
    BRepLib.BuildCurves3d_s(projected, 1e-7)
    edges = cq.Shape.cast(projected).Edges()
    if len(edges) > MAX_EDGES:
        raise ProjectionLimit("该视图的 CAD 边数超过对照上限。")
    paths = []
    for edge in edges:
        curve = edge._geomAdaptor()
        curve_type = edge.geomType()
        if curve_type == "LINE":
            points = [edge.startPoint().toTuple(), edge.endPoint().toTuple()]
        else:
            sampled = GCPnts_QuasiUniformDeflection(curve, DEFLECTION, curve.FirstParameter(), curve.LastParameter())
            if not sampled.IsDone() or sampled.NbPoints() > 1200:
                raise ProjectionLimit("曲线无法在采样上限内投影。")
            points = [sampled.Value(i + 1).Coord() for i in range(sampled.NbPoints())]
        record = {"body_id": body_id, "visibility": kind, "kind": "line" if curve_type == "LINE" else "curve",
                  "points": [[round(x, 7) for x in mapper(p)] for p in points]}
        if len(set(map(tuple, record["points"]))) < 2:
            continue
        if curve_type == "CIRCLE":
            radius = edge.radius()
            if abs(edge.Length() - 2 * math.pi * radius) <= 1e-5:
                record.update(kind="circle", center=mapper(edge.arcCenter().toTuple()), radius=radius)
            else:
                record["kind"] = "arc"
        paths.append(record)
    return paths


def make_view(cq, bodies, view_id, datum, axes, section=None):
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt

    paths = []
    if section is None:
        from OCP.HLRAlgo import HLRAlgo_Projector
        from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

        builder = HLRBRep_Algo()
        for body in bodies.values():
            builder.Add(body.wrapped)
        builder.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(*datum), gp_Dir(*axes[2]), gp_Dir(*axes[0]))))
        builder.Update()
        builder.Hide()
        hlr = HLRBRep_HLRToShape(builder)
        classes = {"visible": (hlr.VCompound, hlr.OutLineVCompound, hlr.Rg1LineVCompound),
                   "hidden": (hlr.HCompound, hlr.OutLineHCompound, hlr.Rg1LineHCompound)}
        for body_id, body in bodies.items():
            for visibility, getters in classes.items():
                for get in getters:
                    paths.extend(_records(cq, get(body.wrapped), body_id, visibility, lambda p: p[:2]))
    else:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Section

        plane = gp_Pln(gp_Pnt(*section), gp_Dir(*axes[2]))
        for body_id, body in bodies.items():
            slicer = BRepAlgoAPI_Section(body.wrapped, plane, True)
            if not slicer.IsDone():
                raise ProjectionLimit("CAD 内核未完成指定剖切。")
            paths.extend(_records(cq, slicer.Shape(), body_id, "visible", lambda p: project_point(p, datum, axes)))
    if len(paths) > MAX_EDGES:
        raise ProjectionLimit("该视图的投影边数超过对照上限。")
    unique = {}
    for path in paths:
        points = tuple(map(tuple, path["points"]))
        orientation_free = min(points, points[::-1])
        key = (path["body_id"], path["visibility"], path["kind"], orientation_free)
        unique.setdefault(key, path)
    paths = [unique[key] for key in sorted(unique)]
    for i, path in enumerate(paths, 1):
        path["id"] = f"{view_id}:projection:{i}"
    return paths
