"""Make the solids of a rough plan fit together before the strict CAD build.

Parts that were measured one by one run into each other: a nozzle into its tank, a leg into the base. The strict
build accepts no two bodies in the same place, so here the smaller part is cut off where the larger one begins.
Whatever cannot be a solid is taken out by itself, with a note, instead of costing the whole model.
Runs in its own process, like the CAD worker: the kernel can crash on bad input.
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

LEFT = 0.12               # a part of which less than this sticks out is inside the other one


def settle(plan):
    from . import cad_runtime, plan as planlib
    from types import SimpleNamespace

    from . import mesh_export
    from .cad_worker import MESH_ANGLE, MESH_DEFLECTION, CadError, _apply, _primitive, _solid
    from .review_route import model
    cq = cad_runtime.load()
    geometry = {}
    for op in model(plan, "page", {"id": "a", "name": "a"})["operations"]:
        geometry[op["feature_id"].removesuffix(":solid")] = op["geometry"]
    rows = {p["id"]: copy.deepcopy(p) for p in plan["primitives"]}
    notes, outer, solid = [], {}, {}
    title = lambda key: f"「{rows[key].get('label') or key}」" if key in rows else key

    def drop(key, reason):
        notes.append(f"{title(key)}{reason}")
        for k in [key, *[k for k, p in rows.items() if p["negative"] and p["owner"] == key]]:
            rows.pop(k, None)

    for key in [k for k, p in rows.items() if not p["negative"]]:
        try:
            outer[key] = solid[key] = _solid(_primitive(cq, geometry[key]))
        except (CadError, RuntimeError, ValueError):
            drop(key, "无法生成实体，已移除")
    for key in [k for k, p in list(rows.items()) if p["negative"]]:
        owner = rows[key]["owner"]
        if owner not in solid:
            rows.pop(key, None)
            continue
        try:
            solid[owner] = _apply(cq, SimpleNamespace(kind="cut"), geometry[key], solid[owner], "opening")
        except (CadError, RuntimeError, ValueError):
            drop(key, "开孔失败，已移除该开孔")
    if plan.get("overlap"):
        # the parts stay whole where they run into each other; only what is no closed body cannot stay
        for key in list(solid):
            try:
                points, faces = solid[key].tessellate(MESH_DEFLECTION, MESH_ANGLE)
                volume = mesh_export.closed_mesh_volume(*mesh_export.weld_brep_mesh((p.toTuple() for p in points), faces))
                if not math.isclose(volume, solid[key].Volume(), rel_tol=.005, abs_tol=1e-3):
                    raise ValueError("mesh")
            except (CadError, RuntimeError, ValueError):
                drop(key, "无法生成封闭的实体，已移除")
        return {**plan, "primitives": list(rows.values())}, notes
    order = sorted(solid, key=lambda k: -outer[k].Volume())
    count = 0

    def cut(target, tool):
        """Take the outer shape of *tool* away from *target*; False when that leaves no single solid."""
        nonlocal count
        try:
            # the same operation with the same checks as in the strict build
            rest = _apply(cq, SimpleNamespace(kind="cut"), geometry[tool], solid[target], "opening")
            if rest.Volume() < LEFT * solid[target].Volume():
                return False
            points, faces = rest.tessellate(MESH_DEFLECTION, MESH_ANGLE)
            mesh_export.closed_mesh_volume(*mesh_export.weld_brep_mesh((p.toTuple() for p in points), faces))
            solid[target] = rest
        except (CadError, RuntimeError, ValueError):
            return False
        count += 1
        key = f"T{count}"
        rows[key] = {**copy.deepcopy(rows[tool]), "id": key, "name": f"{rows[target]['name']}-T{count}", "label": "贴合切口",
                     "negative": True, "owner": target, "source": f"让开{title(tool)}"}
        return True

    for n, small in enumerate(order):
        for big in order[:n]:
            if small not in rows or big not in rows:
                continue
            a, b = planlib.bounds(rows[small]), planlib.bounds(rows[big])
            if not all(min(p, q) - max(r, s) > 1e-4 for p, q, r, s in zip(a[1], b[1], a[0], b[0])):
                continue
            try:
                common = solid[small].intersect(solid[big]).Volume()
            except (RuntimeError, ValueError):
                common = 1.0
            if common <= 1e-6:
                continue
            if cut(small, big) or cut(big, small):
                continue
            drop(small, f"在{title(big)}内部或与其重合，未单独建模")
            solid.pop(small, None)
    return {**plan, "primitives": list(rows.values())}, notes


def run(plan, folder, timeout=240):
    """(plan whose solids do not overlap, notes); the plan comes back unchanged when the kernel cannot be used."""
    from .cad_runtime import ROOT
    with tempfile.TemporaryDirectory(dir=folder, prefix="settle-") as temporary:
        source, target = Path(temporary) / "in.json", Path(temporary) / "out.json"
        source.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        try:
            subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-m", "core.cad_settle", str(source), str(target)], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            data = json.loads(target.read_text(encoding="utf-8"))
            return data["plan"], data["notes"]
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            return plan, []


if __name__ == "__main__":
    result, said = settle(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    Path(sys.argv[2]).write_text(json.dumps({"plan": result, "notes": said}, ensure_ascii=False), encoding="utf-8")
