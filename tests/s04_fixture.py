"""Repeatable S04 drawing and replayable assembly fixtures for S05."""
import argparse
import json
from pathlib import Path

import ezdxf

from core import dimension_solver, modeling_plan


def write_plate(path, *, pitch=90):
    doc = ezdxf.new("R2010", units=ezdxf.units.MM)
    doc.layers.new("CENTER", dxfattribs={"linetype": "CENTER"})
    sheet = doc.modelspace()
    sheet.add_lwpolyline([(-80, -60), (80, -60), (80, 60), (-80, 60)], close=True)
    sheet.add_line((-78, 0), (78, 0), dxfattribs={"layer": "CENTER"})
    sheet.add_line((0, -58), (0, 58), dxfattribs={"layer": "CENTER"})
    for i, text in enumerate(("俯视图", "单件矩形板", "外形中心为原点", "所有孔为通孔",
                              "孔阵列关于两条中心线对称", "中心线交点为原点")):
        sheet.add_text(text, dxfattribs={"insert": (-70, 54 - i * 6), "height": 3})
    for x in (-pitch / 2, pitch / 2):
        sheet.add_circle((x, 0), 10)
        sheet.add_diameter_dim(center=(x, 0), radius=10, angle=135 if x < 0 else 45).render()
    sheet.add_linear_dim(base=(0, -18), p1=(-pitch / 2, 0), p2=(pitch / 2, 0)).render()
    sheet.add_linear_dim(base=(0, -67), p1=(-80, -35), p2=(80, -35)).render()
    sheet.add_linear_dim(base=(-87, 0), p1=(-30, -60), p2=(-30, 60), angle=90).render()
    doc.saveas(path)


def example(name, *, pitch=90, origin=(0, 0, 0)):
    evidence = ["fixture:declared_dimensions"]
    model = {"schema_version": "2.0", "page_id": f"{name}:page", "unit": "mm",
             "world_frame": "X-East/Y-North/Z-Up",
             "assembly": {"id": f"{name}:assembly", "name": name, "origin": list(origin), "source_ids": evidence},
             **{key: [] for key in ("parts", "placements", "bodies", "features", "parameters", "constraints",
                                    "operations", "source_issues")}}

    def add(group, id, **fields):
        model[group].append({"id": id, "source_ids": evidence, **fields})
        return id

    def body(id, pos, spec):
        add("parts", id, name=id, kind=spec["kind"])
        add("placements", f"{id}:pose", part_id=id, origin=pos, axes=modeling_plan.IDENTITY)
        entity = add("bodies", f"{id}:body", part_id=id)
        feature = add("features", f"{id}:blank", part_id=id, body_id=entity, kind="body")
        add("operations", f"{id}:create", body_id=entity, feature_id=feature, depends_on=[], kind="create",
            geometry={"center": [0, 0, 0], **spec})
        return entity

    def cut(id, part_id, owner, previous, spec):
        feature = add("features", id, part_id=part_id, body_id=owner, kind="hole")
        return add("operations", f"{id}:cut", feature_id=feature, body_id=owner, depends_on=[previous],
                   kind="cut", geometry={"kind": "cylinder", **spec})

    def relationship(id, kind, a, b, a_face=0, b_face=0):
        add("constraints", id, kind=kind,
            first={"body_id": a, "axis": "Z", "face": a_face},
            second={"body_id": b, "axis": "Z", "face": b_face})

    if name == "base":
        bottom = body("base", [0, 0, 5], {"kind": "box", "size": [160, 120, 10]})
        column = body("support", [0, 0, 30], {"kind": "box", "size": [40, 40, 40]})
        top = body("top", [0, 0, 55], {"kind": "box", "size": [160, 120, 10]})
        relationship("stand-connection", "support", bottom, column, 1, -1)
        relationship("top-weld", "welded", column, top, 1, -1)
        solve = dimension_solver.solve({id: {"unit": "mm"} for id in ("left:x", "right:x")},
                                      [{"id": "pitch", "terms": {"right:x": 1, "left:x": -1}, "op": "eq", "value": pitch},
                                       {"id": "symmetry", "terms": {"right:x": 1, "left:x": 1}, "op": "eq", "value": 0}])
        previous = "top:create"
        for row in solve["values"]:
            parameter = add("parameters", row["id"], value=row["value"], unit="mm")
            previous = cut(row["id"].split(":")[0], "top", top, previous,
                           {"center": [parameter, 0, 0], "diameter": 20, "height": 10})
    elif name == "flange":
        pipe = body("pipe", [0, 0, 60], {"kind": "cylinder", "diameter": 60, "height": 100})
        flange = body("flange", [0, 0, 5], {"kind": "cylinder", "diameter": 110, "height": 10})
        relationship("pipe-flange-axis", "coaxial", pipe, flange)
        relationship("pipe-flange-face", "contact", flange, pipe, 1, -1)
        cut("pipe-bore", "pipe", pipe, "pipe:create", {"center": [0, 0, 0], "diameter": 50, "height": 100})
        cut("flange-bore", "flange", flange, "flange:create", {"center": [0, 0, 0], "diameter": 50, "height": 10})
    else:
        raise ValueError(name)
    model["precheck"] = modeling_plan.check(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assembly", choices=("base", "flange"))
    parser.add_argument("--pitch", type=float, default=90)
    args = parser.parse_args()
    if args.assembly:
        args.output.write_text(json.dumps(example(args.assembly, pitch=args.pitch), indent=2), encoding="utf-8")
    else:
        write_plate(args.output, pitch=args.pitch)
