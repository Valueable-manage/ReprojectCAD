"""Generate and replay an independently dimensioned three-view S06 acceptance sheet."""
import argparse
import json
from pathlib import Path

import ezdxf

from core import cad_runtime, cad_worker, dimensions, drawing_evidence, projection_validation
from core.dxf_reader import read_drawing
from tests.s05_fixture import SOURCE, operation, single


def write_sheet(path, *, stiffener=False, declared=False, missing_thickness=False):
    doc = ezdxf.new("R2010", units=ezdxf.units.MM)
    doc.layers.new("CENTER", dxfattribs={"linetype": "CENTER"})
    doc.layers.new("HIDDEN", dxfattribs={"linetype": "HIDDEN"})
    msp = doc.modelspace()
    origins = {"top": (0, 0), "front": (0, 1100), "right": (1800, 1100)}

    def coords(view, xy):
        return tuple(x + origin for x, origin in zip(xy, origins[view]))

    def line(view, a, b, layer):
        msp.add_line(coords(view, a), coords(view, b), dxfattribs={"layer": layer})

    def box(view, x0, y0, x1, y1):
        msp.add_lwpolyline([coords(view, p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], close=True)

    def text(view, at, label):
        msp.add_text(label, dxfattribs={"insert": coords(view, at), "height": 4})

    def dim(view, a, b, base, angle=0):
        msp.add_linear_dim(p1=coords(view, a), p2=coords(view, b), base=coords(view, base), angle=angle).render()

    for view, label, width, height in (("top", "俯视图", 1200, 700), ("front", "主视图", 1200, 20),
                                       ("right", "右视图", 700, 20)):
        u, v = width / 2, height / 2
        box(view, -u, -v, u, v)
        line(view, (-u + 2, 0), (u - 2, 0), "CENTER")
        line(view, (0, -v + 2), (0, v - 2), "CENTER")
        notes = [label, "中心线交点为原点", "按原尺寸绘制"]
        if declared:
            notes.append("外形中心为原点")
        if declared and view == "top":
            notes += ["单件矩形板", "所有孔为通孔", "孔阵列关于两条中心线对称"]
        for i, note in enumerate(notes):
            text(view, (-u + 10 + 160 * i, -4), note)
    hole_y = 0 if declared else 40
    for x in (-450, 450):
        msp.add_circle((x, hole_y), 20)
        msp.add_diameter_dim(center=(x, hole_y), radius=20, angle=45).render()
        for xx in (x - 20, x + 20):
            line("front", (xx, -10), (xx, 10), "HIDDEN")
    for y in (hole_y - 20, hole_y + 20):
        line("right", (y, -10), (y, 10), "HIDDEN")
    dim("top", (-450, hole_y), (450, hole_y), (0, -48))
    dim("top", (-600, -100), (600, -100), (0, -380))
    dim("top", (-100, -350), (-100, 350), (-630, 0), 90)
    if not missing_thickness:
        dim("front", (-50, -10), (-50, 10), (-630, 0), 90)
    dim("front", (-600, 0), (600, 0), (0, -48))
    if stiffener:
        box("top", 80, -170, 240, -130)
        box("front", 80, 10, 240, 50)
        box("right", -170, 10, -130, 50)
    doc.saveas(path)


def source(folder, *, stiffener=False):
    path = folder / "three-views.dxf"
    write_sheet(path, stiffener=stiffener)
    raw = read_drawing(path)
    evidence = drawing_evidence.build({"file_id": "three", "name": path.name}, raw, path, folder)
    top = next(v for v in evidence["views"] if v["role"] == "top")
    circles = sorted((r for r in evidence["geometry"] if r["id"] in top["entity_ids"] and
                      r["line_kind"] == "visible" and r["entity"]["t"] == "C"), key=lambda r: r["entity"]["c"][0])
    plate_refs, stiff_refs = [], []
    for v in evidence["views"]:
        def width(c):
            return max(p[0] for p in c["points"]) - min(p[0] for p in c["points"])
        # Pick the authored closed plate/stiffener rectangles by their DXF extents.
        for row in evidence["geometry"]:
            e = row["entity"]
            if row["id"] not in v["entity_ids"] or e["t"] != "P" or row["line_kind"] != "visible":
                continue
            target = plate_refs if width({"points": e["pts"]}) >= 700 else stiff_refs
            target.append(row["id"])
    vid = [v["id"] for v in evidence["views"] if v["role"] in ("top", "front", "side", "side_left")]
    parts = [{"id": "part", "name": "板", "kind": "plate", "view_ids": vid, "evidence_ids": plate_refs}]
    if stiffener:
        parts.append({"id": "stiffener", "name": "加强筋", "kind": "stiffener", "view_ids": vid,
                      "evidence_ids": stiff_refs})
    structure = {"schema_version": "2.0", "page_id": "three", "assembly": {"id": "assembly", "name": "三视图"},
                 "parts": parts, "feature_candidates": [
                     {"id": name, "kind": "hole", "part_id": "part", "view_ids": [top["id"]], "evidence_ids": [row["id"]]}
                     for name, row in zip(("left-hole", "right-hole"), circles)]}
    return evidence, structure, dimensions.build(evidence, structure)


def model(case="correct"):
    raw = single("three views", {"kind": "box", "center": [0, 0, 0], "size": [1200, 700, 20]})
    raw["page_id"] = "three"
    pitch = 800 if case == "pitch" else 900
    for name, x in (("left-hole", -pitch / 2), ("right-hole", pitch / 2)):
        if case == "missing-hole" and name == "right-hole":
            continue
        operation(raw, name, "hole", "cut", geometry={"kind": "cylinder", "center": [x, 40, 0], "height": 20,
                                                      "diameter": 44 if case == "diameter" else 40})
    if case == "rotate":
        raw["placements"][0]["axes"] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    if case in ("extra-part", "stiffener-correct", "moved-stiffener"):
        identity = "added" if case == "extra-part" else "stiffener"
        x = 205 if case == "moved-stiffener" else 160
        child = single(identity, {"kind": "box", "center": [x, -150, 30], "size": [160, 40, 40]})
        keys = {"part": identity, "pose": identity + ":pose", "body": identity + ":body",
                "blank": identity + ":blank", "create": identity + ":create"}
        for group in ("parts", "placements", "bodies", "features", "operations"):
            for row in child[group]:
                raw[group].append({k: keys[v] if k in ("id", "part_id", "body_id", "feature_id") else v
                                   for k, v in row.items()})
    return raw


def replay(folder, case="correct"):
    evidence, structure, artifacts = source(folder, stiffener=case in ("stiffener-correct", "moved-stiffener", "missing-stiffener"))
    raw = model(case)
    cq = cad_runtime.load()
    cad = cad_worker.build(cq, raw, folder)
    report = projection_validation.verify(cq, folder, evidence, structure, artifacts["dimensions"], artifacts["constraints"], raw, cad)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=("correct", "pitch", "missing-hole", "diameter", "rotate", "extra-part",
                                           "stiffener-correct", "moved-stiffener", "missing-stiffener"), default="correct")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("请选择一个空的验收目录。")
    report = replay(args.output, args.case)
    print(json.dumps({"status": report["status"], **report["summary"]}, ensure_ascii=False))
