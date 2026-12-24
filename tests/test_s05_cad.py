import io
import json
import math
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from core import cad_runtime, cad_worker, mesh_export, modeling_plan
from tests.s04_fixture import example
from tests.s05_fixture import operation, plate, single


def z_hits(vertices, triangles, x, y):
    hits = set()
    for ia, ib, ic in triangles:
        a, b, c = (vertices[i] for i in (ia, ib, ic))
        ux, uy = b[0] - a[0], b[1] - a[1]
        vx, vy = c[0] - a[0], c[1] - a[1]
        det = ux * vy - uy * vx
        if abs(det) < 1e-9:
            continue
        s = ((x - a[0]) * vy - (y - a[1]) * vx) / det
        t = (ux * (y - a[1]) - uy * (x - a[0])) / det
        if min(s, t, 1 - s - t) >= -1e-9:
            hits.add(round(a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]), 6))
    return hits


class CadEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cq = cad_runtime.load()

    def output(self):
        folder = tempfile.TemporaryDirectory(prefix="2dto3d-s05-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_roundtrip_plate_volume_and_real_hole_in_step_brep_obj_stl_and_preview(self):
        output = self.output()
        result = cad_worker.build(self.cq, plate(), output)
        target = 100000 - 1000 * math.pi
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["operations"][-1]["feature_id"], "hole")
        self.assertAlmostEqual(result["bodies"][0]["volume_mm3"], target, places=6)
        self.assertEqual(result["bounds_mm"], [[-50, -50, -5], [50, 50, 5]])
        step = self.cq.importers.importStep(str(output / "model.step")).val().Solids()[0]
        brep = self.cq.Shape.importBrep(str(output / "model.brep")).Solids()[0]
        with zipfile.ZipFile(output / "cad_bodies.zip") as archive:
            body = self.cq.Shape.importBrep(io.BytesIO(archive.read("BODY_0001.brep")))
        for shape in (step, brep, body):
            self.assertTrue(shape.isValid())
            self.assertTrue(shape.Shells()[0].Closed())
            self.assertAlmostEqual(shape.Volume(), target, places=5)
            self.assertFalse(shape.isInside(self.cq.Vector(0, 0, 0)))
            self.assertTrue(shape.isInside(self.cq.Vector(25, 0, 0)))
            rims = [e for e in shape.Edges() if e.geomType() == "CIRCLE"]
            self.assertEqual({round(e.arcCenter().z) for e in rims}, {-5, 5})
            self.assertEqual({round(e.radius()) for e in rims}, {10})
        preview = json.loads((output / "cad_preview.json").read_text(encoding="utf-8"))["bodies"][0]
        obj = (output / "model.obj").read_text(encoding="ascii").splitlines()
        stl = (output / "model.stl").read_text(encoding="ascii").splitlines()
        vertices_obj = [tuple(map(float, line.split()[1:])) for line in obj if line.startswith("v ")]
        faces_obj = [tuple(int(i) - 1 for i in line.split()[1:]) for line in obj if line.startswith("f ")]
        stl_points = [tuple(map(float, line.split()[1:])) for line in stl if line.lstrip().startswith("vertex ")]
        vertices_stl, faces_stl = mesh_export.weld_brep_mesh(stl_points,
                                                            ((i, i + 1, i + 2) for i in range(0, len(stl_points), 3)))
        self.assertEqual(stl_points, [vertices_obj[i] for face in faces_obj for i in face])
        self.assertEqual(vertices_obj, [tuple(p) for p in preview["vertices"]])
        self.assertEqual(faces_obj, [tuple(f) for f in preview["triangles"]])
        for vert, tri in ((vertices_obj, faces_obj), (vertices_stl, faces_stl), (preview["vertices"], preview["triangles"])):
            self.assertFalse(z_hits(vert, tri, 0, 0))
            self.assertEqual(z_hits(vert, tri, 25, 0), {-5, 5})
            self.assertLess(abs(mesh_export.closed_mesh_volume(vert, tri) - target) / target, .005)

    def test_named_base_and_flange_pipe_preserve_contacts_without_merging(self):
        for name, parts, contacts in (("base", 3, 2), ("flange", 2, 1)):
            with self.subTest(name=name):
                folder = self.output()
                report = cad_worker.build(self.cq, example(name, origin=(30, 40, 50)), folder)
                self.assertEqual(report["step_roundtrip"], {"parts": parts, "bodies": parts, "status": "verified"})
                self.assertEqual(len(report["assembly_check"]["contacts"]), contacts)
                self.assertTrue(all(c["gap_mm"] == 0 for c in report["assembly_check"]["contacts"]))
                self.assertEqual(len({row["step_body"] for row in report["bodies"]}), parts)
                preview = json.loads((folder / "cad_preview.json").read_text(encoding="utf-8"))
                mesh_export.write_glb(preview, folder / "model.glb")
                glb = (folder / "model.glb").read_bytes()
                size = struct.unpack_from("<I", glb, 12)[0]
                document = json.loads(glb[20:20 + size])
                self.assertEqual(document["scenes"][0]["nodes"], list(range(parts)))
                self.assertEqual({(node["extras"]["part_id"], node["extras"]["body_id"]) for node in document["nodes"]},
                                 {(row["part_id"], row["body_id"]) for row in report["bodies"]})
                if name == "flange":
                    volumes = {b["part_id"]: b["volume_mm3"] for b in report["bodies"]}
                    self.assertAlmostEqual(volumes["pipe"], math.pi * (30**2 - 25**2) * 100, places=5)
                    self.assertAlmostEqual(volumes["flange"], math.pi * (55**2 - 25**2) * 10, places=5)

    def test_extrusion_slot_partial_revolution_and_hollow_swept_elbow(self):
        extrude = single("L profile", {"kind": "extrude", "center": [0, 0, 0], "height": 10,
                                      "profile": [[0, 0], [40, 0], [40, 10], [10, 10], [10, 30], [0, 30], [0, 0]]})
        operation(extrude, "slot", "slot", "cut", geometry={"kind": "box", "center": [5, 15, 5], "size": [4, 8, 10]})
        revolve = single("revolved tube sector", {"kind": "revolve", "center": [0, 0, 0], "axis": "X",
                                                  "profile": [[5, -8], [12, -8], [12, 8], [5, 8], [5, -8]],
                                                  "angle": 120, "start": 30})
        elbow_shape = {"kind": "sweep_pipe", "center": [0, 0, 0], "radius": 40, "angle": 90, "start": 45, "diameter": 12}
        elbow = single("hollow elbow", elbow_shape)
        operation(elbow, "bore", "boolean", "cut", geometry={**elbow_shape, "diameter": 8})
        for model, expected in ((extrude, 5680), (revolve, math.pi * (12**2 - 5**2) * 16 / 3),
                                (elbow, math.pi * (6**2 - 4**2) * 40 * math.pi / 2)):
            with self.subTest(model=model["assembly"]["name"]):
                report = cad_worker.build(self.cq, model, self.output())
                self.assertAlmostEqual(report["bodies"][0]["volume_mm3"], expected, places=4)

    def test_union_intersection_and_explicit_edge_finishes(self):
        box = {"kind": "box", "center": [0, 0, 0], "size": [20, 20, 20]}
        model = single("solid operations", box)
        operation(model, "add", "boolean", "union", geometry={**box, "center": [10, 0, 0]})
        operation(model, "overlap", "boolean", "intersect", geometry={**box, "size": [20, 10, 10]})
        report = cad_worker.build(self.cq, model, self.output())
        self.assertAlmostEqual(report["operations"][1]["volume_after_mm3"], 12000, places=5)
        self.assertAlmostEqual(report["bodies"][0]["volume_mm3"], 2000, places=5)
        for kind, expected in (("fillet", 8000 - (4 - math.pi) * 20), ("chamfer", 7960)):
            with self.subTest(kind=kind):
                edge = single("edge", box)
                operation(edge, "edge", "edge_finish", kind,
                          edge_finish={"endpoints": [[-10, -10, -10], [-10, -10, 10]], "size": 2})
                result = cad_worker.build(self.cq, edge, self.output())
                self.assertAlmostEqual(result["bodies"][0]["volume_mm3"], expected, places=5)

    def test_cut_that_only_overlaps_a_bounding_box_and_real_interference_fail(self):
        geometry = {"kind": "cylinder", "center": [0, 0, 0], "diameter": 10, "height": 10}
        missed = single("missed tool", geometry)
        operation(missed, "tool", "opening", "cut", geometry={**geometry, "center": [8, 8, 0]})
        self.assertEqual(modeling_plan.check(missed)["status"], "ready")
        source = self.output() / "sample.json"
        source.write_text(json.dumps(missed), encoding="utf-8")
        result = self.output()
        with self.assertRaises(cad_runtime.CadError) as cut:
            cad_runtime.run(source, result, origin="drawing", cancelled=lambda: False)
        self.assertEqual(cut.exception.code, "no_cut")
        diag = json.loads((result / "geometry_report.json").read_text(encoding="utf-8"))["errors"][0]
        self.assertEqual((diag["operation_id"], diag["feature_id"], diag["body_id"]), ("tool:cut", "tool", "body"))
        self.assertFalse((result / "model.step").exists())
        overlap = example("base")
        overlap["constraints"] = []
        overlap["placements"][1]["origin"][2] = 8
        with self.assertRaises(cad_runtime.CadError) as clash:
            cad_worker.build(self.cq, overlap, self.output())
        self.assertEqual(clash.exception.code, "interference")
        self.assertEqual(clash.exception.context["body_ids"], ["base:body", "support:body"])

    def test_small_end_caps_cannot_pass_as_a_through_hole(self):
        raw = plate()
        raw["operations"][-1]["geometry"]["height"] = 9.9995
        self.assertEqual(modeling_plan.check(raw)["status"], "ready")
        result = self.output()
        with self.assertRaises(cad_runtime.CadError) as short:
            cad_worker.build(self.cq, raw, result)
        self.assertEqual(short.exception.code, "hole_not_through")
        self.assertEqual(short.exception.context["feature_id"], "hole")
        self.assertFalse((result / "model.step").exists())

    def test_invalid_profile_is_rejected_without_step_and_missing_bundle_reports_explicit_failure(self):
        raw = single("invalid profile", {"kind": "extrude", "center": [0, 0, 0], "height": 10,
                                         "profile": [[0, 0], [20, 20], [0, 20], [20, 0], [0, 0]]})
        out = self.output()
        with self.assertRaises(cad_runtime.CadError) as malformed:
            cad_worker.build(self.cq, raw, out)
        self.assertEqual(malformed.exception.code, "precheck")
        self.assertFalse((out / "model.step").exists())
        with patch.object(cad_runtime, "TARGET", out / "missing"):
            self.assertEqual(cad_runtime.availability()["status"], "missing")
            with self.assertRaises(cad_runtime.CadError) as missing:
                cad_runtime.run(out / "plan.json", out, origin="drawing", cancelled=lambda: False)
        self.assertEqual(missing.exception.code, "kernel_missing")
        self.assertEqual(json.loads((out / "geometry_report.json").read_text(encoding="utf-8"))["status"], "invalid")

    def test_cancelled_cad_process_does_not_publish_partial_geometry(self):
        source = self.output() / "plate.json"
        source.write_text(json.dumps(plate()), encoding="utf-8")
        out = self.output()
        with self.assertRaises(cad_runtime.Cancelled):
            cad_runtime.run(source, out, origin="drawing", cancelled=lambda: True)
        self.assertEqual(list(out.iterdir()), [])
