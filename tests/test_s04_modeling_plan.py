import copy
import json
import tempfile
import unittest
from pathlib import Path

from core import assembly_plan, dimensions, drawing_evidence, modeling_plan, pml, semantics
from core.dxf_reader import read_drawing
from tests.s04_fixture import example, write_plate


def replay(model):
    return modeling_plan.to_legacy(json.loads(json.dumps(model)))["primitives"]


class AssemblyModelingTests(unittest.TestCase):
    def test_base_uses_one_world_transform_and_keeps_welded_parts_separate(self):
        base = example("base")
        self.assertEqual(base["precheck"]["checked_constraints"], ["stand-connection", "top-weld"])
        self.assertEqual(len(base["parts"]), 3)
        first = replay(base)
        shifted = replay(example("base", origin=(100, 200, 300)))
        self.assertEqual([p["owner"] for p in shifted if p["negative"]], ["top:body", "top:body"])
        self.assertEqual([p["pos"] for p in first if p["negative"]], [[-45, 0, 55], [45, 0, 55]])
        for initial, moved in zip(first, shifted):
            self.assertEqual(initial["id"], moved["id"])
            self.assertEqual([a - b for a, b in zip(moved["pos"], initial["pos"])], [100, 200, 300])

    def test_flanges_are_coaxial_contact_is_on_opposing_ends_and_bores_keep_owners(self):
        flange = example("flange")
        self.assertEqual(flange["precheck"]["checked_constraints"], ["pipe-flange-axis", "pipe-flange-face"])
        self.assertEqual([p["owner"] for p in replay(flange) if p["negative"]], ["pipe:body", "flange:body"])
        bad = copy.deepcopy(flange)
        bad["placements"][0]["origin"][0] = 2
        result = modeling_plan.check(bad)
        self.assertEqual(result["status"], "invalid")
        self.assertEqual([row["refs"][0] for row in result["issues"]], ["pipe-flange-axis", "pipe-flange-face"])
        bad["placements"][0]["origin"] = [0, 0, 62]
        result = modeling_plan.check(bad)
        self.assertEqual(result["checked_constraints"], ["pipe-flange-axis"])
        self.assertEqual(result["issues"][0]["refs"], ["pipe-flange-face"])
        bad = copy.deepcopy(flange)
        bad["operations"][-1]["geometry"]["diameter"] = 90
        result = modeling_plan.check(bad)
        self.assertEqual(result["checked_constraints"], ["pipe-flange-axis"])
        self.assertEqual(result["issues"][0]["refs"], ["pipe-flange-face"])

    def test_editing_pitch_resolves_only_linked_holes(self):
        first, changed = map(replay, (example("base", pitch=90), example("base", pitch=100)))
        self.assertEqual([p for p in first if not p["negative"]], [p for p in changed if not p["negative"]])
        self.assertEqual([p["pos"] for p in changed if p["negative"]], [[-50, 0, 55], [50, 0, 55]])
        self.assertEqual([p["owner"] for p in changed if p["negative"]], ["top:body", "top:body"])

    def test_bad_owner_forward_reference_outside_cutter_and_missing_thickness_are_invalid(self):
        for modification, key, expected in [
            (("features", 3, "body_id", "base:body"), "owner", "left"),
            (("operations", 3, "depends_on", ["right:cut"]), "operation", "left:cut"),
            (("operations", 3, "geometry", {"kind": "cylinder", "center": [90, 0, 0], "height": 10, "diameter": 20}),
             "operation", "left:cut"),
            (("operations", 2, "geometry", {"kind": "box", "center": [0, 0, 0], "size": [160, 120, "missing"]}),
             "operation", "top:create"),
        ]:
            with self.subTest(modification=modification):
                group, index, field, value = modification
                model = example("base")
                model[group][index][field] = value
                self.assertEqual(model["precheck"]["status"], "ready")
                result = modeling_plan.check(model)
                self.assertEqual(result["status"], "invalid")
                self.assertTrue(any(issue["code"] == key and expected in issue["refs"] for issue in result["issues"]))
                with self.assertRaises(modeling_plan.PlanError):
                    modeling_plan.to_legacy(model)

    def test_closed_extrusion_and_explicit_compatibility_for_advanced_geometry(self):
        model = example("base")
        model["constraints"] = []
        profile = [[-10, -10], [10, -10], [0, 10], [-10, -10]]
        op = model["operations"][0]
        op["geometry"] = {"kind": "extrude", "center": [0, 0, 0], "profile": profile, "height": 10}
        self.assertEqual(replay(model)[0]["kind"], "EXTRUSION")
        op["geometry"]["profile"] = profile[:-1]
        self.assertEqual(modeling_plan.check(model)["status"], "invalid")
        op["geometry"]["profile"] = [[0, 0], [10, 10], [0, 10], [10, 0], [0, 0]]
        self.assertEqual(modeling_plan.check(model)["status"], "invalid")
        op["geometry"] = {"kind": "sweep_pipe", "center": [0, 0, 0], "radius": 50, "diameter": 10,
                          "start": 0, "angle": 90}
        self.assertEqual(replay(model)[0]["kind"], "TORUS")
        op["geometry"] = {"kind": "revolve", "center": [0, 0, 0], "profile": [[0, 0], [10, 0], [0, 10], [0, 0]],
                          "angle": 360, "start": 0}
        self.assertEqual(modeling_plan.check(model)["status"], "ready")
        with self.assertRaisesRegex(modeling_plan.PlanError, "旋转轮廓"):
            replay(model)

    def test_boolean_and_edge_finish_keep_or_report_the_capability_boundary(self):
        model = example("base")
        model["constraints"] = []
        model["features"].append({"id": "pad", "source_ids": ["fixture:edge"], "body_id": "base:body",
                                  "part_id": "base", "kind": "boolean"})
        model["operations"].append({"id": "pad:add", "kind": "union", "source_ids": ["fixture:edge"],
                                    "feature_id": "pad", "body_id": "base:body", "depends_on": ["base:create"],
                                    "geometry": {"kind": "box", "center": [0, 0, 4], "size": [10, 10, 10]}})
        self.assertEqual(modeling_plan.check(model)["status"], "ready")
        with self.assertRaisesRegex(modeling_plan.PlanError, "union"):
            replay(model)
        model["operations"][-1]["geometry"]["center"][0] = 1000
        self.assertEqual(modeling_plan.check(model)["status"], "invalid")
        model["features"][-1]["kind"] = "edge_finish"
        model["operations"][-1].update(kind="fillet", geometry=None)
        self.assertEqual(modeling_plan.check(model)["status"], "needs_confirmation")

    def test_real_dxf_dimensions_become_owned_operations_and_compatibility_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "plate.dxf"
            for pitch in (90, 100):
                with self.subTest(pitch=pitch):
                    write_plate(path, pitch=pitch)
                    evidence = drawing_evidence.build({"file_id": "plate", "name": path.name}, read_drawing(path), path, root)
                    bom = semantics.material_rows(evidence)
                    structure = semantics.report(evidence, bom, semantics.rule_candidates(evidence, None, bom),
                                                  requested="offline", engine="offline", provider_status="not_requested")
                    missing = assembly_plan.compile_plan(evidence, structure, dimensions.build(evidence, structure))
                    self.assertEqual(missing["precheck"]["status"], "needs_confirmation")
                    self.assertEqual(missing["operations"], [])
                    model = assembly_plan.compile_plan(evidence, structure, dimensions.build(evidence, structure,
                                                                                             user_thickness=10))
                    self.assertEqual(model["precheck"]["status"], "ready")
                    plan = modeling_plan.to_legacy(model, origin="bottom-center")
                    self.assertEqual([p["pos"] for p in plan["primitives"] if p["negative"]],
                                     [[-pitch / 2, 0, 5], [pitch / 2, 0, 5]])
                    self.assertTrue(all(row["source_ids"] for row in model["parameters"]))
                    macro = pml.generate(plan, site="SITE", zone="ZONE")["macro"]
                    self.assertEqual(macro.count("NEW NCYL"), 2)
                    self.assertIn("XLEN 160mm YLEN 120mm ZLEN 10mm", macro)


class MultiPartExtrusionTests(unittest.TestCase):
    @staticmethod
    def inputs():
        contours = [{"id": f"contour-{name}", "kind": "outer", "closed": True,
                     "bbox": [x, 0, x + 20, 10],
                     "edges": [{"type": "line", "a": [x, 0], "b": [x + 20, 0]},
                               {"type": "line", "a": [x + 20, 0], "b": [x + 20, 10]},
                               {"type": "line", "a": [x + 20, 10], "b": [x, 10]},
                               {"type": "line", "a": [x, 10], "b": [x, 0]}]}
                    for name, x in (("a", 0), ("b", 30))]
        evidence = {"page": {"id": "page"}, "texts": [],
                    "views": [{"id": "top", "role": "top", "role_source": "label",
                               "scale": {"status": "calibrated", "source_to_model_mm": 1},
                               "contours": contours}],
                    "dimension_candidates": [{"id": "scale-top", "view_id": "top",
                                               "scale_check": {"status": "cross_checked"}}]}
        structure = {"page_id": "page", "assembly": {"id": "assembly", "name": "Two plates"},
                     "connections": [],
                     "parts": [{"id": name, "name": name, "kind": "plate", "view_ids": ["top"],
                                "evidence_ids": [f"contour-{name}"]} for name in ("a", "b")]}
        values = [{"id": f"depth-{name}", "part_id": name, "feature_id": None, "view_id": None,
                   "axis": "z", "kind": "extent", "surface_id": None, "unit": "mm",
                   "status": "determined", "value": depth, "constraint_ids": [f"constraint-{name}"]}
                  for name, depth in (("a", 5), ("b", 7))]
        constraints = [{"id": f"constraint-{name}", "source_ids": [f"dimension-{name}"]}
                       for name in ("a", "b")]
        artifacts = {"solution": {"page_id": "page", "assembly_id": "assembly", "issues": [], "values": values},
                     "constraints": {"page_id": "page", "assembly_id": "assembly", "constraints": constraints}}
        return evidence, structure, artifacts

    def test_piecewise_mapping_satisfies_nested_dimensions_and_rejects_impossible_chain(self):
        rows = [{"source_coordinates": [0, 10], "value": 100},
                {"source_coordinates": [2, 5], "value": 35}]
        source, target = assembly_plan._piecewise_axis(rows, 10)
        self.assertAlmostEqual(target[-1], 100, places=6)
        self.assertAlmostEqual(target[source.index(5)]-target[source.index(2)], 35)
        self.assertTrue(all(b > a for a, b in zip(target, target[1:])))
        impossible = [{"source_coordinates": [0, 10], "value": 50},
                      {"source_coordinates": [2, 8], "value": 60}]
        self.assertIsNone(assembly_plan._piecewise_axis(impossible, 10))

    def test_two_evidenced_depths_create_two_traceable_extrusions(self):
        evidence, structure, artifacts = self.inputs()
        model = assembly_plan.compile_plan(evidence, structure, artifacts)
        self.assertEqual(model["precheck"]["status"], "ready")
        self.assertEqual([op["geometry"]["axis"] for op in model["operations"]], ["Z", "Z"])
        self.assertEqual([op["geometry"]["height"] for op in model["operations"]], ["depth-a", "depth-b"])
        self.assertTrue(all(op["geometry"]["kind"] == "extrude" for op in model["operations"]))
        self.assertTrue(all(row["source_ids"] for row in model["parameters"]))
        self.assertEqual(len(replay(model)), 2)

    def test_missing_depth_keeps_only_that_part_pending(self):
        evidence, structure, artifacts = self.inputs()
        artifacts["solution"]["values"] = [row for row in artifacts["solution"]["values"] if row["part_id"] != "b"]
        model = assembly_plan.compile_plan(evidence, structure, artifacts)
        self.assertEqual(model["precheck"]["status"], "needs_confirmation")
        self.assertEqual([body["part_id"] for body in model["bodies"]], ["a"])
        self.assertTrue(any(issue["code"] == "placement_unresolved" and issue["refs"] == ["b"]
                            for issue in model["precheck"]["issues"]))
