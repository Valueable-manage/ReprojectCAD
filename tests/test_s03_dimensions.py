import tempfile
import unittest
from pathlib import Path

import ezdxf

from core import analyzer, dimension_solver, dimensions, drawing_evidence, plan_check, semantics
from core.dxf_reader import read_drawing
from tests.s03_fixture import write_array


def build_array(folder, *, symmetry=True, conflict=False, thickness=None, front_width=None):
    path = folder / "array.dxf"
    write_array(path, symmetry=symmetry, conflict=conflict, front_width=front_width)
    drawing = read_drawing(path)
    evidence = drawing_evidence.build({"file_id": "array", "name": path.name}, drawing, path, folder)
    bom = semantics.material_rows(evidence)
    analysis = analyzer.analyze(drawing) if front_width is not None else None
    structure = semantics.report(evidence, bom, semantics.rule_candidates(evidence, analysis, bom),
                                  requested="offline", engine="offline", provider_status="not_requested")
    return evidence, structure, dimensions.build(evidence, structure, user_thickness=thickness)


def hole_positions(solution):
    centers = {}
    for item in solution["values"]:
        if item["kind"] == "center":
            centers.setdefault(item["feature_id"], {})[item["axis"]] = item["value"]
    return centers


class DrawingDimensionTests(unittest.TestCase):
    def test_labelled_six_hole_array_solves_only_with_explicit_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, structure, output = build_array(Path(tmp), thickness=20)
        solution = output["solution"]
        centers = hole_positions(solution)
        self.assertEqual(len(structure["parts"]), 1)
        self.assertEqual(len(structure["feature_candidates"]), 6)
        self.assertEqual({(v["x"], v["y"]) for v in centers.values()},
                         {(x, y) for x in (-450, 450) for y in (-800, 0, 800)})
        self.assertEqual(solution["thickness"]["value_mm"], 20)
        self.assertTrue(any(x["kind"] == "diameter" and x["value"] == 40 for x in solution["values"]))
        self.assertTrue(all(x["status"] == "satisfied" for x in solution["residuals"]))
        self.assertEqual(set(v["origin"] for v in solution["frames"].values()), {"labelled_centerline_intersection"})

    def test_unlabelled_symmetry_and_missing_thickness_are_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, output = build_array(Path(tmp), symmetry=False)
        solution = output["solution"]
        self.assertTrue(hole_positions(solution))
        self.assertTrue(all(c is None for xy in hole_positions(solution).values() for c in xy.values()))
        self.assertTrue(any(x["kind"] == "thickness_required" for x in solution["issues"]))
        self.assertGreater(solution["remaining_dof"], 0)

    def test_conflicting_overall_edges_and_pitch_do_not_choose_a_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, output = build_array(Path(tmp), conflict=True, thickness=20)
        solution = output["solution"]
        self.assertEqual(solution["status"], "conflict")
        self.assertIsNone(solution["remaining_dof"])
        self.assertTrue(any(abs(row["residual"] or 0) == 30 for row in solution["residuals"]))
        conflicts = [v for v in solution["values"] if v["axis"] == "x" and v["kind"] == "center"]
        self.assertEqual(sum(v["status"] == "conflict" and v["value"] is None for v in conflicts), 4)
        self.assertEqual({v["value"] for v in conflicts if v["status"] == "determined"}, {-450, 450})
        self.assertEqual(solution["thickness"]["value_mm"], 20)

    def test_front_and_top_share_the_part_width_without_sharing_an_origin(self):
        for front_width in (1200, 1230):
            with self.subTest(front_width=front_width), tempfile.TemporaryDirectory() as tmp:
                evidence, structure, output = build_array(Path(tmp), front_width=front_width)
                roles = {view["id"]: view["role"] for view in evidence["views"]}
                part_id = structure["parts"][0]["id"]
                solution = output["solution"]
                widths = [b for b in output["dimensions"]["bindings"]
                          if b["status"] == "bound" and b["kind"] == "overall_extent"]
                self.assertEqual({(roles[b["view_id"]], b["part_id"], b["value"]) for b in widths},
                                 {("front", part_id, front_width), ("top", part_id, 1200)})
                origins = {roles[v["view_id"]]: v for v in solution["values"]
                           if v["axis"] == "x" and v["kind"] == "min"}
                self.assertEqual(set(origins), {"front", "top"})
                if front_width == 1200:
                    self.assertEqual(origins["front"]["status"], "free")
                    self.assertEqual(origins["top"]["value"], -600)
                    self.assertFalse(any(r["status"] == "conflict" for r in solution["residuals"]))
                else:
                    self.assertEqual(solution["status"], "conflict")
                    self.assertTrue(any(abs(r["residual"] or 0) == 30 for r in solution["residuals"]))


class GeneralContourObservationTests(unittest.TestCase):
    def test_nonrectangular_outer_and_two_arc_circle_supply_geometry_observations(self):
        outer = {"id": "outer", "kind": "outer", "closed": True, "bbox": [0, 0, 100, 60],
                 "edges": [{"type": "line", "a": [0, 0], "b": [100, 0]},
                           {"type": "arc", "c": [50, 0], "r": 60, "a0": 0, "sweep": 90}],
                 "entity_ids": []}
        opening = {"id": "opening", "kind": "opening_candidate", "closed": True,
                   "edges": [{"type": "arc", "c": [20, 20], "r": 5, "a0": 0, "sweep": 180},
                             {"type": "arc", "c": [20, 20], "r": 5, "a0": 180, "sweep": 180}],
                   "entity_ids": []}
        evidence = {"page": {"source_space": "cad_units"}, "geometry": []}
        structure = {"parts": [{"id": "p", "view_ids": ["front"], "evidence_ids": ["outer"]}],
                     "feature_candidates": [{"id": "h", "part_id": "p", "kind": "hole",
                                              "view_ids": ["front"], "evidence_ids": ["opening"]}]}
        view = {"id": "front", "role": "front", "role_source": "geometry_projection",
                "bbox": [0, 0, 100, 60], "entity_ids": [], "contours": [outer, opening]}
        parts, holes, _ = dimensions._observations(evidence, structure, {"front": view})
        self.assertEqual(parts[("p", "front")]["box"], (0, 0, 100, 60))
        self.assertEqual(holes[("h", "front")]["center"], (20, 20))
    def test_user_unit_confirmation_only_applies_to_cross_checked_ocr(self):
        binding = dimensions.DimensionBinding("d", "ocr", "100", 100, "front", "linear", None, [])
        candidate = {"scale_check": {"status": "cross_checked"}}
        page = {"cad_units": None}
        view = {"scale": {"status": "calibrated"}}
        self.assertEqual(dimensions._unit(binding, candidate, page, set(), view), (None,
                         "标注缺少可确认的工程单位。"))
        self.assertEqual(dimensions._unit(binding, candidate, page, set(), view, "mm"), ("mm", ""))
        candidate["scale_check"]["status"] = "unchecked"
        self.assertIsNone(dimensions._unit(binding, candidate, page, set(), view, "mm")[0])
        candidate["scale_check"]["status"] = "location_verified"
        self.assertEqual(dimensions._unit(binding, candidate, page, set(), view, "mm"), ("mm", ""))
        view["scale"]["status"] = "conflict"
        self.assertIsNone(dimensions._unit(binding, candidate, page, set(), view, "mm")[0])
    def test_printed_radius_is_verified_on_contour_not_converted_to_a_hole(self):
        binding = dimensions.DimensionBinding("r", "ocr", "R10", 10, "front", "radius", None, ["r"],
                                              unit="mm", value=10, result_unit="mm")
        view = {"id": "front", "scale": {"source_to_model_mm": 2}, "contours": [
            {"id": "outer", "entity_ids": ["line", "arc"], "edges": [
                {"type": "arc", "c": [10, 10], "r": 5, "sweep": 90},
                {"type": "arc", "c": [40, 10], "r": 5, "sweep": 90}]}]}
        parts = {("p", "front"): {"box": [0, 0, 50, 50], "contours": [{"id": "outer"}]}}
        evidence = {"texts": [{"id": "text-r", "bbox": [5, 15, 10, 20]}]}
        self.assertTrue(dimensions._verify_unlinked_radial(binding, {"text_id": "text-r"}, view, parts, evidence))
        self.assertEqual((binding.status, binding.kind, binding.part_id), ("verified", "contour_radius", "p"))
        self.assertEqual(binding.feature_ids, [])

    def test_equally_near_contour_radii_share_their_containing_part(self):
        binding = dimensions.DimensionBinding("r2", "ocr", "R10", 10, "front", "radius", None, ["r2"],
                                              unit="mm", value=10, result_unit="mm")
        view = {"id": "front", "scale": {"source_to_model_mm": 2}, "contours": [
            {"id": "rounded-face", "kind": "inner", "entity_ids": ["arc-left", "arc-right"], "edges": [
                {"type": "arc", "c": [10, 10], "r": 5, "sweep": 90},
                {"type": "arc", "c": [30, 10], "r": 5, "sweep": 90}]}]}
        parts = {("p", "front"): {"box": [0, 0, 50, 50], "contours": []}}
        evidence = {"texts": [{"id": "text-r2", "bbox": [18, 15, 22, 20]}]}
        self.assertTrue(dimensions._verify_unlinked_radial(binding, {"text_id": "text-r2"}, view, parts, evidence))
        self.assertEqual((binding.status, binding.kind, binding.part_id), ("verified", "contour_radius", "p"))
        self.assertEqual(binding.feature_ids, [])

    def test_unique_printed_circle_is_verified_with_its_containing_part(self):
        binding = dimensions.DimensionBinding("d", "ocr", "Ø10", 10, "top", "diameter", None, ["d"],
                                              unit="mm", value=10, result_unit="mm")
        view = {"id": "top", "scale": {"source_to_model_mm": 2}, "contours": [
            {"id": "circle", "kind": "opening_candidate", "entity_ids": ["circle-entity"],
             "edges": [{"type": "arc", "c": [20, 20], "r": 2.5, "sweep": 360}]}]}
        parts = {("p", "top"): {"box": [0, 0, 50, 50], "contours": []}}
        evidence = {"texts": [{"id": "text-d", "bbox": [25, 20, 30, 25]}]}
        self.assertTrue(dimensions._verify_unlinked_radial(binding, {"text_id": "text-d"}, view, parts, evidence))
        self.assertEqual((binding.status, binding.kind, binding.part_id), ("verified", "circle_diameter", "p"))
        self.assertIn("circle-entity", binding.evidence_ids)


class EvidenceBackedMultiPartTests(unittest.TestCase):
    def test_bom_material_thickness_is_bound_to_each_named_row(self):
        rows = [{"id": "row-box", "name": "箱体", "material": "玻璃钢t=5mm",
                 "cells": {"name": "text-box", "material": "mat-box"}},
                {"id": "row-left", "name": "左支架", "material": "SUS304 t=1.5mm",
                 "cells": {"name": "text-left", "material": "mat-left"}}]
        structure = {"bill_of_materials": rows,
                     "parts": [{"id": "box", "bom_id": "row-box"}, {"id": "left", "bom_id": "row-left"}]}
        compiler, bindings = dimensions.Compiler(), []
        pending = dimensions._bom_thicknesses({"page": {"id": "p"}}, structure, compiler, bindings)
        result = dimensions.dimension_solver.solve(compiler.variables, compiler.equations)
        values = {row["id"]: row["value"] for row in result["values"]}
        self.assertEqual([values[row["variable_id"]] for row in pending], [5, 1.5])
        self.assertEqual([row.part_id for row in bindings], ["box", "left"])
        self.assertTrue(all(row.status == "bound" for row in bindings))

    def test_repeated_diameter_uses_the_complete_measured_hole_group(self):
        geometry = [{"id": "outer", "line_kind": "visible", "entity": {"t": "P", "closed": True,
                        "pts": [[0, 0], [100, 0], [100, 100], [0, 100]]}}]
        geometry += [{"id": f"circle-{i}", "line_kind": "visible", "entity": {"t": "C", "c": [x, 50], "r": 20}}
                     for i, x in enumerate((25, 75))]
        view = {"id": "top", "role": "top", "role_source": "label", "bbox": [0, 0, 100, 100],
                "scale": {"status": "calibrated", "source_to_model_mm": 1},
                "entity_ids": [g["id"] for g in geometry], "text_ids": [], "contours": []}
        evidence = {"page": {"id": "p", "source_space": "cad_units", "cad_units": "mm"},
                    "geometry": geometry, "views": [view], "texts": [], "dimension_candidates": [
                        {"id": "d", "source": "ocr", "kind": "diameter", "raw_text": "2-Ø40", "printed_value": 40,
                         "count": 2, "view_id": "top", "endpoints": None, "entity_ids": []}]}
        structure = {"page_id": "p", "assembly": {"id": "a"}, "status": "candidates", "bill_of_materials": [],
                     "parts": [{"id": "plate", "view_ids": ["top"], "evidence_ids": ["outer"]}],
                     "feature_candidates": [{"id": f"h{i}", "part_id": "plate", "kind": "hole", "view_ids": ["top"],
                                             "evidence_ids": [f"circle-{i}"]} for i in range(2)]}
        output = dimensions.build(evidence, structure, user_unit="mm")
        binding = output["dimensions"]["bindings"][0]
        self.assertEqual(binding["status"], "bound")
        self.assertEqual(set(binding["feature_ids"]), {"h0", "h1"})
        self.assertEqual({v["value"] for v in output["solution"]["values"] if v["kind"] == "diameter"}, {40})


class LinearSolverTests(unittest.TestCase):
    def test_independent_components_and_inequality_limit(self):
        variables = {key: {"unit": "mm"} for key in ("min", "max", "width", "range", "isolated")}
        equations = [{"id": "C1", "terms": {"min": 1}, "value": 0, "op": "eq"},
                     {"id": "C2", "terms": {"max": 1, "min": -1}, "value": 1200, "op": "eq"},
                     {"id": "C3", "terms": {"width": 1, "max": -1, "min": 1}, "value": 0, "op": "eq"},
                     {"id": "C4", "terms": {"range": 1}, "value": -1, "op": "eq"},
                     {"id": "C5", "terms": {"range": 1}, "value": 0, "op": "ge"}]
        out = dimension_solver.solve(variables, equations)
        values = {row["id"]: row for row in out["values"]}
        self.assertEqual(values["width"]["value"], 1200)
        self.assertEqual(values["range"]["status"], "conflict")
        self.assertEqual(values["isolated"]["status"], "free")
        self.assertEqual(out["issues"][0]["constraint_ids"], ["C4", "C5"])
        for difference, expected in ((.0009, "satisfied"), (.0011, "conflict")):
            with self.subTest(difference=difference):
                equations = [{"id": "a", "terms": {"x": 1}, "value": 10, "op": "eq"},
                             {"id": "b", "terms": {"x": 1}, "value": 10 + difference, "op": "eq"}]
                out = dimension_solver.solve({"x": {"unit": "mm"}}, equations)
                self.assertEqual(out["residuals"][1]["status"], expected)


class BindingIdentityTests(unittest.TestCase):
    def test_suppressed_cad_dimension_does_not_supply_a_printed_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hidden-label.dxf"
            write_array(path)
            document = ezdxf.readfile(path)
            document.modelspace().query("DIMENSION")[0].dxf.text = " "
            document.saveas(path)
            record = read_drawing(path)["dimension_evidence"][0]
        self.assertEqual(record["measured"], 900)
        self.assertIsNone(record["printed_value"])
        self.assertTrue(record["text_suppressed"])

    def test_same_numeric_value_different_parts_and_roles_never_substitute(self):
        geometries = [
            {"id": "edge-A", "line_kind": "visible", "entity": {"t": "P", "closed": True,
                "pts": [[0, 0], [900, 0], [900, 500], [0, 500]]}},
            {"id": "edge-B", "line_kind": "visible", "entity": {"t": "P", "closed": True,
                "pts": [[1200, 0], [2300, 0], [2300, 500], [1200, 500]]}},
            {"id": "circle-C", "line_kind": "visible", "entity": {"t": "C", "c": [1300, 200], "r": 12}},
            {"id": "circle-D", "line_kind": "visible", "entity": {"t": "C", "c": [2200, 200], "r": 12}},
        ]
        view = {"id": "top", "role": "top", "role_source": "label", "bbox": [0, 0, 2300, 500],
                "entity_ids": [g["id"] for g in geometries], "text_ids": [], "contours": []}
        detail = {**view, "id": "detail", "role": "detail", "scale": {"status": "declared", "source_to_model_mm": 2}}
        evidence = {"page": {"id": "test", "source_space": "cad_units", "cad_units": "mm"}, "geometry": geometries,
                    "views": [view, detail], "texts": [], "dimension_candidates": [
                        {"id": "dim-A", "kind": "linear", "printed_value": 900, "raw_text": "900", "entity_ids": [],
                         "source": "cad_dimension", "measurement_factor": 1.0, "view_id": "top",
                         "measurement_direction": [1, 0], "endpoints": [[0, 250], [900, 250]]},
                        {"id": "dim-B", "kind": "linear", "printed_value": 900, "raw_text": "900 mm", "entity_ids": [],
                         "source": "native_pdf", "view_id": "top", "endpoints": [[1300, 200], [2200, 200]]},
                        {"id": "dim-detail", "kind": "linear", "printed_value": 1800, "raw_text": "1800 mm", "entity_ids": [],
                         "source": "native_pdf", "view_id": "detail", "endpoints": [[0, 250], [900, 250]]},
                        {"id": "dim-ocr", "kind": "linear", "printed_value": 999, "raw_text": "999 mm", "entity_ids": [],
                         "source": "ocr", "view_id": "top", "endpoints": [[1300, 200], [2200, 200]]},
                    ]}
        structure = {"page_id": "test", "assembly": {"id": "assembly"}, "status": "candidates",
                     "parts": [{"id": n, "view_ids": ["top"], "evidence_ids": [f"edge-{n}"]} for n in ("A", "B")],
                     "feature_candidates": [{"id": n, "part_id": "B", "kind": "hole", "view_ids": ["top"],
                                              "evidence_ids": [f"circle-{n}"]} for n in ("C", "D")]}
        result = dimensions.build(evidence, structure)
        bound = {row["id"]: row for row in result["dimensions"]["bindings"]}
        self.assertEqual((bound["dim-A"]["part_id"], bound["dim-A"]["kind"]), ("A", "overall_extent"))
        self.assertEqual((bound["dim-B"]["part_id"], bound["dim-B"]["kind"]), ("B", "center_distance"))
        self.assertEqual(bound["dim-B"]["feature_ids"], ["C", "D"])
        self.assertEqual(bound["dim-detail"]["status"], "unresolved")
        self.assertEqual(bound["dim-ocr"]["status"], "unresolved")
        plan = {"primitives": [{"id": "A", "kind": "BOX", "pos": [0, 0, 0], "negative": False,
                               "xlen": 1000, "ylen": 500, "zlen": 20},
                              {"id": "C", "kind": "CYLINDER", "negative": True, "pos": [1300, 200, 0]},
                              {"id": "D", "kind": "CYLINDER", "negative": True, "pos": [2200, 200, 0]}]}
        verification = plan_check.check_bound_dimensions(plan, result)
        self.assertEqual(verification["checked"], 2)
        self.assertEqual(verification["status"], "failed")
        self.assertEqual(len(verification["errors"]), 1)
        self.assertIn("A X 向尺寸为 1000 mm", verification["errors"][0])

    def test_nominal_override_does_not_assume_nonunity_dimension_factor_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence, structure, _ = build_array(Path(tmp), thickness=20)
        original = next(d for d in evidence["dimension_candidates"] if d["printed_value"] == 900)
        original["measurement_factor"] = .1
        original["printed_value"] = 90
        original["rendered_text"] = "90"
        output = dimensions.build(evidence, structure, user_thickness=20)
        entry = next(d for d in output["dimensions"]["bindings"] if d["id"] == original["id"])
        self.assertIsNone(entry["unit"])
        self.assertEqual(entry["status"], "unresolved")
