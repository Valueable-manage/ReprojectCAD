import copy
import json
import tempfile
import unittest
from pathlib import Path

from core import cad_runtime, cad_worker, projection_validation
from tests.s05_fixture import operation
from tests.s06_fixture import model, replay, source


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cq = cad_runtime.load()

    def folder(self):
        temp = tempfile.TemporaryDirectory(prefix="2dto3d-s06-")
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def run_case(self, name):
        directory = self.folder()
        result = replay(directory, name)
        return result, json.loads((directory / "projections.json").read_text(encoding="utf-8"))

    def test_correct_dxf_three_views_holes_hidden_edges_and_multiview_dimensions_pass(self):
        report, overlay = self.run_case("correct")
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["summary"]["not_run"], 0)
        self.assertTrue(all(v["status"] == "passed" for v in overlay["views"]))
        self.assertTrue(any(row["kind"] == "multiview_extent" and row["status"] == "pass" for row in report["checks"]))
        top = next(v for v in overlay["views"] if v["alignment"]["role"] == "top")
        self.assertEqual(top["alignment"]["source_to_mm"], 1)
        self.assertEqual(top["alignment"]["source_origin"], [0, 0])
        circles = [p for p in top["cad"] if p["kind"] == "circle" and p["visibility"] == "visible"]
        self.assertEqual({tuple(p["center"]) for p in circles}, {(-450, 40), (450, 40)})
        self.assertTrue(all(p["body_id"] == "body" and p["feature_ids"] for p in circles))
        self.assertTrue(any(p["visibility"] == "hidden" for v in overlay["views"] for p in v["cad"]))

    def test_wrong_pitch_is_900_versus_800_with_source_and_projected_feature_ids(self):
        report, overlay = self.run_case("pitch")
        row = next(row for row in report["checks"] if row["kind"] == "center_distance")
        self.assertEqual((report["status"], row["status"]), ("failed", "fail"))
        self.assertEqual((row["expected"], row["actual"], row["residual"]), (900, 800, -100))
        self.assertEqual(row["feature_ids"], ["left-hole", "right-hole"])
        self.assertTrue(any(":dimension:" in x for x in row["source_ids"]))
        view = next(v for v in overlay["views"] if v["id"] == row["view_id"])
        self.assertTrue(set(row["projection_ids"]) <= set(view["difference_projection_ids"]))

    def test_missing_hole_wrong_diameter_rotated_view_and_extra_part_are_localized(self):
        cases = (("missing-hole", "hole_missing", "feature_ids", "right-hole"),
                 ("diameter", "diameter", "feature_ids", "left-hole"),
                 ("rotate", "overall_extent", "part_ids", "part"),
                 ("extra-part", "part_extra", "part_ids", "added"))
        for name, kind, field, identity in cases:
            with self.subTest(case=name):
                report, _ = self.run_case(name)
                self.assertEqual(report["status"], "failed")
                self.assertTrue(any(row["kind"] == kind and row["status"] == "fail" and identity in row[field]
                                    for row in report["checks"]))
                if name == "missing-hole":
                    count = next(row for row in report["checks"] if row["kind"] == "hole_count")
                    self.assertEqual((count["expected"], count["actual"]), (2, 1))

    def test_stiffener_shift_reports_45_mm_and_missing_stiffener_retains_source_id(self):
        result, _ = self.run_case("stiffener-correct")
        self.assertEqual(result["status"], "passed")
        result, _ = self.run_case("moved-stiffener")
        moved = [row for row in result["checks"] if row["kind"] == "part_placement" and
                 row["part_ids"] == ["stiffener"] and row["status"] == "fail"]
        self.assertTrue(any(row["residual"] == [45, 0] and row["source_ids"] and row["projection_ids"] for row in moved))
        result, _ = self.run_case("missing-stiffener")
        self.assertTrue(any(row["kind"] == "part_missing" and row["part_ids"] == ["stiffener"] and row["source_ids"]
                            for row in result["checks"]))

    def test_vector_contours_and_precise_dimensions_use_distinct_tolerances(self):
        folder = self.folder()
        evidence, structure, artifacts = source(folder)
        raw = model()
        raw["operations"][1]["geometry"]["center"][0] += .02
        cad = cad_worker.build(self.cq, raw, folder)
        report = projection_validation.verify(self.cq, folder, evidence, structure, artifacts["dimensions"],
                                              artifacts["constraints"], raw, cad)
        pitch = next(row for row in report["checks"] if row["kind"] == "center_distance")
        self.assertEqual(pitch["status"], "fail")
        self.assertAlmostEqual(pitch["residual"], -.02, places=6)
        self.assertEqual(pitch["tolerance"], .001)
        self.assertTrue(any(row["kind"] == "visible_paths" and row["view_id"] == pitch["view_id"]
                            and row["status"] == "pass" and row["tolerance"] == .05 for row in report["checks"]))
        self.assertAlmostEqual(projection_validation._tolerance({"page": {"source_space": "paper_mm",
            "preview": {"px_to_source": [.17, 0, 0, -.17, 0, 0]}}}, {"source_to_mm": 5}), 1.7)

    def test_only_explicitly_defined_planar_section_is_compared(self):
        for defined in (True, False):
            with self.subTest(defined=defined):
                folder = self.folder()
                evidence, structure, artifacts = source(folder)
                top = next(v for v in evidence["views"] if v["role"] == "top")
                section = copy.deepcopy(top)
                section.update(id="section", role="section", label="A-A 剖视")
                if defined:
                    evidence["texts"].append({"id": "three:section-note", "source": "native_cad", "raw_text": "剖切 Z=0 mm"})
                    section["text_ids"].append("three:section-note")
                evidence["views"].append(section)
                raw = model()
                cad = cad_worker.build(self.cq, raw, folder)
                result = projection_validation.verify(self.cq, folder, evidence, structure, artifacts["dimensions"],
                                                      artifacts["constraints"], raw, cad)
                self.assertEqual(result["status"], "passed" if defined else "not_verified")
                section_report = next(v for v in result["views"] if v["id"] == section["id"])
                self.assertEqual(section_report["status"], "passed" if defined else "not_verified")

    def test_scan_missing_view_and_wrong_snapshot_never_pass(self):
        folder = self.folder()
        evidence, structure, artifacts = source(folder)
        raw = model()
        cad = cad_worker.build(self.cq, raw, folder)
        for condition in ("missing", "scan", "another_job"):
            with self.subTest(condition=condition):
                drawing = copy.deepcopy(evidence)
                report = dict(cad)
                if condition == "missing":
                    drawing["views"] = [v for v in drawing["views"] if v["role"] != "side"]
                if condition == "scan":
                    drawing["page"]["geometry_status"] = "raster_only"
                if condition == "another_job":
                    report["page_id"] = "other"
                result = projection_validation.verify(self.cq, folder, drawing, structure, artifacts["dimensions"],
                                                      artifacts["constraints"], raw, report)
                kinds = {"missing": "required_view", "scan": "source_geometry_unverified", "another_job": "snapshot_mismatch"}
                self.assertEqual(result["status"], "not_verified")
                self.assertTrue(any(c["kind"] == kinds[condition] and c["status"] == "not_run" for c in result["checks"]))

    def test_closed_internal_slot_is_checked_and_a_missing_slot_is_flagged(self):
        folder = self.folder()
        evidence, structure, artifacts = source(folder)
        top = next(v for v in evidence["views"] if v["role"] == "top")
        points = [[-60, -160], [60, -160], [60, -100], [-60, -100]]
        geometry_id = "three:slot-polyline"
        evidence["geometry"].append({"id": geometry_id, "line_kind": "visible",
                                     "entity": {"t": "P", "pts": points, "closed": True}})
        top["entity_ids"].append(geometry_id)
        top["contours"].append({"id": "three:slot", "kind": "opening_candidate", "entity_ids": [geometry_id],
                                "edges": [{"type": "line", "a": a, "b": b}
                                          for a, b in zip(points, points[1:] + points[:1])]})
        structure["feature_candidates"].append({"id": "slot", "kind": "slot", "part_id": "part",
                                                "view_ids": [top["id"]], "evidence_ids": ["three:slot"]})
        for cut in (True, False):
            out = self.folder()
            raw = model()
            if cut:
                operation(raw, "slot", "slot", "cut", geometry={"kind": "box", "center": [0, -130, 0], "size": [120, 60, 20]})
            cad = cad_worker.build(self.cq, raw, out)
            report = projection_validation.verify(self.cq, out, evidence, structure, artifacts["dimensions"],
                                                  artifacts["constraints"], raw, cad)
            row = next(r for r in report["checks"] if r["kind"] == "opening_contour")
            self.assertEqual(row["feature_ids"], ["slot"])
            self.assertEqual(row["status"], "pass" if cut else "fail")
