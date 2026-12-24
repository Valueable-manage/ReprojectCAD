import unittest

from core import drawing_evidence, semantic_visual


class VisualEvidenceMappingTests(unittest.TestCase):
    def test_small_overlapping_box_does_not_claim_main_outer_contour(self):
        main = {"id": "main", "kind": "outer", "box": [0, 0, 1000, 1000], "entity_ids": []}
        local = [{"id": "bracket-edge", "kind": "entity", "entity_type": "L",
                  "box": [60, 60, 180, 80]}]
        refs = semantic_visual._part_refs([50, 50, 200, 200], local, [main])
        self.assertEqual(refs, ["bracket-edge"])
        self.assertEqual(semantic_visual._part_refs([0, 0, 1000, 1000], local, [main]), ["main"])

    def test_feature_never_falls_back_to_an_arbitrary_line(self):
        line = {"id": "line", "kind": "entity", "entity_type": "L", "box": [0, 0, 10, 10]}
        circle = {"id": "circle", "kind": "entity", "entity_type": "C", "box": [0, 0, 10, 10]}
        self.assertEqual(semantic_visual._feature_refs([0, 0, 20, 20], [line], []), [])
        self.assertEqual(semantic_visual._feature_refs([0, 0, 20, 20], [line, circle], []), ["circle"])

    def test_approximate_feature_box_selects_nearby_circle_over_containing_face(self):
        face = {"id": "face", "kind": "inner", "box": [0, 0, 100, 100], "entity_ids": []}
        circle = {"id": "hole", "kind": "opening_candidate", "box": [20, 20, 24, 24], "entity_ids": ["circle-edge"]}
        # The vision box starts just below the hole instead of containing its centre.
        self.assertEqual(semantic_visual._feature_refs([18, 25, 28, 31], [], [face, circle]), ["hole", "circle-edge"])

    def test_detail_title_resolves_generic_or_incorrect_visual_name(self):
        bom = [{"id": "box-row", "name": "箱体"}, {"id": "gun-row", "name": "水枪支架"}]
        view = {"role": "detail", "label": "水枪支架 1:2", "local_texts": ["水枪支架 1:2"]}
        self.assertEqual(semantic_visual._matching_bom("箱体", bom, view)["id"], "gun-row")
        self.assertEqual(semantic_visual._matching_bom("支架", bom, view)["id"], "gun-row")
        _, prompt = semantic_visual.messages(view, bom)
        self.assertIn("水枪支架 1:2", prompt)
        self.assertIn("不要把其他视图的主体或箱体并入", prompt)
    def test_integral_bom_row_merges_only_into_unique_same_material_host(self):
        bom = [{"id": "box-row", "material": "玻璃钢t=5mm"},
               {"id": "rib-row", "material": "玻璃钢一体成型"},
               {"id": "bracket-row", "material": "SUS304 t=1.5mm"}]
        parts = [{"id": "box", "bom_id": "box-row", "view_ids": ["front"], "evidence_ids": ["outer"], "quantity": 1},
                 {"id": "rib", "bom_id": "rib-row", "view_ids": ["front"], "evidence_ids": ["rib-outline"], "quantity": 1},
                 {"id": "bracket", "bom_id": "bracket-row", "view_ids": ["side"], "evidence_ids": ["bracket-outline"], "quantity": 1}]
        features = [{"part_id": "rib"}]
        parts, features, _ = semantic_visual._merge_integral_parts(bom, parts, features, [], [], [])
        self.assertEqual([part["id"] for part in parts], ["box", "bracket"])
        self.assertEqual(parts[0]["evidence_ids"], ["outer", "rib-outline"])
        self.assertEqual(features[0]["part_id"], "box")
    def test_primary_view_rejects_unprinted_bom_name_before_leader_reconciliation(self):
        bom = [{"id": "box-row", "name": "箱体"}, {"id": "gun-row", "name": "水枪支架"}]
        view = {"role": "front", "label": "主视图", "local_texts": ["R220", "2-Ø8.5"]}
        self.assertIsNone(semantic_visual._matching_bom("水枪支架", bom, view))
        labelled = {**view, "local_texts": ["箱体", "R220"]}
        self.assertEqual(semantic_visual._matching_bom("水枪支架", bom, labelled)["id"], "box-row")


class OpticalScaleCheckTests(unittest.TestCase):
    def test_multiple_consistent_ocr_dimensions_calibrate_but_outlier_stays_rejected(self):
        view = {"id": "v", "label": "主视图", "scale": {"status": "unknown", "source_to_model_mm": None}}
        candidates = []
        for index, (value, distance) in enumerate(((100, 10), (200, 20), (300, 30), (999, 30))):
            candidates.append({"id": f"d{index}", "view_id": "v", "kind": "linear", "source": "ocr",
                               "printed_value": value, "measured_source_length": distance})
        warnings = []
        drawing_evidence._compare_view_scales([view], candidates, warnings)
        self.assertEqual(view["scale"]["status"], "calibrated")
        self.assertEqual(view["scale"]["source_to_model_mm"], 10)
        self.assertEqual([c["scale_check"]["status"] for c in candidates],
                         ["cross_checked", "cross_checked", "cross_checked", "outlier"])
        self.assertTrue(warnings)

    def test_valid_cluster_wins_when_half_the_other_readings_are_outliers(self):
        view = {"id": "v", "label": "俯视图", "scale": {"status": "unknown", "source_to_model_mm": None}}
        candidates = [{"id": f"d{i}", "view_id": "v", "kind": "linear", "source": "ocr",
                       "printed_value": value, "measured_source_length": distance}
                      for i, (value, distance) in enumerate(((430, 66.865), (450, 69.999), (3, 20.214), (5, 23.326)))]
        drawing_evidence._compare_view_scales([view], candidates, [])
        self.assertEqual(view["scale"]["status"], "calibrated")
        self.assertAlmostEqual(view["scale"]["source_to_model_mm"], 6.42977, places=4)
        self.assertEqual([c["scale_check"]["status"] for c in candidates],
                         ["cross_checked", "cross_checked", "outlier", "outlier"])

    def test_single_or_repeated_ocr_number_cannot_calibrate_a_view(self):
        for values in ((100,), (100, 100)):
            with self.subTest(values=values):
                view = {"id": "v", "label": "详图", "scale": {"status": "unknown", "source_to_model_mm": None}}
                candidates = [{"id": f"d{i}", "view_id": "v", "kind": "linear", "source": "ocr",
                               "printed_value": value, "measured_source_length": 10}
                              for i, value in enumerate(values)]
                drawing_evidence._compare_view_scales([view], candidates, [])
                self.assertEqual(view["scale"]["status"], "unknown")
                self.assertTrue(all(c["scale_check"]["status"] == "unchecked" for c in candidates))


if __name__ == "__main__":
    unittest.main()
