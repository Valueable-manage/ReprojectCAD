"""The ruler laid on a sheet, and solids that are made to fit together."""
import tempfile
import unittest
from pathlib import Path

from core import cad_settle, plan as planlib, plan_review, ruler
from tests.test_s10_ai_review import box, plan


class RulerTests(unittest.TestCase):
    def test_most_numbers_decide_the_scale_and_a_stray_number_does_not(self):
        level, upright, texts = [], [], []
        for n, (value, start) in enumerate([(1000, 100), (600, 150), (400, 300), (777, 100)]):
            y, length = 100 + 80 * n, 300 if value == 777 else value / 2
            level.append((y, start, start + length, 1))
            upright += [(start, y - 20, y + 20, 1), (start + length, y - 20, y + 20, 1)]
            texts.append({"text": str(value), "box_px": [start + length / 2 - 20, y - 18, start + length / 2 + 20, y - 4]})
        k, fit = ruler.calibrate(texts, level, upright)
        self.assertAlmostEqual(k, 2.0, places=3)
        self.assertEqual({r[0] for r in fit}, {1000, 600, 400})

    def test_a_rough_box_lands_on_the_drawn_lines(self):
        level, upright = [(50, 100, 300, 1), (150, 100, 300, 1)], [(100, 50, 150, 1), (300, 50, 150, 1)]
        found, sure = ruler.snap([92, 57, 311, 141], level, upright, 25)
        self.assertEqual((found, sure), ([100, 50, 300, 150], [True] * 4))
        found, sure = ruler.snap([600, 400, 700, 500], level, upright, 25)
        self.assertEqual((found, sure), ([600, 400, 700, 500], [False] * 4))


    def test_a_number_in_a_gap_of_its_line_and_a_callout(self):
        level = [(100, 50, 140, 1), (100, 180, 250, 1)]
        upright = [(50, 90, 110, 1), (250, 90, 110, 1)]
        found = ruler.spans([{"text": "400", "box_px": [145, 92, 175, 108]}], level, upright)
        self.assertIn((400.0, 0, 100, 50, 250), found)
        self.assertEqual(ruler.callout([{"text": "6-230 HOLES"}], 6, 24.0), 23.0)
        self.assertEqual(ruler.callout([{"text": "4×Φ18"}], 4, 17.0), 18.0)
        self.assertIsNone(ruler.callout([{"text": "4×Φ18"}], 6, 17.0))
        self.assertEqual(ruler.declared([{"text": "SCALE 1:20"}]), 20)


class SettleTests(unittest.TestCase):
    def test_parts_that_run_into_each_other_are_cut_to_fit(self):
        leg = {"id": "P2", "kind": "CYLINDER", "name": "leg", "label": "支腿", "axis": "Z", "x": 0, "y": 0, "z": 100, "diameter": 60, "length": 120}
        inside = box("P3", -50, -50, 20, 50, 50, 40, "里面的块")
        rough = plan(box("P1", -300, -200, 0, 300, 200, 100, "底座"), leg, inside)
        with tempfile.TemporaryDirectory() as folder:
            fitted, notes = cad_settle.run(rough, Path(folder))
        kept = {p["id"] for p in fitted["primitives"] if not p["negative"]}
        self.assertEqual((kept, notes), ({"P1", "P2", "P3"}, []))
        self.assertTrue(any(p["negative"] and p["label"] == "贴合切口" for p in fitted["primitives"]))
        self.assertIsNone(plan_review.build_error(fitted))


if __name__ == "__main__":
    unittest.main()
