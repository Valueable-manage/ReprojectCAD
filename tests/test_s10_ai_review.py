"""The AI models, the program measures: findings, single corrections, rescue of bad answers, solids."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from core import ai_planner, jobs, plan as planlib, plan_review, review_route


def box(pid, x0, y0, z0, x1, y1, z1, label="板"):
    return {"id": pid, "kind": "BOX", "label": label, "x0": x0, "y0": y0, "z0": z0, "x1": x1, "y1": y1, "z1": z1}


def web(pid, y, points):
    return {"id": pid, "kind": "EXTRUSION", "label": "腹板", "plane": "XZ", "from": y - 5, "to": y + 5, "points": points}


STRAIGHT = [[-300, 0], [300, 0], [300, 100], [-300, 100]]
SLANTED = [[-350, 0], [350, 0], [300, 100], [-300, 100]]


def plan(*rows):
    data = planlib.from_absolute({"part_name": "座", "equipment_name": "SEAT", "primitives": list(rows)})
    return planlib.normalize(data)


def good():
    return plan(box("P1", -300, -200, 100, 300, 200, 110, "座板"), web("P2", -150, SLANTED), web("P3", 150, SLANTED),
                box("P4", -300, -5, 0, 300, 5, 100, "中间腹板"),
                {"id": "H1", "kind": "CYLINDER", "negative": True, "owner": "P1", "axis": "Z", "x": 250, "y": 100, "z": 105,
                 "diameter": 20, "length": 20})


def flawed():
    return plan(box("P1", -300, -200, 100, 300, 200, 110, "座板"), web("P2", -150, STRAIGHT), web("P3", 150, STRAIGHT),
                {"id": "H1", "kind": "CYLINDER", "negative": True, "owner": "P1", "axis": "Z", "x": 250, "y": 100, "z": 105,
                 "diameter": 20, "length": 20})


def edge(x0, y0, x1, y1, line="visible"):
    return {"a": [x0, y0], "b": [x1, y1], "length": abs(x1 - x0) + abs(y1 - y0), "line": line}


VIEWS = [
    {"label": "俯视图", "role": "top", "origin_paper": [50, 50], "bbox_paper": [0, 0, 100, 100], "contours": [], "dims": [
        {"ok": True, "axis": "h", "text": "600", "from": [-300, -200], "to": [300, -200]}],
     "shapes": {"rectangles": [{"id": "R1", "min": [-300, -200], "max": [300, 200]}], "circles": [{"centre": [250, 100], "diameter": 20}],
                "plates_edge_on": [edge(-350, -150, 350, -150), edge(-350, 150, 350, 150), edge(-300, 0, 300, 0, "hidden")]}},
    {"label": "剖面 A-A", "role": "section", "origin_paper": [50, 150], "bbox_paper": [0, 140, 100, 200], "contours": [], "dims": [],
     "shapes": {"axis": "X", "plates_edge_on": [edge(-300, 105, 300, 105)],
                "slanted_lines": [{"a": [-350, 0], "b": [-300, 100]}, {"a": [350, 0], "b": [300, 100]}]}}]
K = 10


class ReviewTests(unittest.TestCase):
    def test_a_correct_model_has_no_findings(self):
        passed = []
        self.assertEqual(plan_review.review(good(), VIEWS, K, passed), [])
        self.assertIn("dimension", {r["kind"] for r in passed})

    def test_missing_plate_and_slanted_ends_are_found(self):
        kinds = [f["kind"] for f in plan_review.review(flawed(), VIEWS, K)]
        self.assertEqual(kinds.count("slanted"), 2)
        self.assertEqual(kinds.count("plate"), 3)

    def test_a_missing_hole_and_an_invented_plate_are_found(self):
        broken = good()
        broken["primitives"] = [p for p in broken["primitives"] if not p["negative"]]
        self.assertEqual([f["kind"] for f in plan_review.review(broken, VIEWS, K)], ["circle"])
        invented = good()
        invented["primitives"] += plan(box("X", -300, 60, 0, 300, 70, 90))["primitives"]
        self.assertEqual([f["kind"] for f in plan_review.review(invented, VIEWS, K)], ["not_drawn"])

    def test_only_corrections_that_fit_the_drawing_better_are_kept(self):
        start = flawed()
        findings = plan_review.review(start, VIEWS, K)
        answer = {"changes": [
            {"remove": ["P2", "P3"], "add": [web("P2", -150, SLANTED), web("P3", 150, SLANTED)], "reason": "斜切"},
            {"remove": ["P1"], "add": [], "reason": "删座板"},
            {"remove": [], "add": [box("X", -300, 60, 0, 300, 70, 90)], "reason": "多加板"},
            {"remove": [], "add": [{"id": "Y", "kind": "BOX", "x0": "?"}], "reason": "坏数据"}, "坏行", {}],
            "not_part": [{"finding": "F99", "reason": "没有这一条"}, None]}
        result, rest, settled, log = plan_review.improve(start, answer, findings, VIEWS, K)
        self.assertEqual([r["reason"] for r in log if r["accepted"]], ["斜切"])
        self.assertEqual([f["kind"] for f in rest], ["plate"])
        self.assertEqual(settled, {})
        self.assertIn("P1", {p["id"] for p in result["primitives"]})

    def test_plates_running_through_each_other_are_interrupted(self):
        crossing = plan(box("A", -100, -5, 0, 100, 5, 50), box("B", -5, -100, 0, 5, 100, 50))
        result, notes = plan_review.separate(crossing)
        self.assertEqual((len(result["primitives"]), len(notes)), (3, 1))
        self.assertEqual(plan_review.separate(result)[1], [])

    def test_slanted_plates_crossing_a_web_are_interrupted(self):
        # the slope of one plate passes the corner of the other: only one of the two shadows sees it
        rows = [web("A", 0, [[-100, 0], [100, 0], [50, 100], [-50, 100]])]
        for n, x in enumerate((-80, -55, 0, 52, 96)):
            rows.append(box(f"B{n}", x - 5, -100, 60, x + 5, 100, 100))
            rows.append({"id": f"C{n}", "kind": "EXTRUSION", "label": "肘板", "plane": "YZ", "from": x - 3, "to": x + 3,
                         "points": [[-60, 0], [4, 0], [4, 20], [-60, 50]]})
        result, _ = plan_review.separate(plan(*rows))
        solids = result["primitives"]
        self.assertFalse([1 for n, a in enumerate(solids) for b in solids[n + 1:] if plan_review._clash(a, b, 0.01)])

    def test_a_change_without_content_is_an_answer_too(self):
        findings = plan_review.review(flawed(), VIEWS, K)
        _, _, settled, log = plan_review.improve(flawed(), {"changes": [{"finding": ["F1"], "remove": [], "add": [], "reason": "船体线"}]},
                                                 findings, VIEWS, K)
        self.assertEqual((settled, log), ({findings[0]["message"]: "船体线"}, []))

    def test_absolute_form_is_reversible(self):
        source = good()["primitives"]
        back = {p["id"]: p for p in planlib.from_absolute({"primitives": [planlib.to_absolute(p) for p in source]})["primitives"]}
        for p in source:
            for a, b in zip(planlib.bounds(p), planlib.bounds(back[p["id"]])):
                for x, y in zip(a, b):
                    self.assertAlmostEqual(x, y, 1)

    def test_solids_are_built_and_compared(self):
        for source, status in ((good(), "passed"), (flawed(), "failed")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as root:
                source, _ = plan_review.separate(source)
                cad, report = review_route.build(Path(root), source, {"page": {"id": "p"}}, {"id": "a", "name": "座"}, VIEWS, K, {},
                                                 cancelled=lambda: False)
                self.assertEqual(cad["step_roundtrip"]["status"], "verified")
                self.assertEqual(report["status"], status)
                self.assertTrue((Path(root) / "model.step").is_file())


class LoopTests(unittest.TestCase):
    def run_loop(self, answers):
        with tempfile.TemporaryDirectory() as root:
            job = NS(dir=Path(root), meta={}, cancelled=lambda: False, log=lambda *a: None)
            with patch.object(ai_planner, "correct_plan", side_effect=answers) as call:
                result = jobs._review_plan(job, {"ai": {"openai_model": "m"}}, "openai", {**flawed(), "summary": "s"},
                                           {"views": VIEWS, "scale": {"k": K}}, [{"t": "L", "s": "v", "p": [15, 150, 20, 160]}], [], 3, None)
            return result, job.meta["ai_review"], call.call_count

    def test_rounds_stop_when_everything_fits(self):
        first = {"changes": [{"remove": ["P2", "P3"], "add": [web("P2", -150, SLANTED), web("P3", 150, SLANTED)], "reason": "斜切"}]}
        second = {"changes": [{"add": [box("P4", -300, -5, 0, 300, 5, 100)], "reason": "补板"}]}
        result, record, calls = self.run_loop([first, second])
        self.assertEqual((record["after"], record["open"], calls), (0, [], 2))
        self.assertEqual(result["summary"], "s")

    def test_a_failed_round_keeps_the_plan(self):
        result, record, calls = self.run_loop([ai_planner.AIError("坏答案", raw="x")])
        self.assertEqual((calls, len(result["primitives"]), record["rounds"][0]["error"]), (1, 4, "坏答案"))
        self.assertEqual(len(record["open"]), 5)

    def test_useless_answers_end_the_loop(self):
        for answer in ({}, {"changes": None, "not_part": 3}, {"changes": [{"remove": ["P1"], "reason": "删"}]}):
            with self.subTest(answer=answer):
                self.assertEqual(self.run_loop([answer])[2], 1)


class AnswerTests(unittest.TestCase):
    def test_reasoning_switch_uses_the_name_of_each_provider(self):
        ai = lambda url, model, on=False: {"openai_base_url": url, "openai_model": model, "openai_thinking": on}
        options = ai_planner.thinking_options(ai("https://api.deepseek.com", "deepseek-flash"))
        self.assertEqual((options["extra_body"], options["max_tokens"]), ({"thinking": {"type": "disabled"}}, ai_planner.MAX_ANSWER))
        self.assertEqual(ai_planner.thinking_options(ai("https://dashscope.aliyuncs.com/v1", "deepseek-v4.1-flash")),
                         {"extra_body": {"enable_thinking": False}})
        self.assertEqual(ai_planner.thinking_options(ai("https://api.openai.com/v1", "gpt")), {})

    def ask(self, *replies, thinking=False):
        sent = []

        def create(**kwargs):
            sent.append(kwargs)
            text, finish = replies[len(sent) - 1]
            return iter([NS(usage=None, choices=[NS(delta=NS(content=text), finish_reason=finish)]),
                         NS(usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15), choices=[])])
        ai = {"openai_api_key": "k", "openai_base_url": "https://api.deepseek.com", "openai_model": "deepseek-flash", "openai_thinking": thinking}
        client = NS(chat=NS(completions=NS(create=create)))
        return ai_planner._ask(client, ai, [], None), sent

    def test_a_cut_off_answer_keeps_its_complete_entries(self):
        text = json.dumps({"primitives": [{"id": "P1", "pos": [1, 2, 3]}, {"id": "P2"}]})[:-6]
        data, _ = self.ask((text, "length"))
        self.assertEqual(([p["id"] for p in data["primitives"]], data["truncated"]), (["P1"], True))

    def test_reasoning_that_uses_up_the_limit_is_switched_off(self):
        data, sent = self.ask(("", "length"), ('{"primitives": []}', "stop"), thinking=True)
        self.assertEqual([k["extra_body"]["thinking"]["type"] for k in sent], ["enabled", "disabled"])
        self.assertEqual(data["usage"]["total_tokens"], 30)

    def test_nothing_usable_is_reported_with_its_cost(self):
        with self.assertRaisesRegex(ai_planner.AIError, "截断") as error:
            self.ask(("", "length"))
        self.assertEqual(error.exception.usage["total_tokens"], 15)

    def test_small_slips_in_the_json_are_read(self):
        self.assertEqual(ai_planner._extract_json('```json\n{"a": [1, 2,],}\n```'), {"a": [1, 2]})


if __name__ == "__main__":
    unittest.main()
