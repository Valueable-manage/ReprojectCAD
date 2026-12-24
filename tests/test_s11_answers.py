"""What stops a bad plan, and how short answers of the AI are read."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from core import ai_planner, jobs, plan as planlib, plan_review, review_route
from core.paths import ROOT
from tests.test_s10_ai_review import K, SLANTED, VIEWS, box, flawed, good, plan, web

TWISTED = [[-300, 0], [-290, 0], [-290, 100], [-280, 105], [-200, 20], [-200, 0]]      # like the plate that cost a real run


class GateTests(unittest.TestCase):
    def test_an_outline_that_folds_over_itself_is_found_and_repaired_or_taken_out(self):
        twisted = plan(box("P1", -300, -200, 100, 300, 200, 110), web("P2", 0, TWISTED))
        self.assertEqual(list(plan_review.broken(twisted)), ["P2"])
        self.assertIsNotNone(plan_review.build_error(twisted))
        fixed, notes = plan_review.mend(twisted)
        self.assertEqual((plan_review.build_error(fixed), len(notes)), (None, 1))
        self.assertIn("P1", {p["id"] for p in fixed["primitives"]})
        self.assertEqual(plan_review.mend(good())[1], [])

    def test_a_change_that_cannot_be_built_is_refused_however_well_it_scores(self):
        start = flawed()
        findings = plan_review.review(start, VIEWS, K)
        bow = [[-350, 0], [350, 0], [300, 100], [-300, 100], [-350, 0], [-340, 50]]
        answer = {"changes": [{"remove": ["P2", "P3"], "add": [web("P2", -150, bow), web("P3", 150, SLANTED)], "reason": "坏轮廓"}]}
        result, _, _, log = plan_review.improve(start, answer, findings, VIEWS, K)
        self.assertEqual((result, [r["accepted"] for r in log]), (start, [False]))
        self.assertIn("建不成", log[0]["why"])

    def test_printed_sizes_are_kept(self):
        sizes = plan_review.printed_sizes(["2-90x90x10 LINERS", "DECK COAMING: 100X8 F.B.", "900"])
        self.assertEqual([(s["pair"], s["thickness"], s["count"]) for s in sizes], [((90, 90), 10, 2)])
        pads = plan(box("A", 0, 0, 0, 90, 90, 6, "垫片"), box("B", 200, 0, 0, 290, 90, 6, "垫片"), box("C", 0, 200, 0, 500, 208, 100, "围板"))
        fixed, notes = plan_review.keep_printed(pads, sizes)
        self.assertEqual([planlib.bounds(p)[1][2] for p in fixed["primitives"]], [10, 10, 100])
        self.assertEqual(len(notes), 1)
        bent = copy.deepcopy(fixed)
        bent["primitives"][0].update(ylen=40)
        self.assertIn("90x90x10", plan_review._refusal(fixed, bent, sizes))
        self.assertIsNone(plan_review._refusal(fixed, fixed, sizes))

    def test_one_bad_part_does_not_cost_the_model(self):
        broken = plan_review.separate(good())[0]
        broken["primitives"] += plan(box("X", 400, 0, 0, 410, 10, 10), web("Y", 60, [[400, 0], [410, 0], [410, 50], [405, -20]]))["primitives"][1:]
        with tempfile.TemporaryDirectory() as root:
            job = NS(dir=Path(root), meta={"ai_review": {"settled": [], "notes": [], "open": []}}, cancelled=lambda: False, log=lambda *a: None)
            cad, built = jobs._build_reviewed(job, broken, {"page": {"id": "p"}}, {"assembly": {"id": "a", "name": "座"}},
                                              {"views": VIEWS, "scale": {"k": K}})
            self.assertEqual(cad["status"], "verified")
            self.assertIsNone(plan_review.build_error(built))
            self.assertNotIn("cad_error", job.meta["ai_review"])
            self.assertTrue(job.meta["ai_review"]["notes"])


class ChooseTests(unittest.TestCase):
    SETTINGS = {"ai": {"openai_api_key": "k", "openai_base_url": "https://api.deepseek.com", "openai_model": "deepseek-flash"}}

    def client(self, *replies):
        sent, replies = [], list(replies)

        def create(**kwargs):
            sent.append(kwargs)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        client = NS(chat=NS(completions=NS(create=create)))
        client.with_options = lambda **k: client
        return client, sent

    def test_strict_tool_call(self):
        reply = NS(usage=NS(prompt_tokens=10, completion_tokens=2, total_tokens=12), choices=[NS(message=NS(content=None, tool_calls=[
            NS(function=NS(arguments='{"marks": {"L1": "腹板"}}'))]))])
        client, sent = self.client(reply)
        with patch.object(ai_planner, "_client", lambda s: client):
            out = ai_planner.choose(self.SETTINGS, "?", [], {"type": "object"})
        self.assertEqual((out["answer"], out["strict"], out["usage"]["total_tokens"]), ({"marks": {"L1": "腹板"}}, True, 12))
        self.assertTrue(sent[0]["tools"][0]["function"]["strict"])

    def test_plain_json_when_the_strict_mode_is_refused(self):
        try:
            import httpx
        except ModuleNotFoundError:
            import httpx2 as httpx
        import openai
        refusal = openai.BadRequestError("no strict", response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)
        stream = iter([NS(usage=None, choices=[NS(delta=NS(content='{"marks": {"L1": "肘板"}}'), finish_reason="stop")])])
        client, sent = self.client(refusal, stream)
        with patch.object(ai_planner, "_client", lambda s: client):
            out = ai_planner.choose(self.SETTINGS, "?", [], {"type": "object"})
        self.assertEqual((out["answer"]["marks"], out["strict"], len(sent)), ({"L1": "肘板"}, False, 2))

    def test_the_official_model_name_can_see(self):
        self.assertTrue(ai_planner.vision_ok(self.SETTINGS["ai"]))


if __name__ == "__main__":
    unittest.main()
