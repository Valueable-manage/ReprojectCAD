"""The AI works with tools: what it may do, how often, and what becomes of its model."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from core import agent, ai_planner, cad_runtime, cad_settle, modeling_plan, plan as planlib, pml, review_route, shapes
from core.cad_worker import _primitive, _solid
from tests.test_s13_general import Sheet
from tests.unseen import generate

GLM = {"ai": {"openai_api_key": "k", "openai_base_url": "https://open.bigmodel.cn/api/paas/v4/", "openai_model": "glm-5.3-flash"}}


def call(name, args, n=0):
    return {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}}


class ShapeTests(unittest.TestCase):
    PARTS = [
        {"id": "A", "name": "a", "shape": "cylinder", "x": [0, 100], "y": 0, "z": 50, "d": 80, "inner": 60},
        {"id": "B", "name": "b", "shape": "pipe", "path": [[0, 0, 200], [100, 0, 200], [100, 80, 200], [100, 80, 300], [20, 80, 300]], "d": 20, "bend": 30},
        {"id": "C", "name": "c", "shape": "turned", "axis": "y", "x": 300, "z": 0, "steps": [[0, 50], [20, 50], [20, 80], [60, 80], [90, 0]]},
        {"id": "D", "name": "d", "shape": "plate", "plane": "xz", "points": [[0, -60], [100, -60], [60, -10], [0, -10]], "y": [-5, 5]},
        {"id": "E", "name": "e", "shape": "cylinder", "z": [400, 410], "x": 0, "y": 0, "d": 100},
        {"id": "F", "name": "f", "shape": "cylinder", "z": [400, 410], "x": 40, "y": 0, "d": 8, "cut_from": ["E"], "ring": {"n": 8, "axis": "z", "center": [0, 0]}},
    ]

    def test_every_shape_is_the_same_solid_in_the_plan_and_in_the_kernel(self):
        plan, of, notes = shapes.to_plan(self.PARTS, "t")
        self.assertEqual(notes, [])
        model = review_route.model(plan, "p", {"id": "a"})
        self.assertEqual(model["precheck"]["status"], "ready")
        self.assertEqual(sum(of[p["id"]] == "F" for p in plan["primitives"]), 8)
        cq, made = cad_runtime.load(), {}
        for p, op in zip(plan["primitives"], model["operations"]):
            solid = _solid(_primitive(cq, op["geometry"]))
            box, (lo, hi) = solid.BoundingBox(), planlib.bounds(p)
            for a, b in zip((box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax), (*lo, *hi)):
                self.assertAlmostEqual(a, b, delta=0.05, msg=p["id"])
            made.setdefault(of[p["id"]], []).append(solid)
        # the pieces of a pipe meet end to end
        for one, two in zip(made["B"], made["B"][1:]):
            self.assertLess(one.distance(two), 1e-6)
            self.assertLess(one.intersect(two).Volume(), 1e-3)
        self.assertEqual(len(made["B"][0].fuse(*made["B"][1:]).Solids()), 1)

    def test_a_cone_points_the_same_way_in_the_macro(self):
        plan, _, _ = shapes.to_plan([{"id": "K", "name": "k", "shape": "cone", "x": 0, "y": [0, 50], "z": 0, "d": 100, "d2": 40}], "t")
        macro = pml.generate(plan, site="S", zone="Z")["macro"]
        # local Z of this frame is south: the end at y = 0 is the top
        self.assertIn("DTOP 100mm DBOT 40mm HEIG 50mm", macro)
        self.assertIn("Z IS S", macro)

    def test_what_cannot_be_built_is_explained(self):
        for part, word in (({"shape": "box", "x": [0, 1], "y": 3, "z": [0, 1]}, "y"), ({"shape": "cylinder", "x": [0, 1], "y": [0, 1], "z": 0, "d": 3}, "轴向"),
                           ({"shape": "pipe", "path": [[0, 0, 0], [10, 10, 0]], "d": 2}, "平行"), ({"shape": "ball"}, "形状"),
                           ({"shape": "plate", "plane": "xy", "points": [[0, 0], [1, 1], [1, 0], [0, 1]], "z": [0, 1]}, "相交")):
            with self.assertRaisesRegex(shapes.ShapeError, word):
                shapes.compile_part({"id": "Q", "name": "q", **part})

    def test_what_follows_from_the_rest_need_not_be_said(self):
        """A shape that was left out is known from its fields: a good part is not refused for that."""
        for p in self.PARTS:
            short = {k: v for k, v in p.items() if k not in ("shape", "plane")}
            self.assertEqual(shapes.compile_part(shapes.complete(short)), shapes.compile_part(p), p["id"])
        self.assertEqual(shapes.complete({"x": [0, 1], "y": [0, 1], "z": [0, 1]})["shape"], "box")
        self.assertEqual(shapes.complete({"x": 0, "y": 0, "z": [0, 1], "d": 5, "d2": 0})["shape"], "cone")

    def test_parts_may_run_into_each_other(self):
        """A pipe goes into its vessel: nothing is cut away or taken out because of that."""
        plan, _, _ = shapes.to_plan([{"id": "V", "name": "v", "shape": "cylinder", "x": [0, 300], "y": 0, "z": 0, "d": 200, "inner": 190},
                                     {"id": "N", "name": "n", "shape": "cylinder", "x": 150, "y": 0, "z": [20, 160], "d": 40, "inner": 34}], "t")
        plan["overlap"] = True
        with tempfile.TemporaryDirectory() as folder:
            kept, notes = cad_settle.run(plan, Path(folder))
            self.assertEqual((notes, len(kept["primitives"])), ([], 4))
            path = Path(folder) / "plan.json"
            path.write_text(json.dumps(review_route.model(kept, "p", {"id": "a"})), encoding="utf-8")
            with self.assertRaises(cad_runtime.CadError):
                (Path(folder) / "a").mkdir()
                cad_runtime.run(path, Path(folder) / "a", origin="drawing", cancelled=lambda: False)
            (Path(folder) / "b").mkdir()
            self.assertEqual(cad_runtime.run(path, Path(folder) / "b", origin="drawing", cancelled=lambda: False, overlap=True)["status"], "verified")


class LoopTests(unittest.TestCase):
    def play(self, seed, script):
        """Run the loop on a random sheet with scripted answers: script(sheet, n) -> [(tool, args)] or a text."""
        sent = []
        with tempfile.TemporaryDirectory() as folder:
            sheet = Sheet(seed, folder)
            fresh = agent.Bench(sheet.bench.path, sheet.page["texts"])

            def ask(messages):
                sent.append([dict(m) for m in messages])
                answer = script(sheet, len(sent) - 1)
                if isinstance(answer, Exception):
                    raise answer
                if answer == "CUT":
                    return {"role": "assistant", "content": "", "reasoning_content": "想" * 5000}, {"finish": "cut"}
                if isinstance(answer, str):
                    return {"role": "assistant", "content": answer}, {}
                return {"role": "assistant", "content": "", "reasoning_content": f"r{len(sent)}", "tool_calls": [call(*c, n) for n, c in enumerate(answer)]}, {}
            session = agent.run(GLM, fresh, record=lambda *a: None, cancelled=lambda: False, log=lambda *a: None, ask=ask)
        return session, sent

    @staticmethod
    def views(sheet):
        return ("set_views", {"views": generate.boxes(sheet.page, 0, first_angle=sheet.bench.views["side"].looks == "left")})

    def test_a_whole_run(self):
        def script(s, n):
            return [[self.views(s)], [("look", {"view": "front"}), ("measure", {"view": "top"})], [("build", {"parts": s.parts()})], [("view3d", {})],
                    [("finish", {"name": "件", "summary": "", "not_built": [{"name": "件Q", "why": "没有尺寸"}]})]][min(n, 4)]
        session, sent = self.play(300, script)
        self.assertIsNotNone(session.done)
        self.assertEqual((session.builds, session.checks), (1, 1))
        self.assertGreater(min(session.state["views"].values()), 0.85)
        self.assertIn("没有建「件Q」：没有尺寸", agent.open_points(session))
        last = sent[-1]
        # the reasoning goes back unchanged, every call has its answer, pictures come as pictures
        self.assertEqual([m["reasoning_content"] for m in last if m["role"] == "assistant"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(sum(m["role"] == "tool" for m in last), 5)
        self.assertTrue(any(c["type"] == "image_url" for m in last if isinstance(m["content"], list) for c in m["content"]))

    def test_the_number_of_rounds_is_limited(self):
        def stubborn(s, n):
            return [self.views(s)] if n == 0 else [("build", {"parts": s.parts()[:1]})]
        session, sent = self.play(300, stubborn)
        self.assertLessEqual(session.builds, agent.BUILDS)
        self.assertLess(len(sent), 12)                                          # no better several times in a row: it ends there
        self.assertIn("没有自己收尾", "".join(agent.open_points(session)))

        def looker(s, n):
            return [[self.views(s)], [("build", {"parts": s.parts()})]][n] if n < 2 else [("look", {"view": "front"})]
        session, sent = self.play(300, looker)
        self.assertEqual(len(sent), agent.CALLS)
        self.assertLessEqual(sum(c["type"] == "image_url" for m in sent[-1] if isinstance(m["content"], list) for c in m["content"]), agent.PICTURES + 4)

    def test_looking_without_building_is_told(self):
        def script(s, n):
            return [self.views(s)] if n == 0 else [("look", {"view": "front"})] if n < 9 else ai_planner.AIError("断线")
        said = []
        with self.assertRaises(ai_planner.AIError):
            self.play(300, lambda s, n: said.append(1) or script(s, n))
        self.assertEqual(len(said), 10)

        def slow(s, n):
            return script(s, n) if n < 8 else [("build", {"parts": s.parts()})] if n == 8 else [("finish", {"name": "件", "summary": ""})]
        _, sent = self.play(300, slow)
        self.assertEqual(sum("还没有建任何零件" in str(m["content"]) for m in sent[-1] if m["role"] == "tool"), len(range(agent.START, 9, 2)))

    def test_a_step_that_was_cut_goes_on_with_what_is_sure(self):
        def script(s, n):
            return [[self.views(s)], "CUT", [("build", {"parts": s.parts()})], [("finish", {"name": "件", "summary": ""})]][n]
        session, sent = self.play(300, script)
        self.assertIsNotNone(session.done)
        self.assertIn("被打断了", sent[2][-1]["content"])

    def test_done_too_early_is_sent_back_twice_and_then_accepted(self):
        def script(s, n):
            return [[self.views(s)], [("build", {"parts": s.parts()[:1]})]][n] if n < 2 else [("finish", {"name": "件", "summary": ""})]
        session, sent = self.play(301, script)
        self.assertEqual(session.checks, agent.CHECKS)
        self.assertEqual(sum("先别结束" in str(m["content"]) for m in sent[-1] if m["role"] == "tool"), agent.CHECKS - 1)
        self.assertTrue(any("没有对应的零件" in q for q in agent.open_points(session)))

    def test_the_best_model_is_kept(self):
        def script(s, n):
            return [[self.views(s)], [("build", {"parts": s.parts()})], [("build", {"remove": [p["id"] for p in s.parts()[1:]]})], ai_planner.AIError("断线")][n]
        session, _ = self.play(300, script)
        self.assertGreater(min(session.state["views"].values()), 0.85)
        self.assertGreater(len(session.bench.parts), 1)

    def test_the_person_can_take_what_there_is(self):
        wanted = []

        def script(s, n):
            if n == 2:
                wanted.append(True)
                raise agent.Cancelled()                                         # what the open request does when it is told to stop
            return [[self.views(s)], [("build", {"parts": s.parts()})]][n]
        with patch.object(agent, "run", lambda *a, _run=agent.run, **k: _run(*a, **k, enough=lambda: bool(wanted))):
            session, _ = self.play(300, script)
        self.assertGreater(min(session.state["views"].values()), 0.85)
        self.assertIn("提前结束", "".join(agent.open_points(session)))

    def test_a_side_view_needs_to_say_where_the_front_is(self):
        with tempfile.TemporaryDirectory() as folder:
            s = Sheet(300, folder)
            views = generate.boxes(s.page, 0, first_angle=False)
            side = next(v for v in views if v["looks"] == "side")
            facing = {}
            for where in ("left", "right"):
                side["front_at"] = where
                s.session.call("set_views", {"views": views})
                facing[where] = s.bench.views["side"].right
            self.assertEqual(facing, {"left": (1, 1), "right": (1, -1)})
            del side["front_at"]
            self.assertIn("front_at", s.session.call("set_views", {"views": views})[0])

    def test_nonsense_is_answered_and_nothing_built_is_an_error(self):
        def script(s, n):
            return [[("build", {"parts": []})], [("fly", {})], [("build", "{\"parts\": [")], [self.views(s)], [("build", {"parts": [{"id": "A", "shape": "ball"}, 3]})],
                    [("look", {"view": "nowhere"})]][n] if n < 6 else "没有了"
        sent = []
        with self.assertRaises(agent.NoModel):
            _, sent = self.play(300, script)

    def test_no_model_at_all_reports_the_reason_of_the_provider(self):
        with self.assertRaisesRegex(ai_planner.AIError, "余额"):
            self.play(300, lambda s, n: ai_planner.AIError("余额不足"))


class SizeTests(unittest.TestCase):
    def test_a_detailed_model_is_not_refused_for_its_number_of_parts(self):
        box = lambda n: {"id": f"P{n}", "kind": "BOX", "name": f"b{n}", "label": f"b{n}", "negative": False, "owner": "", "axis": "Z", "pos": [n * 20.0, 0.0, 5.0],
                         "xlen": 10.0, "ylen": 10.0, "zlen": 10.0}
        data = review_route.model({"part_name": "t", "primitives": [box(n) for n in range(600)]}, "page", {"id": "A"})
        self.assertEqual((data["precheck"]["status"], len(data["parts"])), ("ready", 600))

class ConverseTests(unittest.TestCase):
    def client(self, *replies):
        sent, replies = [], list(replies)

        def create(**kwargs):
            sent.append(kwargs)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return iter(reply)
        return NS(chat=NS(completions=NS(create=create))), sent

    @staticmethod
    def chunk(content=None, thought=None, calls=None, finish=None, usage=None):
        delta = NS(content=content, tool_calls=calls, reasoning_content=thought)
        return NS(usage=usage, choices=[NS(delta=delta, finish_reason=finish)])

    def test_a_tool_call_comes_in_pieces(self):
        piece = lambda name, args, id_=None: [NS(index=0, id=id_, function=NS(name=name, arguments=args))]
        client, sent = self.client([self.chunk(thought="想"), self.chunk(thought="想"), self.chunk(calls=piece("look", '{"vi', "x1")), self.chunk(calls=piece(None, 'ew": "a"}')),
                                    self.chunk(finish="tool_calls", usage=NS(prompt_tokens=1000, completion_tokens=100, total_tokens=1100))])
        with patch.object(ai_planner, "_client", lambda s: client):
            message, info = ai_planner.converse(GLM, [], agent.TOOLS)
        self.assertEqual(message["reasoning_content"], "想想")
        self.assertEqual(message["tool_calls"][0]["function"], {"name": "look", "arguments": '{"view": "a"}'})
        self.assertAlmostEqual(info["cost_usd"], 0.0002)
        self.assertEqual(sent[0]["extra_body"], {"thinking": {"type": "enabled", "clear_thinking": False}, "reasoning_effort": "low"})

    def test_thinking_without_an_end_is_cut_and_cancelling_works_at_once(self):
        import time

        def endless():
            while True:
                time.sleep(0.02)
                yield self.chunk(thought="想")
        client, _ = self.client(endless())
        with patch.object(ai_planner, "_client", lambda s: client):
            message, info = ai_planner.converse(GLM, [], agent.TOOLS, patience=0.4)
        self.assertEqual(info["finish"], "cut")
        self.assertTrue(message["reasoning_content"])

        def silent():
            time.sleep(30)
            yield self.chunk(thought="想")
        client, _ = self.client(silent())
        begun = time.monotonic()
        with patch.object(ai_planner, "_client", lambda s: client), self.assertRaises(agent.Cancelled):
            ai_planner.converse(GLM, [], agent.TOOLS, stop=lambda: time.monotonic() - begun > 0.5)
        self.assertLess(time.monotonic() - begun, 3)

    def test_a_dead_connection_is_asked_again(self):
        import time

        def dead():
            time.sleep(20)
            yield None
        client, sent = self.client(dead(), [self.chunk(content="好", finish="stop")])
        told = []
        with patch.object(ai_planner, "_client", lambda s: client), patch.object(ai_planner, "SILENT", 0.5):
            message, _ = ai_planner.converse(GLM, [], agent.TOOLS, on_wait=told.append)
        self.assertEqual((message["content"], len(sent), len(told)), ("好", 2, 1))

    def test_openai_reasoning_models_use_the_responses_address(self):
        class Item(NS):
            def model_dump(self, **_):
                return dict(self.__dict__)
        thought = Item(type="reasoning", id="r1", summary=[], encrypted_content="secret")
        look = Item(type="function_call", id="f1", call_id="c1", name="look", arguments='{"view": "a"}')
        events = [NS(type="response.created"), NS(type="response.output_item.done", output_index=0, item=thought),
                  NS(type="response.output_item.added", output_index=1, item=NS(type="function_call", call_id="c1", name="look")),
                  NS(type="response.function_call_arguments.delta", output_index=1, delta='{"view": '),
                  NS(type="response.function_call_arguments.delta", output_index=1, delta='"a"}'),
                  NS(type="response.output_item.done", output_index=1, item=look),
                  NS(type="response.completed", response=NS(usage=NS(input_tokens=1000, output_tokens=100, total_tokens=1100)))]
        sent = []
        client = NS(responses=NS(create=lambda **k: (sent.append(k), iter(events))[1]))
        gpt = {"ai": {"openai_api_key": "k", "openai_base_url": "https://api.openai.com/v1", "openai_model": "gpt-6-luna"}}
        talk = [{"role": "system", "content": "s"}, {"role": "user", "content": agent._content("t", [("图", {"media_type": "image/png", "data": "AA"})])}]
        with patch.object(ai_planner, "_client", lambda s: client):
            message, info = ai_planner.converse(gpt, talk, agent.TOOLS)
            ai_planner.converse(gpt, [*talk, message, {"role": "tool", "tool_call_id": "c1", "content": "ok"}], agent.TOOLS)
        self.assertEqual(message["tool_calls"], [{"id": "c1", "type": "function", "function": {"name": "look", "arguments": '{"view": "a"}'}}])
        self.assertEqual((info["finish"], info["usage"]["input_tokens"]), ("stop", 1000))
        self.assertEqual((sent[0]["reasoning"], sent[0]["store"]), ({"effort": "low"}, False))
        self.assertEqual(sent[0]["input"][1]["content"][2]["image_url"], "data:image/png;base64,AA")
        self.assertEqual([i["type"] for i in sent[1]["input"][2:]], ["reasoning", "function_call", "function_call_output"])
        self.assertEqual([ai_planner.uses_responses(x["ai"]) for x in (gpt, GLM)], [True, False])
        self.assertFalse(ai_planner.uses_responses({**gpt["ai"], "openai_model": "gpt-4o"}))

    def test_a_gpt_behind_another_address_goes_on_without_reasoning(self):
        try:
            import httpx
        except ModuleNotFoundError:
            import httpx2 as httpx
        import openai
        refusal = openai.BadRequestError("function tools conflict with the default 'reasoning_effort'", response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)
        client, sent = self.client(refusal, [self.chunk(content="好", finish="stop")])
        with patch.object(ai_planner, "_client", lambda s: client):
            message, _ = ai_planner.converse({"ai": {"openai_base_url": "https://gateway.example/v1", "openai_model": "gpt-6-luna"}}, [], agent.TOOLS)
        self.assertEqual((message["content"], sent[1]["reasoning_effort"]), ("好", "none"))

    def test_glm_never_gets_the_switch_it_refuses(self):
        self.assertTrue(ai_planner.vision_ok(GLM["ai"]))
        self.assertFalse(ai_planner.vision_ok({"openai_model": "glm-5.3"}))
        self.assertEqual(ai_planner.thinking_options(GLM["ai"], on=False)["extra_body"]["thinking"]["type"], "enabled")
        self.assertEqual(ai_planner.thinking_options(GLM["ai"], on=False)["extra_body"]["reasoning_effort"], "low")


if __name__ == "__main__":
    unittest.main()
