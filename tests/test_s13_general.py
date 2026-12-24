"""The one rule everything here has to keep: a sheet nobody has seen is treated like any other.

A rule that only fits a known drawing, a kind of equipment, a word or a size cannot pass these tests: the items
are random, their names mean nothing, and the program itself is searched for such rules.
"""
import ast
import re
import tempfile
import unittest
from pathlib import Path

from core import agent, workbench
from tests.unseen import generate

CORE = Path(workbench.__file__).parent
GENERAL = ("workbench.py", "agent.py", "shapes.py", "compare.py", "ruler.py", "trace.py", "cad_settle.py", "plan_review.py", "line_rescue.py")
# kinds of equipment and structure; a program that knows one of these words may be about to treat it differently
KINDS = (r"机座|座板|垫片|腹板|肘板|围板|甲板|舱壁|肋位|爬梯|踏棍|栏杆|格栅|电机|马达|泵|风罩|接线盒|封头|端板|法兰|阀|底座|支腿|"
         r"\b(?:SEAT|LINERS?|COAMING|LADDER|PLATFORM|HAND ?RAIL|MOTOR|PUMP|FLANGE|LONGL|BULKHEAD|SIDE FRAME)\b")


def strings(tree):
    """Every text of a module except the descriptions of what it does."""
    skip = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip]


class NothingSpecial(unittest.TestCase):
    def test_the_program_knows_no_kind_of_item(self):
        for name in GENERAL:
            for node in strings(ast.parse((CORE / name).read_text(encoding="utf-8"))):
                self.assertIsNone(re.search(KINDS, node.value, re.I), f"{name}:{node.lineno}")

    def test_no_decision_depends_on_the_name_of_a_part(self):
        """A name may be printed and compared with another name of the same answer, never with a text of the program."""
        for name in GENERAL:
            for node in ast.walk(ast.parse((CORE / name).read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Compare):
                    continue
                sides = [node.left, *node.comparators]
                named = any(isinstance(s, ast.Subscript) and isinstance(s.slice, ast.Constant) and s.slice.value in ("name", "label") for s in sides)
                fixed = any(isinstance(s, ast.Constant) and isinstance(s.value, str) for s in sides)
                self.assertFalse(named and fixed, f"{name}:{node.lineno}")

    def test_there_is_one_way_for_every_sheet(self):
        gone = [f for f in ("standard_route", "pick_route", "templates", "marks", "seat_sheet", "plan_shapes", "ruler_route", "improve") if (CORE / f"{f}.py").exists()]
        self.assertEqual(gone, [])


class Sheet:
    """A random item on paper, its bench, and where the coordinates of the bench start."""

    def __init__(self, seed, folder, change=lambda rows: rows):
        self.rows, first = change(generate.item(seed)), seed % 2 == 1
        path = Path(folder) / f"{seed}.png"
        self.page = generate.sheet(self.rows, path, first_angle=first, seed=seed)
        self.bench = workbench.Bench(path, self.page["texts"])
        self.session = agent.Session(self.bench)
        self.said = self.session.call("set_views", {"views": generate.boxes(self.page, seed, first_angle=first)})[0]
        start = lambda role, a: self.bench.views[role].value(a, self.page["at"][role](0, 0)[generate.VIEW[role][2].index(a)])
        self.shift = [start("front", 0), start("top", 1), start("front", 2)]
        # how far the views disagree about one and the same place, in pixels
        self.off = max(abs(start("top", 0) - self.shift[0]), abs(start("side", 2) - self.shift[2]), abs(start("side", 1) - self.shift[1])) / self.bench.k

    def parts(self):
        return generate.parts(self.rows, self.shift)


class Unseen(unittest.TestCase):
    def test_the_right_model_fits_whatever_the_item_is(self):
        lined_up = 0
        with tempfile.TemporaryDirectory() as folder:
            for seed in range(300, 316):
                with self.subTest(seed):
                    s = Sheet(seed, folder)
                    self.assertAlmostEqual(s.bench.k / s.page["k"], 1, delta=0.012)
                    lined_up += s.off < 6
                    if s.off >= 6:                                               # the AI sees that and says where a line belongs
                        for role, a in (("top", 0), ("side", 1), ("side", 2)):
                            at = s.bench.views[role].value(a, s.page["at"][role](0, 0)[generate.VIEW[role][2].index(a)])
                            s.bench._shift(s.bench.views[role], a, s.shift[a] - at)
                    answer = s.session.call("build", {"parts": s.parts()})[0]
                    self.assertNotIn("没有收下", answer)
                    state = s.session.state
                    self.assertGreater(min(state["views"].values()), 0.85, (state["views"], answer))
                    weak = [k for k, row in state["parts"].items() if max(row.values()) < agent.POOR]
                    self.assertEqual(weak, [], answer)
        self.assertGreaterEqual(lined_up, 13)

    def test_what_is_missing_and_what_is_not_there_is_told(self):
        with tempfile.TemporaryDirectory() as folder:
            for seed in (301, 304, 309):
                with self.subTest(seed):
                    s = Sheet(seed, folder)
                    right = s.parts()
                    s.session.call("build", {"parts": right})
                    good = s.session.state["score"]
                    gone = max((p for p in right[1:] if not p.get("cut_from")), key=lambda p: len(str(p)))
                    s.session.call("build", {"remove": [gone["id"]]})
                    self.assertLess(s.session.state["score"], good)
                    self.assertTrue(any(s.session.state["missing"].values()))
                    lo, hi = -5 * s.bench.k * 60, -5 * s.bench.k * 20
                    ghost = {"id": "X", "name": "件X", "shape": "box", "x": [lo, hi], "y": [lo, hi], "z": [lo, hi]}
                    s.session.call("build", {"parts": [gone, ghost]})
                    self.assertLess(max(s.session.state["parts"]["X"].values()), agent.POOR)
                    self.assertIn("件X", "".join(agent.open_points(s.session)))

    def test_names_and_size_change_nothing(self):
        words = ["电机", "泵底座", "左支座", "端板", "SEAT TOP PLATE", "爬梯", "接线盒", "法兰"]

        def renamed(rows):
            new = {p["name"]: words[n % 8] + str(n) for n, p in enumerate(rows)}
            return [{**p, "name": new[p["name"]], "host": new.get(p["host"], "")} for p in rows]

        def scaled(rows, f=20):
            return [{**p, "box": [[a * f, b * f] for a, b in p["box"]], "bore": p["bore"] and p["bore"] * f, "copies": [tuple(v * f for v in c) for c in p["copies"]],
                     "points": p["points"] and (p["points"][0], [[a * f, b * f] for a, b in p["points"][1]])} for p in rows]
        scores = []
        with tempfile.TemporaryDirectory() as folder:
            for change in (lambda rows: rows, renamed, scaled):
                s = Sheet(303, folder, change)
                s.session.call("build", {"parts": s.parts()})
                scores.append(s.session.state["score"])
        self.assertEqual(scores[0], scores[1])
        self.assertAlmostEqual(scores[0], scores[2], delta=0.03)

    def test_sizes_that_are_right_stay_as_they_are(self):
        with tempfile.TemporaryDirectory() as folder:
            s = Sheet(302, folder)
            for p in s.parts():
                if p["shape"] != "box":
                    continue
                kept = {**p}
                s.bench.build([kept])
                now = next(q for q in s.bench.parts if q["id"] == p["id"])
                for a in "xyz":
                    self.assertAlmostEqual(now[a][0], p[a][0], delta=1.5 * s.bench.k * workbench.NEAR)
                    self.assertAlmostEqual(now[a][1], p[a][1], delta=1.5 * s.bench.k * workbench.NEAR)


if __name__ == "__main__":
    unittest.main()
