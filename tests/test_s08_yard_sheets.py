"""Sheets as a yard exports them: text as strokes, many lines, plan and sections."""
import tempfile
import unittest
from pathlib import Path

from core import jobs, prep, prep_sheet, stroke_text
from core.pdf_reader import read_pdf

# seven-segment digits on a 2 x 3 grid of points
SEGMENTS = {"a": (0, 2, 1, 2), "b": (1, 2, 1, 1), "c": (1, 1, 1, 0), "d": (0, 0, 1, 0), "e": (0, 0, 0, 1),
            "f": (0, 1, 0, 2), "g": (0, 1, 1, 1)}
DIGITS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc",
          "7": "abc", "8": "abcdefg", "9": "abcdfg"}


def line(x0, y0, x1, y1, style="v", w=0.13):
    return {"t": "L", "p": [x0, y0, x1, y1], "s": style, "w": w}


def number(text, x, y, height=3.0, upright=True, w=0.13):
    out = []
    for i, digit in enumerate(text):
        for segment in DIGITS[digit]:
            x0, y0, x1, y1 = SEGMENTS[segment]
            a = [(i * 0.9 + 0.5 * px) * height for px in (x0, x1)]
            b = [0.5 * py * height for py in (y0, y1)]
            if upright:
                out.append(line(x + a[0], y + b[0], x + a[1], y + b[1], w=w))
            else:
                out.append(line(x - b[0], y + a[0], x - b[1], y + a[1], w=w))
    return out


def plate(x, y, w, h):
    return [line(x, y, x + w, y), line(x + w, y, x + w, y + h), line(x + w, y + h, x, y + h), line(x, y + h, x, y)]


def pdf_of(entities, path, width=420, height=297):
    k = 72 / 25.4
    content = "\n".join(f"{e['w'] * k:.3f} w {e['p'][0] * k:.3f} {e['p'][1] * k:.3f} m "
                        f"{e['p'][2] * k:.3f} {e['p'][3] * k:.3f} l S" for e in entities).encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width * k:.2f} {height * k:.2f}] /Contents 4 0 R >>".encode(),
               f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"]
    data, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    start = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    data += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    Path(path).write_bytes(data)


class StrokedLettering(unittest.TestCase):
    def sheet(self):
        part = plate(50, 50, 120, 80) + plate(70, 70, 6, 6)
        rows = [("1360", 60, 140, True), ("250", 120, 140, True), ("804", 60, 30, True), ("965", 120, 30, True),
                ("320", 30, 70, False), ("475", 30, 100, False)]
        return part, [number(t, x, y, upright=up) for t, x, y, up in rows]

    def test_labels_leave_the_outlines_alone(self):
        part, labels = self.sheet()
        entities = part + sum(labels, [])
        before = len(entities)
        self.assertEqual(stroke_text.mark(entities), 6)
        self.assertEqual(len(entities), before)
        self.assertTrue(all(e["s"] == "v" for e in part))
        self.assertTrue(all(e["s"] == stroke_text.STYLE for row in labels for e in row))
        turns = sorted(turn for _, turn, _ in stroke_text.pictures(entities))
        self.assertEqual(turns, [0, 0, 0, 0, 90, 90])

    def test_few_small_shapes_are_not_lettering(self):
        entities = plate(50, 50, 120, 80) + sum((plate(60 + 5 * i, 60, 3, 3) for i in range(12)), [])
        self.assertEqual(stroke_text.mark(entities), 0)
        self.assertTrue(all(e["s"] == "v" for e in entities))

    def test_chain_and_hidden_lines_are_rejoined(self):
        hidden = [line(10 + 4 * i, 10, 13 + 4 * i, 10) for i in range(8)]
        chain, x = [], 10.0
        for i in range(9):
            length = 8.0 if i % 2 == 0 else 1.0
            chain.append(line(x, 40, x + length, 40))
            x += length + 1.0
        out = stroke_text.join_dashes(hidden + chain + plate(100, 100, 20, 20))
        self.assertEqual(sorted(e["s"] for e in out), ["c", "h", "v", "v", "v", "v"])


class PdfPages(unittest.TestCase):
    def read(self, entities):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sheet.pdf"
            pdf_of(entities, path)
            return read_pdf(path, 1, Path(temp) / "preview.png")

    def test_sheet_with_stroked_text_can_be_modelled(self):
        part = plate(50, 50, 120, 80) + plate(70, 70, 40, 30)
        text = sum((number("1360", 20 + 25 * (i % 14), 160 + 9 * (i // 14)) for i in range(70)), [])
        drawing = self.read(part + text)            # about 2000 strokes: used to be "preview only"
        pdf = drawing["pdf"]
        self.assertFalse(pdf["preview_only"])
        self.assertFalse(pdf["scanned"])
        self.assertEqual(pdf["stroked_labels"], 70)
        self.assertLessEqual(sum(e["s"] == "v" for e in drawing["entities"]), len(part))

    def test_page_with_too_many_lines_becomes_a_picture(self):
        lines = [line(20 + (i % 90) * 4, 20 + (i // 90) * 2.5, 22.3 + (i % 90) * 4, 21.7 + (i // 90) * 2.5 + i % 7 * .1)
                 for i in range(9000)]
        pdf = self.read(lines)["pdf"]
        self.assertTrue(pdf["scanned"] and pdf["dense"])
        self.assertFalse(pdf["preview_only"])


class Scale(unittest.TestCase):
    def test_declared_scale(self):
        self.assertEqual(prep._declared_scale({"title": {"scale": "1:25"}}), 25)
        self.assertEqual(prep._declared_scale({"title": {"scale": "SCALE 1/2.5"}}), 2.5)
        # 1.0 is what the reader stores when it found nothing
        self.assertIsNone(prep._declared_scale({"pdf": {"scale": 1.0, "scale_detected": False}}))

    def test_numbers_beside_their_own_line_decide(self):
        """True scale 25; many other lines happen to fit the same numbers at scale 10."""
        values = [500, 750, 1000, 1360]
        cands, readings = [], []
        for i, value in enumerate(values):
            y, length = 40.0 * i, value / 25
            cands.append({"axis": "x", "from": (0, y), "to": (length, y), "measured": length, "main": {"a": (0, y), "b": (length, y)}})
            readings.append({"text": str(value), "box": [length / 2 - 3, y + .5, length / 2 + 3, y + 3]})
            for n in range(3):
                far = 1000 + 50 * i + 10 * n
                cands.append({"axis": "x", "from": (0, far), "to": (value / 10, far), "measured": value / 10, "main": {"a": (0, far), "b": (value / 10, far)}})
        found = prep_sheet.cross_check(readings, [cands])
        self.assertAlmostEqual(found["k"], 25, places=2)
        self.assertEqual(found["located"], 4)


class SectionSheets(unittest.TestCase):
    boxes = [[0, 0, 100, 60], [120, 0, 160, 20], [120, 40, 160, 60]]

    def test_titles_name_plan_and_sections(self):
        named = prep_sheet.titled_views(self.boxes, [("SEAT TOP PLAN", [40, 64, 70, 68]),
                                                     ("A-A ELEV.", [130, 63, 150, 66]), ("B - B SEC.", [130, 23, 150, 26])])
        self.assertEqual({i: v[0] for i, v in named.items()}, {0: "top", 1: "section", 2: "section"})

    def test_without_a_plan_nothing_changes(self):
        self.assertEqual(prep_sheet.titled_views(self.boxes, [("A-A SEC.", [130, 23, 150, 26])]), {})


class Requests(unittest.TestCase):
    def setUp(self):
        from fastapi import HTTPException

        from core import server
        self.server, self.HTTPException = server, HTTPException
        self.started = []

    def start(self, **options):
        from types import SimpleNamespace
        from unittest.mock import patch
        body = SimpleNamespace(file_id="x", options={"structure_only": True, **options})
        with patch.object(self.server, "_check_upload"), patch.object(self.server.jobs, "start_job",
                          side_effect=lambda fid, opts: self.started.append(opts) or SimpleNamespace(id="job")), \
                patch.object(self.server.jobs, "upload_meta", return_value={"pdf": None}):
            return self.server.create_job(body)

    def test_ai_structure_with_dimension_check(self):
        self.assertEqual(self.start(engine="openai", dimension_check=True, dimension_unit="inch"
                                    if "inch" in jobs.dimensions.UNIT_TO_MM else "in"), {"job_id": "job"})
        self.assertEqual(self.started[0]["engine"], "openai")
        self.assertIsNotNone(self.started[0]["dimension_unit"])

    def test_unknown_unit_is_refused(self):
        with self.assertRaises(self.HTTPException):
            self.start(dimension_check=True, dimension_unit="furlong")


class Waiting(unittest.TestCase):
    """While the model works the screen shows real activity and what was read so far."""

    def test_thinking_is_counted(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch

        from core import ai_planner
        deltas = [NS(content=None, reasoning_content="abcd"), NS(content=None, reasoning_content="ef"),
                  NS(content='{"primitives": []}'), NS(content=None)]
        stream = [NS(usage=None, choices=[NS(delta=d)]) for d in deltas]
        client = NS(chat=NS(completions=NS(create=lambda **_: iter(stream))))
        real = ai_planner._sdk("openai")
        fake = NS(OpenAI=lambda **_: client, **{n: getattr(real, n) for n in dir(real) if n.endswith("Error")})
        seen = []
        with patch.object(ai_planner, "_sdk", return_value=fake):
            ai_planner.plan_with_openai_compatible({"ai": {"openai_api_key": "k", "openai_base_url": "http://x",
                                                 "openai_model": "m"}}, {}, None, "E", "",
                                         on_progress=lambda *n: seen.append(n))
        self.assertEqual(seen, [(0, 4), (0, 6), (18, 6)])

    def test_found_views_and_parts(self):
        view = {"role": "top", "label": "俯视图", "size_mm": [10, 20], "dims": [1, 2], "round_dims": [3], "bbox_paper": [0, 0, 1, 1]}
        data = {"views": [view, {**view, "role": "aux"}], "details": [], "scale": {"k": 25}, "straighten": {"applied": False}}
        found = jobs._found_on_sheet(data, {"parts": [{"name": "A"}]})
        self.assertEqual([(v["label"], v["dims"], v["bbox"]) for v in found["views"]], [("俯视图", 3, [0, 0, 1, 1])])
        self.assertEqual((found["scale"], found["parts"]), (25, ["A"]))
        self.assertIsNone(jobs._found_on_sheet({**data, "straighten": {"applied": True}}, {})["views"][0]["bbox"])
        self.assertEqual(jobs._found_on_sheet(None, {})["views"], [])


if __name__ == "__main__":
    unittest.main()
