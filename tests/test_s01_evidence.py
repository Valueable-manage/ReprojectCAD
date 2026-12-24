import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import ezdxf
from PIL import Image

from core import drawing_evidence, dxf_reader
from core.dxf_reader import read_drawing
from core.pdf_reader import read_pdf, render_region
from tests.plate_fixture import write_plate_top_dxf
from tests.s01_fixtures import reference_pdf


class DrawingEvidenceTests(unittest.TestCase):
    def test_rotated_ocr_replaces_partial_numeral_without_changing_evidence_id(self):
        rows = [{"id": "page:text:1", "region_ids": ["page:region:1"], "source": "ocr",
                 "raw_text": "4", "kind": "number", "confidence": .9, "bbox": [10, 10, 12, 16]},
                {"id": "page:text:2", "source": "native_pdf", "raw_text": "40", "kind": "dim",
                 "confidence": None, "bbox": [30, 10, 34, 16]}]
        rotated = [{"source": "ocr", "raw_text": "40", "kind": "number", "confidence": 1,
                    "bbox": [9.8, 9.9, 12.2, 16.1]},
                   {"source": "ocr", "raw_text": "4", "kind": "number", "confidence": .8,
                    "bbox": [9.9, 10, 12.1, 16]}]
        unmatched = drawing_evidence._merge_vertical_texts(rows, rotated)
        self.assertEqual(unmatched, [])
        self.assertEqual(rows[0]["raw_text"], "40")
        self.assertEqual(rows[0]["id"], "page:text:1")
        self.assertEqual(rows[0]["region_ids"], ["page:region:1"])
        self.assertEqual(rows[1]["raw_text"], "40")
        rows.append({"id": "page:text:3", "source": "ocr", "raw_text": "4", "kind": "number",
                     "confidence": .57, "bbox": [10.1, 10, 12.1, 16]})
        drawing_evidence._deduplicate_ocr_numerals(rows)
        self.assertEqual(rows[2]["duplicate_of"], "page:text:1")

    def test_dwg_parser_retains_evidence_after_converter(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            dxf = folder / "plate.dxf"
            write_plate_top_dxf(dxf)
            converted = ezdxf.readfile(dxf)
            dwg = folder / "plate.dwg"
            with patch.object(dxf_reader, "ezdxf", wraps=ezdxf) as api, \
                    patch.object(dxf_reader, "find_oda_converter", return_value="mock-oda.exe"), \
                    patch.object(dxf_reader.odafc, "readfile", return_value=converted) as converter:
                api.options = Mock()
                parse = read_drawing(dwg)
                converter.assert_called_once_with(str(dwg))
            self.assertEqual(parse["format"], "DWG")
            self.assertEqual(len(parse["dimension_evidence"]), 2)

    def test_dxf_radial_callout_keeps_leader_and_center_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / "radial.dxf"
            write_plate_top_dxf(original)
            doc = ezdxf.readfile(original)
            model = doc.modelspace()
            model.add_text("Ø40", dxfattribs={"insert": (-502, -447), "height": 11})
            model.add_leader([(-500, -445), (-467, -411)])
            doc.saveas(original)
            data = read_drawing(original)
            evidence = drawing_evidence.build({"file_id": "radial", "name": original.name}, data, original, folder)
        dimension = next(d for d in evidence["dimension_candidates"] if d.get("raw_text") == "Ø40")
        self.assertEqual(dimension["kind"], "diameter")
        self.assertEqual(dimension["status"], "candidate")
        self.assertIsNone(dimension["endpoints"])
        self.assertTrue(dimension["leader_candidates"])
        linked = [c for c in dimension["center_candidates"] if c["leader_entity_ids"]]
        self.assertEqual([c["center"] for c in linked], [[-450, -400]])

    def test_native_dxf_retains_dimension_endpoints_and_geometry_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / "plate.dxf"
            write_plate_top_dxf(original)
            drawing = read_drawing(original)
            evidence = drawing_evidence.build({"file_id": "plate", "name": original.name}, drawing, original, folder)
        self.assertEqual(evidence["page"]["source_space"], "cad_units")
        self.assertEqual(evidence["page"]["cad_units"], "mm")
        self.assertEqual(len(evidence["geometry"]), len(drawing["entities"]))
        geometry_ids = {entry["id"] for entry in evidence["geometry"]}
        dims = {d["printed_value"]: d for d in evidence["dimension_candidates"] if d["source"] == "cad_dimension"}
        self.assertEqual(dims[900]["endpoints"], [[-450, -400], [450, -400]])
        self.assertEqual(dims[800]["endpoints"], [[-450, -400], [-450, 400]])
        self.assertTrue(dims[900]["entity_ids"])
        self.assertLessEqual(set(dims[900]["entity_ids"]), geometry_ids)
        openings = [r for v in evidence["views"] for r in v["contours"] if r["kind"] == "opening_candidate"]
        self.assertEqual(len(openings), 4)
        self.assertTrue(all(r["closed"] and r["entity_ids"] for r in openings))

    def test_legacy_geometry_cache_reports_incomplete_reparse(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "old.dxf"
            write_plate_top_dxf(path)
            drawing = read_drawing(path)
            drawing.pop("dimension_evidence")
            drawing["source_reparse_unavailable"] = True
            evidence = drawing_evidence.build({"file_id": "old", "name": path.name}, drawing, path, folder)
        self.assertEqual(evidence["page"]["source_status"], "legacy_cache")
        self.assertEqual(evidence["page"]["geometry_status"], "limited")
        self.assertEqual(len(evidence["geometry"]), len(drawing["entities"]))

    def test_vector_pdf_repeated_dimensions_detail_section_and_title(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / "reference.pdf"
            original.write_bytes(reference_pdf())
            drawing = read_pdf(original, 1, folder / "preview.png")
            meta = {"file_id": "ref", "name": original.name}
            evidence = drawing_evidence.build(meta, drawing, original, folder)
            repeated = drawing_evidence.build(meta, drawing, original, folder)
            self.assertEqual(evidence, repeated)
            for view in evidence["views"]:
                crop = view["crop"]
                self.assertIsNotNone(crop)
                with Image.open(folder / "evidence_regions" / crop["file"]) as rendered:
                    self.assertEqual(list(rendered.size), crop["size_px"])
                    self.assertTrue(rendered.getextrema()[0][0] < 255)
        self.assertEqual(evidence["page"]["source_space"], "paper_mm")
        self.assertEqual(evidence["page"]["number"], 1)
        self.assertEqual(evidence["page"]["count"], 2)
        self.assertEqual(len(evidence["geometry"]), len(drawing["entities"]))
        self.assertTrue({"hidden", "center", "annotation"} <= {g["line_kind"] for g in evidence["geometry"]})
        views = {entry["role"]: entry for entry in evidence["views"]}
        self.assertEqual(set(views), {"front", "top", "detail", "section"})
        self.assertEqual(views["front"]["scale"]["source_to_model_mm"], 5)
        self.assertEqual(views["detail"]["scale"]["source_to_model_mm"], 2)
        self.assertIsNone(views["section"]["scale"]["source_to_model_mm"])
        self.assertEqual(views["front"]["projection"]["method"], "first")
        title = next(t for t in evidence["texts"] if t["raw_text"] == "99999")
        self.assertTrue(title["region_ids"])
        self.assertFalse(any(d["printed_value"] == 99999 for d in evidence["dimension_candidates"]))
        dims = [d for d in evidence["dimension_candidates"] if d["printed_value"] == 250]
        self.assertEqual(len(dims), 2)
        self.assertEqual(len({d["id"] for d in dims}), 2)
        self.assertEqual({d["view_id"] for d in dims}, {views["front"]["id"], views["top"]["id"]})
        self.assertTrue(all(d["endpoints"] and d["entity_ids"] and d["source"] == "native_pdf" for d in dims))

    def test_conflicting_scale_and_geometry_limit_stay_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / "conflict.pdf"
            original.write_bytes(reference_pdf(front_value="700"))
            drawing = read_pdf(original, 1, folder / "preview.png")
            meta = {"file_id": "conflict", "name": original.name}
            evidence = drawing_evidence.build(meta, drawing, original, folder)
            with patch.object(drawing_evidence, "MAX_PARSE_GEOMETRY", 1):
                limited = drawing_evidence.build(meta, drawing, original, folder)
        scales = {v["role"]: v["scale"] for v in evidence["views"]}
        self.assertEqual(scales["front"]["status"], "conflict")
        self.assertIsNone(scales["front"]["source_to_model_mm"])
        self.assertEqual(scales["top"]["source_to_model_mm"], 5)
        self.assertEqual(scales["detail"]["source_to_model_mm"], 2)
        self.assertEqual(limited["geometry"], evidence["geometry"])
        self.assertEqual(limited["views"], [])
        self.assertTrue(any("图元过密" in note for note in limited["limitations"]))

    def test_rotated_pdf_region_uses_source_page_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / "reference.pdf"
            original.write_bytes(reference_pdf())
            data = read_pdf(original, 2, folder / "preview.png")
            shape = next(e for e in data["entities"] if e.get("closed"))
            xs, ys = zip(*shape["pts"])
            box = [min(xs) - 3, min(ys) - 3, max(xs) + 3, max(ys) + 3]
            output = folder / "region.png"
            meta = render_region(original, 2, box, output)
            with Image.open(output) as image:
                red = image.convert("RGB").getpixel((2, 2))
                self.assertEqual(red, (255, 255, 255))
                red_points = [(x, y) for y in range(0, image.height, 4) for x in range(0, image.width, 4)
                              if (rgb := image.getpixel((x, y)))[0] > 200 and rgb[1] < 40 and rgb[2] < 40]
            self.assertTrue(red_points)
            mapped = [drawing_evidence._apply(meta["px_to_source"], p) for p in red_points]
            self.assertAlmostEqual(min(p[0] for p in mapped), min(xs), delta=2)
            self.assertAlmostEqual(max(p[1] for p in mapped), max(ys), delta=2)

    def test_sideways_sheet_rotates_geometry_ocr_and_derived_preview_together(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / "sideways.pdf"
            original.write_bytes(b"not-read-by-this-test")
            Image.new("RGB", (200, 100), "white").save(folder / "preview.png")
            entries = []
            for i in range(10):
                x, y = 10 + i * 12, 20
                entries.append({"text": f"LABEL{i}", "score": .99,
                                "box_px": [x, y, x + 4, y + 12],
                                "box_mm": [x, y, x + 4, y + 12]})
            drawing = {"format": "PDF", "bbox": [0, 0, 200, 100],
                       "entities": [{"id": 0, "t": "L", "s": "v", "p": [20, 20, 180, 20]}],
                       "pdf": {"page": 1, "page_count": 1, "scanned": False}}
            read = {"status": "read", "texts": entries}
            with patch.object(drawing_evidence.ocr, "read_sheet", return_value=read):
                evidence = drawing_evidence.build({"file_id": "upright", "name": original.name},
                                                  drawing, original, folder)
            self.assertEqual(evidence["page"]["orientation"]["angle"], 90)
            self.assertEqual(len(evidence["page"]["bbox"]), 4)
            for actual, expected in zip(evidence["page"]["bbox"], [0, 0, 100, 200]):
                self.assertAlmostEqual(actual, expected)
            self.assertEqual(evidence["page"]["preview"]["file"], "evidence_preview.png")
            self.assertEqual(evidence["page"]["preview"]["size_px"], [100, 200])
            for actual, expected in zip(evidence["geometry"][0]["entity"]["p"], [80, 20, 80, 180]):
                self.assertAlmostEqual(actual, expected)
            self.assertTrue(all(0 <= text["bbox"][0] <= text["bbox"][2] <= 100 and
                                0 <= text["bbox"][1] <= text["bbox"][3] <= 200
                                for text in evidence["texts"] if text["source"] == "ocr"))
            with Image.open(folder / "evidence_preview.png") as upright:
                self.assertEqual(upright.size, (100, 200))

    def test_oriented_preview_crop_transform_returns_upright_source_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            preview = folder / "evidence_preview.png"
            Image.new("RGB", (100, 200), "white").save(preview)
            record = {"size_px": [100, 200], "px_to_source": [1, 0, 0, -1, 0, 200]}
            view = {"id": "page:view:1", "bbox": [20, 30, 60, 90]}
            crop = drawing_evidence._crop_preview(view, preview, record, folder, 1)
            top_left = drawing_evidence._apply(crop["px_to_source"], (0, 0))
            bottom_right = drawing_evidence._apply(crop["px_to_source"], crop["size_px"])
            self.assertAlmostEqual(top_left[0], 17)
            self.assertGreaterEqual(bottom_right[1], 27)
            self.assertLessEqual(bottom_right[1], view["bbox"][1])
            self.assertLess(top_left[0], view["bbox"][0])
            self.assertLess(bottom_right[1], view["bbox"][1])
