import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import openai

try:
    import httpx
except ModuleNotFoundError:
    import httpx2 as httpx  # The bundled SDK uses this package in the Windows runtime.

from core import acceptance, analyzer, drawing_evidence, paths, prep_sheet, semantic_ai, semantic_visual, semantics
from core.am12 import Cancelled
from core.dxf_reader import read_drawing
from tests.plate_fixture import write_plate_top_dxf


def assembly_fixture():
    """Two orthographic views and an explicit two-row material table."""
    names = ["顶板", "底板", "围板", "加强筋", "垫板"]
    geometry = []
    hints = []
    view_ids = ("view-front", "view-top")
    views = [{"id": vid, "role": role, "label": label, "bbox": [0, 30, 150, 150],
              "entity_ids": [], "text_ids": [], "contours": []}
             for vid, role, label in zip(view_ids, ("front", "top"), ("主视", "俯视"))]
    for i, name in enumerate(names):
        indices = (i*3, i*3+1, i*3+2)
        for index, view in zip(indices, views):
            geom_id = f"e{index}"
            view["entity_ids"].append(geom_id)
            geometry.append({"id": geom_id, "line_kind": "visible", "entity":
                             {"id": index, "t": "L", "p": [i*10, 10, i*10+2, 10], "s": "v"}})
        geometry.append({"id": f"e{indices[-1]}", "line_kind": "text", "entity":
                         {"id": indices[-1], "t": "T", "p": [i*10, 10], "txt": name, "s": "x"}})
        hints.append({"id": f"P{i+1}", "shape": "PL", "name": name, "name_id": indices[-1],
                      "entity_ids": list(indices[:2]), "owner_ids": []})
    texts = []
    for row, y in zip((("序号", "名称", "材质", "数量"), ("1", "顶板", "钢", "1"), ("2", "垫板", "钢", "2")), (24, 18, 12)):
        for txt, x in zip(row, (5, 20, 40, 60)):
            texts.append({"id": f"t{len(texts)}", "source": "native_pdf", "raw_text": txt, "bbox": [x, y, x+3, y+2]})
    return {"geometry": geometry, "texts": texts, "views": views, "regions": [], "dimension_candidates": [],
            "page": {"id": "fixture", "source_space": "paper_mm", "bbox": [0, 0, 150, 150], "geometry_status": "read"},
            "document": {"name": "基座样件"}, "limitations": []}, {"structure_candidates": hints}


def model_fixture():
    return {"parts": [{"id": "A", "name": "顶板", "kind": "plate", "quantity": 1, "bom_id": "fixture:bom:1",
                       "view_ids": ["view-front", "view-top"], "evidence_ids": ["e0", "e1", "t5"]},
                      {"id": "B", "name": "加强筋", "kind": "stiffener", "quantity": 1,
                       "view_ids": ["view-front", "view-top"], "evidence_ids": ["e9", "e10"]}],
            "feature_candidates": [{"id": "F", "kind": "slot", "part_id": "A", "view_ids": ["view-top"],
                                    "evidence_ids": ["e1"]}],
            "connections": [{"id": "R", "kind": "support", "part_ids": ["A", "B"],
                             "view_ids": ["view-front"], "evidence_ids": ["e0", "e9"]}], "unresolved": []}


def streamed_json(payload, *, raw_text=False, finish_reason="stop", completion_tokens=45):
    def line(**chunk):
        base = {"id": "mock", "object": "chat.completion.chunk", "created": 1, "model": "test-model"}
        return "data: " + json.dumps({**base, **chunk}, ensure_ascii=False) + "\n\n"
    text = payload if raw_text else json.dumps(payload, ensure_ascii=False)
    return (line(choices=[{"index": 0, "delta": {"content": text}}])
            + line(choices=[{"index": 0, "delta": {}, "finish_reason": finish_reason}])
            + line(choices=[], usage={"prompt_tokens": 120, "completion_tokens": completion_tokens,
                                      "total_tokens": 120 + completion_tokens})
            + "data: [DONE]\n\n").encode("utf-8")


class StructureTests(unittest.TestCase):
    def test_rotated_bom_recovers_cited_rows_but_does_not_invent_parts_or_quantities(self):
        for turn in (1, -1):
            with self.subTest(turn=turn):
                evidence, _ = assembly_fixture()
                for text in evidence["texts"]:
                    x0, y0, x1, y1 = text["bbox"]
                    text["bbox"] = ([100 - y1, x0, 100 - y0, x1] if turn == 1 else [y0, 100 - x1, y1, 100 - x0])
                    text["source"] = "ocr"
                next(text for text in evidence["texts"] if text["id"] == "t7")["raw_text"] = "一"
                bom = semantics.material_rows(evidence)
                self.assertEqual([(r["item_number"], r["name"], r["stated_quantity"]) for r in bom],
                                 [(1, "顶板", None), (2, "垫板", 2)])
                self.assertEqual([r["cells"]["name"] for r in bom], ["t5", "t9"])
                self.assertEqual(bom[1]["quantity_source"], "ocr")
                result = semantics.rule_candidates(evidence, None, bom)
                report = semantics.report(evidence, bom, result, requested="offline", engine="offline",
                                          provider_status="not_requested")
                self.assertEqual(report["parts"], [])
                self.assertEqual(report["status"], "needs_confirmation")

    def test_sideways_header_without_rows_does_not_create_a_table_region(self):
        items = [{"text": name, "kind": "parts_header", "box": [10, y, 13, y + 6]}
                 for name, y in zip(("序号", "名称", "材质", "数量"), (80, 60, 40, 20))]
        self.assertIsNone(prep_sheet.find_parts_table(items))

    def test_single_plate_owns_four_holes_without_assigning_thickness_or_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "plate.dxf"
            write_plate_top_dxf(original)
            drawing = read_drawing(original)
            evidence = drawing_evidence.build({"file_id": "plate", "name": original.name}, drawing, original, root)
        data = semantics.rule_candidates(evidence, None, [])
        self.assertEqual(len(data.parts), 1)
        self.assertIsNone(data.parts[0].quantity)
        self.assertEqual([f.kind for f in data.feature_candidates], ["hole"] * 4)
        self.assertEqual({f.part_id for f in data.feature_candidates}, {data.parts[0].id})

    def test_multi_view_bollard_keeps_five_distinct_parts_and_four_owned_holes(self):
        source = paths.SAMPLES / "双柱系缆桩.dxf"
        with tempfile.TemporaryDirectory() as folder:
            raw = read_drawing(source)
            analysis = analyzer.analyze(raw)
            evidence = drawing_evidence.build({"file_id": "bollard", "name": source.name, "analysis": analysis},
                                               raw, source, Path(folder))
        data = semantics.rule_candidates(evidence, analysis, [])
        self.assertEqual(len(data.parts), 5)
        self.assertEqual({len(part.view_ids) for part in data.parts}, {3})
        self.assertEqual(len(data.feature_candidates), 4)
        owners = {f.part_id for f in data.feature_candidates}
        self.assertEqual(len(owners), 1)
        self.assertEqual(next(p.kind for p in data.parts if p.id in owners), "plate")
        ids = {g["id"] for g in evidence["geometry"]}
        self.assertTrue(all(set(f.evidence_ids) <= ids for f in data.feature_candidates))
        ambiguous = copy.deepcopy(analysis)
        next(h for h in ambiguous["structure_candidates"] if h["shape"] == "HOLE")["owner_ids"] = ["P1", "P2"]
        data = semantics.rule_candidates(evidence, ambiguous, [])
        self.assertIsNone(data.feature_candidates[0].part_id)
        issue = next(item for item in data.unresolved if item.kind == "ownership")
        self.assertEqual(issue.part_ids, ["P1", "P2"])

    def test_structural_fixture_reconciles_counts_without_adding_missing_parts(self):
        evidence, analysis = assembly_fixture()
        bom = semantics.material_rows(evidence)
        rules = semantics.rule_candidates(evidence, analysis, bom)
        data = semantics.report(evidence, bom, rules, requested="offline", engine="offline", provider_status="not_requested")
        self.assertEqual([part["name"] for part in data["parts"]], ["顶板", "底板", "围板", "加强筋", "垫板"])
        self.assertEqual(len(data["parts"]), 5)
        self.assertEqual([r["count_check"] for r in data["bill_of_materials"]], ["matches", "mismatch"])
        self.assertEqual(data["bill_of_materials"][1]["stated_quantity"], 2)
        self.assertEqual(data["bill_of_materials"][1]["candidate_quantity"], 1)
        self.assertEqual(data["status"], "needs_confirmation")
        self.assertTrue(all(not any(k in part for k in ("pos", "thickness", "dimensions")) for part in data["parts"]))

    def test_schema_rejects_missing_fields_duplicate_unknown_refs_and_guessed_geometry(self):
        evidence, _ = assembly_fixture()
        bom = semantics.material_rows(evidence)
        tests = [lambda p: p.pop("connections"), lambda p: p["parts"].append(copy.copy(p["parts"][0])),
                 lambda p: p["parts"][0].update(evidence_ids=["made-up"]),
                 lambda p: p["parts"][0].update(thickness=10),
                 lambda p: p["parts"][0].update(quantity=True),
                 lambda p: p["parts"][0].update(quantity=2),
                 lambda p: p["feature_candidates"][0].update(part_id="unknown")]
        for i, change in enumerate(tests):
            with self.subTest(case=i):
                raw = model_fixture()
                change(raw)
                with self.assertRaises(semantics.StructureError):
                    semantics.validate_candidates(raw, evidence, bom)


class VisualProjectionTests(unittest.TestCase):
    def test_detail_projections_map_to_their_own_source_contours(self):
        geometry = []
        entity_ids = []
        contours = []
        for name, x in (("a", 10), ("b", 40)):
            ids = []
            corners = [(x, 10), (x+10, 10), (x+10, 40), (x, 40)]
            for index, (start, end) in enumerate(zip(corners, corners[1:]+corners[:1])):
                eid = f"line-{name}-{index}"
                ids.append(eid)
                entity_ids.append(eid)
                geometry.append({"id": eid, "line_kind": "visible",
                                 "entity": {"t": "L", "p": [*start, *end]}})
            contours.append({"id": f"contour-{name}", "kind": "outer", "closed": True,
                             "bbox": [x, 10, x+10, 40], "entity_ids": ids, "edges": []})
        evidence = {"page": {"id": "page", "source_space": "paper_mm", "bbox": [0, 0, 100, 100],
                             "geometry_status": "read"},
                    "document": {"name": "detail"}, "geometry": geometry, "texts": [], "regions": [],
                    "dimension_candidates": [], "limitations": [],
                    "views": [{"id": "detail", "role": "detail", "label": "支架详图", "bbox": [0, 0, 100, 100],
                               "entity_ids": entity_ids, "text_ids": [], "contours": contours,
                               "crop": {"id": "detail:raster", "size_px": [100, 100],
                                        "px_to_source": [1, 0, 0, 1, 0, 0]}}]}
        response = {"parts": [{"name": "支架", "kind": "bracket", "quantity": 1,
                                "box_norm": [80, 80, 520, 420], "features": [],
                                "projections": [{"role": "side", "box_norm": [80, 80, 220, 420]},
                                                {"role": "front", "box_norm": [380, 80, 520, 420]}]}],
                    "unresolved": []}
        candidates, _ = semantic_visual.build_candidates(
            evidence, [], [{"view_id": "detail", "data": semantic_visual.parse_response(json.dumps(response))}])
        self.assertEqual([(row.role, row.evidence_ids) for row in candidates.projection_candidates],
                         [("side", ["contour-a"]), ("front", ["contour-b"])])
        self.assertEqual(candidates.parts[0].evidence_ids, ["contour-a", "contour-b"])

    def test_old_visual_response_remains_valid_and_bad_projection_role_is_ignored(self):
        data = semantic_visual.parse_response(json.dumps({"parts": [{"name": "支架", "kind": "bracket",
            "box_norm": [0, 0, 500, 500], "projections": [{"role": "perspective", "box_norm": [0, 0, 400, 400]}]}]}))
        self.assertEqual(data["parts"][0]["projections"], [])


class ModelTransportTests(unittest.TestCase):
    settings = {"ai": {"openai_api_key": "test-key", "openai_model": "test-model", "openai_base_url": "https://models.test/v1"}}

    def run_recognition(self, handler, *, cancelled=lambda: False, settings=None):
        evidence, _ = assembly_fixture()
        api = openai.AsyncOpenAI
        self.calls = []
        self.requests = []

        async def route(request):
            self.requests.append(json.loads(request.content))
            return await handler(request)

        def client(**options):
            self.assertEqual(options["max_retries"], 0)
            return api(**options, http_client=httpx.AsyncClient(transport=httpx.MockTransport(route)))

        with tempfile.TemporaryDirectory() as root, patch.object(openai, "AsyncOpenAI", side_effect=client):
            return semantic_ai.recognize(settings or self.settings, evidence, semantics.material_rows(evidence), Path(root),
                                         cancelled=cancelled, on_progress=lambda n: None, record_call=self.calls.append)

    def test_one_bounded_request_uses_structure_prompt_and_preserves_usage(self):
        async def handle(request):
            return httpx.Response(200, content=streamed_json(model_fixture()), headers={"Content-Type": "text/event-stream"})

        result, partial = self.run_recognition(handle)
        self.assertFalse(partial)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0]["max_tokens"], 4000)
        self.assertNotIn("thinking", self.requests[0])
        self.assertNotIn("response_format", self.requests[0])
        self.assertIn("同一物理件", self.requests[0]["messages"][0]["content"])
        self.assertEqual(result.connections[0].kind, "support")
        self.assertEqual(result.feature_candidates[0].part_id, "A")
        self.assertEqual(self.calls[0]["usage"]["total_tokens"], 165)

    def test_deepseek_json_request_honors_thinking_setting(self):
        async def handle(request):
            return httpx.Response(200, content=streamed_json(model_fixture()), headers={"Content-Type": "text/event-stream"})

        for enabled in (False, True):
            with self.subTest(thinking=enabled):
                config = {"ai": {**self.settings["ai"], "openai_base_url": "https://api.deepseek.com/v1",
                                 "openai_model": "deepseek-flash", "openai_thinking": enabled}}
                result, _ = self.run_recognition(handle, settings=config)
                self.assertEqual(len(self.requests), 1)
                self.assertEqual(self.requests[0]["thinking"], {"type": "enabled" if enabled else "disabled"})
                self.assertEqual(self.requests[0]["response_format"], {"type": "json_object"})
                self.assertEqual(self.requests[0]["max_tokens"], 4000)
                self.assertEqual(len(result.parts), 2)

    def test_length_limit_rejects_partial_json_and_preserves_reported_usage(self):
        async def handle(request):
            partial = streamed_json('{"parts":[', raw_text=True, finish_reason="length", completion_tokens=4000)
            return httpx.Response(200, content=partial, headers={"Content-Type": "text/event-stream"})

        with self.assertRaisesRegex(semantic_ai.SemanticProviderError, "4000 Token") as error:
            self.run_recognition(handle)
        self.assertEqual(error.exception.status, "rejected")
        self.assertEqual(self.calls[0]["usage"]["output_tokens"], 4000)
        self.assertEqual(len(self.requests), 1)

    def test_empty_json_response_is_explained(self):
        async def handle(request):
            return httpx.Response(200, content=streamed_json("  ", raw_text=True),
                                  headers={"Content-Type": "text/event-stream"})

        with self.assertRaisesRegex(semantic_ai.SemanticProviderError, "没有返回结构 JSON"):
            self.run_recognition(handle)
        self.assertEqual(len(self.calls), 1)

    def test_invalid_model_counts_keep_distinct_candidates_and_bom_quantity_unknown(self):
        raw = model_fixture()
        raw["parts"][0]["quantity"] = "1"
        raw["parts"].append({"id": "C", "name": "底板", "kind": "plate", "quantity": 2,
                             "view_ids": ["view-front", "view-top"], "evidence_ids": ["e3", "e4"]})

        async def handle(request):
            return httpx.Response(200, content=streamed_json(raw), headers={"Content-Type": "text/event-stream"})

        candidates, _ = self.run_recognition(handle)
        self.assertEqual([(part.id, part.quantity) for part in candidates.parts], [("A", None), ("B", 1), ("C", None)])
        self.assertEqual(candidates.feature_candidates[0].part_id, "A")
        self.assertEqual(candidates.connections[0].part_ids, ["A", "B"])
        issue = candidates.unresolved[0]
        self.assertEqual((issue.kind, issue.part_ids), ("quantity", ["A", "C"]))
        evidence, _ = assembly_fixture()
        report = semantics.report(evidence, semantics.material_rows(evidence), candidates,
                                  requested="openai", engine="openai:test-model", provider_status="responded")
        self.assertEqual(report["status"], "needs_confirmation")
        row = report["bill_of_materials"][0]
        self.assertEqual((row["stated_quantity"], row["candidate_quantity"], row["count_check"]), (1, None, "unknown"))
        self.assertEqual(len(self.requests), 1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            acceptance.write(root / "drawing_evidence.json", evidence)
            acceptance.write(root / semantics.FILENAME, report)
            checks = acceptance.assess(root, "fixture")["checks"]
            self.assertEqual(next(c["status"] for c in checks if c["stage"] == "S02"), "not_run")

    def test_invalid_count_does_not_bypass_other_schema_or_evidence_checks(self):
        raw = model_fixture()
        raw["parts"][0]["quantity"] = True
        raw["parts"][0]["evidence_ids"].append("unrecorded")

        async def handle(request):
            return httpx.Response(200, content=streamed_json(raw), headers={"Content-Type": "text/event-stream"})

        with self.assertRaisesRegex(semantic_ai.SemanticProviderError, "不存在或重复的图纸证据"):
            self.run_recognition(handle)
        self.assertEqual(len(self.calls), 1)

    def test_claimed_views_keep_only_links_supported_by_sent_evidence(self):
        raw = model_fixture()
        raw["parts"][0].update(evidence_ids=["e0", "t5"], view_ids=["view-front", "view-top", "view-front", "view-other"])
        raw["feature_candidates"][0]["view_ids"] = ["view-front"]
        evidence, _ = assembly_fixture()
        bom = semantics.material_rows(evidence)
        with self.assertRaisesRegex(semantics.StructureError, "缺少同页证据"):
            semantics.validate_candidates(raw, evidence, bom)

        async def handle(request):
            return httpx.Response(200, content=streamed_json(raw), headers={"Content-Type": "text/event-stream"})

        result, _ = self.run_recognition(handle)
        self.assertEqual(result.parts[0].view_ids, ["view-front"])
        self.assertEqual(result.parts[1].view_ids, ["view-front", "view-top"])
        self.assertEqual(result.feature_candidates[0].view_ids, [])
        self.assertEqual(result.feature_candidates[0].part_id, "A")
        issue = result.unresolved[0]
        self.assertEqual((issue.kind, issue.part_ids), ("coverage", ["A"]))
        report = semantics.report(evidence, bom, result, requested="openai", engine="openai:test-model", provider_status="responded")
        self.assertEqual(report["status"], "needs_confirmation")
        self.assertEqual(len(self.requests), 1)

    def test_large_page_text_does_not_displace_view_geometry(self):
        evidence, _ = assembly_fixture()
        evidence["texts"].extend({"id": f"page-note-{i}", "raw_text": "标题栏备注" * 100,
                                  "bbox": [160, 160, 190, 190], "source": "native_pdf"} for i in range(100))
        with tempfile.TemporaryDirectory() as folder:
            messages, ids, limited = semantic_ai._messages(evidence, [], Path(folder), False, lambda: False)
        content = messages[1]["content"]
        self.assertLessEqual(len(content), semantic_ai.MAX_CONTEXT_CHARS)
        self.assertTrue(limited)
        records = {row["id"]: row for row in json.loads(content)["observations"]}
        for geometry, view in (("e0", "view-front"), ("e1", "view-top")):
            self.assertIn(geometry, ids)
            self.assertEqual(records[geometry]["view_ids"], [view])
            self.assertIn("shape", records[geometry])
        self.assertEqual(records["page-note-0"]["view_ids"], [])

    def test_bad_output_records_usage_but_does_not_supply_candidates(self):
        raw = model_fixture()
        raw["parts"][0]["evidence_ids"] = ["no-source"]
        duplicate = model_fixture()
        duplicate["parts"][1]["evidence_ids"] = ["e0", "e1"]
        for label, stream in (("unknown evidence", streamed_json(raw)),
                              ("malformed JSON", streamed_json("{ broken json", raw_text=True)),
                              ("duplicated geometry", streamed_json(duplicate))):
            with self.subTest(case=label):
                async def handle(request):
                    return httpx.Response(200, content=stream, headers={"Content-Type": "text/event-stream"})

                with self.assertRaises(semantic_ai.SemanticProviderError) as error:
                    self.run_recognition(handle)
                self.assertEqual(error.exception.status, "rejected")
                self.assertEqual(self.calls[0]["usage"]["total_tokens"], 165)
                self.assertEqual(len(self.requests), 1)

    def test_timeout_keeps_attempt_without_inventing_token_usage(self):
        async def handle(request):
            raise httpx.ReadTimeout("simulated timeout", request=request)

        with self.assertRaisesRegex(semantic_ai.SemanticProviderError, "超时"):
            self.run_recognition(handle)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.calls[0]["usage"], {})

    def test_cancel_stops_a_waiting_model_request(self):
        async def handle(request):
            await asyncio.sleep(10)
            self.fail("request must be cancelled")

        with self.assertRaises(Cancelled):
            self.run_recognition(handle, cancelled=lambda: bool(self.requests))
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.calls[0]["usage"], {})
