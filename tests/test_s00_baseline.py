"""Characterize the bundled pre-refactor app using disposable local data."""
import io
import json
import math
import socket
import struct
import tempfile
import threading
import time
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

import uvicorn
from PIL import Image, ImageDraw

from core import mesh_export, paths, pml
from core.dxf_reader import DrawingError, read_drawing
from core.plan import normalize
from tests.plate_fixture import CUT_VOLUME, HOLE_CENTERS, HOLE_DIAMETER, PLATE_SIZE, UNCUT_VOLUME
from tests.plate_fixture import legacy_plate_input, write_plate_top_dxf
from tests.s01_fixtures import reference_pdf
from tests.s03_fixture import write_array
from tests.s04_fixture import write_plate as write_modeling_plate
from tests.s06_fixture import write_sheet as write_validation_sheet


class LegacyGeometryTests(unittest.TestCase):
    def test_reference_dxf_contains_both_distances_and_four_holes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plate-top.dxf"
            write_plate_top_dxf(path)
            drawing = read_drawing(path)
        self.assertEqual(sorted((dim["measured"], dim["shown"]) for dim in drawing["dims"]),
                         [(800, 800), (900, 900)])
        circles = [entity for entity in drawing["entities"] if entity["t"] == "C"]
        self.assertEqual(sorted(tuple(entity["c"]) for entity in circles), list(HOLE_CENTERS))
        self.assertEqual({entity["r"] for entity in circles}, {HOLE_DIAMETER / 2})

    def test_obj_and_stl_keep_the_legacy_uncut_plate(self):
        plan = normalize(legacy_plate_input())
        self.assertEqual(sum(p["negative"] for p in plan["primitives"]), 4)
        self.assertGreater(UNCUT_VOLUME, CUT_VOLUME)
        macro = pml.generate(plan, site="SITE-TEST", zone="ZONE-TEST", drawing_name="plate")
        self.assertEqual(macro["macro"].count("NEW NCYL"), 4)
        uncut = {**plan, "primitives": [plan["primitives"][0]]}
        with tempfile.TemporaryDirectory() as folder:
            for kind, writer in (("obj", mesh_export.write_obj), ("stl", mesh_export.write_stl)):
                with self.subTest(kind=kind):
                    actual = Path(folder) / f"with_holes.{kind}"
                    reference = Path(folder) / f"without_holes.{kind}"
                    writer(plan, actual)
                    writer(uncut, reference)
                    self.assertEqual(actual.read_bytes(), reference.read_bytes())
            vertices = [tuple(map(float, line.split()[1:])) for line in
                        (Path(folder) / "with_holes.obj").read_text(encoding="utf-8").splitlines()
                        if line.startswith("v ")]
            axes = list(zip(*vertices))
            self.assertEqual(len(vertices), 8)
            self.assertEqual(tuple(max(axis) - min(axis) for axis in axes), PLATE_SIZE)


class LocalApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="2dto3d-s00-")))
        cls.history = root / "jobs"
        uploads = root / "uploads"
        config = root / "settings.json"
        for name, value in {"DATA": root, "JOBS": cls.history, "UPLOADS": uploads,
                            "SETTINGS_FILE": config}.items():
            stack.enter_context(patch.object(paths, name, value))
        # Import after isolating the paths because the server creates data directories.
        from core import am12, jobs, server, settings
        cls.jobs = jobs
        for module, values in ((jobs, {"JOBS": cls.history, "UPLOADS": uploads, "_jobs": {}}),
                               (server, {"UPLOADS": uploads}), (settings, {"SETTINGS_FILE": config})):
            for name, value in values.items():
                stack.enter_context(patch.object(module, name, value))
        for module, name in ((jobs.ai_planner, "make_plan"), (jobs.prep_vision, "read_sheet"), (am12, "LiveDriver"),
                             (server, "LiveDriver"), (jobs.semantic_ai, "recognize")):
            guard = stack.enter_context(patch.object(module, name, side_effect=AssertionError(name)))
            cls.addClassCleanup(guard.assert_not_called)

        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        cls.url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        cls.opener = build_opener(ProxyHandler({}))
        service = uvicorn.Server(uvicorn.Config(server.app, log_level="warning", timeout_graceful_shutdown=3))
        worker = threading.Thread(target=service.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()

        def stop():
            service.should_exit = True
            worker.join(timeout=8)
            if worker.is_alive():
                raise RuntimeError("test HTTP server did not stop")

        stack.callback(stop)
        deadline = time.monotonic() + 8
        while worker.is_alive() and not service.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not service.started:
            raise RuntimeError("test HTTP server did not start")

    def setUp(self):
        """An AI that agrees with what the program read; nothing leaves the machine."""
        jobs, rules, seen = self.jobs, self.jobs.semantics.rule_candidates, {}

        def remember(evidence, analysis, bom):
            seen["rules"] = rules(evidence, analysis, bom)
            return seen["rules"]

        def make_plan(settings, provider, **kwargs):
            if not kwargs.get("draft"):
                raise jobs.ai_planner.AIError("测试：AI 不可用")
            return {**json.loads(json.dumps(kwargs["draft"])), "engine": "openai:mock", "usage": {}}

        for target, name, fake in ((jobs.semantics, "rule_candidates", remember),
                                   (jobs.semantic_ai, "recognize", lambda *a, **k: (seen["rules"], False)),
                                   (jobs.ai_planner, "make_plan", make_plan),
                                   (jobs.ai_planner, "choose", Mock(side_effect=jobs.ai_planner.AIError("测试：AI 不可用"))),
                                   (jobs.ai_planner, "vision_ok", lambda ai: True),
                                   (jobs.ai_planner, "converse", Mock(side_effect=jobs.ai_planner.AIError("AI 没有给出可用的方案（测试）")))):
            patcher = patch.object(target, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, path, *, method="GET", data=None, headers=None):
        return self.opener.open(Request(self.url + path, data=data, method=method, headers=headers or {}),
                                timeout=20)

    def json_request(self, path, data=None, *, method="GET"):
        if data is not None:
            method = "POST"
            data = json.dumps(data).encode()
        with self.request(path, method=method, data=data, headers={"Content-Type": "application/json"}) as response:
            return json.load(response)

    def upload(self, name, content):
        boundary = "s00-test-file-boundary"
        data = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                'Content-Type: application/octet-stream\r\n\r\n').encode("utf-8")
        data += content + f"\r\n--{boundary}--\r\n".encode()
        with self.request("/api/upload", method="POST", data=data,
                          headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}) as response:
            return json.load(response)

    def start(self, fid):
        return self.json_request("/api/jobs", {"file_id": fid, "options": {"engine": "openai", "speed": "fast"}})["job_id"]

    def events(self, jid, *, after_terminal=False):
        if after_terminal:
            job = self.jobs.get_job(jid)
            with job.cond:
                self.assertTrue(job.cond.wait_for(lambda: job.events and
                                job.events[-1]["type"] in ("done", "error", "cancelled"), timeout=70))
        with self.request(f"/api/jobs/{jid}/events") as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            self.assertEqual(response.headers["Cache-Control"], "no-cache")
            deadline = time.monotonic() + 60
            events = []
            for line in response:
                if time.monotonic() > deadline:
                    self.fail(f"job {jid} did not emit a terminal event within 60 seconds")
                if line.startswith(b"data: "):
                    events.append(json.loads(line[6:]))
        self.assertEqual([event["seq"] for event in events], list(range(len(events))))
        return events

    def test_shell_assets_defaults_and_sample_catalog(self):
        self.assertEqual(self.json_request("/api/status")["version"], "0.13.3")
        self.assertEqual(self.json_request("/api/status")["am12"]["mode"], "simulate")
        with self.request("/") as response:
            html = response.read().decode()
        for marker in ('data-page="history"', 'id="page-new"', '/static/js/app.js'):
            self.assertIn(marker, html)
        with self.request("/static/js/api.js") as response:
            self.assertEqual(response.headers.get_content_type(), "text/javascript")
            self.assertIn(b"EventSource", response.read())
        self.assertEqual({item["cat"] for item in self.json_request("/api/samples")}, {"equip", "hull", "pipe"})

    def test_dxf_job_sse_and_downloads(self):
        name = "泵出口管路.dxf"
        meta = self.upload(name, (paths.SAMPLES / name).read_bytes())
        self.assertEqual(meta["format"].lower(), "dxf")
        self.assertEqual(meta["analysis"]["hole_count"], 0)
        self.assertEqual(meta["analysis"]["solid_count"], 16)
        jid = self.start(meta["file_id"])
        events = self.events(jid)
        self.assertEqual(events[-1]["type"], "done", events[-1])
        finished = {event["stage"]: event["status"] for event in events if event["type"] == "stage"}
        self.assertEqual(list(finished), [key for key, _, _ in self.jobs.STAGES])
        # this drawing only gives a draft: no solid was built and compared, and the step says so
        self.assertEqual({key for key, status in finished.items() if status != "done"}, {"check"})
        self.assertEqual(finished["check"], "skipped")
        self.assertTrue(any(event["type"] == "am12" and event["mode"] == "simulate" for event in events))
        record = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual(record["counts"], {"solids": 16, "holes": 0})
        self.assertEqual(set(record["files"]), {"mac", "obj", "stl", "json", "drawing", "zip", "modeling_plan"})
        exported = {}
        for kind in record["files"]:
            with self.request(f"/api/jobs/{jid}/files/{kind}") as response:
                exported[kind] = response.read()
            self.assertEqual(len(exported[kind]), record["sizes"][kind])
        with zipfile.ZipFile(io.BytesIO(exported["zip"])) as bundle:
            self.assertEqual(set(bundle.namelist()), {name for kind, name in record["files"].items() if kind != "zip"})
            self.assertIsNone(bundle.testzip())
        self.assertEqual(exported["drawing"], (paths.SAMPLES / name).read_bytes())
        self.assertEqual(record["modeling_precheck"]["execution"], "legacy_draft")
        self.assertTrue(exported["mac"].startswith(b"-- LEGACY COMPATIBILITY DRAFT."))
        self.assertEqual(json.loads(exported["json"])["verification_status"], "legacy_draft")
        with self.assertRaises(HTTPError) as blocked:
            self.json_request(f"/api/jobs/{jid}/open-am12", {})
        self.assertEqual(blocked.exception.code, 409)
        job_evidence = self.json_request(f"/api/jobs/{jid}/files/evidence")
        self.assertEqual(job_evidence, self.json_request(f"/api/drawings/{meta['file_id']}/evidence"))
        self.assertEqual(job_evidence["page"]["source_space"], "cad_units")
        structure = self.json_request(f"/api/jobs/{jid}/files/semantics")
        self.assertEqual(structure["page_id"], job_evidence["page"]["id"])
        self.assertEqual(structure["source"]["provider_status"], "responded")
        solution = self.json_request(f"/api/jobs/{jid}/files/solution")
        self.assertEqual(solution["page_id"], job_evidence["page"]["id"])
        comparison = self.json_request(f"/api/jobs/{jid}/files/validation_report")
        self.assertEqual(comparison["status"], "not_verified")
        self.assertEqual(comparison["checks"][0]["kind"], "cad_unavailable")

    def test_ready_dxf_reuses_checked_snapshot_for_cad_pml_and_simulated_build(self):
        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "plate.dxf"
            write_modeling_plate(drawing)
            fid = self.upload(drawing.name, drawing.read_bytes())["file_id"]
        options = {"structure_only": True, "dimension_check": True, "engine": "openai", "thickness": 10}
        checked = self.json_request("/api/jobs", {"file_id": fid, "options": options})["job_id"]
        self.assertEqual(self.events(checked)[-1]["job"]["modeling_precheck"]["status"], "ready")
        model = self.json_request(f"/api/jobs/{checked}/files/modeling_plan")
        self.assertEqual([op["kind"] for op in model["operations"]], ["create", "cut", "cut"])
        options = {"structure_job_id": checked, "engine": "openai", "speed": "fast", "thickness": 10}
        jid = self.json_request("/api/jobs", {"file_id": fid, "options": options})["job_id"]
        events = self.events(jid, after_terminal=True)
        self.assertEqual(events[-1]["type"], "done", events[-1])
        result = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual(result["modeling_precheck"]["execution"], "s04_compatible")
        self.assertEqual(result["structure_source_job"], checked)
        self.assertEqual(result["counts"], {"solids": 1, "holes": 2})
        self.assertEqual(result["extent"], [160, 120, 10])
        self.assertEqual(self.json_request(f"/api/jobs/{jid}/files/modeling_plan"), model)
        self.assertEqual(result["cad"]["status"], "verified")
        self.assertAlmostEqual(result["cad"]["volume_mm3"], 160 * 120 * 10 - 2000 * math.pi, places=5)
        cad = self.json_request(f"/api/jobs/{jid}/files/geometry_report")
        self.assertEqual(cad["step_roundtrip"]["status"], "verified")
        self.assertEqual(cad["output_translation_mm"], [0, 0, 5])
        comparison = self.json_request(f"/api/jobs/{jid}/files/validation_report")
        self.assertEqual(comparison["status"], "not_verified")
        self.assertEqual(comparison["summary"]["failed"], 0)
        self.assertEqual({r["expected"] for r in comparison["checks"] if r["kind"] == "required_view"}, {"front", "side"})
        overlay = self.json_request(f"/api/jobs/{jid}/files/projections")
        self.assertTrue(any(view["status"] == "passed" and view["cad"] for view in overlay["views"]))
        preview = self.json_request(f"/api/jobs/{jid}/files/cad_preview")
        self.assertEqual(preview["bodies"][0]["id"], model["bodies"][0]["id"])
        self.assertGreater(len(preview["bodies"][0]["triangles"]), 12)
        with self.request(f"/api/jobs/{jid}/files/step") as response:
            self.assertTrue(response.read().startswith(b"ISO-10303-21;"))
        with self.request(f"/api/jobs/{jid}/files/mac") as response:
            self.assertEqual(response.read().count(b"NEW NCYL"), 2)

    def test_ready_dxf_without_kernel_stops_with_diagnostic_and_no_legacy_output(self):
        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "missing.dxf"
            write_modeling_plate(drawing)
            fid = self.upload(drawing.name, drawing.read_bytes())["file_id"]
            with patch.object(self.jobs.cad_runtime, "TARGET", Path(folder) / "missing-kernel"):
                self.assertEqual(self.json_request("/api/status")["cad_kernel"]["status"], "missing")
                options = {"engine": "openai", "speed": "fast", "thickness": 10}
                jid = self.json_request("/api/jobs", {"file_id": fid, "options": options})["job_id"]
                events = self.events(jid, after_terminal=True)
        self.assertEqual(events[-1]["type"], "error")
        self.assertFalse(any(event["type"] in ("pml", "am12") for event in events))
        record = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual(record["cad"]["code"], "kernel_missing")
        self.assertFalse(record.get("files"))
        report = self.json_request(f"/api/jobs/{jid}/files/geometry_report")
        self.assertEqual(report["errors"][0]["code"], "kernel_missing")
        projection = self.json_request(f"/api/jobs/{jid}/files/validation_report")
        self.assertEqual(projection["checks"][0]["status"], "not_run")

    def test_missing_thickness_then_retry_produces_sealed_formal_delivery(self):
        from core import server, settings

        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "three-views.dxf"
            write_validation_sheet(drawing, declared=True, missing_thickness=True)
            fid = self.upload(drawing.name, drawing.read_bytes())["file_id"]
        original = self.start(fid)
        events = self.events(original, after_terminal=True)
        self.assertEqual(events[-1]["type"], "error")
        pending = self.json_request(f"/api/jobs/{original}/files/acceptance_report")
        self.assertEqual(pending["status"], "pending_input")
        with self.assertRaises(HTTPError) as blocked:
            self.request(f"/api/jobs/{original}/delivery/step")
        self.assertEqual(blocked.exception.code, 409)

        options = {"engine": "openai", "speed": "fast", "thickness": 20}
        retried = self.json_request("/api/jobs", {"file_id": fid, "options": options})["job_id"]
        events = self.events(retried, after_terminal=True)
        config = settings.load()
        config["am12"]["mode"] = "live"
        config["am12"].update(test_site="SITE-DEMO", test_zone="ZONE-TEST")
        with patch.object(settings, "load", return_value=config):
            with self.assertRaises(HTTPError) as unconfirmed:
                self.json_request(f"/api/jobs/{retried}/open-am12", {})
            self.assertEqual(unconfirmed.exception.code, 409)
            trial = {"site": "SITE-DEMO", "zone": "ZONE-TEST", "am12_test_confirmed": True}
            with self.assertRaises(HTTPError) as wrong_zone:
                self.json_request(f"/api/jobs/{retried}/open-am12", {**trial, "zone": "ZONE-OTHER"})
            self.assertEqual(wrong_zone.exception.code, 409)
            with patch.object(server, "LiveDriver") as driver:
                submitted = self.json_request(f"/api/jobs/{retried}/open-am12", trial)
                driver.return_value.run_macro_text.assert_called_once()
                trial_macro = driver.return_value.run_macro_text.call_args.args[1]
                self.assertIn("/ZONE-TEST\nNEW EQUI", trial_macro)
                for command in ("NEW SITE", "NEW ZONE", "DELETE EQUI", "SAVEWORK"):
                    self.assertNotIn(command, trial_macro)
                self.assertEqual(submitted["status"], "sent_unverified")
        self.assertEqual(events[-1]["type"], "done", events[-1])
        record = self.json_request(f"/api/jobs/{retried}")
        self.assertEqual((record["mode"], record["file_id"]), ("simulate", fid))
        self.assertEqual(record["acceptance"]["status"], "passed")
        self.assertTrue(record["acceptance"]["revision"])
        self.assertIn("checking", [e["status"] for e in events if e["type"] == "acceptance"])
        with self.request(f"/api/jobs/{retried}/delivery/step") as response:
            self.assertTrue(response.read().startswith(b"ISO-10303-21;"))
        exported = {}
        for kind in ("glb", "obj", "stl", "mac", "acceptance_report", "zip"):
            with self.request(f"/api/jobs/{retried}/delivery/{kind}") as response:
                exported[kind] = response.read()
        self.assertNotIn(b"DELETE EQUI", exported["mac"])
        self.assertNotIn(b"SAVEWORK", exported["mac"])
        self.assertIn(b"NEW NCYL", exported["mac"])
        self.assertEqual(json.loads(exported["acceptance_report"])["am12"]["field_verified"], False)
        with zipfile.ZipFile(io.BytesIO(exported["zip"])) as archive:
            self.assertIsNone(archive.testzip())
            self.assertTrue({"model.step", "model.glb", "model.obj", "model.stl", "acceptance_report.json",
                             "modeling_plan.json", "three-views.dxf"} <= set(archive.namelist()))
            for kind in ("glb", "acceptance_report"):
                self.assertEqual(archive.read(record["files"][kind]), exported[kind])
        preview = self.json_request(f"/api/jobs/{retried}/files/cad_preview")
        glb = exported["glb"]
        self.assertEqual(struct.unpack_from("<4sII", glb), (b"glTF", 2, len(glb)))
        length, tag = struct.unpack_from("<I4s", glb, 12)
        self.assertEqual((tag, length % 4), (b"JSON", 0))
        document = json.loads(glb[20:20 + length])
        size, tag = struct.unpack_from("<I4s", glb, 20 + length)
        self.assertEqual((tag, size), (b"BIN\0", len(glb) - 28 - length))
        binary = memoryview(glb)[28 + length:]
        for node, body in zip(document["nodes"], preview["bodies"], strict=True):
            self.assertEqual(node["extras"], {"body_id": body["id"], "part_id": body["part_id"]})
            geom = document["meshes"][node["mesh"]]["primitives"][0]
            positions = document["bufferViews"][document["accessors"][geom["attributes"]["POSITION"]]["bufferView"]]
            indices = document["bufferViews"][document["accessors"][geom["indices"]]["bufferView"]]
            vertices = [(x * 1000, -z * 1000, y * 1000) for x, y, z in struct.iter_unpack(
                "<3f", binary[positions["byteOffset"]:positions["byteOffset"] + positions["byteLength"]])]
            triangles = list(struct.iter_unpack("<3I", binary[indices["byteOffset"]:indices["byteOffset"] + indices["byteLength"]]))
            self.assertEqual(triangles, [tuple(face) for face in body["triangles"]])
            for expected, actual in zip(body["vertices"], vertices, strict=True):
                self.assertLess(math.dist(expected, actual), 0.001)
            self.assertAlmostEqual(mesh_export.closed_mesh_volume(vertices, triangles),
                                   mesh_export.closed_mesh_volume(body["vertices"], body["triangles"]), delta=2.0)
        obj = exported["obj"].decode().splitlines()
        stl = exported["stl"].decode().splitlines()
        body = preview["bodies"][0]
        self.assertEqual([tuple(map(float, line.split()[1:])) for line in obj if line.startswith("v ")],
                         [tuple(vertex) for vertex in body["vertices"]])
        self.assertEqual([tuple(map(float, line.split()[1:])) for line in stl if line.strip().startswith("vertex ")],
                         [tuple(body["vertices"][i]) for triangle in body["triangles"] for i in triangle])
        archive_path = self.history / retried / record["files"]["zip"]
        archive_path.write_bytes(exported["zip"] + b" ")
        self.assertEqual(self.json_request(f"/api/jobs/{retried}")["acceptance"]["status"], "stale")
        archive_path.write_bytes(exported["zip"])
        self.assertEqual(self.json_request(f"/api/jobs/{original}/files/acceptance_report"), pending)

        model_file = self.history / retried / "modeling_plan.json"
        model_file.write_bytes(model_file.read_bytes() + b" ")
        changed = self.json_request(f"/api/jobs/{retried}")
        self.assertEqual(changed["acceptance"]["status"], "stale")
        for path, method in ((f"/api/jobs/{retried}/delivery/step", "GET"),
                             (f"/api/jobs/{retried}/open-am12", "POST")):
            with self.assertRaises(HTTPError) as rejected:
                self.request(path, method=method)
            self.assertEqual(rejected.exception.code, 409)

    def test_geometry_can_deliver_when_pml_mapping_is_unsupported(self):
        from core import modeling_plan

        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "isolated-cad.dxf"
            write_validation_sheet(drawing, declared=True)
            fid = self.upload(drawing.name, drawing.read_bytes())["file_id"]
        options = {"engine": "openai", "speed": "fast", "out_obj": False, "out_stl": False, "out_glb": False}
        with patch.object(modeling_plan, "to_legacy", side_effect=modeling_plan.PlanError("试验：AM12 不支持的特征")):
            jid = self.json_request("/api/jobs", {"file_id": fid, "options": options})["job_id"]
            terminal = self.events(jid, after_terminal=True)[-1]
        self.assertEqual(terminal["type"], "done", terminal)
        record = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual(record["acceptance"]["status"], "passed")
        self.assertEqual(record["am12_trial"]["status"], "unsupported")
        self.assertTrue({"mac", "glb", "obj", "stl"}.isdisjoint(record["files"]))
        for kind in ("mac", "glb", "obj", "stl"):
            with self.assertRaises(HTTPError) as missing:
                self.request(f"/api/jobs/{jid}/delivery/{kind}")
            self.assertEqual(missing.exception.code, 404)
        with self.assertRaises(HTTPError) as blocked:
            self.json_request(f"/api/jobs/{jid}/open-am12", {})
        self.assertEqual(blocked.exception.code, 409)

    def test_ai_timeout_stops_without_a_model(self):
        name = "泵出口管路.dxf"
        fid = self.upload(name, (paths.SAMPLES / name).read_bytes())["file_id"]

        def simulated_timeout(*args, **kwargs):
            kwargs["record_call"]({"engine": "openai:mock-timeout", "usage": {}})
            raise self.jobs.semantic_ai.SemanticProviderError("模拟模型响应超时")

        with patch.object(self.jobs.semantic_ai, "recognize", side_effect=simulated_timeout) as call, \
                patch.object(self.jobs.ai_planner, "make_plan",
                             side_effect=self.jobs.ai_planner.AIError("模拟模型响应超时")):
            jid = self.json_request("/api/jobs", {"file_id": fid, "options": {"engine": "openai", "speed": "fast"}})["job_id"]
            terminal = self.events(jid, after_terminal=True)[-1]
        self.assertEqual(terminal["type"], "error")
        self.assertIn("AI 没有给出可用的方案", terminal["message"])
        call.assert_called_once()
        record = self.json_request(f"/api/jobs/{jid}")
        self.assertFalse(record.get("files"))
        self.assertEqual(len(record["ai_calls"]), 2)
        for ai_call in record["ai_calls"]:
            self.assertNotIn("total_tokens", ai_call)
            self.assertNotIn("cost_usd", ai_call)
        with self.assertRaises(HTTPError) as exc:
            self.request(f"/api/jobs/{jid}/delivery/obj")
        self.assertEqual(exc.exception.code, 409)

    def test_interrupted_execution_recovers_as_non_deliverable(self):
        jid = "20200101-000001-abcd"
        folder = self.history / jid
        folder.mkdir()
        data = {"id": jid, "state": "running", "acceptance": {"status": "checking"}}
        (folder / "job.json").write_text(json.dumps(data), encoding="utf-8")
        result = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual((result["state"], result["acceptance"]["status"]), ("error", "interrupted"))
        self.assertTrue(result["interrupted"])
        with self.assertRaises(HTTPError) as exc:
            self.request(f"/api/jobs/{jid}/delivery/zip")
        self.assertEqual(exc.exception.code, 409)

    def test_live_mode_with_incomplete_projection_keeps_report_and_does_not_start_am12(self):
        from core import settings

        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "single.dxf"
            write_modeling_plate(drawing)
            fid = self.upload(drawing.name, drawing.read_bytes())["file_id"]
        config = settings.load()
        config["am12"]["mode"] = "live"
        with patch.object(settings, "load", return_value=config):
            jid = self.json_request("/api/jobs", {"file_id": fid, "options": {"engine": "openai", "thickness": 10}})["job_id"]
            events = self.events(jid, after_terminal=True)
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("真实 AM12 未执行", events[-1]["message"])
        self.assertFalse(any(event["type"] in ("am12", "pml") for event in events))
        report = self.json_request(f"/api/jobs/{jid}/files/validation_report")
        self.assertEqual(report["status"], "not_verified")
        self.assertGreater(report["summary"]["passed"], 0)

    def test_unresolved_assembly_blocks_live_mode_before_creating_driver_or_macro(self):
        from core import settings

        fid = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})["file_id"]
        config = settings.load()
        config["am12"]["mode"] = "live"
        with patch.object(settings, "load", return_value=config):
            jid = self.start(fid)
            events = self.events(jid, after_terminal=True)
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("装配方案暂无法生成 AM12 宏", events[-1]["message"])
        self.assertFalse(any(event["type"] in ("pml", "am12") for event in events))
        model = self.json_request(f"/api/jobs/{jid}/files/modeling_plan")
        self.assertEqual(model["precheck"]["status"], "needs_confirmation")
        self.assertTrue(any(issue["code"] == "placement_unresolved" for issue in model["precheck"]["issues"]))
        self.assertFalse(self.json_request(f"/api/jobs/{jid}").get("files"))

    def test_standalone_dimension_check_reuses_paired_structure_and_accepts_user_thickness(self):
        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "array.dxf"
            write_array(drawing)
            meta = self.upload(drawing.name, drawing.read_bytes())
        fid = meta["file_id"]
        start = {"structure_only": True, "engine": "openai"}
        source = self.json_request("/api/jobs", {"file_id": fid, "options": start})["job_id"]
        self.assertEqual(self.events(source)[-1]["type"], "done")

        check_options = {**start, "dimension_check": True, "structure_job_id": source}
        first = self.json_request("/api/jobs", {"file_id": fid, "options": check_options})["job_id"]
        self.assertEqual(self.events(first)[-1]["type"], "done")
        first_solution = self.json_request(f"/api/jobs/{first}/files/solution")
        self.assertTrue(any(issue["kind"] == "thickness_required" for issue in first_solution["issues"]))
        check_options.update(thickness=20, structure_job_id=first)
        with patch.object(self.jobs.analyzer, "analyze", side_effect=AssertionError("reused snapshot must not reanalyze")):
            second = self.json_request("/api/jobs", {"file_id": fid, "options": check_options})["job_id"]
            events = self.events(second)
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["job"]["structure_source_job"], first)
        self.assertFalse(any(event["type"] in ("am12", "pml", "element") for event in events))
        second_solution = self.json_request(f"/api/jobs/{second}/files/solution")
        self.assertEqual(second_solution["thickness"]["value_mm"], 20)
        self.assertFalse(any(issue["kind"] == "thickness_required" for issue in second_solution["issues"]))
        for name in ("semantics", "evidence"):
            self.assertEqual(self.json_request(f"/api/jobs/{source}/files/{name}"),
                             self.json_request(f"/api/jobs/{second}/files/{name}"))
        bound = self.json_request(f"/api/jobs/{second}/files/dimensions")
        self.assertTrue(any(row["source"] == "user_input" and row["value"] == 20 for row in bound["bindings"]))
        foreign = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})["file_id"]
        with self.assertRaises(HTTPError) as error:
            self.json_request("/api/jobs", {"file_id": foreign, "options": check_options})
        self.assertEqual(error.exception.code, 400)

    def test_conflicting_dimensions_block_ordinary_build_before_pml(self):
        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "conflict.dxf"
            write_array(drawing, conflict=True, front_view=True)
            meta = self.upload(drawing.name, drawing.read_bytes())
        self.assertGreater(meta["analysis"]["primitive_count"], 0)
        jid = self.start(meta["file_id"])
        events = self.events(jid, after_terminal=True)
        self.assertEqual(events[-1]["type"], "error", events[-1])
        self.assertIn("尺寸互相矛盾", events[-1]["message"])
        self.assertFalse(any(event["type"] in ("am12", "pml", "element") for event in events))
        self.assertEqual(self.json_request(f"/api/jobs/{jid}/files/solution")["status"], "conflict")
        self.assertFalse(self.json_request(f"/api/jobs/{jid}").get("files"))

    def test_single_view_missing_thickness_blocks_normal_job_and_keeps_report(self):
        with tempfile.TemporaryDirectory() as folder:
            drawing = Path(folder) / "single.dxf"
            write_array(drawing)
            meta = self.upload(drawing.name, drawing.read_bytes())
        jid = self.start(meta["file_id"])
        events = self.events(jid, after_terminal=True)
        self.assertEqual(events[-1]["type"], "error", events[-1])
        self.assertIn("填写零件厚度", events[-1]["message"])
        self.assertFalse(any(event["type"] in ("pml", "am12") for event in events))
        report = self.json_request(f"/api/jobs/{jid}/files/solution")
        self.assertTrue(any(issue["kind"] == "thickness_required" for issue in report["issues"]))

    def test_structure_only_job_stops_before_model_build_and_exports_semantics(self):
        meta = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})
        options = {"structure_only": True, "engine": "openai"}
        jid = self.json_request("/api/jobs", {"file_id": meta["file_id"], "options": options})["job_id"]
        events = self.events(jid)
        terminal = events[-1]
        self.assertEqual(terminal["type"], "done", terminal)
        self.assertEqual(terminal["job"]["mode"], "structure")
        self.assertNotIn("plan", terminal["job"])
        self.assertFalse(any(event["type"] in ("am12", "pml", "element") for event in events))
        result = self.json_request(f"/api/jobs/{jid}/files/semantics")
        self.assertEqual(len(result["parts"]), 5)
        self.assertEqual(len(result["feature_candidates"]), 4)
        self.assertTrue(all(len(p["view_ids"]) == 3 for p in result["parts"]))

    def test_structure_model_timeout_reports_rule_fallback_and_unknown_usage(self):
        meta = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})

        def simulated_timeout(*args, **kwargs):
            kwargs["record_call"]({"engine": "openai:mock-timeout", "usage": {}})
            raise self.jobs.semantic_ai.SemanticProviderError("AI 结构识别超时。")

        opts = {"structure_only": True, "engine": "openai"}
        with patch.object(self.jobs.semantic_ai, "recognize", side_effect=simulated_timeout):
            jid = self.json_request("/api/jobs", {"file_id": meta["file_id"], "options": opts})["job_id"]
            terminal = self.events(jid)[-1]
        self.assertEqual(terminal["type"], "done", terminal)
        self.assertEqual(terminal["job"]["ai_calls"], [{"purpose": "structure", "model": "openai:mock-timeout"}])
        result = self.json_request(f"/api/jobs/{jid}/files/semantics")
        self.assertEqual(result["status"], "needs_confirmation")
        self.assertEqual(result["source"], {"requested_engine": "openai", "used_engine": "offline", "provider_status": "unavailable"})
        self.assertEqual(len(result["parts"]), 5)
        self.assertTrue(any(r["kind"] == "provider" and "超时" in r["message"] for r in result["unresolved"]))

    def test_structure_model_candidate_and_usage_persist_without_a_model_plan(self):
        meta = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})
        settings = self.jobs.settings_mod.load()
        settings["ai"]["openai_model"] = "mock-structure"

        def simulated_answer(config, evidence, bom, folder, **kwargs):
            self.assertEqual(config["ai"]["openai_model"], "mock-structure")
            view = evidence["views"][0]
            raw = {"parts": [{"id": "ai-part", "name": "底板", "kind": "plate", "quantity": 1,
                              "view_ids": [view["id"]], "evidence_ids": [view["entity_ids"][0]]}],
                   "feature_candidates": [], "connections": [], "unresolved": []}
            kwargs["record_call"]({"engine": "openai:mock-structure", "cost_usd": .001,
                                   "usage": {"input_tokens": 42, "output_tokens": 21, "total_tokens": 63}})
            return self.jobs.semantics.validate_candidates(raw, evidence, bom), False

        with patch.object(self.jobs.settings_mod, "load", return_value=settings), \
                patch.object(self.jobs.semantic_ai, "recognize", side_effect=simulated_answer):
            opts = {"structure_only": True, "engine": "openai"}
            jid = self.json_request("/api/jobs", {"file_id": meta["file_id"], "options": opts})["job_id"]
            terminal = self.events(jid)[-1]
        self.assertEqual(terminal["type"], "done", terminal)
        self.assertNotIn("plan", terminal["job"])
        self.assertEqual(terminal["job"]["usage"]["total_tokens"], 63)
        self.assertEqual(terminal["job"]["cost_usd"], .001)
        data = self.json_request(f"/api/jobs/{jid}/files/semantics")
        self.assertEqual(data["source"]["used_engine"], "openai:mock-structure")
        self.assertEqual(data["source"]["provider_status"], "responded")
        self.assertEqual([part["name"] for part in data["parts"]], ["底板"])

    def test_bollard_retains_the_labelled_depth_views(self):
        meta = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})
        preview = meta["analysis"]
        self.assertEqual(len(preview["views"]), 3)
        self.assertEqual((preview["solid_count"], preview["hole_count"]), (5, 4))
        fid = meta["file_id"]
        self.assertIsNone(self.json_request(f"/api/drawings/{fid}/requirements")["thickness_required"])
        jid = self.start(fid)
        terminal = self.events(jid, after_terminal=True)[-1]
        self.assertEqual(terminal["type"], "done", terminal)
        self.assertEqual(self.json_request(f"/api/jobs/{jid}")["counts"], {"solids": 5, "holes": 4})

    def test_standalone_images_preview_and_ocr_coordinates(self):
        png = io.BytesIO()
        image = Image.new("RGB", (640, 400), "white")
        ImageDraw.Draw(image).rectangle((75, 80, 190, 195), outline="black", width=4)
        image.save(png, format="PNG")
        meta = self.upload("sheet.png", png.getvalue())
        self.assertEqual(meta["image"]["size_px"], [640, 400])
        self.assertNotIn("pdf", meta)
        fid = meta["file_id"]
        with self.request(f"/api/drawings/{fid}/pdf-preview") as preview:
            self.assertEqual(preview.read(8), b"\x89PNG\r\n\x1a\n")

        def sample_ocr(path, *, evidence=False, page_mm=None):
            if path.name == "preview.png":
                return {"status": "read", "texts": [{"text": "900", "box_px": [90, 95, 120, 110], "score": .95}]}
            return {"status": "empty", "texts": []}

        with patch.object(self.jobs.ocr, "read_sheet", side_effect=sample_ocr):
            evidence = self.json_request(f"/api/drawings/{fid}/evidence")
        self.assertEqual(evidence["page"]["geometry_status"], "raster_only")
        self.assertEqual(evidence["page"]["source_space"], "image_px")
        self.assertEqual(evidence["geometry"], [])
        text = evidence["texts"][0]
        self.assertEqual(text["source"], "ocr")
        self.assertEqual(text["raw_text"], "900")
        self.assertEqual(text["bbox"], [90, 290, 120, 305])
        self.assertEqual(text["box_px"], [90, 95, 120, 110])
        self.assertEqual(text["raster_id"], evidence["page"]["preview"]["id"])
        self.assertTrue(all(v["scale"]["source_to_model_mm"] is None for v in evidence["views"]))
        jid = self.start(fid)
        terminal = self.events(jid, after_terminal=True)[-1]
        self.assertEqual(terminal["type"], "error")
        self.assertIn("AI 没有给出可用的方案", terminal["message"])
        self.assertEqual(self.json_request(f"/api/jobs/{jid}/files/evidence"), evidence)

        jpeg = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        image.save(jpeg, format="JPEG", exif=exif)
        uploaded = self.upload("sheet.jpg", jpeg.getvalue())
        self.assertEqual(uploaded["image"]["size_px"], [400, 640])
        with self.assertRaises(HTTPError) as failure:
            self.upload("wrong.png", jpeg.getvalue())
        self.assertEqual(failure.exception.code, 400)
        self.assertIn("扩展名与内容一致", json.load(failure.exception)["detail"])

    def test_selected_pdf_page_has_independent_evidence_and_preview(self):
        source = reference_pdf()
        first = self.upload("two-pages.pdf", source)
        fid = first["file_id"]
        second = self.json_request(f"/api/drawings/{fid}/pdf-page?page=2", {})
        same = self.upload("two-pages.pdf", source)
        self.assertEqual(same["file_id"], fid)
        first_evidence = self.json_request(f"/api/drawings/{fid}/evidence")
        second_evidence = self.json_request(f"/api/drawings/{second['file_id']}/evidence")
        self.assertEqual(first_evidence["document"]["id"], second_evidence["document"]["id"])
        self.assertEqual(second_evidence["page"]["number"], 2)
        self.assertNotEqual(first_evidence["page"]["id"], second_evidence["page"]["id"])
        self.assertTrue(any(t["raw_text"] == "PAGE TWO" for t in second_evidence["texts"]))
        self.assertFalse(any(t["raw_text"] == "PAGE TWO" for t in first_evidence["texts"]))
        crop = first_evidence["views"][0]["crop"]["file"]
        with self.request(f"/api/drawings/{fid}/evidence-regions/{crop}") as preview:
            self.assertEqual(preview.read(8), b"\x89PNG\r\n\x1a\n")

    def test_vector_pdf_upload_render_and_job_without_an_answer(self):
        name = "四柱设备支座-测试图.pdf"
        meta = self.json_request(f"/api/samples/{quote(name)}", {}, method="POST")
        self.assertEqual(meta["format"].lower(), "pdf")
        self.assertFalse(meta["pdf"]["scanned"])
        self.assertFalse(meta["pdf"]["preview_only"])
        fid = meta["file_id"]
        with self.request(f"/api/drawings/{fid}/pdf-preview") as preview:
            self.assertEqual(preview.read(8), b"\x89PNG\r\n\x1a\n")
        with self.assertRaises(HTTPError) as failure:
            self.json_request(f"/api/drawings/{fid}/pdf-page?page=0", {})
        self.assertEqual(failure.exception.code, 400)
        jid = self.start(fid)
        events = self.events(jid)
        # a page without an answer of the AI must not come out as a model
        self.assertEqual(events[-1]["type"], "error", events[-1])
        self.assertIn("AI 没有给出可用的方案", events[-1]["message"])
        record = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual(record["pdf_page"], 1)
        self.assertFalse(record.get("files"))

    def test_scanned_pdf_without_an_ai_answer_reports_error(self):
        image = Image.new("RGB", (320, 240), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 40, 280, 200), outline="black", width=3)
        draw.ellipse((85, 85, 120, 120), outline="black", width=3)
        raster = io.BytesIO()
        image.save(raster, format="PDF", resolution=96)
        meta = self.upload("scan.pdf", raster.getvalue())
        self.assertTrue(meta["pdf"]["scanned"])
        jid = self.start(meta["file_id"])
        events = self.events(jid, after_terminal=True)
        self.assertEqual(events[-1]["type"], "error", events[-1])
        self.assertIn("AI 没有给出可用的方案", events[-1]["message"])
        record = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual(record["state"], "error")
        self.assertFalse(record.get("files"))

    def test_live_sse_waits_for_terminal_error(self):
        meta = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})
        started_saving = threading.Event()
        release = threading.Event()
        save = self.jobs.Job.save_meta

        def delay_save(job):
            if job.meta.get("state") == "error":
                started_saving.set()
                release.wait(timeout=12)
            save(job)

        with patch.object(self.jobs, "load_upload", side_effect=DrawingError("S00 test read failure")), \
                patch.object(self.jobs.Job, "save_meta", delay_save):
            jid = self.start(meta["file_id"])
            try:
                self.assertTrue(started_saving.wait(timeout=5))
                with self.request(f"/api/jobs/{jid}/events") as response:
                    live = []
                    for line in response:
                        if not line.startswith(b"data: "):
                            continue
                        event = json.loads(line[6:])
                        live.append(event)
                        if event["type"] == "log" and event["level"] == "error":
                            self.assertFalse(self.jobs.get_job(jid).finished)
                            release.set()
            finally:
                release.set()
            replay = self.events(jid, after_terminal=True)
        self.assertEqual(live, replay)
        self.assertEqual(live[-1]["type"], "error")
        self.assertIn("S00 test read failure", live[-1]["message"])
        self.assertEqual(self.json_request(f"/api/jobs/{jid}")["acceptance"]["status"], "failed")

    def test_cancel_running_job(self):
        meta = self.json_request(f"/api/samples/{quote('双柱系缆桩.dxf')}", {})
        release = threading.Event()
        entered = threading.Event()
        pace = self.jobs._pace

        def wait_for_cancel(*args):
            entered.set()
            if not release.wait(timeout=10):
                raise RuntimeError("test did not release the job")
            return pace(*args)

        with patch.object(self.jobs, "_pace", side_effect=wait_for_cancel):
            jid = self.start(meta["file_id"])
            try:
                self.assertTrue(entered.wait(timeout=5))
                self.assertTrue(self.json_request(f"/api/jobs/{jid}/cancel", {})["ok"])
            finally:
                release.set()
            self.assertEqual(self.events(jid, after_terminal=True)[-1]["type"], "cancelled")
        self.assertEqual(self.json_request(f"/api/jobs/{jid}")["state"], "cancelled")

    def test_legacy_history_rebases_existing_download_path(self):
        jid = "20200101-000000-abcd"
        folder = self.history / jid
        folder.mkdir()
        (folder / "LEGACY.mac").write_bytes(b"NEW EQUI /LEGACY\n")
        legacy = {"id": jid, "state": "done", "files": {"mac": "LEGACY.mac"}, "plan": {}, "links": {},
                  "output_dir": "X:/old-machine", "macro_path": "X:/old-machine/LEGACY.mac"}
        (folder / "job.json").write_text(json.dumps(legacy), encoding="utf-8")
        listing = self.json_request("/api/jobs")
        listed = next(item for item in listing if item["id"] == jid)
        self.assertNotIn("plan", listed)
        self.assertNotIn("links", listed)
        record = self.json_request(f"/api/jobs/{jid}")
        self.assertEqual(Path(record["macro_path"]), folder / "LEGACY.mac")
        self.assertNotIn("acceptance_status", record)
        with self.request(f"/api/jobs/{jid}/files/mac") as response:
            self.assertEqual(response.read(), b"NEW EQUI /LEGACY\n")


if __name__ == "__main__":
    unittest.main()
