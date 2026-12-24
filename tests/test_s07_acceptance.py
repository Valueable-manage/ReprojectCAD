import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core import acceptance, assembly_plan, cad_runtime, dimensions, drawing_evidence, repair, semantics
from core.dxf_reader import read_drawing
from tests.s06_fixture import write_sheet


def snapshot(folder):
    source = folder / "plate.dxf"
    write_sheet(source, declared=True)
    evidence = drawing_evidence.build({"file_id": "fixture", "name": source.name}, read_drawing(source), source, folder)
    bom = semantics.material_rows(evidence)
    structure = semantics.report(evidence, bom, semantics.rule_candidates(evidence, None, bom),
                                  requested="offline", engine="offline", provider_status="not_requested")
    artifacts = dimensions.build(evidence, structure)
    model = assembly_plan.compile_plan(evidence, structure, artifacts)
    acceptance.write(folder / "drawing_evidence.json", evidence)
    acceptance.write(folder / "semantics.json", structure)
    acceptance.write(folder / "modeling_plan.json", model)
    for key, name in dimensions.FILES.items():
        acceptance.write(folder / name, artifacts[key])
    return evidence, structure, artifacts, model


def wrong_pitch(model):
    draft = copy.deepcopy(model)
    params = {p["id"]: p for p in draft["parameters"]}
    for op in draft["operations"]:
        if op["kind"] == "cut":
            row = params[op["geometry"]["center"][0]]
            row["value"] = row["value"] * 800 / 900
    return draft


class ClosedLoopTests(unittest.TestCase):
    def folder(self):
        temp = tempfile.TemporaryDirectory(prefix="2dto3d-s07-")
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def evaluate(self, folder, model):
        acceptance.write(folder / "modeling_plan.json", model)
        cad_runtime.run(folder / "modeling_plan.json", folder, origin="bottom-center",
                        cancelled=lambda: False, evidence_dir=folder)
        return acceptance.assess(folder, "fixture")

    def repair(self, folder, evidence, structure, artifacts, draft, *, cancelled=lambda: False,
               on_state=lambda status: None, limit=1):
        acceptance.write(folder / "modeling_plan.json", draft)
        job = SimpleNamespace(dir=folder, id="fixture", cancelled=cancelled)
        return repair.run(job, draft, evidence, structure, artifacts,
                          origin="bottom-center", thickness=None, on_state=on_state, limit=limit)

    def test_zero_rounds_keeps_wrong_pitch_as_diagnostic(self):
        out = self.folder()
        evidence, structure, artifacts, model = snapshot(out)
        draft = wrong_pitch(model)
        _, chosen, rounds = self.repair(out, evidence, structure, artifacts, draft, limit=0)
        self.assertEqual((chosen, rounds), (draft, 0))
        self.assertEqual(acceptance.read(out / acceptance.HISTORY)["stop_reason"], "repair_disabled")
        self.assertEqual(acceptance.assess(out, "fixture")["status"], "failed")

    def test_rebinds_800_to_900_from_original_evidence_and_revalidates_every_gate(self):
        out = self.folder()
        evidence, structure, artifacts, model = snapshot(out)
        states = []
        _, chosen, rounds = self.repair(out, evidence, structure, artifacts, wrong_pitch(model), on_state=states.append)
        self.assertEqual((states, rounds, chosen), (["repairing"], 1, model))
        report = acceptance.assess(out, "fixture", attempt_count=rounds)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(all(row["status"] == "pass" for row in report["checks"]))
        history = acceptance.read(out / acceptance.HISTORY)
        attempt = history["rounds"][0]
        self.assertTrue(attempt["accepted"])
        self.assertEqual((attempt["before_checks"][0]["actual"], attempt["after_checks"][0]["actual"]), (800, 900))
        self.assertEqual(attempt["before_checks"][0]["expected"], 900)
        self.assertTrue(attempt["before_checks"][0]["source_ids"])
        self.assertEqual({tuple(row["before_mm"]) for row in attempt["changes"]}, {(-400, 0, 0), (400, 0, 0)})
        self.assertEqual({tuple(row["after_mm"]) for row in attempt["changes"]}, {(-450, 0, 0), (450, 0, 0)})
        self.assertEqual(history["ai_calls"], 0)

    def test_candidate_with_new_critical_error_is_rejected_after_one_round(self):
        out = self.folder()
        evidence, structure, artifacts, model = snapshot(out)
        original = wrong_pitch(model)
        real = cad_runtime.run

        def injected(plan, folder, **kwargs):
            result = real(plan, folder, **kwargs)
            if folder.name == "candidate":
                path = folder / "validation_report.json"
                changed = acceptance.read(path)
                changed["checks"].append({"id": "S06:injected", "kind": "part_extra", "status": "fail"})
                changed["status"] = "failed"
                changed["summary"]["failed"] = 1
                acceptance.write(path, changed)
            return result

        with patch.object(cad_runtime, "run", side_effect=injected) as worker:
            _, chosen, rounds = self.repair(out, evidence, structure, artifacts, original)
        self.assertEqual(worker.call_count, 2)
        self.assertEqual((chosen, rounds), (original, 1))
        history = acceptance.read(out / acceptance.HISTORY)
        self.assertFalse(history["rounds"][0]["accepted"])
        self.assertEqual(history["stop_reason"], "round_limit_without_full_acceptance")
        self.assertEqual(acceptance.assess(out, "fixture")["status"], "failed")
        check = next(row for row in acceptance.read(out / "validation_report.json")["checks"] if row["kind"] == "center_distance")
        self.assertEqual(check["actual"], 800)

    def test_unchanged_proposal_does_not_run_again(self):
        out = self.folder()
        evidence, structure, artifacts, model = snapshot(out)
        draft = wrong_pitch(model)
        with patch.object(assembly_plan, "compile_plan", return_value=draft), patch.object(
                cad_runtime, "run", wraps=cad_runtime.run) as worker:
            _, chosen, rounds = self.repair(out, evidence, structure, artifacts, draft)
        self.assertEqual(worker.call_count, 1)
        self.assertEqual((chosen, rounds), (draft, 1))
        self.assertEqual(acceptance.read(out / acceptance.HISTORY)["stop_reason"], "unchanged_candidate")

    def test_missing_confirmed_hole_stays_failed_and_is_not_repaired_by_deleting_evidence(self):
        out = self.folder()
        evidence, structure, artifacts, model = snapshot(out)
        draft = copy.deepcopy(model)
        final = draft["operations"].pop()
        draft["features"] = [f for f in draft["features"] if f["id"] != final["feature_id"]]
        _, chosen, rounds = self.repair(out, evidence, structure, artifacts, draft)
        self.assertEqual((chosen, rounds), (draft, 0))
        report = acceptance.assess(out, "fixture")
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any(row["stage"] == "S04" and row["status"] == "fail" for row in report["checks"]))
        missing = [row for row in report["routes"] if row["kind"] == "hole_missing"]
        self.assertIn(final["feature_id"], missing[0]["feature_ids"])

    def test_missing_check_and_changed_revision_cannot_deliver(self):
        out = self.folder()
        _, _, _, model = snapshot(out)
        report = self.evaluate(out, model)
        captured = acceptance.proof(out)
        model_file = out / "modeling_plan.json"
        original = model_file.read_bytes()
        model_file.write_bytes(original + b" ")
        self.assertEqual(acceptance.seal(out, report, ["model.step"], checked=captured)["status"], "stale")
        model_file.write_bytes(original)
        sealed = acceptance.seal(out, report, ["model.step"])
        acceptance.write(out / acceptance.REPORT, sealed)
        record = {"id": "fixture", "state": "done", "files": {"step": "model.step"},
                  "acceptance": {"status": "passed", "revision": sealed["revision"]}}
        self.assertTrue(acceptance.current(out, record))
        report_path = out / "validation_report.json"
        comparison = acceptance.read(report_path)
        strict_case = copy.deepcopy(comparison)
        pitch = next(row for row in strict_case["checks"] if row["kind"] == "center_distance")
        pitch.update(actual=pitch["expected"] + 0.0008, residual=0.0008)
        acceptance.write(report_path, strict_case)
        self.assertEqual(acceptance.assess(out, "fixture")["status"], "passed")
        self.assertEqual(acceptance.assess(out, "fixture", tolerance=0.0005)["status"], "failed")
        comparison["checks"].append({"id": "skipped", "kind": "required_view", "status": "not_run"})
        acceptance.write(report_path, comparison)
        self.assertFalse(acceptance.current(out, record))
        self.assertEqual(acceptance.assess(out, "fixture")["status"], "not_verified")
        comparison["checks"] = [row for row in comparison["checks"] if row["kind"] != "center_distance"
                                and row["status"] == "pass"]
        comparison["summary"]["passed"] = len(comparison["checks"])
        acceptance.write(report_path, comparison)
        self.assertEqual(acceptance.assess(out, "fixture")["status"], "not_verified")

    def test_cancelled_repair_has_no_promoted_geometry(self):
        out = self.folder()
        evidence, structure, artifacts, model = snapshot(out)
        checking = []
        with self.assertRaises(cad_runtime.Cancelled):
            self.repair(out, evidence, structure, artifacts, wrong_pitch(model), cancelled=lambda: bool(checking),
                        on_state=checking.append)
        self.assertEqual(acceptance.read(out / acceptance.HISTORY)["stop_reason"], "cancelled")
        self.assertEqual(checking, ["repairing"])
        self.assertFalse((out / "model.step").exists())
