"""One evidence-scoped deterministic repair; candidates are isolated until fully rechecked."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

from . import acceptance, assembly_plan, cad_runtime, dimensions, modeling_plan, projection_validation
from .am12 import Cancelled

LIMIT = 1
RECHECK_SECONDS = 45
PRODUCED = (*cad_runtime.FILES.values(), *projection_validation.FILES.values())


def _revision(raw):
    return hashlib.sha256(json.dumps(raw, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _scope(model, comparison, sources):
    invalid = [row for row in comparison["checks"] if row["status"] == "fail" and row["kind"] == "center_distance"]
    valid_bindings = {row["id"]: row for row in sources["dimensions"]["bindings"]
                      if row["status"] == "bound" and row["kind"] == "center_distance" and
                      row["source"] in ("cad_dimension", "native_pdf")}
    holes = {f["id"]: f["part_id"] for f in model["features"] if f["kind"] == "hole"}
    targets = {}
    for row in invalid:
        matches = [valid_bindings[id] for id in row["source_ids"] if id in valid_bindings and
                   set(valid_bindings[id]["feature_ids"]) == set(row["feature_ids"]) and
                   valid_bindings[id]["value"] == row["expected"]]
        if len(matches) != 1 or row.get("axis") not in ("x", "y", "z") or row.get("actual") is None:
            return {}, invalid
        binding = matches[0]
        for id in binding["feature_ids"]:
            if holes.get(id) != binding["part_id"]:
                return {}, invalid
            targets.setdefault(id, set()).add("xyz".index(row["axis"]))
    return targets, invalid


def _changes(before, after, targets):
    parts = ("schema_version", "page_id", "unit", "world_frame", "assembly", "parts", "bodies", "features",
             "placements", "constraints", "source_issues")
    if any(before[key] != after[key] for key in parts):
        return None
    model0, _, geoms0 = modeling_plan.resolve_for_execution(before)
    model1, _, geoms1 = modeling_plan.resolve_for_execution(after)
    if len(model0.operations) != len(model1.operations):
        return None
    changes = []
    for old, new in zip(model0.operations, model1.operations):
        if old.model_dump(exclude={"geometry"}) != new.model_dump(exclude={"geometry"}):
            return None
        a, b = geoms0[old.id], geoms1[new.id]
        if a == b:
            continue
        if (old.kind != "cut" or old.feature_id not in targets or a.get("kind") != "cylinder" or
                {k: v for k, v in a.items() if k != "center"} != {k: v for k, v in b.items() if k != "center"}):
            return None
        changed_axes = {i for i, (x, y) in enumerate(zip(a["center"], b["center"])) if x != y}
        if not changed_axes <= targets[old.feature_id]:
            return None
        changes.append({"operation_id": old.id, "feature_id": old.feature_id, "body_id": old.body_id,
                        "before_mm": a["center"], "after_mm": b["center"]})
    return changes


def run(job, initial, evidence, structure, artifacts, *, origin, thickness, on_state, limit=LIMIT,
        tolerance=modeling_plan.TOL):
    """Return (accepted CAD report, active plan, attempts)."""
    history = {"schema_version": "2.0", "job_id": job.id, "max_rounds": limit,
               "round_time_limit_s": RECHECK_SECONDS, "ai_calls": 0, "cost_usd": 0, "rounds": []}

    def log(reason):
        history["stop_reason"] = reason
        acceptance.write(job.dir / acceptance.HISTORY, history)

    output_names = ("drawing_evidence.json", "semantics.json", *dimensions.FILES.values(), modeling_plan.FILENAME)
    with tempfile.TemporaryDirectory(dir=job.dir, prefix="acceptance-") as temporary:
        parent = Path(temporary)
        baseline = parent / "initial"
        baseline.mkdir()
        for name in output_names:
            shutil.copy2(job.dir / name, baseline / name)
        try:
            cad = cad_runtime.run(baseline / modeling_plan.FILENAME, baseline, origin=origin,
                                  cancelled=job.cancelled, evidence_dir=baseline)
        except cad_runtime.CadError:
            if (baseline / cad_runtime.REPORT).is_file():
                shutil.copy2(baseline / cad_runtime.REPORT, job.dir / cad_runtime.REPORT)
            log("cad_failed")
            raise
        except Cancelled:
            log("cancelled")
            raise
        active, model = baseline, initial
        comparison = acceptance.read(baseline / projection_validation.FILES["validation_report"])
        targets, triggers = _scope(initial, comparison, artifacts)
        reason = "verification_complete" if comparison["status"] == "passed" else "requires_confirmation"
        if targets and not limit:
            reason = "repair_disabled"
        if targets and limit:
            on_state("repairing")
            began = time.monotonic()
            entry = {"round": 1, "stage": "S03", "revalidated": ["S04", "S05", "S06"],
                     "method": "rebind_and_resolve_from_saved_evidence", "before_revision": _revision(initial),
                     "before_checks": triggers, "accepted": False, "status": "running", "cost_usd": 0}
            history["rounds"].append(entry)
            log("checking_candidate")
            try:
                if job.cancelled():
                    raise Cancelled()
                rebound = dimensions.build(evidence, structure, user_thickness=thickness)
                candidate = assembly_plan.compile_plan(evidence, structure, rebound)
                changes = _changes(initial, candidate, targets) if candidate["precheck"]["status"] == "ready" else None
                entry.update(candidate_revision=_revision(candidate), changes=changes or [])
                if not changes or entry["candidate_revision"] == entry["before_revision"]:
                    reason = "unchanged_candidate" if changes == [] else "unconfirmed_scope"
                else:
                    staged = parent / "candidate"
                    staged.mkdir()
                    for name in output_names[:2]:
                        shutil.copy2(baseline / name, staged / name)
                    for key, name in dimensions.FILES.items():
                        acceptance.write(staged / name, rebound[key])
                    acceptance.write(staged / modeling_plan.FILENAME, candidate)
                    remaining = RECHECK_SECONDS - (time.monotonic() - began)
                    if remaining <= 0:
                        raise cad_runtime.CadError("本轮修正已超过时限。", code="repair_timeout")
                    candidate_cad = cad_runtime.run(staged / modeling_plan.FILENAME, staged, origin=origin,
                                                    cancelled=job.cancelled, evidence_dir=staged, timeout=remaining)
                    assessed = acceptance.assess(staged, job.id, attempt_count=1, tolerance=tolerance)
                    revised = acceptance.read(staged / projection_validation.FILES["validation_report"])
                    repaired = {(row["view_id"], tuple(row["feature_ids"])): row for row in revised["checks"]
                                if row["kind"] == "center_distance" and row["status"] == "pass"}
                    matched = [repaired.get((row["view_id"], tuple(row["feature_ids"]))) for row in triggers]
                    entry.update(after_summary=revised["summary"], after_checks=[row for row in matched if row],
                                 after_acceptance=assessed["status"],
                                 remaining_checks=[row for row in revised["checks"] if row["status"] != "pass"])
                    if assessed["status"] == "passed" and all(matched):
                        reason = "accepted"
                        entry["accepted"] = True
                        active, model, cad = staged, candidate, candidate_cad
                    else:
                        reason = "round_limit_without_full_acceptance"
            except Cancelled:
                entry["status"] = "cancelled"
                log("cancelled")
                raise
            except (cad_runtime.CadError, modeling_plan.PlanError) as exc:
                entry["error"] = {"code": getattr(exc, "code", "plan_error"), "message": str(exc)}
                reason = "candidate_failed"
            entry.update(status=reason, elapsed_s=round(time.monotonic() - began, 3))
        if job.cancelled():
            log("cancelled")
            raise Cancelled()
        cad_runtime.publish(active, job.dir, PRODUCED)
        if active is not baseline:
            for name in output_names[2:]:
                (active / name).replace(job.dir / name)
        log(reason)
    return cad, model, len(history["rounds"])
