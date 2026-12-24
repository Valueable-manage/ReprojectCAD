"""Process boundary for the bundled OpenCASCADE runtime."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .am12 import Cancelled
from .paths import ROOT

TARGET = ROOT / "runtime" / "cad-packages"
VERSIONS = {"cadquery": "2.8.0", "cadquery_ocp": "7.9.3.1.1"}
REPORT = "geometry_report.json"
FILES = {"step": "model.step", "brep": "model.brep", "cad_bodies": "cad_bodies.zip",
         "cad_preview": "cad_preview.json", "geometry_report": REPORT,
         "obj": "model.obj", "stl": "model.stl"}
_slot = threading.BoundedSemaphore(1)
TIMEOUT = 180


class CadError(ValueError):
    def __init__(self, message, *, code="cad_error", context=None):
        super().__init__(message)
        self.code = code
        self.context = context or {}


def availability():
    installed = all((TARGET / f"{package}-{version}.dist-info").is_dir() for package, version in VERSIONS.items())
    return {"status": "installed" if installed else "missing",
            "cadquery": VERSIONS["cadquery"], "ocp": VERSIONS["cadquery_ocp"]}


def load():
    if availability()["status"] != "installed":
        raise CadError("缺少 S05 CAD 离线依赖 runtime/cad-packages，精确建模已停止。", code="kernel_missing")
    if str(TARGET) not in sys.path:
        sys.path.insert(0, str(TARGET))
    try:
        import cadquery
        import OCP
    except (ImportError, OSError) as exc:
        raise CadError(f"CAD 内核或其 DLL 无法加载：{exc}", code="kernel_load") from exc
    if cadquery.__version__ != VERSIONS["cadquery"] or OCP.__version__ != VERSIONS["cadquery_ocp"].rsplit(".", 1)[0]:
        raise CadError("加载的 CAD 内核版本与离线依赖锁不一致。", code="kernel_version")
    return cadquery


def _failure(folder, error):
    report = {"schema_version": "2.0", "status": "invalid", "unit": "mm",
              "errors": [{"code": error.code, "message": str(error), **error.context}]}
    (folder / REPORT).write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")


def publish(source, target, names=tuple(FILES.values())):
    if any(not (source / name).is_file() or (target / name).exists() for name in names):
        raise CadError("CAD 结果文件不完整或目标文件已存在。", code="artifact_publish")
    moved = []
    try:
        for name in names:
            path = target / name
            (source / name).replace(path)
            moved.append(path)
    except OSError as exc:
        for path in moved:
            path.unlink()
        raise CadError("无法完整保存 CAD 结果。", code="artifact_publish") from exc


def run(plan_path, folder, *, origin, cancelled, evidence_dir=None, timeout=TIMEOUT, overlap=False):
    if not _slot.acquire(blocking=False):
        busy = CadError("CAD 内核正在处理另一项任务，请等待完成后重试。", code="kernel_busy")
        _failure(folder, busy)
        raise busy
    try:
        if availability()["status"] != "installed":
            raise CadError("缺少 S05 CAD 离线依赖 runtime/cad-packages，精确建模已停止。", code="kernel_missing")
        with tempfile.TemporaryDirectory(dir=folder, prefix="cad-work-") as temporary:
            draft = Path(temporary)
            command = [sys.executable, "-I", "-B", "-X", "utf8", "-m", "core.cad_worker",
                       str(plan_path), str(draft), "--origin", origin]
            if overlap:
                command.append("--overlap")
            names = tuple(FILES.values())
            if evidence_dir is not None:
                from .projection_validation import FILES as projection_files

                command.extend(("--evidence-dir", str(evidence_dir)))
                names += tuple(projection_files.values())
            try:
                worker = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as exc:
                raise CadError("不能启动本机 CAD 进程。", code="worker_start") from exc
            deadline = time.monotonic() + timeout
            try:
                while worker.poll() is None:
                    if cancelled():
                        raise Cancelled()
                    if time.monotonic() >= deadline:
                        raise CadError("CAD 几何处理超时，已停止。", code="worker_timeout")
                    try:
                        worker.wait(timeout=.15)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()
            if cancelled():
                raise Cancelled()
            report_path = draft / REPORT
            if not report_path.is_file():
                raise CadError("CAD 引擎结束时没有返回几何报告。", code="worker_exit")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if worker.returncode or report.get("status") != "verified":
                shutil.copy2(report_path, folder / REPORT)
                first = (report.get("errors") or [{"message": "CAD Worker 未完成验证。"}])[0]
                raise CadError(first["message"], code=first.get("code", "worker_failed"))
            publish(draft, folder, names)
            return report
    except CadError as exc:
        if not (folder / REPORT).is_file():
            _failure(folder, exc)
        raise
    finally:
        _slot.release()
