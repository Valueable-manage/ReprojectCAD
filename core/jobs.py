"""Uploads and modelling jobs: the end-to-end pipeline with a live event stream."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

from . import ai_planner, analyzer, assembly_plan, cad_runtime, drawing_evidence, image_reader, mesh_export, modeling_plan, ocr, plan_check, pml, prep, prep_scan, prep_vision
from . import dimensions, semantic_ai, semantics
from . import acceptance, agent, cad_settle, plan_review, projection_validation, repair, review_route, workbench
from . import plan as planlib
from . import settings as settings_mod
from .am12 import Cancelled, DriverError, make_driver
from .dxf_reader import DrawingError, read_drawing
from .paths import JOBS, UPLOADS, ensure_dirs

STAGES = [
    ("env", "检查运行环境", 3),
    ("parse", "读取图纸", 6),
    ("views", "识别视图与比例", 6),
    ("prep", "图纸预处理", 6),
    ("plan", "识别部件并生成方案", 8),
    ("check", "CAD 建模与投影校验", 8),
    ("pml", "生成 AM12 命令", 4),
    ("connect", "连接 AM12", 5),
    ("build", "AM12 逐步建模", 55),
    ("export", "保存与导出", 5),
]
_STAGE_WEIGHT = {k: w for k, _, w in STAGES}
_STAGE_ORDER = [k for k, _, _ in STAGES]
_am12_lock = threading.Lock()
_pdf_page_lock = threading.Lock()
_evidence_lock = threading.RLock()
_structure_ai_slot = threading.BoundedSemaphore(1)


# ====================================================================== uploads
def _short_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_of(folder: Path, meta: dict) -> Path:
    """Where the sheet itself lives: a PDF sub-page shares the file of its first page."""
    return UPLOADS / str(meta.get("pdf_source") or folder.name) / str(meta.get("name") or "")


def find_upload_by_hash(digest: str) -> str | None:
    """The upload that already holds these exact bytes, if there is one."""
    for folder in sorted(UPLOADS.iterdir(), reverse=True):
        meta_path = folder / "meta.json"
        if not folder.is_dir() or not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (meta.get("pdf") or {}).get("page", 1) != 1:
            continue
        if meta.get("sha256") == digest:
            return folder.name
        if meta.get("sha256"):
            continue
        src = _source_of(folder, meta)
        if not src.is_file():
            continue
        try:
            if _sha256(src.read_bytes()) != digest:
                continue
        except OSError:
            continue
        # remember it, so the next upload does not have to read the file again
        meta["sha256"] = digest
        try:
            meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        return folder.name
    return None


def delete_upload(fid: str) -> tuple[bool, str]:
    """Remove one drawing from the machine. Finished jobs keep their own copy."""
    folder = UPLOADS / fid
    if folder.parent != UPLOADS or not (folder / "meta.json").is_file():
        return False, "图纸不存在"
    for job in _jobs.values():
        if job.fid == fid and job.state == "running":
            return False, "这张图纸正在被一个任务使用，请等任务结束或先取消它。"
    # PDF sub-pages share the file of their first page: they go with it
    for other in UPLOADS.iterdir():
        meta_path = other / "meta.json"
        if other.is_dir() and other != folder and meta_path.is_file():
            try:
                if json.loads(meta_path.read_text(encoding="utf-8")).get("pdf_source") == fid:
                    shutil.rmtree(other, ignore_errors=True)
            except (OSError, ValueError):
                pass
    shutil.rmtree(folder, ignore_errors=True)
    return True, ""


def _hash_groups() -> dict[str, set[str]]:
    """Upload folders grouped by the content of the sheet they hold."""
    groups: dict[str, set[str]] = {}
    for folder in UPLOADS.iterdir():
        meta_path = folder / "meta.json"
        if not folder.is_dir() or not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        digest = meta.get("sha256")
        if not digest:
            src = _source_of(folder, meta)
            if src.is_file():
                try:
                    digest = _sha256(src.read_bytes())
                except OSError:
                    digest = None
        if digest:
            groups.setdefault(digest, set()).add(folder.name)
    return groups


def _job_runs() -> list[dict]:
    out = []
    for d in sorted(JOBS.iterdir(), reverse=True):
        f = d / "job.json"
        if not f.is_file():
            continue
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        counts = rec.get("counts") or {}
        out.append({"id": rec.get("id") or d.name, "file_id": rec.get("file_id"),
                    "created": rec.get("created", ""), "state": rec.get("state", ""),
                    "part_name": rec.get("part_name", ""), "file_name": rec.get("file_name", ""),
                    "solids": counts.get("solids"), "holes": counts.get("holes"),
                    "duration": rec.get("duration"), "cost_usd": rec.get("cost_usd")})
    return out


def runs_by_upload() -> dict[str, list[dict]]:
    """For every upload, the jobs that already modelled the same sheet (newest first).

    Copies of one sheet share their jobs: the reminder has to fire on the second
    run of a drawing, not only on the second upload of the same file.
    """
    groups = _hash_groups()
    by_fid: dict[str, list[dict]] = {}
    for job in _job_runs():
        fid = job.get("file_id")
        if not fid:
            continue
        digest = next((h for h, fids in groups.items() if fid in fids), None)
        for same in (groups.get(digest, {fid}) if digest else {fid}):
            by_fid.setdefault(same, []).append({k: v for k, v in job.items() if k != "file_id"})
    return by_fid


def runs_for_upload(fid: str) -> list[dict]:
    return runs_by_upload().get(fid, [])


def register_upload(src_name: str, data: bytes) -> dict:
    ensure_dirs()
    digest = _sha256(data)
    existing = find_upload_by_hash(digest)
    if existing:
        # the same sheet is already here: keep one copy instead of piling them up
        meta = upload_meta(existing)
        suffix = Path(src_name).suffix.lower()
        expected = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".pdf": "PDF",
                    ".dwg": "DWG", ".dxf": "DXF"}.get(suffix)
        if expected and meta.get("format", "").upper() != expected:
            raise DrawingError("请选择扩展名与内容一致的图纸文件。")
        meta["duplicate"] = True
        meta["previous_jobs"] = runs_for_upload(existing)
        return meta
    fid = _short_id()
    folder = UPLOADS / fid
    folder.mkdir(parents=True)
    safe = Path(src_name).name or "drawing.dxf"
    path = folder / safe
    path.write_bytes(data)
    meta = process_upload(fid, path)
    meta["sha256"] = digest
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def select_pdf_page(fid: str, number: int) -> dict:
    """Keep a stable page ID per selection. Jobs refer to immutable snapshots."""
    meta = upload_meta(fid)
    if 'pdf' not in meta:
        raise DrawingError("仅 PDF 图纸支持翻页。")
    if not 1 <= number <= meta['pdf']['page_count']:
        raise DrawingError(f"PDF 页码超出范围，文件共 {meta['pdf']['page_count']} 页。")
    root = meta['pdf_source']
    target = root if number == 1 else f"{root}-p{number}"
    folder = UPLOADS / target
    with _pdf_page_lock:
        if (folder / "meta.json").is_file():
            return upload_meta(target)
        folder.mkdir(exist_ok=True)
        return process_upload(target, UPLOADS / root / meta['name'], page=number, source=root)


def process_upload(fid: str, path: Path, *, page: int = 1, source: str = "") -> dict:
    folder = UPLOADS / fid
    s = settings_mod.load()
    try:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            from .pdf_reader import read_pdf
            drawing = read_pdf(path, page, folder / "preview.png")
        elif suffix in image_reader.DRAWING_IMAGE_SUFFIXES:
            drawing = image_reader.read_drawing_image(path, folder / "preview.png")
        else:
            drawing = read_drawing(path, s["cad"].get("oda_converter", ""))
    except DrawingError:
        # A sub-page shares the original PDF with page 1. Only discard its own cache.
        shutil.rmtree(folder, ignore_errors=True)
        raise
    (folder / "drawing.json").write_text(json.dumps(drawing, ensure_ascii=False), encoding="utf-8")
    preview = {"views": [], "projection": None, "scale": None, "primitive_count": 0, "warnings": [], "error": None}
    raster = drawing.get("image") or drawing.get("pdf") or {}
    if raster.get("scanned"):
        preview.update(hole_count=0, solid_count=0, equipment_name="", image_only=True,
                       warnings=[raster["message"]])
    else:
        try:
            if drawing.get("pdf", {}).get("preview_only"):
                raise analyzer.AnalysisError(drawing["pdf"]["message"])
            a = analyzer.analyze(drawing)
            holes = sum(1 for part in a["plan"]["primitives"] if part["negative"])
            preview.update(views=a["views"], projection=a["projection"], scale=a["scale"],
                           primitive_count=len(a["plan"]["primitives"]), warnings=a["warnings"],
                           hole_count=holes, solid_count=len(a["plan"]["primitives"]) - holes,
                           equipment_name=a["plan"]["equipment_name"])
        except (analyzer.AnalysisError, planlib.PlanError) as exc:
            preview["error"] = str(exc)
    meta = {
        "file_id": fid,
        "name": path.name,
        "size": path.stat().st_size,
        "format": drawing["format"],
        "dxf_version": drawing["dxf_version"],
        "units": drawing["units"],
        "title": drawing["title"],
        "layers": drawing["layers"][:30],
        "counts": drawing["counts"],
        "entity_count": len(drawing["entities"]),
        "dim_count": len(drawing["dims"]),
        "analysis": preview,
    }
    if "pdf" in drawing:
        meta.update(pdf=drawing["pdf"], pdf_source=source or fid)
    if "image" in drawing:
        meta["image"] = drawing["image"]
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    if "pdf" in drawing and raster.get("scanned"):
        _traced_vector(fid)          # traced once here, so the first preview is not slow
    return meta


def upload_meta(fid: str) -> dict:
    folder = UPLOADS / fid
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    pdf = meta.get("pdf") or {}
    if pdf.get("preview_only"):
        # refused by an older reader: read the page once more
        meta = _reread_pdf(fid, meta)
    return meta


def _reread_pdf(fid: str, meta: dict) -> dict:
    """Re-read a PDF page whose stored record predates the scanned-sheet support."""
    pdf = meta.get("pdf") or {}
    src = UPLOADS / meta.get("pdf_source", fid) / meta["name"]
    if not src.is_file():
        return meta
    try:
        fresh = process_upload(fid, src, page=pdf.get("page", 1), source=meta.get("pdf_source", fid))
    except Exception:
        return meta
    if meta.get("sha256"):
        fresh["sha256"] = meta["sha256"]
        (UPLOADS / fid / "meta.json").write_text(json.dumps(fresh, ensure_ascii=False), encoding="utf-8")
    return fresh


def _drawing_needs_reread(meta: dict, drawing: dict) -> bool:
    """A PDF record written before the reader stored line widths cannot separate the
    annotation lines from the part lines: the page has to be read once more."""
    if meta.get("format") != "PDF":
        return False
    ents = drawing.get("entities") or []
    return any(e["t"] != "T" and "w" not in e for e in ents[:50])


def load_upload(fid: str) -> tuple[dict, dict, Path]:
    folder = UPLOADS / fid
    meta = upload_meta(fid)
    src = UPLOADS / meta.get("pdf_source", fid) / meta["name"]
    drawing = json.loads((folder / "drawing.json").read_text(encoding="utf-8"))
    if _drawing_needs_reread(meta, drawing) and src.is_file():
        try:
            from .pdf_reader import read_pdf
            drawing = read_pdf(src, int((meta.get("pdf") or {}).get("page", 1) or 1),
                               folder / "preview.png")
            (folder / "drawing.json").write_text(json.dumps(drawing, ensure_ascii=False),
                                                 encoding="utf-8")
        except Exception:
            pass
    return meta, drawing, src


def sheet_requirements(fid: str) -> dict:
    """What the user has to supply before this sheet can be modelled.

    Deterministic only: the same preprocessing a job runs, without a model call and
    without writing anything, so the UI can ask for a thickness before a job starts.
    """
    meta, drawing, _ = load_upload(fid)
    if (meta.get("image") or meta.get("pdf") or {}).get("scanned") or not drawing.get("entities"):
        return {"thickness_required": None, "thickness_hint": None, "views": [],
                "note": "扫描件没有矢量几何，厚度无法由本机确定"}
    s = settings_mod.load()
    try:
        data = prep.run(drawing, _ocr_cached(fid, meta),
                        straighten=s.get("prep", {}).get("straighten", True),
                        labelled_views=tuple(v["role"] for v in meta["analysis"].get("views", []) if v.get("labelled")))
    except Exception as exc:
        return {"thickness_required": None, "thickness_hint": None, "views": [],
                "note": f"预处理未成功：{exc}"}
    # on a page of a PDF the AI finds the views itself: only a sheet the job would refuse has to be asked about here
    known = len(data["views"]) > 1
    return {"thickness_required": None if known else data.get("thickness_required"),
            "thickness_hint": data.get("thickness_hint"),
            "views": [v["label"] for v in data["views"]],
            "scale": (data.get("scale") or {}).get("k")}


def _evidence_source(meta: dict, drawing: dict, original: Path) -> dict:
    """Read additional evidence from older uploads without replacing their preview data."""
    pdf = drawing.get("pdf")
    try:
        if pdf and "pdf_points_to_paper_mm" not in pdf:
            from .pdf_reader import read_pdf
            with tempfile.TemporaryDirectory() as temp:
                return read_pdf(original, pdf["page"], Path(temp) / "preview.png")
        if not pdf and not drawing.get("image") and drawing.get("dimension_metadata_revision") != 2:
            return read_drawing(original, settings_mod.load()["cad"].get("oda_converter", ""))
    except (DrawingError, OSError):
        return {**drawing, "source_reparse_unavailable": True}
    return drawing


def sheet_evidence(fid: str) -> Path:
    folder = UPLOADS / fid
    target = folder / drawing_evidence.FILENAME
    with _evidence_lock:
        if target.is_file():
            try:
                cached = json.loads(target.read_text(encoding="utf-8"))
                page = cached.get("page", {})
                if (cached.get("schema_version") == drawing_evidence.SCHEMA_VERSION
                        and cached.get("evidence_revision") == drawing_evidence.EVIDENCE_REVISION
                        and page.get("id") == fid and page.get("source_status") == "parsed"
                        and page.get("ocr_status") not in ("failed", "unavailable")):
                    return target
            except (OSError, ValueError):
                pass
        meta, drawing, original = load_upload(fid)
        if not original.is_file():
            raise DrawingError("原始图纸不可用，无法生成证据。")
        source_drawing = _evidence_source(meta, drawing, original)
        # A refreshed parser may assign different indices to the old preview's entities.
        if source_drawing is not drawing:
            meta = {**meta, "analysis": {}}
        payload = drawing_evidence.build(meta, source_drawing, original, folder)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, suffix=".tmp",
                                         delete=False) as out:
            temp = Path(out.name)
            try:
                json.dump(payload, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                out.close()
                temp.replace(target)
            finally:
                out.close()
                temp.unlink(missing_ok=True)
        return target


def _traced_vector(fid: str) -> dict | None:
    """Vector entities traced from a scanned sheet, for display only; cached next to the upload.

    A scanned PDF page carries no vector geometry, so the picture panel would have
    nothing to draw. The trace is an approximation made from pixels: it is never
    used for modelling.
    """
    folder = UPLOADS / fid
    cache = folder / "vector.json"
    if cache.is_file():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    preview = folder / "preview.png"
    if not preview.is_file():
        return None
    try:
        from . import raster_vector
        data = raster_vector.trace(preview)
    except Exception:
        return None
    if not data:
        return None
    try:
        cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return data


def drawing_preview(fid: str) -> dict:
    meta, drawing, _ = load_upload(fid)
    if (meta.get("pdf") or {}).get("scanned"):
        traced = _traced_vector(fid)
        if traced:
            return {"entities": traced["entities"], "bbox": traced["bbox"], "traced": True}
    return {"entities": drawing["entities"], "bbox": drawing["bbox"]}


# ====================================================================== jobs
class Job:
    def __init__(self, fid: str, options: dict):
        self.id = _short_id()
        self.fid = fid
        self.options = options
        self.created = time.time()
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.state = "running"
        self.cancel_requested = False
        self.settle_requested = False                # stop improving, finish with the best model there is
        self.progress = 0.0
        self.dir = JOBS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta: dict = {}

    # ---- events
    def emit(self, ev: dict) -> None:
        with self.cond:
            ev["seq"] = len(self.events)
            ev["ts"] = round(time.time() - self.created, 2)
            self.events.append(ev)
            self.cond.notify_all()

    def wait_events(self, since: int, timeout: float) -> list[dict]:
        with self.cond:
            if len(self.events) <= since and self.state == "running":
                self.cond.wait(timeout)
            return self.events[since:]

    def finish(self, state: str, event: dict) -> None:
        with self.cond:
            self.emit(event)
            self.state = state

    @property
    def finished(self) -> bool:
        return self.state != "running"

    def cancelled(self) -> bool:
        return self.cancel_requested

    def log(self, msg: str, level: str = "info") -> None:
        self.emit({"type": "log", "level": level, "msg": msg})

    def stage(self, key: str, status: str, detail: str = "") -> None:
        self.emit({"type": "stage", "stage": key, "status": status, "detail": detail})

    def set_progress(self, stage: str, frac: float) -> None:
        done = sum(_STAGE_WEIGHT[k] for k in _STAGE_ORDER[:_STAGE_ORDER.index(stage)])
        total = sum(_STAGE_WEIGHT.values())
        value = min(100.0, 100.0 * (done + _STAGE_WEIGHT[stage] * max(0.0, min(1.0, frac))) / total)
        if value >= self.progress + 0.2 or frac >= 1.0:
            self.progress = max(self.progress, value)
            self.emit({"type": "progress", "value": round(self.progress, 1)})

    def save_meta(self) -> None:
        acceptance.write(self.dir / "job.json", self.meta)


_jobs: dict[str, Job] = {}


def start_job(fid: str, options: dict) -> Job:
    job = Job(fid, options)
    _jobs[job.id] = job
    threading.Thread(target=_run, args=(job,), daemon=True, name=f"job-{job.id}").start()
    return job


def get_job(jid: str) -> Job | None:
    return _jobs.get(jid)


def cancel_job(jid: str) -> bool:
    job = _jobs.get(jid)
    if job and job.state == "running":
        job.cancel_requested = True
        return True
    return False


def settle_job(jid: str) -> bool:
    job = _jobs.get(jid)
    if job and job.state == "running":
        job.settle_requested = True
        return True
    return False


def job_record(jid: str) -> dict | None:
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{4}", jid):
        return None
    path = JOBS / jid / "job.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        _restore_job_status(record, jid, path.parent)
        # The whole application folder can be copied to another PC or drive.
        macro = (record.get("files") or {}).get("mac")
        if macro:
            record["output_dir"] = str(path.parent)
            record["macro_path"] = str(path.parent / Path(macro).name)
        return record
    job = _jobs.get(jid)
    return job.meta if job else None


def _restore_job_status(record, jid, folder):
    if record.get("state") == "running" and jid not in _jobs:
        record.update(state="error", error="上次运行中断，可使用原任务重新核对。", interrupted=True,
                      acceptance={"status": "interrupted"})
    elif (record.get("acceptance") or {}).get("status") == "passed" and not acceptance.current(folder, record):
        record["acceptance"] = {**record["acceptance"], "status": "stale"}


def list_jobs(limit: int = 100) -> list[dict]:
    ensure_dirs()
    out = []
    for d in sorted(JOBS.iterdir(), reverse=True):
        f = d / "job.json"
        if f.exists():
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            # Full artifact integrity is checked on opening a result and at delivery.
            if rec.get("state") == "running" and d.name not in _jobs:
                _restore_job_status(rec, d.name, d)
            rec.pop("plan", None)
            rec.pop("links", None)
            out.append(rec)
        if len(out) >= limit:
            break
    return out


def delete_job(jid: str) -> bool:
    d = JOBS / jid
    if d.exists() and d.parent == JOBS:
        shutil.rmtree(d, ignore_errors=True)
        _jobs.pop(jid, None)
        return True
    return False


def job_file(jid: str, kind: str) -> Path | None:
    rec = job_record(jid)
    if not rec:
        return None
    name = (rec.get("files") or {}).get(kind)
    if kind == "evidence" and rec.get("drawing_evidence") == drawing_evidence.FILENAME:
        name = drawing_evidence.FILENAME
    if kind == "semantics" and rec.get("semantics_file") == semantics.FILENAME:
        name = semantics.FILENAME
    if kind in dimensions.FILES and (rec.get("dimension_files") or {}).get(kind) == dimensions.FILES[kind]:
        name = dimensions.FILES[kind]
    if kind == "modeling_plan" and rec.get("modeling_plan_file") == modeling_plan.FILENAME:
        name = modeling_plan.FILENAME
    if kind == "geometry_report" and rec.get("cad_report_file") == cad_runtime.REPORT:
        name = cad_runtime.REPORT
    if kind == "cad_preview" and rec.get("cad_preview_file") == cad_runtime.FILES["cad_preview"]:
        name = cad_runtime.FILES["cad_preview"]
    if kind == "rvm" and rec.get("rvm_file"):
        name = rec["rvm_file"]
    if kind in projection_validation.FILES and (rec.get("projection_files") or {}).get(kind) == projection_validation.FILES[kind]:
        name = projection_validation.FILES[kind]
    if kind in ("acceptance_report", "repair_history"):
        name = {"acceptance_report": acceptance.REPORT, "repair_history": acceptance.HISTORY}[kind]
    if not name:
        return None
    path = JOBS / jid / name
    return path if path.exists() else None


def structure_snapshot(jid: str, fid: str) -> Path | None:
    if not isinstance(jid, str) or not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{4}", jid):
        return None
    record = job_record(jid)
    if not record or record.get("state") != "done" or record.get("file_id") != fid:
        return None
    if record.get("semantics_file") != semantics.FILENAME or record.get("drawing_evidence") != drawing_evidence.FILENAME:
        return None
    folder = JOBS / jid
    return folder if all((folder / name).is_file() for name in (semantics.FILENAME, drawing_evidence.FILENAME)) else None


# ====================================================================== pipeline
def _pace(job: Job, seconds: float, speed: float, simulate: bool):
    """Pause between stages in demo mode so the audience can follow along."""
    if not simulate:
        return
    end = time.monotonic() + seconds / speed
    while time.monotonic() < end:
        if job.cancelled():
            raise Cancelled()
        time.sleep(max(0.0, min(0.05, end - time.monotonic())))


def _usage_line(raw: dict) -> str:
    """One line describing what the model call cost."""
    u = raw.get("usage") or {}
    msg = (f"AI 调用消耗：输入 {u.get('input_tokens', 0)} tokens，输出 {u.get('output_tokens', 0)} tokens，"
           f"合计 {u.get('total_tokens', 0)} tokens")
    if raw.get("cost_usd") is not None:
        msg += f"，估算费用 ${raw['cost_usd']:.6f}"
    return msg


def _stroked_entities(folder: Path, page: dict) -> list | None:
    if not page.get("stroked_labels"):
        return None
    return json.loads((folder / "drawing.json").read_text(encoding="utf-8"))["entities"]


def _ocr_cached(fid: str, meta: dict) -> dict:
    """The OCR result of the sheet, read from the cache or produced now."""
    folder = UPLOADS / fid
    cache = folder / "ocr.json"
    if cache.is_file():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    try:
        page = meta.get("pdf") or {}
        data = ocr.read_sheet(folder / "preview.png",
                              page_mm=(page.get("width_mm"), page.get("height_mm")),
                              entities=_stroked_entities(folder, page))
        cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
    except Exception:
        return {}


def _ocr_raw(job: Job, meta: dict) -> dict:
    data = _ocr_cached(job.fid, meta)
    if not data and not (UPLOADS / job.fid / "ocr.json").is_file():
        job.log("文字识别未返回结果", "detail")
    return data


def _ocr_block(job: Job, meta: dict) -> dict:
    """Local OCR turns a rasterised sheet back into text the model can quote."""
    data = _ocr_raw(job, meta)
    if not data.get("texts"):
        return {}
    job.log(f"文字识别：识别到 {len(data['texts'])} 处文字、"
            f"{len(data.get('dimension_values') or [])} 个尺寸值")
    return {"note": ocr.NOTE,
            "dimension_values": data.get("dimension_values") or [],
            "notes": data.get("notes") or [],
            "texts": data.get("texts") or []}


def _record_ai_call(job: Job, purpose: str, raw: dict) -> None:
    """Every model call is kept with its token usage and estimated cost."""
    usage = raw.get("usage") or {}
    call = {"purpose": purpose, "model": raw.get("engine", "")}
    call.update(usage)
    if raw.get("cost_usd") is not None:
        call["cost_usd"] = raw["cost_usd"]
    job.meta.setdefault("ai_calls", []).append(call)
    total = job.meta.setdefault("usage", {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        total[key] = int(total.get(key, 0)) + int(usage.get(key) or 0)
    if call.get("cost_usd") is not None:
        job.meta["cost_usd"] = round(float(job.meta.get("cost_usd") or 0.0) + call["cost_usd"], 8)


def _save_structure(job: Job, settings: dict, drawing: dict, analysis: dict | None, requested: str):
    snapshot = json.loads((job.dir / drawing_evidence.FILENAME).read_text(encoding="utf-8"))
    bom = semantics.material_rows(snapshot)
    source_entities = [item["entity"] for item in snapshot["geometry"]]
    if analysis and source_entities != drawing["entities"]:
        # Older uploads may have been re-read for their evidence; their old entity IDs cannot be reused.
        analysis = None
        if source_entities and snapshot["page"]["source_status"] == "parsed":
            try:
                analysis = analyzer.analyze({**drawing, "entities": source_entities})
            except (analyzer.AnalysisError, planlib.PlanError):
                job.log("旧图纸重读后无法建立对应的规则部件候选。", "detail")
    if job.cancelled():
        raise Cancelled()
    try:
        rules = semantics.rule_candidates(snapshot, analysis, bom)
    except semantics.StructureError as exc:
        rules = semantics.StructureCandidates(parts=[], feature_candidates=[], connections=[], unresolved=[
            semantics.Unresolved(kind="missing_evidence", message=str(exc))])
    result = rules
    engine = "offline"
    status = "not_requested"
    diagnostic = None
    if requested == "openai":
        if _structure_ai_slot.acquire(blocking=False):
            try:
                result, limited = semantic_ai.recognize(
                    settings, snapshot, bom, job.dir, cancelled=job.cancelled,
                    on_progress=lambda n: job.set_progress("plan", min(.95, n / semantic_ai.MAX_OUTPUT_CHARS)),
                    record_call=lambda response: _record_ai_call(job, "structure", response),
                )
                engine, status = f"openai:{settings['ai']['openai_model']}", "responded"
                if limited:
                    result.unresolved.append(semantics.Unresolved(kind="coverage", message="AI 请求按预算选择了部分图纸证据。"))
            except semantic_ai.SemanticProviderError as exc:
                status, diagnostic = exc.status, str(exc)
            except (ai_planner.AIError, DrawingError) as exc:
                status, diagnostic = "unavailable", str(exc)
            finally:
                _structure_ai_slot.release()
        else:
            status, diagnostic = "unavailable", "已有 AI 结构识别正在运行。"
    if job.cancelled():
        raise Cancelled()
    if diagnostic:
        job.log(f"{diagnostic} 保留现有候选，结构待确认。", "detail")
    data = semantics.report(snapshot, bom, result, requested=requested, engine=engine, provider_status=status,
                            diagnostic=diagnostic)
    (job.dir / semantics.FILENAME).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1),
                                                encoding="utf-8")
    job.meta["semantics_file"] = semantics.FILENAME
    job.meta["structure"] = {"status": data["status"], "source": data["source"], "parts": len(data["parts"]),
                             "features": len(data["feature_candidates"]), "unresolved": len(data["unresolved"])}
    job.log(f"结构识别保留 {len(data['parts'])} 个部件候选、{len(data['feature_candidates'])} 个特征候选，"
            f"{len(data['unresolved'])} 项记录在结构文件中。", "detail")
    return snapshot, data


def _save_dimensions(job: Job, evidence: dict, structure: dict, thick: float | None, unit: str | None = None):
    return _store_dimensions(job, dimensions.build(evidence, structure, user_thickness=thick, user_unit=unit))


def _store_dimensions(job: Job, artifacts: dict):
    if job.cancelled():
        raise Cancelled()
    for kind, name in dimensions.FILES.items():
        (job.dir / name).write_text(json.dumps(artifacts[kind], ensure_ascii=False, allow_nan=False, indent=1),
                                    encoding="utf-8")
    job.meta["dimension_files"] = dimensions.FILES.copy()
    solution = artifacts["solution"]
    bound = sum(item["status"] == "bound" for item in artifacts["dimensions"]["bindings"])
    unresolved = sum(item["status"] == "unresolved" for item in artifacts["dimensions"]["bindings"])
    job.meta["dimension_check"] = {"status": solution["status"], "bound": bound, "unresolved": unresolved,
                                   "remaining_dof": solution["remaining_dof"], "thickness": solution["thickness"],
                                   "plan_verification": {"checked": 0, "status": "not_checked", "errors": []}}
    job.log(f"尺寸核对：已绑定 {bound} 条标注，{unresolved} 条待确认。", "detail")
    return artifacts


def _save_modeling_plan(job: Job, evidence: dict, structure: dict, artifacts: dict):
    return _store_plan(job, assembly_plan.compile_plan(evidence, structure, artifacts))


def _store_plan(job: Job, model: dict):
    if job.cancelled():
        raise Cancelled()
    (job.dir / modeling_plan.FILENAME).write_text(
        json.dumps(model, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")
    check = model["precheck"]
    job.meta["modeling_plan_file"] = modeling_plan.FILENAME
    job.meta["modeling_precheck"] = {"status": check["status"], "issue_count": len(check["issues"]),
                                   "issues": check["issues"][:6], "execution": "precheck_only"}
    labels = {"ready": "可以建模", "needs_confirmation": "装配待确认", "invalid": "建模前校验失败"}
    job.log(f"参数化建模方案：{labels[check['status']]}。", "detail")
    return model


def _record_projection(job: Job, report):
    job.meta["projection_files"] = projection_validation.FILES.copy()
    job.meta["projection_validation"] = {"status": report["status"], **report["summary"]}


def _acceptance_state(job: Job, status, *, save=True, **fields):
    job.meta["acceptance"] = {"status": status, **fields}
    if save:
        job.save_meta()
    job.emit({"type": "acceptance", **job.meta["acceptance"]})


def _record_acceptance(job, *, stop=None, attempts=0, diagnostic=None, files=None, checked=None):
    policy = job.meta.get("validation_policy", {})
    result = acceptance.assess(job.dir, job.id, stop=stop, attempt_count=attempts, diagnostic=diagnostic,
                               tolerance=policy.get("dimension_tolerance_mm", modeling_plan.TOL))
    if job.meta.get("am12_trial"):
        result["am12"] = job.meta["am12_trial"]
    if files is not None and result["status"] == "passed":
        if checked is None:
            result.update(status="stale", diagnostic="缺少建模阶段的验收版本，请重新核验。")
        else:
            result = acceptance.seal(job.dir, result, files, checked=checked)
    stored = {**result, "status": "checking"} if files is None and result["status"] == "passed" else result
    acceptance.write(job.dir / acceptance.REPORT, stored)
    if (job.dir / acceptance.HISTORY).is_file():
        job.meta["repair_history_file"] = acceptance.HISTORY
    if files is None:
        _acceptance_state(job, stored["status"], repair_rounds=attempts,
                          revision=result.get("revision"), report=acceptance.REPORT)
    return result


def _reuse_structure(job: Job, source: Path):
    evidence = json.loads((job.dir / drawing_evidence.FILENAME).read_text(encoding="utf-8"))
    structure = json.loads((source / semantics.FILENAME).read_text(encoding="utf-8"))
    if evidence["page"]["id"] != job.fid or structure["page_id"] != job.fid:
        raise DrawingError("所选部件结构与当前图纸证据页不一致。")
    shutil.copy2(source / semantics.FILENAME, job.dir / semantics.FILENAME)
    job.meta["semantics_file"] = semantics.FILENAME
    job.meta["structure_source_job"] = source.name
    job.meta["structure"] = {"status": structure["status"], "source": structure["source"], "parts": len(structure["parts"]),
                             "features": len(structure["feature_candidates"]), "unresolved": len(structure["unresolved"])}
    job.log("已复用所选任务的部件结构及同页图纸证据快照。")
    return evidence, structure


class MissingInput(Exception):
    """The sheet cannot be modelled until the user supplies something."""


def _found_on_sheet(prep_data: dict | None, structure: dict) -> dict:
    """What was really read from the sheet so far, shown while the model is working."""
    turned = ((prep_data or {}).get("straighten") or {}).get("applied")
    views = [{"label": v["label"], "size_mm": v.get("size_mm"),
              "dims": len(v["dims"]) + len(v["round_dims"]),
              "bbox": None if turned else v.get("bbox_paper")}
             for v in ((prep_data or {}).get("views") or []) + ((prep_data or {}).get("details") or [])
             if v["role"] != "aux"]
    return {"type": "found", "views": views, "scale": ((prep_data or {}).get("scale") or {}).get("k"),
            "parts": [p["name"] for p in structure.get("parts") or []][:12]}


def _thickness_option(opts: dict) -> float | None:
    """The thickness the user typed for a single-view sheet, when there is one."""
    raw = opts.get("thickness")
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and 0 < value <= 100000 else None


def _dimension_unit_option(opts: dict) -> str | None:
    value = opts.get("dimension_unit")
    return value if value in dimensions.UNIT_TO_MM else None


def _thickness_errors(plan: dict, thick: float, axis: str = "y") -> list[str]:
    """The part has to be exactly as thick as the user said, in the thickness direction."""
    try:
        mn, mx = planlib.plan_bounds(plan)
    except Exception:
        return []
    j = "xyz".index(axis)
    size = mx[j] - mn[j]
    if abs(size - thick) <= max(0.5, 0.02 * thick):
        return []
    ids = []
    for p in plan.get("primitives") or []:
        if p.get("negative"):
            continue
        try:
            lo, hi = planlib.bounds(p)
        except Exception:
            continue
        if abs(lo[j] - mn[j]) < 1e-6 or abs(hi[j] - mx[j]) < 1e-6:
            ids.append(p["id"])
    who = "、".join(ids[:6]) or "模型"
    return [f"厚度方向（{axis.upper()}）的总尺寸是 {size:.1f} mm，而给定厚度是 {thick:g} mm（涉及 {who}）："
            f"该方向必须正好是 {thick:g} mm，不得从图上推定"]


def _extents_list(raw: dict) -> list:
    """The overall sizes the model declared, as a list whatever shape it answered in.

    Some models answer with {"x": {...}, "y": {...}} instead of the array the schema
    asks for; read as a list of items it would be an empty one, and the check would
    only ever say that nothing was declared.
    """
    ex = (raw or {}).get("extents")
    if isinstance(ex, dict):
        out: list[dict] = []
        for axis, item in ex.items():
            if isinstance(item, dict):
                out.append(dict(item, axis=str(item.get("axis") or axis).upper()))
            elif isinstance(item, (int, float)):
                out.append({"axis": str(axis).upper(), "value": item, "views": [], "basis": ""})
        return out
    return ex if isinstance(ex, list) else []


def _vision_readings(job: Job, meta: dict, s: dict) -> dict:
    """The printed annotations as read by the vision model, cached next to the upload.

    One call per sheet and model; the cache is keyed by the model and the rendered
    page, so re-running a job does not pay for the same reading twice.
    """
    if not s.get("prep", {}).get("vision_read", True):
        return {}
    if not prep_vision.available(s):
        job.log("未启用视觉读标注：没有可用的视觉模型，标注数值只用本机 OCR", "detail")
        return {}
    preview = UPLOADS / job.fid / "preview.png"
    if not preview.is_file():
        return {}
    stat = preview.stat()
    stamp = {"model": (s["ai"].get("openai_model") or ""), "size": stat.st_size,
             "mtime": int(stat.st_mtime)}
    cache = UPLOADS / job.fid / "vision.json"
    if cache.is_file():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if cached.get("stamp") == stamp:
                data = cached.get("readings") or {}
                job.log(f"视觉读标注：沿用上次结果（{len(data.get('texts') or [])} 处读数，未重复计费）")
                return data
        except (OSError, ValueError):
            pass
    page = meta.get("pdf") or {}
    try:
        data = prep_vision.read_sheet(preview, (page.get("width_mm"), page.get("height_mm")), s)
    except Exception as exc:
        job.log(f"视觉读标注未成功（{exc}），标注数值改用本机 OCR", "detail")
        return {}
    if not data:
        job.log("视觉读标注没有返回可用的读数，标注数值改用本机 OCR", "detail")
        return {}
    _record_ai_call(job, "视觉读标注", data)
    job.log(f"视觉读标注：{len(data.get('texts') or [])} 处读数、"
            f"{len(data.get('dimension_values') or [])} 个尺寸值")
    job.log(_usage_line(data))
    try:
        cache.write_text(json.dumps({"stamp": stamp, "readings": data}, ensure_ascii=False),
                         encoding="utf-8")
    except OSError:
        pass
    return data


def _review_plan(job: Job, settings: dict, provider: str, plan: dict, prep_data: dict, entities: list, images: list,
                 rounds: int, on_progress, readings=()) -> dict:
    """Measure the plan of the AI against the sheet and hand the differences back to it.

    The AI corrects, the program measures: every correction is tried by itself and stays only when
    the model then agrees better with the drawn lines, so a round can never make the plan worse.
    """
    views, k, readings = prep_data["views"], prep_data["scale"]["k"], list(readings)
    if not k or not plan_review.frames(views) or not any(plan_review.drawn(v) for v, _, _ in plan_review.frames(views)):
        job.log("这张图没有可自动对照的视图，AI 的方案没有逐条核对。", "detail")
        return plan
    head = {key: plan[key] for key in plan if key != "primitives"}
    acceptance.write(job.dir / "ai_plan_first.json", plan)
    # one primitive that cannot be built must not cost the whole model
    plan, mended = plan_review.mend(plan)
    plan, notes = plan_review.correct(plan)
    sizes = plan_review.printed_sizes([t for v in views + prep_data.get("details", []) for t in v.get("texts") or []] + readings)
    plan, sized = plan_review.keep_printed(plan, sizes)
    notes = mended + notes + sized
    findings, settled = plan_review.review(plan, views, k), {}
    record = {"before": len(findings), "rounds": [], "notes": notes, "settled": [], "open": []}
    job.meta["ai_review"] = record
    refused: list = []
    job.log(f"方案校核：{str(len(findings)) + ' 处与图纸不一致' if findings else '与图纸一致'}")
    for number in range(1, rounds + 1):
        asked = plan_review.batch(findings, settled)
        if not asked or job.cancelled():
            break
        job.log(f"第 {number} 轮修正：{len(asked)} 处不一致")
        entry = {"round": number, "found": len(findings), "asked": len(asked), "accepted": [], "refused": []}
        record["rounds"].append(entry)
        near = [] if (prep_data.get("straighten") or {}).get("applied") else plan_review.lines_near(asked, views, entities, k)
        shown = {f["view"] for f in asked}
        crops = [im for im in images if im.get("label") in shown] or images
        try:
            answer = ai_planner.correct_plan(settings, provider, plan_review.message(plan, asked, near, refused), crops,
                                             on_progress=on_progress)
        except ai_planner.AIError as exc:
            name = settings["ai"].get("openai_model", "")
            _record_ai_call(job, f"核对修改第 {number} 轮（失败）", {"engine": f"openai:{name}", "usage": exc.usage,
                            "cost_usd": ai_planner.estimate_cost(name, exc.usage) if exc.usage else None})
            entry["error"] = str(exc)
            job.log(f"第 {number} 轮修正未返回有效结果（{exc}），保留上一版方案。", "warn")
            break
        _record_ai_call(job, f"核对修改第 {number} 轮", answer)
        acceptance.write(job.dir / f"ai_changes_{number}.json", {"findings": asked, "answer": answer})
        if job.cancelled():
            raise Cancelled()
        # the ids of the answer belong to the findings that were sent
        plan, findings, new, log = plan_review.improve(plan, answer, findings, views, k, sizes)
        settled.update({m: r for m, r in new.items() if m in {f["message"] for f in asked}})
        entry["accepted"] = [r["reason"] for r in log if r["accepted"]]
        refused = [r for r in log if not r["accepted"]]
        entry["refused"] = [{"reason": r["reason"], "why": r["why"]} for r in refused]
        left = sum(f["message"] not in settled for f in findings)
        job.log(f"第 {number} 轮修正：提交 {len(log)} 处，校核后采用 {len(entry['accepted'])} 处，"
                f"退掉 {len(refused)} 处；还剩 {left} 处不一致。")
        if not entry["accepted"] and not new:
            break
    try:
        apart, cut = plan_review.separate(plan)
        # interrupting a plate may leave a piece that cannot be built: then the plates stay as they were
        if plan_review.broken(apart).keys() - plan_review.broken(plan).keys():
            raise ValueError("断开后有零件建不成实体")
        plan = apart
        record["notes"] += cut
    except Exception as exc:
        # the corrected plan was paid for: it goes on, the CAD kernel will name plates that still overlap
        traceback.print_exc()
        job.log(f"相交板件自动断开失败（{exc}）", "warn")
    findings = plan_review.review(plan, views, k)
    record["after"] = len(findings)
    record["open"] = [{"view": f["view"], "message": f["message"]} for f in findings if f["message"] not in settled]
    record["settled"] = [{"view": f["view"], "message": f["message"], "reason": settled[f["message"]]} for f in findings
                         if f["message"] in settled]
    acceptance.write(job.dir / "ai_review.json", record)
    return {**head, "primitives": plan["primitives"]}


def _call_recorder(job: Job, settings: dict):
    """What a route calls after every question to the AI, also after one that failed."""
    def record(purpose, result):
        if isinstance(result, ai_planner.AIError):
            model = settings["ai"].get("openai_model", "")
            _record_ai_call(job, purpose + "（失败）", {"engine": f"openai:{model}", "usage": result.usage,
                            "cost_usd": ai_planner.estimate_cost(model, result.usage) if result.usage else None})
        else:
            _record_ai_call(job, purpose, result)
    return record


SHARP = 6000                                   # pixels a page of drawn lines is measured with; a scan has no more than it has


def _sharp(job: Job, meta: dict, texts: list, k):
    """(picture to measure on, readings, scale): drawn lines are rendered finer than for the screen."""
    from PIL import Image
    preview, pdf = UPLOADS / job.fid / "preview.png", meta.get("pdf") or {}
    if not pdf or pdf.get("scanned"):
        return preview, texts, k
    try:
        with Image.open(preview) as im:
            wide = im.width
        target = job.dir / "measure.png"
        from .pdf_reader import render_page
        size = render_page(load_upload(job.fid)[2], pdf["page"], target, SHARP)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        job.log(f"高分辨率渲染未成功（{exc}），按预览图测量", "detail")
        return preview, texts, k
    f = size[0] / wide
    return target, [{**t, "box_px": [v * f for v in t["box_px"]]} if t.get("box_px") else t for t in texts], k and k / f


def _agent_plan(job: Job, settings: dict, texts: list, k, name: str, page_mm=None, hints=(), meta=None) -> tuple[dict, dict]:
    """The AI models the sheet itself with the tools of the workbench: (plan, views to compare with)."""
    if not ai_planner.vision_ok(settings["ai"]):
        if not settings["ai"].get("openai_api_key"):
            raise ai_planner.AIError("未配置大模型 API Key（系统设置 → AI 模型）")
        raise ai_planner.AIError("当前大模型不支持识图，请在「系统设置 → AI 模型」中换用能看图的模型")
    asked, last = [0], [0.0]
    record = _call_recorder(job, settings)

    def count(purpose, result):
        record(purpose, result)
        asked[0] += 1
        job.set_progress("plan", min(0.95, asked[0] / agent.CALLS))
        job.emit({"type": "ai", "chars": 0, "thought": 0, "note": purpose})

    def progress(chars, thought):
        now = time.monotonic()
        if now - last[0] > 1.5:
            last[0] = now
            job.emit({"type": "ai", "chars": chars, "thought": thought})

    picture, texts, k = _sharp(job, meta or {}, texts, k)
    bench = workbench.Bench(picture, texts, k=k, page_mm=page_mm)
    job.log(f"比例：1 像素 = {bench.k:.4g} mm，{bench.how}" if bench.scaled else "未能自动算出比例，由 AI 按标注尺寸指定")
    try:
        session = agent.run(settings, bench, hints=hints, record=count, cancelled=job.cancelled, log=job.log, progress=progress,
                            show=lambda kind, items: job.emit({"type": "spots", "kind": kind, "items": items}),
                            saved=lambda trail: acceptance.write(job.dir / "ai_steps.json", {"steps": trail}),
                            changed=lambda plan: job.emit({"type": "plan", "plan": agent.centred(plan)[0], "links": {}, "cad_preview": False, "draft": True, "kinds": len(bench.parts)}),
                            turned=lambda n: job.emit({"type": "round", "n": n, "of": agent.BUILDS}),
                            enough=lambda: job.settle_requested)
    except agent.NoModel as exc:
        raise ai_planner.AIError(str(exc)) from exc
    if session is None or job.cancelled():
        raise Cancelled()
    acceptance.write(job.dir / "ai_steps.json", {"steps": session.trail, "parts": bench.parts, "state": session.state, "finish": session.done})
    plan, shift = agent.centred(bench.plan)
    done, questions = session.done or {}, agent.open_points(session)
    plan.update(part_name=str(done.get("name") or "未命名")[:60], summary=str(done.get("summary") or "")[:400], equipment_name=name, element_name=planlib.element_name(name))
    plan, fitted = cad_settle.run({**plan, "overlap": True}, job.dir)
    for line in fitted:
        job.log(line, "detail")
    plan["engine"] = f"openai:{settings['ai'].get('openai_model', '')}"
    views = bench.comparable(shift)
    # plan_review counts in millimetres of paper; how far an edge may lie beside its line is given in pixels
    fine = bench.k * (workbench.NEAR + 1) / 0.12
    findings = plan_review.review(plan, views, fine)
    reason = "模型里没有零件的边落在这个尺寸的端点上：可能是漏了零件，也可能只是定位尺寸，请核对"
    names = {p["id"]: p for p in bench.parts}
    flagged = {q.split("」")[0].lstrip("「") for q in questions if q.startswith("「")}
    rows = [{"id": key, "name": p["name"], "state": "待确认" if p["name"] in flagged else "已建模",
             "drawn": round(max(session.state["parts"].get(key, {}).values(), default=0), 2)} for key, p in names.items()]
    job.meta["ai_review"] = {
        "before": len(findings), "rounds": [], "notes": fitted, "after": len(findings), "open": [],
        "ruler": {"parts": rows, "questions": questions, "scale": bench.k, "loose": False, "covered": {n: round(v, 3) for n, v in session.state["views"].items()}},
        "calls": asked[0], "builds": session.builds, "checks": session.checks,
        "settled": [{"view": f["view"], "message": f["message"], "reason": reason} for f in findings]}
    acceptance.write(job.dir / "ai_review.json", job.meta["ai_review"])
    plan["warnings"] += questions + fitted
    job.log(f"AI 建模完成：调用 {asked[0]} 次，建模 {session.builds} 次，{len(rows)} 种零件，{len(questions)} 项待确认。")
    return plan, {"views": views, "scale": {"k": fine}}


def _pixel_scale(job: Job, meta: dict, prep_data: dict) -> float | None:
    """Millimetres of the part per pixel of the preview, from the scale measured on the vector lines."""
    if (prep_data.get("straighten") or {}).get("applied"):
        return None
    from PIL import Image
    with Image.open(UPLOADS / job.fid / "preview.png") as im:
        return prep_data["scale"]["k"] * prep_data["page_mm"][0] / im.width


def _build_reviewed(job: Job, plan: dict, evidence: dict, structure: dict, prep_data: dict):
    """(CAD report, plan it was built from). One plan after the other is tried until a model can be built.

    The report is None when even the first plan of the AI gives no solid.
    """
    record = job.meta["ai_review"]
    views, k = prep_data["views"], prep_data["scale"]["k"]

    def attempts():
        yield plan, None
        rest = plan
        for _ in range(4 if record.get("ruler") else 0):
            # an outline model does without the one small part the kernel cannot write
            bad = re.search(r"BODY_(\d{4})", problem[0])
            solids = [p for p in rest["primitives"] if not p["negative"]]
            if not bad or not 0 < int(bad.group(1)) <= len(solids) or len(solids) < 3:
                break
            gone = solids[int(bad.group(1)) - 1]
            rest = {**rest, "primitives": [p for p in rest["primitives"] if gone["id"] not in (p["id"], p.get("owner"))]}
            for row in record["ruler"]["parts"]:
                if row["name"] == gone.get("label"):
                    row["state"] = "无法生成有效实体，未建模"
            yield rest, f"「{gone.get('label') or gone['id']}」无法生成有效实体，已移除"
        fixed, notes = plan_review.mend(plan)
        if notes:
            yield fixed, "；".join(notes)
        first = job.dir / "ai_plan_first.json"
        if first.is_file():
            start = plan_review.correct(json.loads(first.read_text(encoding="utf-8")))[0]
            start, _ = plan_review.mend(plan_review.separate(start)[0])
            yield {**plan, "primitives": start["primitives"]}, "AI 修改后的方案建不成实体，已退回它的第一版方案"

    problem = [""]
    for candidate, reason in attempts():
        settled = {r["message"]: r["reason"] for r in record["settled"]}
        if reason:
            record["notes"].append(reason)
            found = plan_review.review(candidate, views, k)
            record["after"] = len(found)
            record["open"] = [{"view": f["view"], "message": f["message"]} for f in found if f["message"] not in settled]
        try:
            cad, report = review_route.build(job.dir, candidate, evidence, structure["assembly"], views, k, settled,
                                             cancelled=job.cancelled)
            break
        except cad_runtime.CadError as exc:
            record.setdefault("cad_error", str(exc))
            problem[0] = str(exc)
            job.log(f"CAD 实体生成失败：{exc}", "warn")
    else:
        return None, plan
    if record.pop("cad_error", None):
        job.log(record["notes"][-1], "warn")
        acceptance.write(job.dir / "ai_review.json", record)
    job.meta["cad"] = {"status": cad["status"], "body_count": len(cad["bodies"]),
                       "volume_mm3": sum(row["volume_mm3"] for row in cad["bodies"]),
                       "mesh_triangles": cad["mesh_triangles"], "kernel": cad["kernel"]}
    job.meta["cad_report_file"] = cad_runtime.REPORT
    job.meta["cad_preview_file"] = cad_runtime.FILES["cad_preview"]
    _record_projection(job, report)
    job.log(f"CAD 实体生成并通过 STEP 回读：{len(cad['bodies'])} 个；图线核对通过 {report['summary']['passed']} 项，"
            f"有差异 {report['summary']['failed']} 项，待确认 {report['summary']['not_run']} 项。")
    return cad, candidate


def _run(job: Job) -> None:
    opts = job.options
    s = settings_mod.load()
    simulate = s["am12"].get("mode") != "live"
    # a repeated check has nobody watching the simulated building
    speed = {"slow": 0.6, "normal": 1.0, "fast": 2.2}.get(opts.get("speed", "normal"), 1.0)
    structure_only = opts.get("structure_only") is True
    provider = "openai"
    animate = simulate and not structure_only
    current = "env"
    started = time.time()
    driver = None
    attempts = 0
    checked_revision = None
    checked_meshes = tuple(cad_runtime.FILES[key] for key in ("obj", "stl") if opts.get(f"out_{key}", True))
    job.meta = {
        "id": job.id, "file_id": job.fid, "created": datetime.now().isoformat(timespec="seconds"),
        "state": "running", "options": opts, "mode": "structure" if structure_only else ("simulate" if simulate else "live"),
    }
    policy = s.get("validation", {})
    limit = 0 if policy.get("repair_rounds") == 0 else repair.LIMIT
    tolerance = 0.0005 if policy.get("dimension_tolerance_mm") == 0.0005 else modeling_plan.TOL
    job.meta["validation_policy"] = {"repair_rounds": limit, "dimension_tolerance_mm": tolerance}
    try:
        if not structure_only:
            _acceptance_state(job, "modeling")
        # ---------------------------------------------------------- env
        job.stage("env", "running")
        source_job = None
        if opts.get("structure_job_id"):
            source_job = structure_snapshot(opts["structure_job_id"], job.fid)
            if source_job is None:
                raise DrawingError("所选部件结构已经不可用，或不属于当前图纸页。")
        meta, drawing, src_path = load_upload(job.fid)
        if "pdf" in meta:
            if meta["pdf"]["preview_only"] and not structure_only:
                raise DrawingError(meta["pdf"]["message"])
            job.meta.update(pdf_page=meta["pdf"]["page"], pdf_page_count=meta["pdf"]["page_count"])
            job.log(f"PDF 第 {meta['pdf']['page']} / {meta['pdf']['page_count']} 页，按所选页建模")
        job.meta.update(file_name=meta["name"], part_name=meta["title"].get("name", ""))
        scanned = bool((meta.get("image") or meta.get("pdf") or {}).get("scanned"))
        engine_label = f"大模型（{s['ai']['openai_model']}）"
        job.log(f"识别：{engine_label}")
        if scanned and not structure_only:
            job.log("扫描件或图片，无矢量图线，采用图像识别流程", "warn")
        if not structure_only:
            job.log("AM12 模式：" + ("演示模式（模拟 AM12 环境）" if simulate else "真实 AM12（命令窗口驱动）"))
        _pace(job, 0.2, speed, animate)
        job.set_progress("env", 1)
        job.stage("env", "done", engine_label)

        # ---------------------------------------------------------- parse
        current = "parse"
        job.stage("parse", "running")
        job.log(f"图纸：{meta['name']}（{meta['format']} {meta['dxf_version']}，单位 {meta['units']}）")
        counts = "、".join(f"{k} {v}" for k, v in list(meta["counts"].items())[:6])
        job.log(f"图元统计：{counts}")
        job.log(f"图层 {len(meta['layers'])} 个，尺寸标注 {meta['dim_count']} 个")
        if job.cancelled():
            raise Cancelled()
        with _evidence_lock:
            evidence = source_job / drawing_evidence.FILENAME if source_job else sheet_evidence(job.fid)
            if job.cancelled():
                raise Cancelled()
            shutil.copy2(evidence, job.dir / evidence.name)
            crops = evidence.parent / "evidence_regions"
            if crops.is_dir():
                shutil.copytree(crops, job.dir / crops.name)
            for preview_name in ("preview.png", "evidence_preview.png"):
                preview = evidence.parent / preview_name
                if preview.is_file():
                    shutil.copy2(preview, job.dir / preview.name)
        job.meta["drawing_evidence"] = evidence.name
        job.log("已保存图纸证据与来源坐标，识别候选可供后续阶段核对")
        _pace(job, 0.5, speed, animate)
        job.set_progress("parse", 1)
        job.stage("parse", "done", f"{meta['entity_count']} 个图元")

        # ---------------------------------------------------------- views
        current = "views"
        job.stage("views", "running")
        analysis = None
        if scanned:
            job.log("本页是扫描件，缺少矢量图元。" if structure_only else
                    "本页是扫描件，没有矢量几何，由 AI 直接读图", "detail")
        elif source_job is None:
            try:
                analysis = analyzer.analyze(drawing, scale=opts.get("scale") or None,
                                            origin=opts.get("origin", "bottom-center"),
                                            equipment_name=opts.get("equipment_name", ""))
            except (analyzer.AnalysisError, planlib.PlanError) as exc:
                job.log(f"未匹配到标准三视图：{exc}", "detail")
                job.log("转入 AI 识别流程")
        if analysis:
            names = "、".join(v["label"] for v in analysis["views"])
            proj = "第一角投影（GB）" if analysis["projection"] == "first" else "第三角投影"
            job.emit({"type": "views", "views": analysis["views"]})
            job.log(f"识别到视图：{names}（{proj}）")
            sc = analysis["shape_counts"]
            for role, c in sc.items():
                job.log(f"  {analyzer.ROLE_LABEL[role]}：矩形 {c['rects']}，圆 {c['circles']}，多边形 {c['polys']}")
            src = {"dims": "由尺寸标注推算", "pdf": "PDF 图纸比例", "manual": "手动设定", "default": "默认"}[analysis["scale_source"]]
            job.log(f"比例系数：{analysis['scale']:g}（{src}）")
            for w in analysis["warnings"]:
                job.log(w, "detail")
        _pace(job, 0.3, speed, animate)
        job.set_progress("views", 1)
        job.stage("views", "done", f"{len(analysis['views'])} 个视图" if analysis else "由 AI 识别")

        if structure_only:
            current = "plan"
            job.stage(current, "running", "识别部件结构")
            evidence, structure = (_reuse_structure(job, source_job) if source_job else
                                   _save_structure(job, s, drawing, analysis, provider))
            if opts.get("dimension_check"):
                artifacts = _save_dimensions(job, evidence, structure, _thickness_option(opts), _dimension_unit_option(opts))
                _save_modeling_plan(job, evidence, structure, artifacts)
                job.stage(current, "done", "尺寸与参数化建模方案已保存")
            else:
                job.stage(current, "done", "部件结构证据已保存")
            job.meta.update(state="done", duration=round(time.time() - started, 1),
                            engine=job.meta["structure"]["source"]["used_engine"])
            job.save_meta()
            job.emit({"type": "progress", "value": 100})
            job.finish("done", {"type": "done", "job": dict(job.meta)})
            return
        page_sheet = scanned or bool(meta.get("pdf"))
        # on a page of a PDF or a picture the parts are asked for once, by the route that builds them
        evidence, structure = (_reuse_structure(job, source_job) if source_job else
                               _save_structure(job, s, drawing, analysis, "" if page_sheet else provider))
        user_thick = _thickness_option(opts)
        current = "prep"
        dimension_artifacts = _save_dimensions(job, evidence, structure, user_thick, _dimension_unit_option(opts))
        model = _save_modeling_plan(job, evidence, structure, dimension_artifacts)
        current = "prep"
        solution = dimension_artifacts["solution"]
        # on a page of a PDF or a picture the AI names the parts and the program measures them: what the rules
        # for simple three-view files miss or misread there must not stop it
        if page_sheet:
            analysis = None
        if solution["status"] == "conflict" and not page_sheet:
            raise MissingInput("已绑定的尺寸互相矛盾，请核对尺寸求解报告后重新建模。")
        thickness = solution["thickness"]
        thickness_axis = thickness["axis"] if thickness else "y"
        # a sheet with named sections shows its thicknesses there; one number for all would be wrong
        sectioned = any(view["role"] == "section" for view in evidence["views"])
        if not sectioned and not page_sheet and any(issue["kind"] == "thickness_required" for issue in solution["issues"]):
            raise MissingInput("图纸缺少明确的厚度尺寸，请填写零件厚度（mm）后复验。")
        precheck = job.meta["modeling_precheck"]
        # a page of a PDF or a picture has one way only, whatever is written on it
        exact_plan = precheck["status"] == "ready" and not page_sheet
        compatible = None
        cad = reviewed = None
        compatibility_error = None
        if exact_plan:
            if not opts.get("holes", True) and any(f["kind"] == "hole" for f in model["features"]):
                raise MissingInput("当前选项会省略已确认的孔，请启用切孔后复验。")
        if not exact_plan and (source_job or not simulate or precheck["status"] != "needs_confirmation" and not page_sheet):
            raise MissingInput("装配方案暂无法生成 AM12 宏：" + precheck["issues"][0]["message"])
        precheck["execution"] = "cad_pending" if exact_plan else "legacy_draft"
        if not exact_plan:
            job.log("当前仅生成旧版兼容草案，参数化装配方案仍待确认。", "detail")
        if thickness and thickness["status"] == "determined" and user_thick is None:
            user_thick = thickness["value_mm"]

        # ---------------------------------------------------------- prep
        current = "prep"
        job.stage("prep", "running")
        prep_data = None
        if exact_plan:
            job.log("使用已核对的 S04 参数化方案。")
        elif scanned:
            job.log("本页是扫描件，没有矢量几何，跳过图纸预处理", "detail")
        elif not s.get("prep", {}).get("enabled", True):
            job.log("图纸预处理已关闭", "detail")
        else:
            try:
                ocr_data = _ocr_raw(job, meta)
                vision = {} if page_sheet else _vision_readings(job, meta, s)       # on a page the AI reads the numbers itself
                # the vision readings never join the text layer the sheet is cut with:
                # they only add printed values, which still have to match a measured span
                prep_data = prep.build(drawing, ocr_data,
                                       UPLOADS / job.fid / "preview.png", UPLOADS / job.fid,
                                       straighten=s.get("prep", {}).get("straighten", True),
                                       vision=vision or None, labelled_views=tuple(
                                           v["role"] for v in (analysis or {}).get("views", []) if v.get("labelled")))
                st0 = prep_data.get("straighten") or {}
                if st0.get("applied"):
                    job.log(f"图纸摆正：整体旋转 {st0['angle']:g}°（{st0['reason']}）", "detail")
                sc = prep_data["scale"]
                if sc["k"]:
                    job.log(f"预处理：比例 1 mm 图纸 = {sc['k']:.4f} mm 实物"
                            f"（{sc['samples']} 个标注，中位偏差 {sc['spread'] * 100:.2f}%）")
                else:
                    job.log("预处理：图上没能标定出比例，坐标仍是纸面毫米", "detail")
                for v in prep_data["views"] + prep_data["details"]:
                    n_out = sum(1 for c in v["contours"] if c["kind"] == "outer")
                    n_in = len(v["contours"]) - n_out
                    job.log(f"  {v['label']}：外轮廓 {n_out} 个，内部轮廓 {n_in} 个，"
                            f"标注 {len(v['dims']) + len(v['round_dims'])} 个")
                for c in prep_data["conflicts"]:
                    job.log(c, "detail")
                st = prep_data["stats"]
                job.log(f"预处理：{st['entities_in']} 个图元 → {len(prep_data['views'])} 个视图的干净轮廓，"
                        f"{st['texts_in']} 处文字保留 {st['texts_kept']} 处")
                cc = prep_data.get("cross_check") or {}
                if cc:
                    job.log(f"交叉校验：{cc.get('agreed', 0)} 个标注的数值与图上量到的距离一致")
                    if cc.get("unmatched") or cc.get("ignored"):
                        job.log(f"交叉校验：{len(cc.get('unmatched') or [])} 个读数找不到对应尺寸线，"
                                f"忽略 {len(cc.get('ignored') or [])} 个远离尺寸线的读数（页脚等）", "detail")
                every = prep_data["views"] + prep_data["details"]
                n_dim = sum(len(v["dims"]) for v in every)
                n_vis = sum(1 for v in every for d in v["dims"] if d.get("source") == "vision")
                if n_dim:
                    job.log(f"标注数值来源：视觉模型 {n_vis} 个，本机 OCR {n_dim - n_vis} 个"
                            f"（共 {n_dim} 个线性标注）")
            except Exception as exc:
                job.log(f"预处理失败（{exc}），改用原有方式继续", "detail")
                prep_data = None
        # one view alone cannot show how thick the part is: when the sheet carries no
        # thickness at all the user has to give it, and the model must never invent one
        thick_req = (prep_data or {}).get("thickness_required")
        no_thickness = MissingInput(
            f"图纸只有{thick_req.get('view') or '一个视图'}，图上没有任何视图或标注给出厚度方向的尺寸，"
            "模型不能替您推定。请在参数设定中填写零件厚度（mm）后重新开始。") if thick_req and user_thick is None else None
        if no_thickness and not page_sheet:
            raise no_thickness
        if thick_req and user_thick is not None:
            origin = "user" if _thickness_option(opts) is not None else "drawing"
            job.log(f"采用 {user_thick:g} mm 的明确厚度约束。", "warn")
            job.meta["thickness"] = {"value": user_thick, "axis": thickness_axis.upper(), "source": origin}
        elif (prep_data or {}).get("thickness_hint"):
            h = prep_data["thickness_hint"]
            job.log(f"厚度 {h['value']:g} mm 取自图面文字「{h['source']}」")
        _pace(job, 0.2, speed, simulate)
        job.set_progress("prep", 1)
        if exact_plan:
            job.stage("prep", "done", f"{job.meta['dimension_check']['bound']} 个尺寸已核对")
        elif prep_data:
            job.stage("prep", "done", "已整理视图和标注")
        else:
            job.stage("prep", "skipped", "未执行")

        # ---------------------------------------------------------- plan
        current = "plan"
        job.stage("plan", "running")
        links = analysis["links"] if analysis else {}
        equip_name = opts.get("equipment_name") or (analysis["plan"]["equipment_name"] if analysis else "EQUIP-01")
        if exact_plan:
            job.stage(current, "done", f"{len(model['parts'])} 个部件")
            current = "check"
            job.log("正在生成并复核 CAD 实体、STEP 和三角网格。")
            job.stage(current, "running", "执行 CAD 实体建模")
            job.meta["cad_report_file"] = cad_runtime.REPORT
            _acceptance_state(job, "checking")
            try:
                cad, final_model, attempts = repair.run(
                    job, model, evidence, structure, dimension_artifacts, origin=opts.get("origin", "bottom-center"),
                    thickness=_thickness_option(opts), on_state=lambda status: _acceptance_state(job, status),
                    limit=limit, tolerance=tolerance)
                if final_model is not model:
                    model = final_model
                    job.log("按同一图纸证据重新求解孔距，复验通过后采用修正方案。")
                try:
                    compatible = modeling_plan.to_legacy(model, translation=cad["output_translation_mm"])
                except modeling_plan.PlanError as exc:
                    compatibility_error = str(exc)
                precheck["execution"] = "s04_compatible" if compatible else "cad_only"
                if compatibility_error:
                    precheck["compatibility_error"] = compatibility_error
                    job.log("CAD 模型可独立校验，当前方案无法无损生成 PML：" + compatibility_error, "warn")
                plan = compatible if compatible else {"equipment_name": equip_name, "part_name": model["assembly"]["name"],
                                                       "primitives": [], "warnings": []}
            except cad_runtime.CadError as exc:
                job.meta["cad"] = {"status": "invalid", "code": exc.code}
                _record_projection(job, projection_validation.unfinished(
                    job.dir, code="cad_unavailable", message="CAD 实体未生成，未执行投影对照。", page_id=job.fid))
                raise
            job.meta["cad"] = {"status": cad["status"], "body_count": len(cad["bodies"]),
                               "volume_mm3": sum(row["volume_mm3"] for row in cad["bodies"]),
                               "mesh_triangles": cad["mesh_triangles"], "kernel": cad["kernel"]}
            job.meta["cad_preview_file"] = cad_runtime.FILES["cad_preview"]
            job.log(f"CAD 实体校验通过，STEP 回读及封闭网格验证通过：{len(cad['bodies'])} 个实体。")
            report = json.loads((job.dir / projection_validation.FILES["validation_report"]).read_text(encoding="utf-8"))
            _record_projection(job, report)
            job.log(f"图纸投影对照通过 {report['summary']['passed']} 项、差异 {report['summary']['failed']} 项、"
                    f"未验证 {report['summary']['not_run']} 项。", "info" if report["status"] == "passed" else "warn")
            verdict = _record_acceptance(job, attempts=attempts)
            if verdict["status"] == "passed":
                checked_revision = acceptance.proof(job.dir, checked_meshes)
            if not simulate and verdict["status"] != "passed":
                raise MissingInput("正式验收存在差异或未验证项，请查看报告；真实 AM12 未执行。")
            entity_ids = {g["id"]: g["entity"]["id"] for g in evidence["geometry"]}
            contour_refs = {c["id"]: c["entity_ids"] for view in evidence["views"] for c in view["contours"]}
            sourced = {item["id"]: item["source_ids"] for item in model["bodies"] + model["features"]}
            links = {primitive["id"]: list(dict.fromkeys(entity_ids[ref] for source in sourced[primitive["id"]]
                     for ref in contour_refs.get(source, [source]) if ref in entity_ids))
                     for primitive in plan["primitives"]}
        else:
            job.emit(_found_on_sheet(prep_data, structure))
            job.log("正在生成建模方案")
            last = [0.0]

            def on_progress(chars: int, thought: int = 0):
                now = time.monotonic()
                if now - last[0] > 1.5:
                    last[0] = now
                    job.emit({"type": "ai", "chars": chars, "thought": thought})
                    base = 0.8 * thought / (thought + 60000)
                    job.set_progress("plan", base + (0.95 - base) * min(1.0, chars / 6000))

            name = planlib.element_name(equip_name, "EQUIP-01")
            picked = compare = None
            readings = []
            if prep_data:
                readings = [t for t in (ocr_data or {}).get("texts") or []] + [
                    {**t, "source": "vision"} for t in (vision or {}).get("texts") or []]
            # one way for every sheet, whatever is drawn on it
            if page_sheet:
                texts = (ocr_data if prep_data else _ocr_raw(job, meta)).get("texts") or []
                hints = [f"设备名称 {opts['equipment_name']}"] if opts.get("equipment_name") else []
                if user_thick is not None:
                    hints.append(f"{thickness_axis.lower()} 方向的厚度是 {user_thick:g} mm")
                picked, compare = _agent_plan(job, s, texts, (prep_data or {}).get("scale", {}).get("k") and _pixel_scale(job, meta, prep_data), name,
                                              (meta.get("pdf") or {}).get("width_mm"), hints, meta)
            image = None
            images: list[dict] = []
            image_mode = "raster"
            # A scanned sheet or a photo of a drawing: cut it into its separate views first, so that
            # every number the model reads belongs to the view it was printed in.
            scan = None
            known_values: list = []
            if scanned and not picked and ai_planner.vision_ok(s["ai"]):
                page = meta.get("pdf") or {}
                try:
                    scan = prep_scan.build(UPLOADS / job.fid / "preview.png", job.dir,
                                           page_mm=(page.get("width_mm"), page.get("height_mm")),
                                           page_ocr=_ocr_raw(job, meta))
                except Exception as exc:
                    job.log(f"分视图裁图失败（{exc}），改用整页图片继续", "detail")
                    scan = None
                if not scan:
                    job.log("图上没能分出多个视图，改用整页图片交给 AI", "detail")
                else:
                    job.log(f"已把图纸切成 {len(scan['views'])} 个视图分别送图："
                            + "、".join(v["label"] for v in scan["views"]))
                    for v in scan["views"]:
                        job.log(f"  {v['label']}：OCR 读到 {len(v['ocr_texts'])} 处文字、"
                                f"{len(v['dimension_values'])} 个尺寸值")
                    job.log("整页图片只用于了解各视图的位置，不用于读数；每个尺寸只属于它所在的视图", "detail")
            if scan:
                context = prep_scan.context(scan)
                images = scan["images"]
                known_values = scan["dimension_values"]
                image_mode = "scan"
            elif prep_data:
                context = prep.context(prep_data)
                if user_thick is not None:
                    context["thickness"] = {"axis": thickness_axis.upper(), "value": user_thick,
                                            "source": "明确的厚度约束"}
                images = prep_data.get("crops") or []
                image_mode = "prep"
                # what the sheet says, for the traceability check: the printed values the
                # preprocessing tied to a measured distance, plus the thickness the user gave
                every = prep_data["views"] + prep_data["details"]
                known_values = ([d["value"] for v in every for d in v["dims"]]
                                + [d["text"] for v in every for d in v["dims"]]
                                + [r["value"] for v in every for r in v["round_dims"]]
                                + [r["text"] for v in every for r in v["round_dims"]])
                # a value the local OCR read is on the sheet, whether or not it found its dimension line
                known_values += ocr_data.get("dimension_values") or []
                known_values += [t["text"] for t in ocr_data.get("texts") or [] if re.search(r"\d\s*[xX×]\s*\d|\d\s*~", t["text"])]
                if user_thick is not None:
                    known_values.append(user_thick)
                job.log(f"预处理结果已交给 AI：{len(images)} 张视图裁图 + 轮廓与标注，不含原始图元")
            elif scanned:
                page_meta = meta.get("pdf") or {}
                context = {"source": "scanned sheet",
                           "units": "millimetres",
                           "sheet_size_mm": [page_meta["width_mm"], page_meta["height_mm"]] if page_meta else None,
                           "note": "扫描件没有矢量几何，尺寸请从图面标注读取"}
                render = UPLOADS / job.fid / "preview.png"
                image = image_reader.ai_payload(render, max_edge=image_reader.MAX_AI_PAGE_EDGE)
            elif analysis:
                context = analysis["ai_context"]
            else:
                # 规则引擎没能读懂这张图纸：把渲染出来的图纸连同纸面坐标一起交给模型，
                # 让它直接读图面标注，而不是凭空猜尺寸。
                context = analyzer.raw_context(drawing)
                render = UPLOADS / job.fid / "preview.png"
                if meta.get("format") == "PDF":
                    context["units"] = "paper millimetres (the sheet is printed reduced, the ratio is unknown)"
                    context["unit_to_mm"] = None
                    context["note"] = ("这些坐标是图纸纸面坐标，比例未知，不能当作零件真实尺寸；"
                                       "所有尺寸一律以渲染图上印出的标注为准。")
                if render.is_file() and ai_planner.vision_ok(s["ai"]):
                    image = image_reader.ai_payload(render, max_edge=image_reader.MAX_AI_PAGE_EDGE)
                    image_mode = "page"
                    job.log("已把图纸渲染图与图元一并交给 AI 读图建模")
                else:
                    job.log("规则引擎未能识别，且没有可用的图纸渲染图，只能依据原始图元推断", "detail")
            if not analysis and not prep_data and not scan and not picked:
                # 文字层缺失（转曲 PDF 或扫描件）：用本地 OCR 把标注读回文本。
                block = _ocr_block(job, meta)
                if block:
                    context["ocr"] = block

            def call_model() -> dict:
                kwargs = {"context": context, "draft": analysis["plan"] if analysis else None,
                          "equipment_name": planlib.element_name(equip_name, "EQUIP-01"),
                          "part_hint": meta["title"].get("name", ""),
                          "on_progress": on_progress}
                if image_mode in ("prep", "scan"):
                    kwargs.update(images=images, image_mode=image_mode)
                else:
                    kwargs.update(image=image, image_mode=image_mode)
                try:
                    raw = ai_planner.make_plan(s, provider, **kwargs)
                except ai_planner.AIError as exc:
                    if exc.raw:
                        (job.dir / "ai_answer_rejected.txt").write_text(exc.raw, encoding="utf-8")
                    model_name = (s.get("ai") or {}).get("openai_model", "")
                    _record_ai_call(job, "生成建模方案（失败）",
                                    {"engine": f"openai:{model_name}", "usage": exc.usage,
                                     "cost_usd": ai_planner.estimate_cost(model_name, exc.usage) if exc.usage else None})
                    raise
                _record_ai_call(job, "生成建模方案", raw)
                if raw.get("usage"):
                    job.log(_usage_line(raw))
                return raw

            try:
                raw = {"engine": picked["engine"]} if picked else call_model()
                try:
                    plan = picked or planlib.normalize(raw)
                except planlib.PlanError:
                    acceptance.write(job.dir / "plan_rejected.json", raw)
                    raise
                plan["engine"] = raw.get("engine", provider)
                if raw.get("truncated"):
                    note = "AI 的回答被接口截断，只用了完整的部分，可能缺少部件"
                    plan["warnings"].append(note)
                    job.log(note, "warn")
                if image_mode == "prep" and limit and not picked:
                    plan = _review_plan(job, s, provider, plan, prep_data, drawing["entities"], images, plan_review.ROUNDS, on_progress,
                                        [str(t.get("text") or "") for t in readings])
                # The model read a picture, so nothing in its answer is verified: check the geometry
                # and whether the numbers can be traced back to the sheet.
                strict = bool(scan)

                def _check(plan_obj: dict, raw_obj: dict) -> dict:
                    """Geometry and traceability, plus the overall sizes on the picture paths."""
                    r = plan_check.check(plan_obj, known=known_values, strict=strict)
                    if image_mode in ("scan", "raster"):
                        e_err, e_warn = plan_check.check_extents(
                            plan_obj, _extents_list(raw_obj),
                            scan["views"] if scan else None, known=known_values)
                        r["errors"] = list(r["errors"]) + e_err
                        r["warnings"] = list(r["warnings"]) + e_warn
                    elif image_mode == "prep":
                        # the geometry is already exact here; what the model says about its
                        # own overall sizes is only checked for consistency, never a hard error
                        e_err, e_warn = plan_check.check_extents(
                            plan_obj, _extents_list(raw_obj), None, known=known_values)
                        r["warnings"] = (list(r["warnings"]) + e_warn + ["（提示）" + e for e in e_err])
                    if user_thick is not None:
                        r["errors"] = list(r["errors"]) + _thickness_errors(plan_obj, user_thick, thickness_axis)
                    if scan:
                        # the outline of every view is measured in pixels: its proportions must fit the model
                        outlines = [dict(v["outline"], label=v.get("label"))
                                    for v in scan["views"] if v.get("outline")]
                        r["errors"] = list(r["errors"]) + plan_check.check_proportions(plan_obj, outlines)
                    return r

                # parts that were measured on the lines have been compared with them already
                res = {"strict": False, "errors": [], "warnings": [], "detail": {}} if picked else _check(plan, raw)
                if res["errors"]:
                    acceptance.write(job.dir / "plan_checked_first.json", plan)
                    note = "AI 草案存在几何错误，原始特征已保留：" + "；".join(res["errors"])
                    job.log(note, "detail")
                    plan["warnings"].append(note)
                for w in res["warnings"]:
                    if w not in plan["warnings"]:
                        plan["warnings"].append(w)
                    job.log("方案校验：" + w, "detail")
                measurements = raw.get("measurements") or []
                if scan and measurements:
                    for w in plan_check.check_measurements(measurements, scan["views"]):
                        if w not in plan["warnings"]:
                            plan["warnings"].append(w)
                        job.log("方案校验：" + w, "detail")
                job.meta["plan_check"] = {"strict": res["strict"], "errors": res["errors"],
                                          "warnings": res["warnings"], "detail": res["detail"],
                                          "measurements": measurements,
                                          "extents": _extents_list(raw)}
                (job.dir / "plan_check.json").write_text(
                    json.dumps(job.meta["plan_check"], ensure_ascii=False, indent=1), encoding="utf-8")
                if analysis and {p["id"] for p in plan["primitives"]} != set(links):
                    links = {pid: ids for pid, ids in links.items() if pid in {p["id"] for p in plan["primitives"]}}
                job.log(f"AI 已返回建模方案：{len(plan['primitives'])} 个实体")
            except (ai_planner.AIError, planlib.PlanError) as exc:
                if "没有任何实体" in str(exc):
                    raise type(exc)("图纸中未识别到可建模的零件视图。系统图、原理图等示意图没有零件外形和尺寸，不支持三维建模。") from exc
                raise type(exc)(f"AI 没有给出可用的方案：{exc}") from exc
        if user_thick is not None:
            # whatever route the plan came by, the part has to end up exactly as thick
            # as the user said - say so instead of shipping a model that ignored it
            thickness_errors = _thickness_errors(plan, user_thick, thickness_axis)
            if thickness_errors and thickness and thickness["status"] == "determined" and len([
                    part for part in plan["primitives"] if not part["negative"]]) == 1:
                raise MissingInput(thickness_errors[0])
            for err in thickness_errors:
                if err not in plan["warnings"]:
                    plan["warnings"].append(err)
                job.log("厚度校验：" + err, "detail")
        typed_name = (opts.get("equipment_name") or "").strip()
        if typed_name:
            plan["equipment_name"] = typed_name
        # AM12 element names and file names stay ASCII; the typed (Chinese) name is kept for display
        plan["element_name"] = planlib.element_name(plan.get("equipment_name", ""), "EQUIP-01")
        if planlib.has_non_ascii(plan["equipment_name"]):
            job.log(f"设备名称含汉字：AM12 元素名用 /{plan['element_name']}，"
                    "汉字名保留在界面和建模方案中（宏文件保持纯英文）", "warn")
        if not opts.get("holes", True):
            plan["primitives"] = [p for p in plan["primitives"] if not p["negative"]]
        if not plan["primitives"] and not cad:
            raise planlib.PlanError("建模方案中没有任何实体")
        if not cad and "ai_review" not in job.meta:
            _record_projection(job, projection_validation.unfinished(
                job.dir, code="cad_unavailable", page_id=job.fid, message="兼容草案缺少经核验的 CAD 实体，未执行投影对照。"))
        if not cad:
            verdict = _record_acceptance(job, stop="draft", diagnostic="兼容演示结果没有通过正式验收。")
        plan["verification_status"] = "cad_verified" if cad else "legacy_draft"
        n_pos = sum(1 for p in plan["primitives"] if not p["negative"])
        n_neg = len(plan["primitives"]) - n_pos
        if cad and not compatible:
            n_pos = len(cad["bodies"])
            n_neg = sum(f["kind"] == "hole" for f in model["features"])
        if "ai_review" in job.meta:
            # one hole through two plates is cut from both; what only makes two parts fit is no hole
            n_neg = len({(p["axis"], *(round(x) for a, x in zip("XYZ", p["pos"]) if a != p["axis"]))
                         for p in plan["primitives"] if p["negative"] and p.get("label") != "贴合切口"})
        # one "recognised part" event per primitive, so the app can show the parts being found in the drawing
        total_p = len(plan["primitives"])
        # however many parts there are, the demo shows them all within about five seconds
        tempo = max(1.6, total_p / 12)
        for i, prim in enumerate(plan["primitives"]):
            job.emit({"type": "recog", "index": i, "total": total_p, "primitive": prim, "ids": links.get(prim["id"], [])})
            _pace(job, 0.12 / tempo, speed, simulate)
            job.set_progress("plan", (i + 1) / total_p)
        for w in plan.get("warnings", []):
            if not analysis or w not in analysis["warnings"]:
                job.log(w, "detail")
        if cad:
            job.save_meta()
        job.emit({"type": "plan", "plan": plan, "links": links, "cad_preview": bool(cad)})
        job.set_progress("plan", 1)
        spent = job.meta.get("usage") or {}
        detail = f"{n_pos} 个实体" + (f"，{n_neg} 个孔" if n_neg else "")
        if spent.get("total_tokens"):
            detail += f" · {spent['total_tokens']} tokens"
            if job.meta.get("cost_usd") is not None:
                detail += f" · ${job.meta['cost_usd']:.6f}"
        if cad:
            result = job.meta["projection_validation"]
            job.set_progress("check", 1)
            job.stage("check", "done" if result["status"] == "passed" else "partial", detail + (
                f" · {result['passed']} 项核对全部通过" if result["status"] == "passed" else
                f" · 核对 {result['passed']} 项通过，{result['failed']} 项有差异，{result['not_run']} 项未核对"))
        else:
            job.stage("plan", "done", detail)
            if "ai_review" in job.meta:
                current = "check"
                job.stage("check", "running", "执行 CAD 实体建模")
                reviewed, built = _build_reviewed(job, plan, evidence, structure, compare or prep_data)
                if built is not plan:
                    plan["primitives"] = built["primitives"]
                    job.save_meta()
                if reviewed is None:
                    _record_projection(job, projection_validation.unfinished(
                        job.dir, code="cad_unavailable", page_id=job.fid, message="AI 方案没有建成 CAD 实体，未执行投影对照。"))
                verdict = _record_acceptance(job, stop="draft", diagnostic="部件由 AI 识别，待人工确认。")
                result = job.meta["projection_validation"]
                job.set_progress("check", 1)
                job.stage("check", "partial" if reviewed is None or result["failed"] or result["not_run"] else "done",
                          f"CAD 实体没有建成：{job.meta['ai_review']['cad_error']}" if reviewed is None else
                          f"{len(reviewed['bodies'])} 个 CAD 实体 · 核对 {result['passed']} 项通过，{result['failed']} 项有差异，"
                          f"{result['not_run']} 项待确认")
                if reviewed:
                    job.emit({"type": "plan", "plan": plan, "links": links, "cad_preview": True})
            else:
                job.set_progress("check", 1)
                job.stage("check", "skipped", "未执行：部件和尺寸没有全部确认，只有草案")

        # ---------------------------------------------------------- pml
        if not simulate and (checked_revision is None or acceptance.proof(job.dir, checked_meshes) != checked_revision):
            raise MissingInput("验收方案或产物已变化，请重新建模；真实 AM12 未执行。")
        current = "pml"
        job.stage("pml", "running")
        rvm_path = ""
        site = opts.get("site") or s["defaults"]["site"]
        zone = opts.get("zone") or s["defaults"]["zone"]
        supported = bool(compatible or not cad)
        if supported and not (pml.target_name(site) and pml.target_name(zone)):
            raise MissingInput("SITE 和 ZONE 只能使用字母、数字、点、下划线及连字符。")
        if supported and not simulate and not pml.approved_target(s, site, zone, opts.get("am12_test_confirmed")):
            raise MissingInput("请在系统设置登记独立测试 SITE 和 ZONE，并在开始建模前确认本次现场操作。")
        gen, macro_name = None, None
        job.meta["am12_trial"] = {"status": "unsupported" if not supported else "simulate" if simulate else "pending",
                                  "site": site, "zone": zone, "field_verified": False}
        if supported:
            if not simulate and s["am12"].get("export_rvm"):
                rvm_path = str(Path(s["am12"]["macro_dir"]) / f"{job.id}.rvm")
            standalone_draft = simulate and verdict["status"] != "passed"
            gen = pml.generate(plan, site=site, zone=zone, drawing_name=meta["name"],
                               replace_existing=standalone_draft and opts.get("replace", True),
                               savework=standalone_draft and opts.get("savework", True), existing_target=not standalone_draft,
                               rvm_path=rvm_path)
            macro_name = f"{plan['element_name']}.mac"
            draft_header = ""
            if verdict["status"] != "passed":
                draft_header = "-- DRAFT. FORMAL ACCEPTANCE HAS NOT PASSED.\n"
                if not compatible:
                    draft_header = "-- LEGACY COMPATIBILITY DRAFT. ASSEMBLY NOT VERIFIED.\n"
            (job.dir / macro_name).write_text(draft_header + gen["macro"], encoding="ascii", errors="replace")
            n_lines = sum(len(st["commands"]) for st in gen["steps"])
            job.log(f"已生成 PML 宏：{macro_name}（{len(gen['steps'])} 个步骤，{n_lines} 行命令）")
            job.emit({"type": "pml", "steps": [{"title": st["title"], "pid": st["pid"], "n": len(st["commands"])}
                                               for st in gen["steps"]]})
            _pace(job, 0.2, speed, simulate)
        else:
            n_lines = 0
        job.set_progress("pml", 1)
        job.stage("pml", "done" if gen else "skipped", f"{n_lines} 行命令" if gen else "未执行：PML 不支持当前几何")

        if gen is None:
            job.emit({"type": "am12", "event": "unsupported", "mode": "simulate"})
            for stage in ("connect", "build"):
                job.set_progress(stage, 1)
                job.stage(stage, "skipped", "未执行：当前几何使用 CAD 文件交付")
        else:
            # ---------------------------------------------------------- connect
            current = "connect"
            job.stage("connect", "running")
            # Only the real AM12 is shared: every simulated run has an environment of its own.
            if not simulate and not _am12_lock.acquire(timeout=1):
                raise DriverError("AM12 正在执行另一个任务，请等它完成后再试")
            try:
                driver = make_driver({**s, "am12": {**s["am12"], "mode": "simulate"}} if simulate else s, speed, job.id)
                driver.tempo = tempo
                info = driver.connect(job.emit, job.cancelled)
                job.emit({"type": "am12", "event": "connected", "mode": driver.mode, "info": info})
                job.log(f"已连接：{info['title']}")
                job.set_progress("connect", 1)
                job.stage("connect", "done", "模拟环境" if simulate else "已连接")

                # ------------------------------------------------------ build
                current = "build"
                job.stage("build", "running")
                by_id = {p["id"]: p for p in plan["primitives"]}
                stop_frames = threading.Event()
                if not simulate:
                    def frames():
                        while not stop_frames.is_set():
                            img = driver.frame()
                            if img:
                                job.emit({"type": "frame", "jpeg": img})
                            stop_frames.wait(0.8)
                    threading.Thread(target=frames, daemon=True).start()
                try:
                    if not simulate:
                        if job.cancelled():
                            raise Cancelled()
                        driver.run_macro_text(f"{job.id}_trial.mac", gen["macro"])
                        job.meta["am12_trial"]["status"] = "sent_unverified"
                        job.log("已向测试 ZONE 提交宏，请在 AM12 中核对命令反馈和模型。")
                        job.set_progress("build", 1)
                    total = len(gen["steps"])
                    for i, st in enumerate(gen["steps"] if simulate else []):
                        job.emit({"type": "step", "index": i, "status": "running", "title": st["title"], "pid": st["pid"]})
                        driver.run_step(i, st, job.emit, job.cancelled)
                        if st["pid"]:
                            job.emit({"type": "element", "primitive": by_id[st["pid"]], "index": i})
                        elif st["key"] == "hierarchy":
                            job.emit({"type": "hierarchy", "site": opts.get("site") or s["defaults"]["site"],
                                      "zone": opts.get("zone") or s["defaults"]["zone"],
                                      "equipment": plan["element_name"]})
                        job.emit({"type": "step", "index": i, "status": "done", "title": st["title"], "pid": st["pid"]})
                        job.set_progress("build", (i + 1) / total)
                        job.stage("build", "running", f"{i + 1}/{total} {st['title']}")
                finally:
                    stop_frames.set()
                if not simulate:
                    img = driver.frame()
                    if img:
                        (job.dir / "am12_final.jpg").write_bytes(__import__("base64").b64decode(img))
                job.stage("build", "done", f"{len(gen['steps'])} 步模拟完成" if simulate else "已提交测试宏，等待现场核对")
            finally:
                if not simulate:
                    _am12_lock.release()

        # ---------------------------------------------------------- export
        current = "export"
        job.stage("export", "running")
        base = plan["element_name"]
        files = {"mac": macro_name} if macro_name else {}
        if cad:
            files.update({key: name for key, name in cad_runtime.FILES.items()
                          if key not in ("step", "obj", "stl") or opts.get(f"out_{key}", True)})
            files.update(projection_validation.FILES)
            if verdict["status"] == "passed" and opts.get("out_glb", True):
                mesh_export.write_glb(acceptance.read(job.dir / cad_runtime.FILES["cad_preview"]), job.dir / "model.glb")
                files["glb"] = "model.glb"
        elif reviewed:
            files.update({key: name for key, name in cad_runtime.FILES.items()
                          if key not in ("step", "obj", "stl") or opts.get(f"out_{key}", True)})
            files.update(projection_validation.FILES)
        elif opts.get("out_obj", True):
            mesh_export.write_obj(plan, job.dir / f"{base}.obj")
            files["obj"] = f"{base}.obj"
        if not cad and not reviewed and opts.get("out_stl", True):
            mesh_export.write_stl(plan, job.dir / f"{base}.stl")
            files["stl"] = f"{base}.stl"
        (job.dir / f"{base}_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        files["json"] = f"{base}_plan.json"
        files["modeling_plan"] = modeling_plan.FILENAME
        shutil.copy2(src_path, job.dir / src_path.name)
        files["drawing"] = src_path.name
        if rvm_path and Path(rvm_path).exists():
            shutil.copy2(rvm_path, job.dir / Path(rvm_path).name)
            job.meta["rvm_file"] = Path(rvm_path).name
        _pace(job, 0.2, speed, simulate)
        evidence_files = {"evidence": drawing_evidence.FILENAME, "semantics": semantics.FILENAME,
                          **dimensions.FILES, "repair_history": acceptance.HISTORY}
        if cad:
            files.update({key: name for key, name in evidence_files.items() if (job.dir / name).is_file()})
        final = _record_acceptance(job, stop="draft" if not cad else None, attempts=attempts, files=files.values(),
                                   checked=checked_revision)
        if cad:
            files["acceptance_report"] = acceptance.REPORT
        zip_name = f"{base}_{'验收文件' if final['status'] == 'passed' else '草案文件'}.zip"
        packed = acceptance.package(job.dir, zip_name, files.values())
        files["zip"] = zip_name
        if job.cancelled():
            raise Cancelled()
        _acceptance_state(job, final["status"], save=False, repair_rounds=attempts, revision=final.get("revision"),
                          report=acceptance.REPORT, **({"package": packed} if final["status"] == "passed" else {}))
        if (job.dir / "ai_review.json").is_file():
            files["ai_review"] = "ai_review.json"
        sizes = {k: (job.dir / v).stat().st_size for k, v in files.items()}
        mins, maxs = cad["bounds_mm"] if cad else planlib.plan_bounds(plan)
        duration = round(time.time() - started, 1)
        job.meta.update(
            state="done", duration=duration, plan=plan, links=links, files=files, sizes=sizes,
            engine=plan.get("engine", f"openai:{s['ai'].get('openai_model', '')}"), equipment=plan["equipment_name"],
            element_name=plan["element_name"],
            part_name=plan.get("part_name") or job.meta.get("part_name"),
            counts={"solids": n_pos, "holes": n_neg},
            extent=[round(maxs[i] - mins[i], 1) for i in range(3)],
            macro_path=str(job.dir / macro_name) if macro_name else None, output_dir=str(job.dir),
        )
        job.save_meta()
        job.set_progress("export", 1)
        job.stage("export", "done", f"{len(files)} 个文件")
        job.log(f"全部完成，用时 {duration} 秒")
        job.finish("done", {"type": "done", "job": dict(job.meta)})
    except Cancelled:
        job.stage(current, "error", "已取消")
        if not structure_only:
            _record_acceptance(job, stop="cancelled", attempts=attempts, diagnostic="用户取消了本次执行。")
        job.meta.update(state="cancelled")
        job.save_meta()
        job.finish("cancelled", {"type": "cancelled"})
    except (DrawingError, analyzer.AnalysisError, ai_planner.AIError, planlib.PlanError, modeling_plan.PlanError, cad_runtime.CadError,
            DriverError, MissingInput) as exc:
        _fail(job, current, str(exc), pending=isinstance(exc, MissingInput), attempts=attempts)
    except Exception as exc:  # unexpected – keep the app alive and report it
        traceback.print_exc()
        _fail(job, current, f"内部错误：{exc}", attempts=attempts)
    finally:
        if driver is not None:
            try:
                driver.close()
            except Exception:
                pass


def _fail(job: Job, stage: str, message: str, *, pending=False, attempts=0) -> None:
    job.stage(stage, "error", message)
    job.log(message, "error")
    if job.meta.get("mode") != "structure":
        prior = (job.meta.get("acceptance") or {}).get("status")
        status = prior if prior in ("failed", "not_verified", "pending_input") else "pending_input" if pending else "failed"
        _record_acceptance(job, stop=status, attempts=attempts, diagnostic=message)
    job.meta.update(state="error", error=message)
    job.save_meta()
    job.finish("error", {"type": "error", "message": message, "stage": stage})
