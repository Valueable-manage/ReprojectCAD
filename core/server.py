"""FastAPI application: serves the UI and the JSON / SSE API."""
from __future__ import annotations

import asyncio
import json
import math
import mimetypes
import re
import subprocess
from datetime import datetime

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from . import acceptance, cad_runtime
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import APP_NAME, APP_VERSION, ai_planner, image_reader, jobs, pml
from . import settings as settings_mod
from .am12 import DriverError, LiveDriver
from .dxf_reader import DrawingError, find_oda_converter
from .paths import SAMPLES, UPLOADS, WEB, ensure_dirs

ensure_dirs()
# Windows file associations can label .js as text/plain, which blocks ES modules.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("model/gltf-binary", ".glb")
app = FastAPI(title=APP_NAME, version=APP_VERSION, docs_url=None, redoc_url=None)
class _NoCacheStaticFiles(StaticFiles):
    """Frontend assets are re-read on every load so an updated build is picked up at once."""

    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


app.mount("/static", _NoCacheStaticFiles(directory=WEB), name="static")

NO_CACHE = {"Cache-Control": "no-store",
            "Content-Security-Policy": "connect-src 'self'; img-src 'self' data: blob:; font-src 'self' data:"}

SAMPLE_CATEGORIES = [
    {"key": "equip", "title": "设备舾装", "desc": "设备基座、甲板舾装与系泊件"},
    {"key": "pipe", "title": "管道", "desc": "管段、弯头、法兰与阀门"},
    {"key": "hull", "title": "船体", "desc": "船体分段与全船总体模型"},
]
SAMPLE_INFO = {
    "双柱系缆桩.dxf": {"title": "双柱系缆桩", "desc": "底板 + 双立柱 + 帽板，含 4 个地脚螺栓孔", "tag": "甲板舾装",
                    "cat": "equip", "level": "入门"},
    "泵基座.dxf": {"title": "泵基座", "desc": "面板 + 腹板 + 三角肘板，面板带安装孔", "tag": "设备基座",
                "cat": "equip", "level": "入门"},
    "单滚轮导缆器.dxf": {"title": "单滚轮导缆器", "desc": "底座 + 侧板 + 水平滚轮与轴", "tag": "系泊设备",
                   "cat": "equip", "level": "入门"},
    "泵出口管路.dxf": {"title": "泵出口管路", "desc": "DN200 立管 + 两个空间弯头 + 闸阀 + 管支架，共 16 个零件",
                  "tag": "管系", "cat": "pipe", "level": "进阶"},
    "海水分配总管.dxf": {"title": "海水分配总管", "desc": "DN300 总管 + 3 路 DN150 支管（弯头、法兰）+ 鞍座，共 19 个零件",
                   "tag": "管系", "cat": "pipe", "level": "进阶"},
    "双层底分段.dxf": {"title": "双层底分段 DB-03", "desc": "内底板、外板、桁材、肋板、纵骨，含减轻孔与人孔，共 37 个构件",
                  "tag": "船体分段", "cat": "hull", "level": "复杂"},
    "散货船总体模型.dxf": {"title": "散货船总体模型", "desc": "全船：分层船体、球鼻艏、5 舱口、4 台甲板吊、上层建筑、烟囱，共 43 个零件",
                    "tag": "全船", "cat": "hull", "level": "复杂"},
}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers=NO_CACHE)


# ------------------------------------------------------------------ status & settings
def _status() -> dict:
    s = settings_mod.load()
    ai = s["ai"]
    label, ready = ai["openai_model"] or "未配置模型", bool(ai["openai_api_key"] and ai["openai_model"])
    live = s["am12"]["mode"] == "live"
    return {
        "app": APP_NAME, "version": APP_VERSION,
        "ai": {"provider": "openai", "label": label, "ready": ready},
        "am12": {"mode": s["am12"]["mode"], "label": "真实 AM12" if live else "演示模式"},
        "oda": find_oda_converter(s["cad"].get("oda_converter", "")),
        "cad_kernel": cad_runtime.availability(),
        "defaults": s["defaults"],
    }


@app.get("/api/status")
def status():
    return _status()


@app.get("/api/settings")
def get_settings():
    return settings_mod.public_view()


@app.post("/api/settings")
def post_settings(body: dict):
    policy = body.get("validation", {})
    if not isinstance(policy, dict):
        raise HTTPException(400, "验收设置格式错误。")
    if "repair_rounds" in policy and (type(policy["repair_rounds"]) is not int or policy["repair_rounds"] not in (0, 1)):
        raise HTTPException(400, "自动修正轮数可设为 0 或 1。")
    if "dimension_tolerance_mm" in policy and policy["dimension_tolerance_mm"] not in (0.001, 0.0005):
        raise HTTPException(400, "验收尺寸容差可设为 0.001 或 0.0005 mm。")
    am12 = body.get("am12", {})
    if not isinstance(am12, dict) or any(am12.get(k, "") != "" and not pml.target_name(am12[k])
                                         for k in ("test_site", "test_zone")):
        raise HTTPException(400, "AM12 测试 SITE 或 ZONE 名称无效。")
    settings_mod.save(body)
    return {"settings": settings_mod.public_view(), "status": _status()}


@app.post("/api/settings/import-env")
def post_import_env(body: dict):
    try:
        info = settings_mod.import_env(str(body.get("connection_id") or ""))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"读取环境变量失败：{exc}")
    return {"settings": settings_mod.public_view(), "imported": info}


@app.post("/api/settings/fetch-models")
def post_fetch_models(body: dict):
    base_url = str(body.get("base_url") or "").strip()
    if not base_url:
        raise HTTPException(400, "请先填写接口地址")
    api_key = str(body.get("api_key") or "").strip()
    if not api_key:
        cid = str(body.get("connection_id") or "")
        cfg = (settings_mod.load()["ai"].get("connections") or {}).get(cid) or {}
        api_key = cfg.get("api_key") or ""
    try:
        models = settings_mod.fetch_models(base_url, api_key)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"models": models}


class TestBody(BaseModel):
    provider: str


@app.post("/api/settings/test-ai")
def test_ai(body: TestBody):
    try:
        return {"ok": True, **ai_planner.test_connection(settings_mod.load(), body.provider)}
    except ai_planner.AIError as exc:
        return {"ok": False, "message": str(exc)}
    except Exception as exc:
        return {"ok": False, "message": f"测试失败：{exc}"}


@app.post("/api/settings/test-am12")
def test_am12():
    s = settings_mod.load()
    if s["am12"]["mode"] != "live":
        return {"ok": True, "message": "当前为演示模式，无需连接 AM12"}
    try:
        info = LiveDriver(s).connect()
        return {"ok": True, "message": f"已找到 AM12：{info['title']}"}
    except DriverError as exc:
        return {"ok": False, "message": str(exc)}


# ------------------------------------------------------------------ drawings
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = file.filename or "drawing.dxf"
    if not name.lower().endswith((".dxf", ".dwg", ".pdf") + image_reader.DRAWING_IMAGE_SUFFIXES):
        raise HTTPException(400, "请选择 DXF、DWG、PDF、PNG 或 JPG 图纸。")
    limit = 200 * 1024 * 1024
    if file.size is not None and file.size > limit:
        raise HTTPException(400, "文件过大（超过 200MB）")
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(400, "文件过大（超过 200MB）")
    try:
        return await asyncio.to_thread(jobs.register_upload, name, data)
    except DrawingError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/samples")
def samples():
    out = []
    order = list(SAMPLE_INFO)
    for f in sorted(SAMPLES.glob("*.dxf"), key=lambda p: (order.index(p.name) if p.name in order else 99, p.name)):
        info = SAMPLE_INFO.get(f.name, {"title": f.stem, "desc": "", "tag": "示例", "cat": "equip", "level": ""})
        out.append({"file": f.name, **info})
    return out


@app.get("/api/sample-categories")
def sample_categories():
    return SAMPLE_CATEGORIES


@app.post("/api/samples/{name}")
async def use_sample(name: str):
    path = SAMPLES / name
    if path.parent != SAMPLES or not path.is_file() or path.suffix.lower() not in (".dxf", ".pdf"):
        raise HTTPException(404, "示例不存在")
    try:
        return await asyncio.to_thread(jobs.register_upload, name, path.read_bytes())
    except DrawingError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/samples/{name}/preview")
def sample_preview(name: str):
    from .dxf_reader import read_drawing
    path = SAMPLES / name
    if path.parent != SAMPLES or not path.exists():
        raise HTTPException(404, "示例不存在")
    d = read_drawing(path)
    return {"entities": d["entities"], "bbox": d["bbox"]}


def _check_upload(fid: str):
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]+(?:-p\d+)?", fid) or not (UPLOADS / fid / "meta.json").is_file():
        raise HTTPException(404, "图纸不存在")


@app.get("/api/uploads")
def uploads(limit: int = 60):
    """Drawings uploaded before, newest first: pick one instead of sending the file again."""
    out = []
    runs = jobs.runs_by_upload()
    folders = [p for p in UPLOADS.iterdir() if p.is_dir() and (p / "meta.json").is_file()]
    folders.sort(key=lambda p: p.name, reverse=True)
    for folder in folders:
        meta_path = folder / "meta.json"
        try:
            meta = jobs.upload_meta(folder.name)
        except Exception:
            continue
        pdf = meta.get("pdf") or None
        if pdf and pdf.get("preview_only"):
            continue  # a page with nothing to model is not worth offering
        try:
            stamp = datetime.fromtimestamp(meta_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        except OSError:
            stamp = ""
        out.append({
            "file_id": meta.get("file_id") or folder.name,
            "name": meta.get("name") or folder.name,
            "format": meta.get("format", ""),
            "size": meta.get("size", 0),
            "uploaded": stamp,
            "entity_count": meta.get("entity_count", 0),
            "pdf": {"page": pdf.get("page", 1), "page_count": pdf.get("page_count", 1)} if pdf else None,
            "image": bool(meta.get("image")),
            "has_prep": (folder / "prep.json").is_file(),
            "run_count": len(runs.get(meta.get("file_id") or folder.name, [])),
        })
        if len(out) >= max(1, min(limit, 200)):
            break
    return out


@app.delete("/api/uploads/{fid}")
def delete_upload(fid: str):
    _check_upload(fid)
    ok, message = jobs.delete_upload(fid)
    if not ok:
        raise HTTPException(409, message)
    return {"ok": True}


@app.get("/api/drawings/{fid}")
def drawing(fid: str):
    _check_upload(fid)
    return {"meta": jobs.upload_meta(fid), "preview": jobs.drawing_preview(fid),
            "runs": jobs.runs_for_upload(fid)}


@app.get("/api/drawings/{fid}/requirements")
def drawing_requirements(fid: str):
    """What the user has to supply before this sheet can be modelled (no model call)."""
    _check_upload(fid)
    return jobs.sheet_requirements(fid)


@app.post("/api/drawings/{fid}/pdf-page")
def pdf_page(fid: str, page: int):
    _check_upload(fid)
    try:
        return jobs.select_pdf_page(fid, page)
    except DrawingError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/drawings/{fid}/pdf-preview")
def pdf_preview(fid: str):
    _check_upload(fid)
    path = UPLOADS / fid / "preview.png"
    if not path.is_file():
        raise HTTPException(404, "此图纸没有原图预览。")
    return FileResponse(path, media_type="image/png", headers=NO_CACHE)


@app.get("/api/drawings/{fid}/evidence")
def evidence(fid: str):
    _check_upload(fid)
    try:
        path = jobs.sheet_evidence(fid)
    except DrawingError as exc:
        raise HTTPException(422, str(exc)) from exc
    return FileResponse(path, filename=path.name, media_type="application/json", headers=NO_CACHE)


@app.get("/api/drawings/{fid}/evidence-regions/{name}")
def evidence_region(fid: str, name: str):
    _check_upload(fid)
    if not re.fullmatch(r"view-[1-9]\d*\.png", name):
        raise HTTPException(404, "裁图不存在。")
    path = UPLOADS / fid / "evidence_regions" / name
    if not path.is_file():
        raise HTTPException(404, "裁图不存在。")
    return FileResponse(path, media_type="image/png", headers=NO_CACHE)


# ------------------------------------------------------------------ jobs
class JobBody(BaseModel):
    file_id: str
    options: dict = {}


@app.post("/api/jobs")
def create_job(body: JobBody):
    _check_upload(body.file_id)
    if "origin" in body.options and body.options["origin"] not in ("drawing", "bottom-center"):
        raise HTTPException(400, "请选择图纸原点或底面中心。")
    if "structure_only" in body.options and type(body.options["structure_only"]) is not bool:
        raise HTTPException(400, "结构识别模式必须为布尔值。")
    if "dimension_check" in body.options and (type(body.options["dimension_check"]) is not bool or
            (body.options["dimension_check"] and not body.options.get("structure_only"))):
        raise HTTPException(400, "独立尺寸核对应在结构识别模式中启用。")
    if body.options.get("engine", "openai") != "openai":
        raise HTTPException(400, "离线模式已经取消，只能用 AI 建模。")
    if body.options.get("structure_only"):
        options = {"structure_only": True, "engine": "openai"}
        if body.options.get("dimension_check"):
            thickness = body.options.get("thickness")
            if thickness is not None and (type(thickness) not in (int, float) or not 0 < thickness <= 100000
                                           or not math.isfinite(thickness)):
                raise HTTPException(400, "零件厚度必须为正数且不超过 100000 mm。")
            unit = body.options.get("dimension_unit")
            if unit is not None and unit not in jobs.dimensions.UNIT_TO_MM:
                raise HTTPException(400, "图纸尺寸单位请选择毫米、厘米或英寸。")
            options.update(dimension_check=True, thickness=thickness, dimension_unit=unit)
            source = body.options.get("structure_job_id")
            if source is not None:
                if jobs.structure_snapshot(source, body.file_id) is None:
                    raise HTTPException(400, "请选择同一图纸页已完成的结构识别任务。")
                options["structure_job_id"] = source
        job = jobs.start_job(body.file_id, options)
        return {"job_id": job.id}
    page = jobs.upload_meta(body.file_id).get("pdf")
    if any(k in body.options and type(body.options[k]) is not bool
           for k in ("out_step", "out_obj", "out_stl", "out_glb", "am12_test_confirmed")):
        raise HTTPException(400, "输出格式和 AM12 测试确认必须为布尔值。")
    if page:
        if page["preview_only"]:
            raise HTTPException(400, page["message"])
        scale = body.options.get("scale")
        if scale is not None and (type(scale) not in (int, float) or not 0 < scale <= 100000 or not math.isfinite(scale)):
            raise HTTPException(400, "PDF 建模比例系数必须为正数且不超过 100000。")
    thick = body.options.get("thickness")
    if thick not in (None, ""):
        if type(thick) not in (int, float) or not 0 < thick <= 100000 or not math.isfinite(thick):
            raise HTTPException(400, "零件厚度必须为正数且不超过 100000 mm。")
    length = body.options.get("length")
    if length is not None and (type(length) not in (int, float) or not 0 < length <= 100000 or not math.isfinite(length)):
        raise HTTPException(400, "长度 L 必须为正数且不超过 100000 mm。")
    source = body.options.get("structure_job_id")
    if source is not None:
        folder = jobs.structure_snapshot(source, body.file_id)
        record = jobs.job_record(folder.name) if folder else None
        if not record or (record.get("modeling_precheck") or {}).get("status") != "ready":
            raise HTTPException(400, "请选择当前图纸页已通过建模前校验的任务。")
    job = jobs.start_job(body.file_id, dict(body.options, engine="openai"))
    return {"job_id": job.id}


@app.get("/api/jobs")
def list_jobs():
    return jobs.list_jobs()


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    rec = jobs.job_record(jid)
    if not rec:
        raise HTTPException(404, "任务不存在")
    return rec


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    return {"ok": jobs.delete_job(jid)}


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    return {"ok": jobs.cancel_job(jid)}


@app.post("/api/jobs/{jid}/settle")
def settle(jid: str):
    """Stop improving and finish with the best model there is."""
    return {"ok": jobs.settle_job(jid)}


@app.get("/api/jobs/{jid}/events")
async def events(jid: str, since: int = 0):
    job = jobs.get_job(jid)
    if job is None:
        raise HTTPException(404, "任务不在运行")

    async def stream():
        n = since
        while True:
            evs = await asyncio.to_thread(job.wait_events, n, 10.0)
            if evs:
                for ev in evs:
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                n = evs[-1]["seq"] + 1
            else:
                yield ": ping\n\n"
            if job.finished and n >= len(job.events):
                break

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{jid}/files/{kind}")
def job_file(jid: str, kind: str):
    path = jobs.job_file(jid, kind)
    if path is None:
        raise HTTPException(404, "文件不存在")
    return FileResponse(path, filename=path.name)


@app.get("/api/jobs/{jid}/delivery/{kind}")
def validated_delivery(jid: str, kind: str):
    record = jobs.job_record(jid)
    if record is None:
        raise HTTPException(404, "任务不存在。")
    if (record.get("acceptance") or {}).get("status") != "passed":
        raise HTTPException(409, "当前版本未通过正式验收，可查看草案和诊断。")
    if kind not in record["files"]:
        raise HTTPException(404, "此任务没有该格式。")
    path = jobs.job_file(jid, kind)
    if path is None:
        raise HTTPException(409, "已验收文件缺失，请重新核验。")
    return FileResponse(path, filename=path.name)


@app.post("/api/jobs/{jid}/reveal")
def reveal(jid: str):
    path = jobs.job_file(jid, "zip") or jobs.job_file(jid, "mac")
    if path is None:
        raise HTTPException(404, "文件不存在")
    subprocess.Popen(["explorer", "/select,", str(path)])
    return {"ok": True}


@app.post("/api/jobs/{jid}/open-am12")
def open_in_am12(jid: str, body: dict | None = None):
    rec = jobs.job_record(jid)
    if not rec or rec.get("state") != "done":
        raise HTTPException(404, "任务不存在或尚未完成")
    s = settings_mod.load()
    if (rec.get("acceptance") or {}).get("status") != "passed":
        raise HTTPException(409, "当前版本未通过正式验收，无法送入 AM12。")
    if not rec.get("macro_path"):
        raise HTTPException(409, "当前几何无法无损生成 PML，请使用 CAD 文件。")
    execution = (rec.get("modeling_precheck") or {}).get("execution")
    projection = rec.get("projection_validation")
    if projection and projection["status"] != "passed":
        raise HTTPException(409, "图纸投影对照存在差异或未验证项，无法送入真实 AM12。")
    if execution == "legacy_draft" or (s["am12"]["mode"] == "live" and rec.get("mode") != "live"
                                      and execution != "s04_compatible"):
        raise HTTPException(409, "该任务没有通过装配校验的 AM12 宏，无法在 AM12 中打开。")
    macro = rec["macro_path"]
    if s["am12"]["mode"] != "live":
        return {"ok": True, "mode": "simulate", "macro_path": macro, "command": f"$M/{macro}",
                "message": "演示模式已生成 PML，现场执行暂未验证。"}
    confirm = body or {}
    site, zone = confirm.get("site"), confirm.get("zone")
    if not pml.approved_target(s, site, zone, confirm.get("am12_test_confirmed")):
        raise HTTPException(409, "请先登记并确认本次现场操作使用独立测试 SITE 和 ZONE。")
    plan_path = jobs.job_file(jid, "json")
    if execution != "s04_compatible" or plan_path is None:
        raise HTTPException(409, "缺少与当前验收版本绑定的 AM12 方案。")
    gen = pml.generate(acceptance.read(plan_path), site=site, zone=zone, existing_target=True,
                       replace_existing=False, savework=False)
    if not jobs._am12_lock.acquire(blocking=False):
        raise HTTPException(409, "AM12 正在执行另一项任务。")
    drv = None
    try:
        drv = LiveDriver(s, jid)
        drv.connect()
        drv.run_macro_text(f"{jid}_trial.mac", gen["macro"])
        return {"ok": True, "mode": "live", "status": "sent_unverified",
                "message": f"已向测试 ZONE /{zone} 提交宏，请在 AM12 中检查命令反馈和模型。"}
    except DriverError as exc:
        return JSONResponse({"ok": False, "mode": "live", "message": str(exc)}, status_code=200)
    finally:
        if drv is not None:
            drv.close()
        jobs._am12_lock.release()
