"""Offline OCR for sheets whose text layer is missing.

A CAD export that flattens text into outlines leaves a PDF without a single text
object, so the printed dimensions and the parts list only exist in the rendered
page. This module reads that page with a local OCR engine (RapidOCR / PP-OCR,
bundled in the runtime, no network access) and turns it back into text, which is
handed to the model next to the picture.

OCR on engineering drawings misreads often: a diameter sign comes back as "0",
"R" as "/", the multiplication sign as "x", and a decimal point may be lost. The
result is therefore always presented as a hint with its position on the sheet,
never as a measurement.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

_lock = threading.Lock()
_run_lock = threading.Lock()
_engine = None

# A dimension as it is written on a drawing: 578, Ø40, R30, 2-Ø8.5, 90x40, 1:50.
_TOKEN = re.compile(r"[ØøΦφRr]?\s?\d+(?:[.,]\d+)?(?:\s?[xX×*]\s?\d+(?:[.,]\d+)?)*")
_HAS_DIGIT = re.compile(r"\d")
_HAS_HAN = re.compile(r"[\u4e00-\u9fff]")

_SCALE = re.compile(r"\d\s*:\s*\d")
_QUALIFIER = re.compile(r"(?i)(max|min|typ|ref|nom|appx|approx|mm)|最大|最小|约|参考")
_REST = re.compile(r"[\s.,:;/\\()（）\[\]×xX*°ΦφØøRr\-–—±~≈%]+")


def is_callout(text: str) -> bool:
    """True when the whole string is a dimension callout (578, Ø40, R30, 2-Ø8.5, MAX.1100).

    A number inside a sentence ("Print at 100 %", "planex2d.org/docs/exercises",
    "1:2") is not a dimension of the part and must not end up among the values
    a plan is checked against.
    """
    t = str(text or "").strip()
    if not t or _SCALE.search(t):
        return False
    rest = _REST.sub("", _QUALIFIER.sub("", _TOKEN.sub("", t)))
    return not rest


NOTE = ("本机离线 OCR 从渲染图上识别出的文字与尺寸，仅供参考：Ø 可能被读成 0 或 O，R 可能被读成 /，"
        "× 可能被读成 x，小数点偶尔丢失。请在图上核对；与画面冲突时以画面为准，"
        "识别不出或互相矛盾的数值不得当作依据。")


def available() -> bool:
    """True when the bundled OCR engine can be used."""
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _get_engine():
    global _engine
    with _lock:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR
            _engine = RapidOCR()
        return _engine


def _page_scale(preview: Path, page_mm) -> tuple[float, float]:
    """Pixels per millimetre for the rendered sheet (falls back to raw pixels)."""
    if not page_mm or not page_mm[0] or not page_mm[1]:
        return (1.0, 1.0)
    try:
        from PIL import Image
        with Image.open(preview) as img:
            w, h = img.size
    except Exception:
        return (1.0, 1.0)
    return (w / float(page_mm[0]), h / float(page_mm[1]))


def _stroked_labels(entities, page_height: float) -> list[dict]:
    """Text exported as strokes, recognised label by label from a clean picture."""
    import numpy as np

    from . import stroke_text

    pictures = stroke_text.pictures(entities)
    if not pictures:
        return []
    with _run_lock:
        read, _ = _get_engine().text_rec([np.asarray(image)[:, :, ::-1] for _, _, image in pictures])
    out = []
    for (box, turn, _), row in zip(pictures, read):
        text, score = str(row[0]).strip(), float(row[1])
        if text and score >= 0.5:
            out.append({"text": text, "score": round(score, 2), "turn": turn, "stroked": True,
                        "box_mm": [round(box[0], 2), round(page_height - box[3], 2),
                                   round(box[2], 2), round(page_height - box[1], 2)]})
    return out


def _prefer_labels(entries: list[dict], labels: list[dict], kx: float, ky: float) -> list[dict]:
    """Replace what the page reading saw at a label by the reading of the label itself."""
    def shared(a, b):
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        return w * h if w > 0 and h > 0 else 0.0

    def area(b):
        return max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))

    for label in labels:
        x0, y0, x1, y1 = label["box_mm"]
        label["box_px"] = [round(x0 * kx), round(y0 * ky), round(x1 * kx), round(y1 * ky)]
    kept = []
    for entry in entries:
        cover = sum(shared(entry["box_mm"], label["box_mm"]) for label in labels)
        inside = any(shared(entry["box_mm"], label["box_mm"]) >= 0.5 * area(entry["box_mm"]) for label in labels)
        if not inside and cover < 0.4 * area(entry["box_mm"]):
            kept.append(entry)
    return kept + labels


def read_sheet(preview: Path, page_mm=None, *, evidence: bool = False, angle: float = 0, entities=None) -> dict:
    """Recognise the text on a rendered sheet.

    ``angle`` rotates a detail crop for vertical dimension text; returned boxes
    are in that rotated image and are mapped back by the evidence builder.
    ``entities`` are the lines of a vector sheet in paper millimetres: labels that were
    exported as strokes are then read one by one, upright, instead of from the page.

    Returns {"dimension_values": [...], "notes": [...], "texts": [...]} where each
    text carries its position on the sheet. An empty dict means the engine is
    unavailable or found nothing.
    """
    if not preview.is_file() or not available():
        return {"status": "unavailable", "texts": []} if evidence else {}
    try:
        engine = _get_engine()
        with _run_lock:
            if angle:
                import numpy as np
                from PIL import Image
                with Image.open(preview) as image:
                    rotated = image.convert("RGB").rotate(angle, expand=True)
                    result, _ = engine(np.asarray(rotated))
            else:
                result, _ = engine(str(preview))
    except Exception:
        return {"status": "failed", "texts": []} if evidence else {}
    labels = []
    if entities and page_mm and page_mm[1]:
        try:
            labels = _stroked_labels(entities, float(page_mm[1]))
        except Exception:
            labels = []           # the reading of the page still stands
    if not result and not labels:
        return {"status": "empty", "texts": []} if evidence else {}
    kx, ky = _page_scale(preview, page_mm)
    entries, dims, notes = [], set(), []
    for item in result or []:
        try:
            box, text = item[0], str(item[1]).strip()
            score = float(item[2])
        except (IndexError, TypeError, ValueError):
            continue
        if not text:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        rect = [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]
        entries.append({"text": text, "score": round(score, 2), "box_px": rect,
                        "box_mm": [round(min(xs) / kx, 1), round(min(ys) / ky, 1),
                                   round(max(xs) / kx, 1), round(max(ys) / ky, 1)]})
    if labels:
        entries = _prefer_labels(entries, labels, kx, ky)
    for entry in entries:
        text = entry["text"]
        if is_callout(text):
            for match in _TOKEN.finditer(text):
                value = match.group(0).strip().replace(" ", "")
                if _HAS_DIGIT.search(value):
                    dims.add(value)
        if _HAS_HAN.search(text):
            notes.append(text)
    entries.sort(key=lambda e: (e["box_px"][1], e["box_px"][0]))
    output = {
        "dimension_values": sorted(dims, key=lambda s: (len(s), s)),
        "notes": notes[:60],
        "texts": entries if evidence else entries[:160 if not labels else 400],
    }
    if evidence:
        output["status"] = "read" if entries else "empty"
    return output
