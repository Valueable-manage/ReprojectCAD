"""Cut a scanned sheet into its separate views and read the text inside each.

A scan carries no vector geometry, so the model has to read the picture itself.
One small picture of the whole sheet is not enough: with several views and dense
dimension lines on one page, numbers of one view get used as sizes of another.
This module finds the separate views on the sheet, cuts each out at full
resolution and runs the local OCR on every crop, so every number can be tied to
the view it was read in. Nothing here calls a model.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import image_reader, ocr, view_measure

MAX_VIEWS = 8
CROP_MAX_EDGE = 1600
OVERVIEW_EDGE = 1400
OCR_TILE = 900          # px - the OCR detector reads small text better on smaller pictures
MIN_CROP_EDGE = 900      # px - a small crop is enlarged before it is read: both OCR and the model see more
_PICTORIAL = ("OMETRIC", "PICTURE", "PERSPECTIVE", "轴测", "立体")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_TITLE_WORDS = ("MODEL", "DRAW", "TITLE", "DWG", "SCALE", "WEIGHT", "图号", "比例", "名称", "材料", "重量", "制图")


def numbers(texts) -> list[float]:
    """Every number written in the given strings."""
    out: list[float] = []
    for t in texts:
        for m in _NUM.finditer(str(t)):
            try:
                out.append(float(m.group(0).replace(",", ".")))
            except ValueError:
                pass
    return out


def _boxes(preview: Path, *, limit: int | None = MAX_VIEWS) -> list[tuple[tuple[int, int, int, int], str]]:
    """Bounding boxes (full-resolution pixels) of the separate views on the sheet."""
    try:
        import cv2
        import numpy as np
    except (ImportError, OSError):
        return []
    # read through PIL: OpenCV cannot open a path with non-ASCII characters on Windows
    try:
        from PIL import Image
        with Image.open(preview) as im:
            img = np.array(im.convert("L"))
    except Exception:
        return []
    if img.size == 0:
        return []
    h, w = img.shape
    k = max(1, int(round(w / 700)))
    hh, ww = h // k, w // k
    if hh < 40 or ww < 40:
        return []
    # block minimum keeps thin lines that an area average would wash out
    small = img[:hh * k, :ww * k].reshape(hh, k, ww, k).min(axis=(1, 3))
    dark = (small < 200).astype(np.uint8)
    # the sheet frame would tie every view together: drop the long border lines
    dark[dark.mean(axis=1) > 0.6, :] = 0
    dark[:, dark.mean(axis=0) > 0.6] = 0
    m = max(2, int(round(0.015 * max(hh, ww))))
    dark[:m, :] = 0
    dark[-m:, :] = 0
    dark[:, :m] = 0
    dark[:, -m:] = 0
    d = max(3, int(round(0.02 * max(hh, ww))) | 1)
    fat = cv2.dilate(dark, np.ones((d, d), np.uint8), iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fat, connectivity=8)
    area = hh * ww
    big: list[list[int]] = []
    small_boxes: list[list[int]] = []
    for i in range(1, n):
        x, y, bw, bh, a = (int(v) for v in stats[i])
        if a < 0.0004 * area:
            continue
        # The sheet frame (with the notes and the title block hanging on it) runs along the
        # page edge and is mostly empty: it would tie every view into one picture.
        fill = a / float(bw * bh)
        if fill < 0.35:
            edge = min(x, y, ww - (x + bw), hh - (y + bh))
            if edge <= 0.08 * max(hh, ww) and (bh >= 0.7 * hh or bw >= 0.7 * ww):
                continue
            ix, iy = max(1, int(0.06 * bw)), max(1, int(0.06 * bh))
            inner = int((labels[y + iy:y + bh - iy, x + ix:x + bw - ix] == i).sum()) if bh > 2 * iy and bw > 2 * ix else a
            if inner < 0.15 * a:
                continue
        box = [x, y, x + bw, y + bh]
        (big if a >= 0.012 * area else small_boxes).append(box)
    if not big:
        return []
    # a dimension chain whose extension lines do not touch the part still belongs to the view
    # next to it: pull it into the nearest view
    # stray text and dimension chains that touch no view are left out: pulling them in would
    # bridge neighbouring views and merge the whole sheet into one picture
    gap = 0.006 * max(hh, ww)
    merged = True
    while merged:
        merged = False
        for i in range(len(big)):
            for j in range(i + 1, len(big)):
                a, b = big[i], big[j]
                if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                    big[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    big.pop(j)
                    merged = True
                    break
            if merged:
                break
    big.sort(key=lambda b: (int(b[1] / (0.3 * hh)), b[0]))
    # a leader line often ties two views together: cut wide or tall blocks into overlapping halves
    out: list[tuple[list[int], str]] = []
    for b in big:
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        pos = _position(b, ww, hh)
        if bw > 1.35 * bh and bw > 0.45 * ww:
            mid, ov = x0 + bw // 2, int(0.12 * bw)
            out.append(([x0, y0, mid + ov, y1], pos + "·左半"))
            out.append(([mid - ov, y0, x1, y1], pos + "·右半"))
        elif bh > 1.35 * bw and bh > 0.45 * hh:
            mid, ov = y0 + bh // 2, int(0.12 * bh)
            out.append(([x0, y0, x1, mid + ov], pos + "·上半"))
            out.append(([x0, mid - ov, x1, y1], pos + "·下半"))
        else:
            out.append((b, pos))
    return [((b[0] * k, b[1] * k, b[2] * k, b[3] * k), tag) for b, tag in out[:limit]]


def _position(box, w: int, h: int) -> str:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return ("上" if cy < h / 2 else "下") + ("左" if cx < w / 2 else "右")


def _read(path: Path, folder: Path, tag: str) -> dict:
    """OCR of one crop, read in overlapping tiles so small text is not lost."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
            nx, ny = max(1, -(-w // OCR_TILE)), max(1, -(-h // OCR_TILE))
            if nx * ny == 1:
                return ocr.read_sheet(path)
            texts: dict[tuple, dict] = {}
            dims: list[str] = []
            ox, oy = int(0.2 * w / nx), int(0.2 * h / ny)
            for iy in range(ny):
                for ix in range(nx):
                    x0 = max(0, ix * (w // nx) - ox)
                    y0 = max(0, iy * (h // ny) - oy)
                    x1 = min(w, (ix + 1) * (w // nx) + ox)
                    y1 = min(h, (iy + 1) * (h // ny) + oy)
                    tile = folder / f"{tag}_ocr_{iy}_{ix}.png"
                    try:
                        im.crop((x0, y0, x1, y1)).save(tile, "PNG", compress_level=3)
                        read = ocr.read_sheet(tile)
                    except Exception:
                        continue
                    finally:
                        tile.unlink(missing_ok=True)
                    for t in read.get("texts") or []:
                        bx = t.get("box_px") or [0, 0, 0, 0]
                        key = (t["text"], round((bx[0] + bx[2]) / 2 / 12), round((bx[1] + bx[3]) / 2 / 12))
                        texts.setdefault(key, {"text": t["text"], "score": t.get("score", 0),
                                               "box_px": [bx[0] + x0, bx[1] + y0, bx[2] + x0, bx[3] + y0]})
                    for v in read.get("dimension_values") or []:
                        if v not in dims:
                            dims.append(v)
            entries = sorted(texts.values(), key=lambda e: (e["box_px"][1], e["box_px"][0]))
            return {"texts": entries, "dimension_values": dims, "notes": []}
    except Exception:
        return ocr.read_sheet(path)


def build(preview: Path, out_dir: Path, page_mm=None, page_ocr: dict | None = None) -> dict:
    """Split the sheet into views; returns {} when no separate view can be found."""
    try:
        from PIL import Image
    except (ImportError, OSError):
        return {}
    if not preview.is_file():
        return {}
    boxes = _boxes(preview)
    if len(boxes) < 2:
        return {}
    with Image.open(preview) as im:
        page = im.convert("RGB")
        pw, ph = page.size
        folder = out_dir / "scan"
        folder.mkdir(exist_ok=True)
        views: list[dict] = []
        images: list[dict] = []
        pad = int(0.015 * max(pw, ph))
        for i, (b, tag) in enumerate(boxes):
            x0, y0 = max(0, b[0] - pad), max(0, b[1] - pad)
            x1, y1 = min(pw, b[2] + pad), min(ph, b[3] + pad)
            crop = page.crop((x0, y0, x1, y1))
            try:
                # measured at the printed size: the enlarged copy below would thicken every line
                outline = view_measure.measure_crop(crop.convert("L"))
            except Exception:
                outline = None
            name = f"scan_view_{i + 1}.png"
            path = folder / name
            try:
                crop.save(path, "PNG", compress_level=6)
            except OSError:
                continue
            read = _read(path, folder, f"view{i + 1}")
            cw, ch = crop.size
            longest = max(cw, ch)
            if longest < MIN_CROP_EDGE:
                # The OCR reads the crop at its printed size: enlarging it first only added
                # misreadings in tests. The model, which has to read the numbers itself, gets an
                # enlarged copy of the same crop.
                factor = min(3.0, MIN_CROP_EDGE / max(longest, 1))
                crop = crop.resize((max(1, int(cw * factor)), max(1, int(ch * factor))), Image.LANCZOS)
                try:
                    crop.save(path, "PNG", compress_level=6)
                except OSError:
                    pass
            texts = [t["text"] for t in (read.get("texts") or [])]
            dims = list(read.get("dimension_values") or [])
            title = any(any(wd in t.upper() for wd in _TITLE_WORDS) for t in texts)
            is_title = title and b[0] > pw * 0.4 and b[1] > ph * 0.6
            if not is_title and b[1] > ph * 0.6 and len(texts) >= 4 and sum(
                    1 for t in texts if ocr.is_callout(t)) <= 1:
                # a block low on the sheet that carries no dimension at all, only prose, is the
                # title block: its numbers (scale, sheet number, dates) are not sizes of the part
                if sum(1 for t in texts if len(t.strip()) >= 4) >= 3:
                    is_title = True
            pictorial = any(any(wd in t.upper() for wd in _PICTORIAL) for t in texts)
            label = f"视图 {i + 1}（{tag}）"
            if is_title:
                label = "标题栏"
                dims = []
            elif pictorial:
                label = f"轴测示意图 {i + 1}（{tag}）"
                dims = []
            view = {
                "label": label,
                "box_px": [x0, y0, x1, y1],
                "box_mm": ([round(x0 / pw * page_mm[0], 1), round(y0 / ph * page_mm[1], 1),
                            round(x1 / pw * page_mm[0], 1), round(y1 / ph * page_mm[1], 1)]
                           if page_mm and page_mm[0] and page_mm[1] else None),
                "ocr_texts": texts[:90],
                "dimension_values": dims,
                "picture": not is_title and not pictorial,
                "pictorial": pictorial,
                "outline": outline if not is_title and not pictorial else None,
                "file": name,
            }
            views.append(view)
            if view["picture"]:
                payload = image_reader.ai_payload(path, max_edge=CROP_MAX_EDGE)
                payload.update(label=label, role="scan", file=name, size_px=list(crop.size))
                images.append(payload)
    if len(views) < 2 or not images:
        return {}
    overview = image_reader.ai_payload(preview, max_edge=OVERVIEW_EDGE)
    overview.update(label="整页（仅供了解各视图的位置）", role="overview")
    images.insert(0, overview)
    values = sorted({v for view in views if view["picture"] for v in view["dimension_values"]},
                    key=lambda s: (len(s), s))
    # text that belongs to no view (title block, notes in the frame) is kept apart, never as a dimension source
    outside = []
    for t in ((page_ocr or {}).get("texts") or []):
        bx = t.get("box_px") or [0, 0, 0, 0]
        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        if not any(v["box_px"][0] <= cx <= v["box_px"][2] and v["box_px"][1] <= cy <= v["box_px"][3] for v in views):
            outside.append(t["text"])
    return {"views": views, "images": images, "dimension_values": values, "page_mm": page_mm,
            "sheet_texts": outside[:80]}


def _view_context(v: dict) -> dict:
    out = {k: v[k] for k in ("label", "box_mm", "ocr_texts", "dimension_values", "picture")
           if v.get(k) is not None}
    if v.get("outline"):
        o = v["outline"]
        out["outline_px"] = [o["w"], o["h"]]
        out["outline_note"] = "本机按像素量出的该视图零件外框（宽×高，像素），可用来校验尺寸比例"
    if v.get("pictorial"):
        out["note"] = "这是轴测示意图，只能帮助理解形状，不能从中取任何尺寸"
    elif not v.get("picture"):
        out["note"] = "这是标题栏或图框，不是视图，不能从中取尺寸"
    return out


def context(data: dict) -> dict:
    """The compact description handed to the model together with the pictures."""
    return {
        "source": "scanned sheet",
        "units": "millimetres",
        "sheet_size_mm": data.get("page_mm"),
        "how_to_read": (
            "这是一张扫描件，已被切成若干个视图分别送图。每个视图的 ocr_texts 和 dimension_values 是本机 OCR "
            "在这个视图的裁图里读到的文字和尺寸，只属于这个视图；图上印的数才是真实毫米，图纸通常按比例缩小印刷，"
            "不要按比例再缩放。OCR 常把 Ø 读成 0 或 O、R 读成 /、小数点丢失，也会漏读，请对照裁图核对，"
            "与画面冲突时以画面为准。一个尺寸只能用于它所在的视图和它所量的方向，绝不能把一个视图里的数字"
            "当成另一个视图或另一个方向的尺寸。整页图片只用来了解各视图在图上的位置，不用来读数。"
            "每个视图的 outline_px 是本机按像素量出的零件外框（宽×高）；同一张图上各视图的比例相同，"
            "所以外框的宽高比必须等于该视图所示两个方向整体尺寸之比，对不上就说明某个方向读错了。"),
        "views": [_view_context(v) for v in data["views"]],
        "all_dimension_values": data.get("dimension_values") or [],
        "sheet_texts": data.get("sheet_texts") or [],
    }
