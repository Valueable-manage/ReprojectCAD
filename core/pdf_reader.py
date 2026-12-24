"""Read one PDF page locally. Drawing coordinates are paper millimetres, Y up."""
from __future__ import annotations

import ctypes as ct
import math
import re
import threading
from collections import Counter
from contextlib import closing
from pathlib import Path

from . import stroke_text
from .dxf_reader import DrawingError, _title_info

MM = 25.4 / 72
# PDFium is not thread-safe, including operations on different documents.
_lock = threading.Lock()
# Beyond this a page is handled as a picture: rebuilding outlines would take minutes.
MAX_GEOMETRY = 3000
MAX_EDGES = 8000
_RATIO = r"(\d+(?:\.\d+)?)\s*[:：]\s*(\d+(?:\.\d+)?)"


def _scale(text, labels):
    named = re.findall(r"(?:比\s*例(?:\s*尺)?|SCALE)\s*[:：]?\s*" + _RATIO, text, re.I)
    pairs = named or [m.groups() for label in labels if (m := re.fullmatch(_RATIO, label.strip()))]
    factors = {round(float(b) / float(a), 8) for a, b in pairs if 0 < float(a) < 1e8 and 0 < float(b) < 1e8}
    if len(factors) == 1 and 0.0001 <= min(factors) <= 100000:
        return factors.pop(), True
    return 1.0, False


def _page_matrix(page, pdf):
    left, bottom, right, top = page.get_bbox()
    # Flatten the displayed CropBox into the same orientation as the PNG.
    params = {
        0: (1, 0, 0, 1, -left, -bottom),
        90: (0, -1, 1, 0, -bottom, right),
        180: (-1, 0, 0, -1, right, top),
        270: (0, 1, -1, 0, top, -left),
    }
    return pdf.PdfMatrix(*params[page.get_rotation()]).scale(MM, MM)


def _circle_or_arc(pts, closed):
    """Fit a circle only when the contour follows it throughout, with consistent winding."""
    if len(pts) < 7:
        return None
    x, y = pts[0]
    bx, by = max(pts, key=lambda p: math.dist(p, pts[0]))
    bx -= x
    by -= y
    cx, cy = max(pts, key=lambda p: abs(bx*(p[1]-y) - by*(p[0]-x)))
    cx -= x
    cy -= y
    det = 2*(bx*cy - by*cx)
    if abs(det) < 1e-7:
        return None
    b2, c2 = bx*bx + by*by, cx*cx + cy*cy
    center = (x + (b2*cy - c2*by)/det, y + (bx*c2 - cx*b2)/det)
    r = math.dist(pts[0], center)
    if r < .13 or r > 1e5 or any(abs(math.dist(p, center)-r) > max(.003, .003*r) for p in pts):
        return None
    angles = [math.atan2(p[1]-center[1], p[0]-center[0]) for p in pts]
    turns = [math.remainder(b-a, math.tau) for a, b in zip(angles, angles[1:])]
    sweep = sum(turns)
    if abs(sweep) < .15 or any(turn*sweep < -1e-5 for turn in turns):
        return None
    entry = {"c": [round(v, 3) for v in center], "r": round(r, 3)}
    if closed and abs(sweep) > 1.8*math.pi:
        return dict(entry, t="C")
    if closed:
        return None
    ends = [round(math.degrees(a) % 360, 3) for a in (angles[0], angles[-1])]
    return dict(entry, t="A", a=ends if sweep > 0 else ends[::-1])


def _shape(points, closed, curved):
    if len(points) < 2:
        return None
    same = math.dist(points[0], points[-1]) < .002
    closed = closed or same
    if curved or (closed and len(points) >= 16):
        circle = _circle_or_arc(points + ([points[0]] if closed and not same else []), closed)
        if circle:
            return {**circle, "representation": "fitted_path"}
    pts = []
    for x, y in points[:-1] if same else points:
        p = [round(x, 3), round(y, 3)]
        if not pts or pts[-1] != p:
            pts.append(p)
    if len(pts) == 2:
        return {"t": "L", "p": pts[0]+pts[1]}
    if len(pts) >= 3:
        return {"t": "P", "pts": pts, "closed": closed,
                "representation": "sampled_curve" if curved else "stroked_path"}
    return None


def _subpaths(obj, matrix, raw, count):
    pts, control = [], []
    curved = closed = False
    for i in range(count):
        seg = raw.FPDFPath_GetPathSegment(obj, i)
        x, y = ct.c_float(), ct.c_float()
        if not seg or not raw.FPDFPathSegment_GetPoint(seg, x, y):
            continue
        point = matrix.on_point(x.value, y.value)
        if not all(math.isfinite(v) and abs(v) < 1e7 for v in point):
            return
        kind = raw.FPDFPathSegment_GetType(seg)
        if kind == raw.FPDF_SEGMENT_MOVETO:
            if pts:
                yield _shape(pts, closed, curved)
            pts, control, closed, curved = [point], [], False, False
        elif kind == raw.FPDF_SEGMENT_LINETO:
            pts.append(point)
        elif kind == raw.FPDF_SEGMENT_BEZIERTO and pts:
            control.append(point)
            if len(control) == 3:
                start = pts[-1]
                for k in range(1, 9):
                    t, u = k / 8, 1 - k / 8
                    pts.append(tuple(u**3*a + 3*u*u*t*b + 3*u*t*t*c + t**3*d
                                     for a,b,c,d in zip(start, *control)))
                control, curved = [], True
        closed |= bool(raw.FPDFPathSegment_GetClose(seg))
    if pts:
        yield _shape(pts, closed, curved)


class _DensePage(Exception):
    """Keep a readable raster preview for sheets beyond the rule engine's limits."""


def _extract(page, tp, pdf, raw, width, height):
    transform = _page_matrix(page, pdf)
    paths, texts = [], []
    segments = 0
    text_limited = False
    for index, obj in enumerate(page.get_objects(textpage=tp)):
        if index > 32000:
            raise _DensePage
        if obj.type not in (raw.FPDF_PAGEOBJ_PATH, raw.FPDF_PAGEOBJ_TEXT):
            continue
        parent = obj.container
        matrix = transform
        parents = []
        while parent is not None:
            parents.append(parent.get_matrix())
            parent = parent.container
        for m in reversed(parents):
            matrix = m.multiply(matrix)
        if obj.type == raw.FPDF_PAGEOBJ_TEXT:
            if len(texts) >= 2000:
                text_limited = True
                continue
            try:
                label = obj.extract().strip()
                x0,y0,x1,y1 = obj.get_bounds()
            except (pdf.PdfiumError, UnicodeError):
                continue
            x,y = matrix.on_point((x0+x1)/2, (y0+y1)/2)
            if label and 0 <= x <= width and 0 <= y <= height:
                font = obj.get_matrix().multiply(matrix)
                angle = math.degrees(math.atan2(font.b, font.a))
                h = obj.get_font_size() * math.hypot(font.c, font.d)
                if not math.isfinite(h) or not math.isfinite(angle):
                    continue
                corners = [matrix.on_point(xx, yy) for xx in (x0, x1) for yy in (y0, y1)]
                xs, ys = zip(*corners)
                bounds = [round(v, 3) for v in (min(xs), min(ys), max(xs), max(ys))]
                text_limited |= len(label) > 512
                texts.append(dict(t='T', s='x', txt=label[:512], p=[round(x,3),round(y,3)],
                                  h=round(max(.3, min(h, 50)),3), rot=round(angle,2), ha=1, va=2,
                                  bounds=bounds))
            continue
        fill, stroke = ct.c_int(), ct.c_int()
        if not raw.FPDFPath_GetDrawMode(obj, fill, stroke) or not stroke.value:
            continue  # filled glyph outlines and background rectangles are not CAD edges
        count = raw.FPDFPath_CountSegments(obj)
        segments += count
        if segments > 60000:
            raise _DensePage
        matrix = obj.get_matrix().multiply(matrix)
        sw = ct.c_float()
        raw.FPDFPageObj_GetStrokeWidth(obj, sw)
        weight = sw.value * math.sqrt(abs(matrix.a*matrix.d - matrix.b*matrix.c))
        rgba = [ct.c_uint() for _ in range(4)]
        if raw.FPDFPageObj_GetStrokeColor(obj, *rgba):
            if not rgba[3].value or min(c.value for c in rgba[:3]) > 245:
                continue
        dash = raw.FPDFPageObj_GetDashCount(obj)
        for ent in _subpaths(obj, matrix, raw, count):
            if not ent:
                continue
            if len(paths) >= 12000:
                raise _DensePage
            paths.append((ent, weight, dash))
    # Thin dimension and table lines must not join three distinct projections.
    weights = sorted(w for e,w,_ in paths if w > 0 and (e.get('closed') or e['t']=='C'))
    if not weights:
        weights = sorted(w for _,w,_ in paths if w > 0)
    typical = weights[int(.80 * (len(weights)-1))] if weights else 0
    entities = []
    for e, w, dash in paths:
        style = 'h' if dash else 'v'
        if dash >= 4:
            style = 'c'
        elif w and w < min(.23, typical*.53):
            style = 'd'
        e['s'] = style
        # The printed line weight is kept: a sheet whose lines were all exported at
        # the same width cannot be split by the rule above, and the preprocessing
        # then needs the width classes to tell a dimension line from a part edge.
        e['w'] = round(w, 4) if w else 0.0
        entities.append(e)
    return entities + texts, text_limited


def _read_page(doc, path, number, preview, pdf, raw):
    if not 1 <= number <= len(doc):
        raise DrawingError(f"PDF 页码超出范围，文件共 {len(doc)} 页。")
    dense = geometry_limited = text_limited = False
    with closing(doc[number-1]) as page:
        w,h = page.get_size()
        if not all(math.isfinite(v) and .1 < v < 1e7 for v in (w,h)):
            raise DrawingError("PDF 页面的纸张尺寸无效。")
        width, height = round(w*MM, 3), round(h*MM, 3)
        # Bound memory by pixel dimensions, even on very large engineering sheets.
        with closing(page.render(scale=min(5, 3000/max(w,h)), draw_annots=True)) as bitmap:
            image = bitmap.to_pil()
            image.save(preview, "PNG", compress_level=3)
            image.close()
            preview_size = [bitmap.width, bitmap.height]
        affine = _page_matrix(page, pdf)
        rotation = page.get_rotation()
        with closing(page.get_textpage()) as tp:
            n = tp.count_chars()
            text = tp.get_text_range(0, min(n, 20000)).replace('\r\n','\n').strip() if n else ''
            try:
                items, text_limited = _extract(page, tp, pdf, raw, width, height)
            except (_DensePage, pdf.PdfiumError):
                items, dense, geometry_limited = [], True, True
    lettering = stroke_text.mark(items)
    if lettering:
        items = stroke_text.join_dashes(items)
    layer = {'v':'轮廓','h':'虚线','c':'中心线','d':'辅助线','x':'文字',stroke_text.STYLE:'转曲文字'}
    for i, ent in enumerate(items):
        ent.update(id=i, ly=layer[ent['s']])
    labels = [e['txt'] for e in items if e['t']=='T']
    scale, detected = _scale(text, labels)
    title = _title_info(items, path)
    if not title.get("tag"):
        tag = re.search(r"(?:设备编号|位号|分段号|管段号|船舶编号|TAG)\s*[:：]?\s*([A-Za-z0-9_-]+)", text, re.I)
        if tag:
            title["tag"] = tag[1]
    if title['name'] in ('主视图','左视图','右视图','俯视图','侧视图'):
        title['name'] = path.stem
    title['scale'] = (f"1:{scale:g}" if scale >= 1 else f"{1/scale:g}:1") if detected else ""
    geometry = [e for e in items if e['s'] in ('v','h')]
    edges = sum(1 if e['t']=='L' else len(e.get('pts',[])) if not e.get('closed') else 0 for e in geometry)
    dense |= len(geometry) > MAX_GEOMETRY or edges > MAX_EDGES or any(len(e.get('pts', [])) > 1000 for e in geometry)
    # A page the outline reader cannot handle is still a readable picture.
    scanned = dense or not geometry
    if dense:
        items = [e for e in items if e['t'] == 'T']
        message = ("本页矢量线条过多，已改按图片处理：由 AI 看图认零件，程序在图上量尺寸。"
                   "单独导出需要建模的三视图或改用 DXF 会更准确。")
    elif scanned:
        message = ("本页是扫描件或图片，没有可提取的矢量线条。由 AI 看图认零件，"
                   "程序在图上量尺寸。")
    elif detected:
        message = "已读取图面比例，打印缩放可能影响实际尺寸。"
    else:
        message = "未找到唯一的图纸比例，暂按纸面 1:1 读取。"
    if lettering and not scanned:
        message += "图上文字已转成线条，本机已将其与零件轮廓分开，文字内容由 OCR 读取，请核对。"
    meta = dict(page=number, page_count=len(doc), width_mm=width, height_mm=height, text=text,
                preview_only=False, dense=bool(dense), stroked_labels=lettering, scanned=bool(scanned), scale=scale, scale_detected=detected,
                message=message, preview_size_px=preview_size, rotation=rotation,
                pdf_points_to_paper_mm=[affine.a, affine.b, affine.c, affine.d, affine.e, affine.f],
                geometry_limited=geometry_limited, text_limited=text_limited or geometry_limited or n > 20000)
    layers = Counter(e['ly'] for e in items)
    return dict(file=path.name, format="PDF", dxf_version=f"第 {number} / {len(doc)} 页",
                units="mm", unit_to_mm=1.0, entities=items, bbox=[0,0,width,height],
                layers=[dict(name=k,count=v) for k,v in layers.items()], counts=dict(Counter(e['t'] for e in items)),
                dims=[], title=title, pdf=meta)


def render_region(src: Path, number: int, paper_box, target: Path) -> dict:
    """Render the original PDF region, returning its pixel-to-paper transform."""
    import pypdfium2 as pdf

    with _lock, pdf.PdfDocument(src) as doc, closing(doc[number - 1]) as page:
        width, height = page.get_size()
        x0, y0, x1, y1 = paper_box
        x0, y0 = max(0, x0 / MM), max(0, y0 / MM)
        x1, y1 = min(width, x1 / MM), min(height, y1 / MM)
        if min(x1 - x0, y1 - y0) <= 0:
            raise DrawingError("裁图区域超出原始 PDF 页面。")
        scale = min(12, 2000 / max(x1 - x0, y1 - y0))
        trim = (x0, y0, width - x1, height - y1)
        with closing(page.render(scale=scale, crop=trim, draw_annots=True)) as bitmap:
            with bitmap.to_pil() as image:
                image.save(target, "PNG", compress_level=3)
            sx = width * MM / math.ceil(width * scale)
            sy = height * MM / math.ceil(height * scale)
            return {"size_px": [bitmap.width, bitmap.height], "px_to_source": [
                sx, 0, 0, -sy, math.ceil(x0 * scale) * sx, height * MM - math.ceil((height - y1) * scale) * sy]}


def render_page(src: Path, number: int, target: Path, long: int) -> tuple[int, int]:
    """Render a whole page with *long* pixels on its longer side; returns the size of the picture."""
    import pypdfium2 as pdf

    with _lock, pdf.PdfDocument(src) as doc, closing(doc[number - 1]) as page:
        with closing(page.render(scale=long / max(page.get_size()), draw_annots=True)) as bitmap:
            with bitmap.to_pil() as image:
                image.convert("L").save(target, "PNG", compress_level=1)
            return bitmap.width, bitmap.height


def read_pdf(path: Path, number: int, preview: Path) -> dict:
    with _lock:
        try:
            import pypdfium2 as pdf
            import pypdfium2.raw as raw
        except (ImportError, OSError) as exc:
            raise DrawingError("PDF 组件缺失，请完整解压带 PDF 功能的软件包。") from exc
        try:
            with pdf.PdfDocument(path) as doc:
                return _read_page(doc, path, number, preview, pdf, raw)
        except pdf.PdfiumError as exc:
            if exc.err_code == raw.FPDF_ERR_PASSWORD:
                raise DrawingError("PDF 受密码保护，请先用有权限的阅读器另存为不加密的 PDF。") from exc
            raise DrawingError("PDF 读取失败，请检查文件是否损坏或重新导出。") from exc
        except (OSError, RuntimeError, ValueError, OverflowError) as exc:
            raise DrawingError("无法解析此 PDF 页面，请检查文件或从 CAD 重新导出。") from exc
