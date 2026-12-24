"""Read DXF / DWG drawings into a compact, JSON-friendly structure.

Every entity becomes a small dict used both by the browser preview and by the
view / shape recognition in ``analyzer.py``:

    {"id": 12, "t": "L", "p": [x1, y1, x2, y2], "s": "v", "ly": "OUTLINE"}

``t`` (type): L line, P polyline (``pts``, ``closed``), C circle (``c``, ``r``),
A arc (``c``, ``r``, ``a``=[start, end] degrees), T text (``p``, ``h``, ``rot``, ``txt``),
S filled solid (``pts``).

``s`` (style): v visible outline, h hidden (dashed), c centre line, d dimension,
f frame / title block, x annotation text.
"""
from __future__ import annotations

import glob
import math
import os
import re
from pathlib import Path

import ezdxf
from ezdxf.addons import odafc

FRAME_RE = re.compile(r"图框|标题|边框|FRAME|BORDER|TITLE|^TK$|^TB$", re.I)
DIM_RE = re.compile(r"DIM|标注|尺寸", re.I)
CENTER_RE = re.compile(r"CENTER|CENTRE|中心|DASHDOT|点划|点画|AXIS|轴线|PHANTOM", re.I)
HIDDEN_RE = re.compile(r"HIDDEN|DASH|虚线|隐藏|DOT", re.I)

UNIT_NAMES = {0: "mm", 1: "inch", 2: "ft", 4: "mm", 5: "cm", 6: "m"}
UNIT_TO_MM = {"mm": 1.0, "inch": 25.4, "ft": 304.8, "cm": 10.0, "m": 1000.0}

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


class DrawingError(Exception):
    """A drawing could not be opened; the message is shown to the user."""


# ----------------------------------------------------------------- loading
def find_oda_converter(configured: str = "") -> str:
    if configured and os.path.exists(configured):
        return configured
    patterns = [
        r"C:\Program Files\ODA\ODAFileConverter*\ODAFileConverter.exe",
        r"C:\Program Files (x86)\ODA\ODAFileConverter*\ODAFileConverter.exe",
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return ""


def load_document(path: Path, oda_path: str = ""):
    suffix = path.suffix.lower()
    if suffix == ".dxf":
        try:
            return ezdxf.readfile(str(path)), "DXF"
        except (IOError, ezdxf.DXFStructureError) as exc:
            raise DrawingError(f"DXF 文件无法读取：{exc}") from exc
    if suffix == ".dwg":
        exe = find_oda_converter(oda_path)
        if not exe:
            raise DrawingError(
                "读取 DWG 需要免费的 ODA File Converter。请安装后在「系统设置 → CAD」中填写路径，"
                "或在 CAD 软件中将图纸另存为 DXF 后上传。"
            )
        ezdxf.options.set("odafc-addon", "win_exec_path", exe)
        try:
            return odafc.readfile(str(path)), "DWG"
        except Exception as exc:  # odafc raises several unrelated types
            raise DrawingError(f"DWG 转换失败：{exc}") from exc
    raise DrawingError("只支持 .dwg / .dxf 格式的图纸")


# ----------------------------------------------------------------- helpers
def _r(v: float) -> float:
    value = float(v)
    if not math.isfinite(value):
        raise ValueError("non-finite CAD coordinate")
    return round(value, 3)


def _linetype(e, doc, inherited: str = "") -> str:
    lt = (e.dxf.get("linetype", "BYLAYER") or "BYLAYER").upper()
    if lt == "BYBLOCK":
        return inherited
    if lt == "BYLAYER":
        layer = doc.layers.get(e.dxf.get("layer", "0"))
        return (layer.dxf.get("linetype", "CONTINUOUS") if layer else "CONTINUOUS").upper()
    return lt


def _style(e, doc, layer: str, inherited_lt: str = "") -> str:
    if FRAME_RE.search(layer):
        return "f"
    if DIM_RE.search(layer):
        return "d"
    lt = _linetype(e, doc, inherited_lt)
    if CENTER_RE.search(layer) or CENTER_RE.search(lt):
        return "c"
    if HIDDEN_RE.search(layer) or (HIDDEN_RE.search(lt) and not CENTER_RE.search(lt)):
        return "h"
    return "v"


def _arc_points(cx, cy, r, a0, a1, step_deg=10.0):
    if a1 < a0:
        a1 += 360.0
    n = max(2, int(math.ceil((a1 - a0) / step_deg)) + 1)
    return [[_r(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / (n - 1)))),
             _r(cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / (n - 1))))] for i in range(n)]


def _lwpolyline_points(e):
    pts = []
    raw = list(e.get_points("xyb"))
    closed = bool(e.closed)
    count = len(raw)
    for i, (x, y, bulge) in enumerate(raw):
        pts.append([_r(x), _r(y)])
        if bulge and (i < count - 1 or closed):
            nx, ny, _ = raw[(i + 1) % count]
            # arc from (x,y) to (nx,ny) with given bulge
            from ezdxf.math import bulge_to_arc
            center, sa, ea, radius = bulge_to_arc((x, y), (nx, ny), bulge)
            arc = _arc_points(center.x, center.y, radius, math.degrees(sa), math.degrees(ea))
            if bulge < 0:
                arc = arc[::-1]
            pts.extend(arc[1:-1])
    return pts, closed


def _clean_text(s: str) -> str:
    s = s.replace("%%c", "Ø").replace("%%C", "Ø").replace("%%d", "°").replace("%%D", "°")
    s = s.replace("%%p", "±").replace("%%P", "±")
    return s.strip()


# ----------------------------------------------------------------- extraction
class _Collector:
    def __init__(self, doc):
        self.doc = doc
        self.items: list[dict] = []
        self.counts: dict[str, int] = {}
        self.layers: dict[str, int] = {}
        self.dims: list[dict] = []
        self.dimension_evidence: list[dict] = []
        self.skipped: dict[str, int] = {}

    def add(self, item: dict, layer: str):
        item["id"] = len(self.items)
        item["ly"] = layer
        self.items.append(item)
        self.layers[layer] = self.layers.get(layer, 0) + 1

    def visit(self, e, depth=0, parent_layer: str | None = None, parent_lt: str = "", force_style: str | None = None):
        kind = e.dxftype()
        layer = e.dxf.get("layer", "0")
        if parent_layer and layer == "0":
            layer = parent_layer
        if depth == 0:
            self.counts[kind] = self.counts.get(kind, 0) + 1
        style = force_style or _style(e, self.doc, layer, parent_lt)
        try:
            if kind == "LINE":
                s, t = e.dxf.start, e.dxf.end
                self.add({"t": "L", "p": [_r(s.x), _r(s.y), _r(t.x), _r(t.y)], "s": style}, layer)
            elif kind == "LWPOLYLINE":
                pts, closed = _lwpolyline_points(e)
                if len(pts) >= 2:
                    self.add({"t": "P", "pts": pts, "closed": closed, "s": style}, layer)
            elif kind == "POLYLINE":
                pts = [[_r(v.dxf.location.x), _r(v.dxf.location.y)] for v in e.vertices]
                if len(pts) >= 2:
                    self.add({"t": "P", "pts": pts, "closed": bool(e.is_closed), "s": style}, layer)
            elif kind == "CIRCLE":
                c = e.dxf.center
                self.add({"t": "C", "c": [_r(c.x), _r(c.y)], "r": _r(e.dxf.radius), "s": style}, layer)
            elif kind == "ARC":
                c = e.dxf.center
                self.add({"t": "A", "c": [_r(c.x), _r(c.y)], "r": _r(e.dxf.radius),
                          "a": [_r(e.dxf.start_angle), _r(e.dxf.end_angle)], "s": style}, layer)
            elif kind in ("ELLIPSE", "SPLINE"):
                pts = [[_r(p.x), _r(p.y)] for p in e.flattening(0.5)]
                if len(pts) >= 2:
                    self.add({"t": "P", "pts": pts, "closed": False, "s": style}, layer)
            elif kind in ("TEXT", "ATTRIB", "MTEXT"):
                # ha: 0 left / 1 centre / 2 right;  va: 0 baseline / 1 bottom / 2 middle / 3 top
                if kind == "MTEXT":
                    txt = e.plain_text()
                    ins = e.dxf.insert
                    h = e.dxf.get("char_height", 2.5)
                    rot = e.dxf.get("rotation", 0.0)
                    ap = int(e.dxf.get("attachment_point", 1) or 1)
                    ha, va = (ap - 1) % 3, {0: 3, 1: 2, 2: 1}[min(2, (ap - 1) // 3)]
                else:
                    txt = e.dxf.text
                    ins = e.dxf.insert
                    halign, valign = int(e.dxf.get("halign", 0)), int(e.dxf.get("valign", 0))
                    if halign or valign:
                        ins = e.dxf.get("align_point", ins) or ins
                    h = e.dxf.get("height", 2.5)
                    rot = e.dxf.get("rotation", 0.0)
                    ha = {0: 0, 1: 1, 2: 2, 4: 1}.get(halign, 0)
                    va = 2 if halign == 4 else valign
                txt = _clean_text(txt or "")
                if txt:
                    tstyle = "f" if style == "f" else ("d" if style == "d" else "x")
                    self.add({"t": "T", "p": [_r(ins.x), _r(ins.y)], "h": _r(h), "rot": _r(rot),
                              "txt": txt, "ha": ha, "va": va, "s": tstyle}, layer)
            elif kind == "SOLID" or kind == "TRACE":
                pts = [[_r(v.x), _r(v.y)] for v in e.vertices()]
                if len(pts) >= 3:
                    self.add({"t": "S", "pts": pts, "s": style}, layer)
            elif kind == "DIMENSION":
                self._dimension(e, layer)
            elif kind == "LEADER":
                points = [[_r(v[0]), _r(v[1])] for v in e.vertices]
                if len(points) >= 2:
                    self.add({"t": "P", "pts": points, "closed": False, "s": "d",
                              "line_role": "leader"}, layer)
            elif kind == "POINT":
                p = e.dxf.location
                self.add({"t": "POINT", "p": [_r(p.x), _r(p.y)], "s": "d", "line_role": "construction_point"}, layer)
            elif kind == "INSERT" and depth < 4:
                lt = _linetype(e, self.doc, parent_lt)
                for ve in e.virtual_entities():
                    self.visit(ve, depth + 1, parent_layer=layer, parent_lt=lt,
                               force_style="f" if FRAME_RE.search(layer) else None)
                for att in e.attribs:
                    self.visit(att, depth + 1, parent_layer=layer)
            else:
                self.skipped[kind] = self.skipped.get(kind, 0) + 1
        except (AttributeError, ValueError, ZeroDivisionError):
            self.skipped[kind] = self.skipped.get(kind, 0) + 1

    def _dimension(self, e, layer):
        measured = None
        try:
            m = e.get_measurement()
            if isinstance(m, (int, float)):
                measured = float(m)
        except Exception:
            measured = None
        dimlfac = 1.0
        try:
            dimlfac = float(e.override().get("dimlfac", 1.0) or 1.0)
        except Exception:
            pass
        dim_type = int(e.dxf.dimtype) & 15
        if dim_type in (2, 5):
            dimlfac = 1.0  # Angular measurements are not scaled by DIMLFAC.
        original_text = e.dxf.get("text", "") or ""
        text = original_text.strip()
        text_suppressed = bool(original_text and not text)
        shown = None
        if measured is not None and not text_suppressed:
            if text in ("", "<>"):
                shown = measured * dimlfac
            else:
                cleaned = _clean_text(text.replace("<>", f"{measured * dimlfac:.3f}"))
                m2 = _NUM_RE.search(cleaned.replace(",", ""))
                if m2:
                    shown = float(m2.group())
            if measured > 1e-9 and shown:
                self.dims.append({"measured": _r(measured), "shown": _r(shown), "text": _clean_text(text) or None})
        start = len(self.items)
        block = None
        try:
            block = e.get_geometry_block()
        except Exception:
            block = None
        if block is not None:
            for ve in block:
                self.visit(ve, depth=1, parent_layer=layer, force_style="d")
        endpoints = None
        direction = None
        center = None
        if dim_type in (0, 1) and e.dxf.hasattr("defpoint2") and e.dxf.hasattr("defpoint3"):
            endpoints = [[_r(p.x), _r(p.y)] for p in (e.dxf.defpoint2, e.dxf.defpoint3)]
            if dim_type == 0:
                angle = math.radians(float(e.dxf.get("angle", 0)))
                direction = [math.cos(angle), math.sin(angle)]
        if dim_type in (3, 4) and e.dxf.hasattr("defpoint") and e.dxf.hasattr("defpoint4"):
            start_point, circle_point = e.dxf.defpoint, e.dxf.defpoint4
            endpoints = [[_r(p.x), _r(p.y)] for p in (start_point, circle_point)]
            center = ([_r((start_point.x + circle_point.x) / 2), _r((start_point.y + circle_point.y) / 2)]
                      if dim_type == 3 else endpoints[0])
        position = e.dxf.get("text_midpoint", None)
        label = next((item["txt"] for item in self.items[start:] if item["t"] == "T"), None)
        self.dimension_evidence.append({
            "layer": layer, "kind": {0: "linear", 1: "linear", 2: "angle", 3: "diameter",
                                      4: "radius", 5: "angle", 6: "ordinate"}.get(dim_type, "unknown"),
            "raw_text": _clean_text(text), "rendered_text": label,
            "text_suppressed": text_suppressed,
            "printed_value": _r(shown) if shown is not None else None,
            "measured": _r(measured) if measured is not None else None, "endpoints": endpoints,
            "measurement_factor": dimlfac if math.isfinite(dimlfac) else None,
            "measurement_direction": direction, "radial_center": center,
            "position": [_r(position.x), _r(position.y)] if position is not None else None,
            "entity_ids": list(range(start, len(self.items))),
        })


def _bbox(items):
    xs, ys = [], []
    for it in items:
        t = it["t"]
        if t == "L":
            xs += [it["p"][0], it["p"][2]]
            ys += [it["p"][1], it["p"][3]]
        elif t in ("P", "S"):
            xs += [p[0] for p in it["pts"]]
            ys += [p[1] for p in it["pts"]]
        elif t in ("C", "A"):
            xs += [it["c"][0] - it["r"], it["c"][0] + it["r"]]
            ys += [it["c"][1] - it["r"], it["c"][1] + it["r"]]
        elif t == "T":
            xs.append(it["p"][0])
            ys.append(it["p"][1])
    if not xs:
        return [0.0, 0.0, 100.0, 100.0]
    return [_r(min(xs)), _r(min(ys)), _r(max(xs)), _r(max(ys))]


def _title_info(items, path: Path) -> dict:
    texts = [it for it in items if it["t"] == "T"]
    info = {"name": "", "number": "", "scale": "", "material": "", "english": "", "tag": ""}
    for it in texts:
        txt = it["txt"]
        m = re.search(r"(?:设备编号|位号|分段号|管段号|船舶编号|TAG)\s*[:：]?\s*([A-Za-z0-9\-_]+)", txt, re.I)
        if m and not info["tag"]:
            info["tag"] = m.group(1)
        m = re.search(r"比例\s*[:：]?\s*(\d+\s*[:：]\s*\d+)", txt) or re.fullmatch(r"\s*(1\s*[:：]\s*\d+)\s*", txt)
        if m and not info["scale"]:
            info["scale"] = m.group(1).replace("：", ":").replace(" ", "")
        m = re.search(r"图号\s*[:：]?\s*([A-Za-z0-9\-_.]+)", txt) or re.fullmatch(r"\s*([A-Z]{2,}[A-Z0-9]*[-_][A-Z0-9\-_.]+)\s*", txt)
        if m and not info["number"]:
            info["number"] = m.group(1)
        m = re.search(r"材料\s*[:：]\s*(\S+)", txt)
        if m and not info["material"]:
            info["material"] = m.group(1)
    frame_texts = [it for it in texts if it["s"] == "f"]
    pool = frame_texts or texts
    skip = re.compile(r"比例|图号|材料|设计|审核|校对|日期|公司|有限|单位|重量|数量|张|第|编号|位号|SCALE|DRAWN|CHECK|DATE|TAG", re.I)
    candidates = [it for it in pool if not skip.search(it["txt"]) and re.search(r"[\u4e00-\u9fff]", it["txt"])]
    if candidates:
        info["name"] = max(candidates, key=lambda it: it["h"])["txt"]
    eng = [it for it in pool if re.fullmatch(r"[A-Z][A-Z0-9 \-()/.]{3,}", it["txt"]) and not skip.search(it["txt"])
           and it["txt"] != info["number"] and re.search(r"[A-Z]{3,}\s+[A-Z]{3,}", it["txt"])]
    if eng:
        info["english"] = max(eng, key=lambda it: it["h"])["txt"]
    if not info["name"]:
        info["name"] = path.stem
    return info


def read_drawing(path: Path, oda_path: str = "") -> dict:
    doc, fmt = load_document(path, oda_path)
    msp = doc.modelspace()
    col = _Collector(doc)
    for e in msp:
        col.visit(e)
    items = col.items
    if not items:
        raise DrawingError("图纸模型空间中没有可识别的图元")
    geom_items = [it for it in items if it["s"] in ("v", "h", "c", "d", "f")] or items
    declared_units = int(doc.header.get("$INSUNITS", 0) or 0)
    units_code = declared_units or 4
    units = UNIT_NAMES.get(units_code, "mm")
    return {
        "file": path.name,
        "format": fmt,
        "dxf_version": doc.dxfversion,
        "units": units,
        "unit_to_mm": UNIT_TO_MM.get(units, 1.0),
        "entities": items,
        "bbox": _bbox(geom_items),
        "layers": sorted(({"name": k, "count": v} for k, v in col.layers.items()), key=lambda d: -d["count"]),
        "counts": dict(sorted(col.counts.items(), key=lambda kv: -kv[1])),
        "dims": col.dims,
        "dimension_evidence": col.dimension_evidence,
        "dimension_metadata_revision": 2,
        "declared_units": UNIT_NAMES.get(declared_units) if declared_units else None,
        "unsupported_entities": col.skipped,
        "title": _title_info(items, path),
    }
