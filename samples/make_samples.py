"""Generate the demo three-view drawings (DXF) shipped in this folder.

    python samples/make_samples.py

Each drawing is modelled at 1:1 (mm) in model space inside a paper frame drawn at the
sheet scale, with outline / hidden / centre-line / dimension / text layers like a real
shop drawing. Categories: equipment & outfitting (设备), piping (管道), hull (船体).
"""
from __future__ import annotations

import math
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment

HERE = Path(__file__).resolve().parent
COMPANY = "示例设计单位"
A3, A2, A1 = (420, 297), (594, 420), (841, 594)
MC = TextEntityAlignment.MIDDLE_CENTER


class Sheet:
    def __init__(self, scale: int = 10, paper=A3):
        self.S = scale
        self.paper = paper
        self.doc = ezdxf.new("R2013", setup=True)
        self.doc.header["$INSUNITS"] = 4
        self.doc.header["$LTSCALE"] = 0.6 * scale
        self.doc.styles.add("CN", font="simhei.ttf")
        for name, color, lt in [("轮廓", 7, "CONTINUOUS"), ("虚线", 2, "HIDDEN"), ("中心线", 1, "CENTER"),
                                ("标注", 3, "CONTINUOUS"), ("文字", 7, "CONTINUOUS"), ("图框", 8, "CONTINUOUS"),
                                ("引出线标注", 4, "CONTINUOUS")]:
            self.doc.layers.add(name, color=color, linetype=lt)
        self.msp = self.doc.modelspace()

    # -- primitives --------------------------------------------------------
    def rect(self, x0, y0, x1, y1, hidden=False):
        self.msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True,
                                dxfattribs={"layer": "虚线" if hidden else "轮廓"})

    def poly(self, pts, hidden=False):
        self.msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "虚线" if hidden else "轮廓"})

    def circle(self, cx, cy, r, hidden=False):
        self.msp.add_circle((cx, cy), r, dxfattribs={"layer": "虚线" if hidden else "轮廓"})

    def arc(self, cx, cy, r, a0, a1, hidden=False):
        self.msp.add_arc((cx, cy), r, a0, a1, dxfattribs={"layer": "虚线" if hidden else "轮廓"})

    def cline(self, x0, y0, x1, y1):
        self.msp.add_line((x0, y0), (x1, y1), dxfattribs={"layer": "中心线"})

    def cross(self, cx, cy, r):
        e = r + 25
        self.cline(cx - e, cy, cx + e, cy)
        self.cline(cx, cy - e, cx, cy + e)

    def text(self, s, x, y, h=None, layer="文字", align=TextEntityAlignment.MIDDLE_CENTER, rot=0.0):
        t = self.msp.add_text(s, height=h or 3.5 * self.S, rotation=rot, dxfattribs={"layer": layer, "style": "CN"})
        t.set_placement((x, y), align=align)

    def leader(self, s, tx, ty, px, py, h):
        """Part name with a leader line ending in a dot inside the part (like a GA drawing callout)."""
        self.text(s, tx, ty, h=h)
        w = sum(0.6 if ord(ch) < 128 else 1.0 for ch in s) * h
        dx, dy = px - tx, py - ty
        if abs(dx) * h > abs(dy) * w * 0.5:
            sx, sy = tx + math.copysign(w / 2 + 0.4 * h, dx), ty
        else:
            sx, sy = tx, ty + math.copysign(0.9 * h, dy)
        self.msp.add_line((sx, sy), (px, py), dxfattribs={"layer": "引出线标注"})
        self.msp.add_circle((px, py), 0.22 * h, dxfattribs={"layer": "引出线标注"})

    def dim_h(self, x0, x1, y, base_y):
        d = self.msp.add_linear_dim(base=(x0, base_y), p1=(x0, y), p2=(x1, y), angle=0, dimstyle="EZDXF",
                                    override=self._dimov(), dxfattribs={"layer": "标注"})
        d.render()

    def dim_v(self, y0, y1, x, base_x):
        d = self.msp.add_linear_dim(base=(base_x, y0), p1=(x, y0), p2=(x, y1), angle=90, dimstyle="EZDXF",
                                    override=self._dimov(), dxfattribs={"layer": "标注"})
        d.render()

    def _dimov(self):
        S = self.S
        return {"dimtxt": 3.0 * S, "dimasz": 2.5 * S, "dimexe": 1.5 * S, "dimexo": 1.0 * S, "dimgap": 1.0 * S,
                "dimclrd": 3, "dimclre": 3, "dimdec": 0, "dimlfac": 1.0, "dimpost": "<>"}

    def label(self, s, x, y):
        self.text(s, x, y, h=4.5 * self.S)

    def table(self, x0, y_top, title, rows, col_w=(34, 40), row_h=7.5):
        """A small table drawn on the frame layer (not read as geometry)."""
        S = self.S
        f = {"layer": "图框"}
        w = sum(col_w) * S
        y = y_top
        self.msp.add_lwpolyline([(x0, y), (x0 + w, y), (x0 + w, y - row_h * S), (x0, y - row_h * S)], close=True, dxfattribs=f)
        self.text(title, x0 + w / 2, y - row_h * S / 2, h=3.4 * S, layer="图框")
        y -= row_h * S
        for k, v in rows:
            self.msp.add_lwpolyline([(x0, y), (x0 + w, y), (x0 + w, y - row_h * S), (x0, y - row_h * S)], close=True, dxfattribs=f)
            self.msp.add_line((x0 + col_w[0] * S, y), (x0 + col_w[0] * S, y - row_h * S), dxfattribs=f)
            self.text(k, x0 + col_w[0] * S / 2, y - row_h * S / 2, h=2.8 * S, layer="图框")
            self.text(v, x0 + col_w[0] * S + col_w[1] * S / 2, y - row_h * S / 2, h=2.8 * S, layer="图框")
            y -= row_h * S

    # -- frame & title block ------------------------------------------------
    def frame(self, name, english, number, tag, material, weight, tag_label="设备编号"):
        S = self.S
        W, H = self.paper[0] * S, self.paper[1] * S
        self.msp.add_lwpolyline([(0, 0), (W, 0), (W, H), (0, H)], close=True, dxfattribs={"layer": "图框"})
        self.msp.add_lwpolyline([(25 * S, 5 * S), (W - 5 * S, 5 * S), (W - 5 * S, H - 5 * S), (25 * S, H - 5 * S)],
                                close=True, dxfattribs={"layer": "图框"})
        # title block 180 x 48 at bottom right
        x0, y0 = W - 5 * S - 180 * S, 5 * S
        x1, y1 = W - 5 * S, 5 * S + 48 * S
        f = {"layer": "图框"}
        self.msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True, dxfattribs=f)
        for yy in (16, 32):
            self.msp.add_line((x0, y0 + yy * S), (x1, y0 + yy * S), dxfattribs=f)
        for xx in (25, 75, 100, 135):
            self.msp.add_line((x0 + xx * S, y0), (x0 + xx * S, y0 + 32 * S), dxfattribs=f)
        T = TextEntityAlignment.MIDDLE_CENTER
        L = TextEntityAlignment.MIDDLE_LEFT

        def cell(s, cx, cy, h=3.2):
            self.text(s, x0 + cx * S, y0 + cy * S, h=h * S, layer="图框", align=T)

        self.text(name, x0 + 60 * S, y0 + 42 * S, h=6.5 * S, layer="图框", align=T)
        self.text(english, x0 + 140 * S, y0 + 44.5 * S, h=3.0 * S, layer="图框", align=T)
        self.text(f"{tag_label} {tag}", x0 + 140 * S, y0 + 38.5 * S, h=3.0 * S, layer="图框", align=T)
        cell("图号", 12.5, 24)
        cell(number, 50, 24, 3.4)
        cell("比例", 87.5, 24)
        cell(f"1:{S}", 117.5, 24, 3.4)
        cell("材料", 12.5, 8)
        cell(material, 50, 8, 3.4)
        cell("重量", 87.5, 8)
        cell(weight, 117.5, 8, 3.4)
        self.text("设计 / 审核", x0 + 157.5 * S, y0 + 24 * S, h=3.0 * S, layer="图框", align=T)
        self.text(COMPANY, x0 + 157.5 * S, y0 + 8 * S, h=2.4 * S, layer="图框", align=T)
        self.text("注：未注明尺寸单位均为 mm。示例图纸，仅用于演示。", 30 * S, 10 * S, h=3.0 * S,
                  layer="文字", align=L)

    def save(self, name):
        self.doc.saveas(HERE / name)
        print("written", HERE / name)


# ============================================================== 1. double bollard
def bollard():
    sh = Sheet(10)
    FX, FZ = 1250, 1700   # front view origin (x=0, z=0)
    TX, TY = 1250, 900    # top view origin (x=0, y=0)
    SX, SZ = 2650, 1700   # side (left) view origin (y=0, z=0); first-angle: sheet_x = SX - y
    # front view
    sh.rect(FX - 500, FZ, FX + 500, FZ + 30)
    for cx in (-250, 250):
        sh.rect(FX + cx - 136.5, FZ + 30, FX + cx + 136.5, FZ + 480)
        sh.rect(FX + cx - 170, FZ + 480, FX + cx + 170, FZ + 505)
        sh.cline(FX + cx, FZ - 40, FX + cx, FZ + 545)
    for cx in (-440, 440):
        sh.rect(FX + cx - 13, FZ, FX + cx + 13, FZ + 30, hidden=True)
        sh.cline(FX + cx, FZ - 30, FX + cx, FZ + 60)
    sh.dim_h(FX - 500, FX + 500, FZ, FZ - 130)
    sh.dim_h(FX - 250, FX + 250, FZ + 505, FZ + 610)
    sh.dim_v(FZ, FZ + 505, FX + 500, FX + 640)
    sh.dim_v(FZ, FZ + 30, FX - 500, FX - 600)
    sh.dim_v(FZ + 480, FZ + 505, FX - 420, FX - 600)
    sh.label("主视图", FX, FZ + 760)
    # top view
    sh.rect(TX - 500, TY - 200, TX + 500, TY + 200)
    for cx in (-250, 250):
        sh.circle(TX + cx, TY, 170)
        sh.circle(TX + cx, TY, 136.5, hidden=True)
        sh.cross(TX + cx, TY, 170)
    for cx in (-440, 440):
        for cy in (-150, 150):
            sh.circle(TX + cx, TY + cy, 13)
            sh.cross(TX + cx, TY + cy, 13)
    sh.dim_h(TX - 440, TX + 440, TY - 150, TY - 300)
    sh.dim_v(TY - 200, TY + 200, TX + 500, TX + 620)
    sh.dim_v(TY - 150, TY + 150, TX - 440, TX - 600)
    sh.text("4-Ø26 通孔", TX - 330, TY + 260, h=32)
    sh.text("立柱 Ø273   帽板 Ø340×25", TX + 250, TY + 260, h=32)
    sh.label("俯视图", TX, TY - 430)
    # left view (sheet_x = SX - y)
    sh.rect(SX - 200, SZ, SX + 200, SZ + 30)
    sh.rect(SX - 136.5, SZ + 30, SX + 136.5, SZ + 480)
    sh.rect(SX - 170, SZ + 480, SX + 170, SZ + 505)
    for cy in (-150, 150):
        sh.rect(SX - cy - 13, SZ, SX - cy + 13, SZ + 30, hidden=True)
    sh.cline(SX, SZ - 40, SX, SZ + 545)
    sh.dim_h(SX - 200, SX + 200, SZ, SZ - 130)
    sh.dim_h(SX - 136.5, SX + 136.5, SZ + 300, SZ + 300)
    sh.label("左视图", SX, SZ + 760)
    sh.frame("双柱系缆桩", "DOUBLE BOLLARD", "DEMO-001", "BOLLARD-01", "Q235B", "约 245 kg")
    sh.save("双柱系缆桩.dxf")


# ============================================================== 2. pump foundation
def pump_seat():
    sh = Sheet(10)
    FX, FZ = 1250, 1650
    TX, TY = 1250, 780
    SX, SZ = 2700, 1650
    # front view (X-Z)
    sh.rect(FX - 350, FZ + 380, FX + 350, FZ + 400)
    sh.rect(FX - 350, FZ, FX + 350, FZ + 380)
    sh.rect(FX - 350, FZ, FX - 338, FZ + 380, hidden=True)
    sh.rect(FX + 338, FZ, FX + 350, FZ + 380, hidden=True)
    for bx in (-200, 200):
        sh.rect(FX + bx - 5, FZ, FX + bx + 5, FZ + 300)
    for cx in (-300, 300):
        sh.rect(FX + cx - 11, FZ + 380, FX + cx + 11, FZ + 400, hidden=True)
        sh.cline(FX + cx, FZ + 340, FX + cx, FZ + 440)
    sh.cline(FX, FZ - 40, FX, FZ + 440)
    sh.dim_h(FX - 350, FX + 350, FZ, FZ - 130)
    sh.dim_h(FX - 300, FX + 300, FZ + 400, FZ + 500)
    sh.dim_v(FZ, FZ + 400, FX + 350, FX + 480)
    sh.dim_v(FZ, FZ + 300, FX - 350, FX - 480)
    sh.label("主视图", FX, FZ + 660)
    # top view (X-Y)
    sh.rect(TX - 350, TY - 250, TX + 350, TY + 250)
    for y0, y1 in ((188, 200), (-200, -188)):
        sh.rect(TX - 350, TY + y0, TX + 350, TY + y1, hidden=True)
    sh.rect(TX - 350, TY - 188, TX - 338, TY + 188, hidden=True)
    sh.rect(TX + 338, TY - 188, TX + 350, TY + 188, hidden=True)
    for bx in (-200, 200):
        for y0, y1 in ((200, 320), (-320, -200)):
            sh.rect(TX + bx - 5, TY + y0, TX + bx + 5, TY + y1)
    for cx in (-300, 300):
        for cy in (-150, 150):
            sh.circle(TX + cx, TY + cy, 11)
            sh.cross(TX + cx, TY + cy, 11)
    sh.dim_h(TX - 350, TX + 350, TY - 250, TY - 420)
    sh.dim_v(TY - 250, TY + 250, TX + 350, TX + 480)
    sh.dim_v(TY - 320, TY + 320, TX - 350, TX - 500)
    sh.text("4-Ø22", TX - 300, TY + 50, h=30)
    sh.label("俯视图", TX, TY - 560)
    # left view (Y-Z), sheet_x = SX - y
    sh.rect(SX - 250, SZ + 380, SX + 250, SZ + 400)
    sh.rect(SX - 188, SZ, SX + 188, SZ + 380)
    sh.rect(SX - 200, SZ, SX - 188, SZ + 380)
    sh.rect(SX + 188, SZ, SX + 200, SZ + 380)
    for sign in (1, -1):   # brackets: y from 200 to 320 (toe 40 high), apex at web
        pts = [(200, 0), (320, 0), (320, 40), (200, 300)]
        sh.poly([(SX - sign * y, SZ + z) for y, z in pts])
    for cy in (-150, 150):
        sh.rect(SX - cy - 11, SZ + 380, SX - cy + 11, SZ + 400, hidden=True)
    sh.dim_h(SX - 320, SX + 320, SZ, SZ - 130)
    sh.dim_h(SX - 250, SX + 250, SZ + 400, SZ + 500)
    sh.label("左视图", SX, SZ + 660)
    sh.text("面板 20   腹板 12   肘板 10", SX, SZ - 300, h=32)
    sh.frame("泵基座", "PUMP FOUNDATION", "DEMO-002", "PUMP-SEAT-01", "AH36", "约 118 kg")
    sh.save("泵基座.dxf")


# ============================================================== 3. roller fairlead
def fairlead():
    sh = Sheet(10)
    FX, FZ = 1250, 1700
    TX, TY = 1250, 900
    SX, SZ = 2650, 1700
    # front view (X-Z)
    sh.rect(FX - 300, FZ, FX + 300, FZ + 25)
    for px in (-200, 200):
        sh.rect(FX + px - 12.5, FZ + 25, FX + px + 12.5, FZ + 305)
    sh.rect(FX - 180, FZ + 80, FX + 180, FZ + 280)
    sh.rect(FX - 250, FZ + 150, FX + 250, FZ + 210, hidden=True)
    for cx in (-260, 260):
        sh.rect(FX + cx - 11, FZ, FX + cx + 11, FZ + 25, hidden=True)
    sh.cline(FX - 300, FZ + 180, FX + 300, FZ + 180)
    sh.dim_h(FX - 300, FX + 300, FZ, FZ - 130)
    sh.dim_h(FX - 250, FX + 250, FZ + 305, FZ + 420)
    sh.dim_v(FZ, FZ + 305, FX + 300, FX + 430)
    sh.dim_v(FZ + 80, FZ + 280, FX - 300, FX - 430)
    sh.label("主视图", FX, FZ + 600)
    # top view (X-Y)
    sh.rect(TX - 300, TY - 150, TX + 300, TY + 150)
    for px in (-200, 200):
        sh.rect(TX + px - 12.5, TY - 150, TX + px + 12.5, TY + 150)
    sh.rect(TX - 180, TY - 100, TX + 180, TY + 100)
    sh.rect(TX - 250, TY - 30, TX + 250, TY + 30, hidden=True)
    for cx in (-260, 260):
        for cy in (-110, 110):
            sh.circle(TX + cx, TY + cy, 11)
            sh.cross(TX + cx, TY + cy, 11)
    sh.dim_h(TX - 180, TX + 180, TY - 100, TY - 260)
    sh.dim_v(TY - 150, TY + 150, TX + 300, TX + 430)
    sh.text("4-Ø22", TX - 260, TY + 200, h=30)
    sh.label("俯视图", TX, TY - 380)
    # left view (Y-Z), sheet_x = SX - y
    sh.rect(SX - 150, SZ, SX + 150, SZ + 25)
    sh.rect(SX - 150, SZ + 25, SX + 150, SZ + 305)
    sh.circle(SX, SZ + 180, 100, hidden=True)
    sh.circle(SX, SZ + 180, 30)
    sh.cross(SX, SZ + 180, 100)
    for cy in (-110, 110):
        sh.rect(SX - cy - 11, SZ, SX - cy + 11, SZ + 25, hidden=True)
    sh.dim_h(SX - 150, SX + 150, SZ, SZ - 130)
    sh.dim_v(SZ, SZ + 180, SX + 150, SX + 280)
    sh.text("滚轮 Ø200   轴 Ø60", SX, SZ + 420, h=32)
    sh.label("左视图", SX, SZ + 600)
    sh.frame("单滚轮导缆器", "ROLLER FAIRLEAD", "DEMO-003", "FAIRLEAD-01", "ZG270-500", "约 96 kg")
    sh.save("单滚轮导缆器.dxf")


# ============================================================== projection helper
class Views:
    """Draw 3D parts into a first-angle three-view layout so the views always agree.

    front (X right, Z up) at F, top (X right, Y up) at T below it, left view (Y, Z) at S to the
    right of the front view, drawn mirrored (sheet x = S.x - y) as in first-angle projection.
    ``hid`` lists the views ("f", "t", "s") where a part is drawn dashed (hidden).
    """

    def __init__(self, sh: Sheet, F, T, S):
        self.sh, self.F, self.T, self.S = sh, F, T, S

    # view -> sheet
    def f(self, x, z):
        return self.F[0] + x, self.F[1] + z

    def t(self, x, y):
        return self.T[0] + x, self.T[1] + y

    def s(self, y, z):
        return self.S[0] - y, self.S[1] + z

    def _rect(self, v, a0, a1, b0, b1, hidden):
        to = getattr(self, v)
        (x0, y0), (x1, y1) = to(a0, b0), to(a1, b1)
        self.sh.rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), hidden=hidden)

    def _cl(self, v, a0, b0, a1, b1):
        to = getattr(self, v)
        self.sh.cline(*to(a0, b0), *to(a1, b1))

    def _circle(self, v, a, b, r, hidden, cross=True):
        x, y = getattr(self, v)(a, b)
        self.sh.circle(x, y, r, hidden=hidden)
        if cross:
            e = r * 0.25 + 1.2 * self.sh.S
            self.sh.cline(x - r - e, y, x + r + e, y)
            self.sh.cline(x, y - r - e, x, y + r + e)

    # parts
    def box(self, x0, x1, y0, y1, z0, z1, hid=""):
        self._rect("f", x0, x1, z0, z1, "f" in hid)
        self._rect("t", x0, x1, y0, y1, "t" in hid)
        self._rect("s", y0, y1, z0, z1, "s" in hid)

    def cyl(self, axis, c, d, a0, a1, hid="", cl=True):
        """Cylinder of diameter d along axis, centre line through c, from a0 to a1 along the axis."""
        r = d / 2
        x, y, z = c
        e = 1.5 * self.sh.S
        if axis == "Z":
            self._circle("t", x, y, r, "t" in hid, cl)
            self._rect("f", x - r, x + r, a0, a1, "f" in hid)
            self._rect("s", y - r, y + r, a0, a1, "s" in hid)
            if cl:
                self._cl("f", x, a0 - e, x, a1 + e)
                self._cl("s", y, a0 - e, y, a1 + e)
        elif axis == "X":
            self._circle("s", y, z, r, "s" in hid, cl)
            self._rect("f", a0, a1, z - r, z + r, "f" in hid)
            self._rect("t", a0, a1, y - r, y + r, "t" in hid)
            if cl:
                self._cl("f", a0 - e, z, a1 + e, z)
                self._cl("t", a0 - e, y, a1 + e, y)
        else:
            self._circle("f", x, z, r, "f" in hid, cl)
            self._rect("t", x - r, x + r, a0, a1, "t" in hid)
            self._rect("s", a0, a1, z - r, z + r, "s" in hid)
            if cl:
                self._cl("t", x, a0 - e, x, a1 + e)
                self._cl("s", a0 - e, z, a1 + e, z)

    def ext_z(self, pts, z0, z1, hid=""):
        """Plan polygon (x, y) extruded from z0 to z1."""
        self.sh.poly([self.t(x, y) for x, y in pts], hidden="t" in hid)
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        self._rect("f", min(xs), max(xs), z0, z1, "f" in hid)
        self._rect("s", min(ys), max(ys), z0, z1, "s" in hid)

    def ext_y(self, pts, y0, y1, hid=""):
        """Front-view polygon (x, z) extruded across y0..y1."""
        self.sh.poly([self.f(x, z) for x, z in pts], hidden="f" in hid)
        xs, zs = [q[0] for q in pts], [q[1] for q in pts]
        self._rect("t", min(xs), max(xs), y0, y1, "t" in hid)
        self._rect("s", y0, y1, min(zs), max(zs), "s" in hid)

    def bend(self, axis, c, radius, d, a0, sweep, hid=""):
        """Pipe bend: centre c, bend radius, tube diameter d, sweeping a0 -> a0 + sweep (degrees)."""
        r = d / 2
        x, y, z = c

        def sector(cu, cv):
            angs = [a0, a0 + sweep] + [k * 90.0 for k in range(math.ceil(a0 / 90), math.floor((a0 + sweep) / 90) + 1)]
            us, vs = [], []
            for a in angs:
                for rr in (radius - r, radius + r):
                    us.append(cu + rr * math.cos(math.radians(a)))
                    vs.append(cv + rr * math.sin(math.radians(a)))
            return min(us), max(us), min(vs), max(vs)

        def arcs(v, cu, cv, mirror=False):
            px, py = getattr(self, v)(cu, cv)
            b0, b1 = (180 - (a0 + sweep), 180 - a0) if mirror else (a0, a0 + sweep)
            for rr in (radius - r, radius + r):
                self.sh.arc(px, py, rr, b0, b1, hidden=v[0] in hid)
            self.sh.msp.add_arc((px, py), radius, b0, b1, dxfattribs={"layer": "中心线"})

        if axis == "Z":
            u0, u1, v0, v1 = sector(x, y)
            arcs("t", x, y)
            self._rect("f", u0, u1, z - r, z + r, "f" in hid)
            self._rect("s", v0, v1, z - r, z + r, "s" in hid)
        elif axis == "Y":
            u0, u1, v0, v1 = sector(x, z)
            arcs("f", x, z)
            self._rect("t", u0, u1, y - r, y + r, "t" in hid)
            self._rect("s", y - r, y + r, v0, v1, "s" in hid)
        else:
            u0, u1, v0, v1 = sector(y, z)
            arcs("s", y, z, mirror=True)
            self._rect("t", x - r, x + r, u0, u1, "t" in hid)
            self._rect("f", x - r, x + r, v0, v1, "f" in hid)

    # annotation
    def name(self, v, s, u, w, h, rot=0.0):
        x, y = getattr(self, v)(u, w)
        self.sh.text(s, x, y, h=h, rot=rot)

    def callout(self, v, s, tu, tw, pu, pw, h):
        to = getattr(self, v)
        self.sh.leader(s, *to(tu, tw), *to(pu, pw), h)


# ============================================================== 4. pump discharge spool (piping)
def pump_spool():
    sh = Sheet(20)
    V = Views(sh, F=(1300, 3300), T=(1300, 1300), S=(5750, 3300))
    D, R = 219, 300           # DN200 pipe, long-radius bend
    r = D / 2
    Z = 1200                  # height of the horizontal run
    V.cyl("Z", (0, 0, 0), 340, 0, 24)                       # pump-side flange
    V.cyl("Z", (0, 0, 0), D, 24, 900)                        # riser
    V.bend("Y", (R, 0, 900), R, D, 90, 90)                   # bend up -> +X (front-view arcs)
    V.cyl("X", (0, 0, Z), D, R, 1100)                        # horizontal run
    V.cyl("X", (0, 0, Z), 340, 1100, 1124)                   # valve flanges + body
    V.cyl("X", (0, 0, Z), 290, 1124, 1376)
    V.cyl("X", (0, 0, Z), 340, 1376, 1400)
    V.cyl("Z", (1250, 0, 0), 160, Z + 100, 1750)             # bonnet, handwheel, stem
    V.cyl("Z", (1250, 0, 0), 420, 1750, 1782)
    V.cyl("Z", (1250, 0, 0), 44, 1782, 1900)
    V.cyl("X", (0, 0, Z), D, 1400, 2000)
    V.bend("Z", (2000, R, Z), R, D, 270, 90)                 # bend +X -> +Y (plan-view arcs)
    V.cyl("Y", (2000 + R, 0, Z), D, R, 1300)                 # run along +Y
    V.cyl("Y", (2000 + R, 0, Z), 340, 1300, 1324)            # outlet flange
    V.box(1550, 1850, -160, 160, 0, 20)                      # pipe support: base + post
    V.box(1640, 1760, -60, 60, 20, Z - r, hid="t")
    h = 70
    V.callout("f", "泵出口法兰", -420, -260, 0, 12, h)
    V.callout("f", "立管 DN200", -520, 500, 0, 500, h)
    V.callout("f", "闸阀阀体", 1250, 820, 1250, 1150, h)
    V.callout("f", "阀盖", 900, 1640, 1250, 1500, h)
    V.callout("f", "手轮", 1700, 1900, 1400, 1766, h)
    V.callout("f", "阀杆", 1000, 2050, 1250, 1850, h)
    V.callout("f", "管支架底板", 1700, -230, 1700, 10, h)
    V.callout("f", "管支架", 2050, 600, 1700, 600, h)
    V.callout("t", "出口法兰", 2780, 1312, 2300, 1312, h)
    V.callout("t", "水平管 DN200", 700, -420, 700, 0, h)
    V.callout("t", "直管段", 1500, 420, 1480, 0, h)
    V.callout("t", "支管 DN200", 2780, 800, 2300, 800, h)
    # dimensions
    sh.dim_h(*V.f(0, 0)[:1], *V.f(2300, 0)[:1], V.f(0, 0)[1], V.f(0, -330)[1])
    sh.dim_v(V.f(0, 0)[1], V.f(0, Z)[1], V.f(2300, 0)[0] + 300, V.f(2300, 0)[0] + 500)
    sh.dim_v(V.f(0, Z)[1], V.f(0, 1900)[1], V.f(1250, 0)[0] + 220, V.f(2300, 0)[0] + 500)
    sh.dim_v(V.t(0, 0)[1], V.t(0, 1324)[1], V.t(2470, 0)[0], V.t(2470, 0)[0] + 200)
    sh.label("主视图", *V.f(1150, 2350))
    sh.label("俯视图", *V.t(1150, -520))
    sh.label("左视图", *V.s(560, 2350))
    sh.text("DN200 PN16   弯头 R=1.5D   闸阀 Z41H-16", *V.s(560, -480), h=60)
    sh.frame("泵出口管路", "PUMP DISCHARGE PIPING", "DEMO-101", "SW-PIPE-201", "20#钢 GB/T 8163", "约 210 kg",
             tag_label="管段号")
    sh.save("泵出口管路.dxf")


# ============================================================== 5. sea-water manifold (piping)
def manifold():
    sh = Sheet(20)
    V = Views(sh, F=(1250, 3350), T=(1250, 1250), S=(5900, 3350))
    DH, Zh = 324, 800                     # DN300 header
    D, R = 168, 230                       # DN150 branches
    r = D / 2
    V.cyl("X", (0, 0, Zh), 460, -30, 0)                    # inlet flange
    V.cyl("X", (0, 0, Zh), DH, 0, 2600)                    # header
    V.cyl("X", (0, 0, Zh), 460, 2600, 2630)                # blind flange
    for xb in (650, 1300, 1950):
        V.cyl("Z", (xb, 0, 0), D, 900, 1300)               # riser
        V.bend("X", (xb, R, 1300), R, D, 90, 90)           # up -> +Y (side-view arcs)
        V.cyl("Y", (xb, 0, 1300 + R), D, R, 820)           # branch
        V.cyl("Y", (xb, 0, 1300 + R), 285, 820, 842)       # branch flange
    for xs in (330, 2270):                                  # saddle supports
        V.box(xs - 160, xs + 160, -260, 260, 0, 20)
        V.box(xs - 10, xs + 10, -210, 210, 20, Zh - DH / 2, hid="t")
    h = 70
    V.callout("f", "进口法兰", -430, 1250, -15, 900, h)
    V.callout("f", "海水总管 DN300", 1300, 380, 1000, 760, h)
    V.callout("f", "盲板法兰", 3050, 1250, 2615, 900, h)
    V.callout("f", "1#支管立管", 650, 1820, 650, 1100, h)
    V.callout("f", "2#支管立管", 1300, 1820, 1300, 1100, h)
    V.callout("f", "3#支管立管", 1950, 1820, 1950, 1100, h)
    V.callout("f", "支座底板", -230, 160, 250, 10, h)
    V.callout("f", "支座腹板", 2700, 420, 2270, 420, h)
    V.callout("t", "支座底板", 2780, -420, 2400, -240, h)
    V.callout("t", "支座腹板", -300, -420, 330, -150, h)
    for i, xb in enumerate((650, 1300, 1950), 1):
        V.callout("t", f"{i}#支管", xb - 330, 560, xb, 560, h)
        V.callout("t", f"{i}#法兰", xb + 360, 1000, xb, 831, h)
    sh.dim_h(V.f(-30, 0)[0], V.f(2630, 0)[0], V.f(0, 0)[1], V.f(0, -330)[1])
    sh.dim_h(V.f(650, 0)[0], V.f(1300, 0)[0], V.f(0, 1530)[1], V.f(0, 2050)[1])
    sh.dim_v(V.f(0, 0)[1], V.f(0, Zh)[1], V.f(2630, 0)[0], V.f(2630, 0)[0] + 260)
    sh.dim_v(V.t(0, 0)[1], V.t(0, 842)[1], V.t(2630, 0)[0], V.t(2630, 0)[0] + 260)
    sh.label("主视图", *V.f(1300, 2300))
    sh.label("俯视图", *V.t(1300, -620))
    sh.label("左视图", *V.s(300, 2300))
    sh.text("总管 DN300   支管 3×DN150   弯头 R=1.5D", *V.s(300, -480), h=60)
    sh.frame("海水分配总管", "SEA WATER MANIFOLD", "DEMO-102", "SW-MANI-01", "20#钢 GB/T 8163", "约 380 kg",
             tag_label="管段号")
    sh.save("海水分配总管.dxf")


# ============================================================== 6. double-bottom block (hull)
def double_bottom():
    sh = Sheet(50, A2)
    V = Views(sh, F=(1900, 16600), T=(1900, 8100), S=(21300, 16600))
    L, B, Hdb = 9600, 7200, 1800
    t_bot, t_in, t_gir, t_flr, t_lng, h_lng = 18, 18, 16, 14, 12, 250
    floors = (1200, 3600, 6000, 8400)
    girders = (-4800, 0, 4800)
    longis = (-6200, -3200, -1600, 1600, 3200, 6200)
    V.box(0, L, -B, B, 0, t_bot)                                                 # bottom shell
    V.box(0, L, -B, B, Hdb - t_in, Hdb, hid="")                                  # inner bottom
    for yg in girders:
        V.box(0, L, yg - t_gir / 2, yg + t_gir / 2, t_bot, Hdb - t_in, hid="t")
    for xf in floors:
        V.box(xf - t_flr / 2, xf + t_flr / 2, -(B - 200), B - 200, t_bot, Hdb - t_in, hid="t")
    for yl in longis:
        V.box(0, L, yl - t_lng / 2, yl + t_lng / 2, t_bot, t_bot + h_lng, hid="t")
        V.box(0, L, yl - t_lng / 2, yl + t_lng / 2, Hdb - t_in - h_lng, Hdb - t_in, hid="t")
    # lightening holes in the floors and girders, manholes in the inner bottom
    for xf in floors:
        for yh in (-2400, 2400):
            V.cyl("X", (0, yh, 900), 700, xf - t_flr / 2, xf + t_flr / 2, hid="ft", cl=False)
    for xh in (2400, 7200):
        for yg in girders:
            V.cyl("Y", (xh, 0, 900), 600, yg - t_gir / 2, yg + t_gir / 2, hid="ts", cl=False)
    for yh in (-2400, 2400):
        V.cyl("Z", (4800, yh, 0), 600, Hdb - t_in, Hdb, hid="fs")
    h = 170
    # names: transverse section (left view) and longitudinal section (front view)
    V.callout("s", "内底板", -5600, 2350, -5600, Hdb - 9, h)
    V.callout("s", "船底外板", -5600, -520, -5600, 9, h)
    V.callout("s", "中桁材", 900, 2350, 0, 1500, h)
    V.callout("s", "旁桁材", 4800, 2350, 4800, 1500, h)
    V.callout("s", "旁桁材", -3300, 2350, -4800, 1500, h)
    V.callout("s", "内底纵骨", 3200, -520, 3200, Hdb - t_in - 100, h)
    V.callout("s", "船底纵骨", 1600, -520, 1600, 120, h)
    for i, xf in enumerate(floors):
        V.callout("f", f"肋板 FR{30 + 3 * i}", xf, 2400, xf, 1500, h)
    # dimensions
    sh.dim_h(V.f(0, 0)[0], V.f(L, 0)[0], V.f(0, 0)[1], V.f(0, -650)[1])
    sh.dim_v(V.f(0, 0)[1], V.f(0, Hdb)[1], V.f(L, 0)[0], V.f(L, 0)[0] + 450)
    sh.dim_h(V.t(floors[0], 0)[0], V.t(floors[1], 0)[0], V.t(0, B)[1], V.t(0, B + 450)[1])
    sh.dim_v(V.t(0, -B)[1], V.t(0, B)[1], V.t(L, 0)[0], V.t(L, 0)[0] + 450)
    sh.dim_h(V.s(B, 0)[0], V.s(-B, 0)[0], V.s(0, 0)[1], V.s(0, -1150)[1])
    sh.label("主视图（纵剖面）", *V.f(L / 2, 3050))
    sh.label("俯视图", *V.t(L / 2, -B - 750))
    sh.label("左视图（横剖面）", *V.s(0, 3050))
    sh.text("肋距 800   肋板间距 3 档   减轻孔 Ø700 / Ø600   人孔 Ø600", *V.s(0, -1900), h=170)
    sh.frame("双层底分段 DB-03", "DOUBLE BOTTOM BLOCK", "DEMO-201", "DB-03", "AH36 / A", "约 21.6 t",
             tag_label="分段号")
    sh.save("双层底分段.dxf")


# ============================================================== 7. bulk carrier general arrangement (hull)
def _hull_layer(xa, xf, B, transom, stern_len, bow_len, n_s=6, n_b=8, cut=None):
    """Plan outline of one waterline layer: elliptic stern with transom, parallel body, full bow."""
    k = math.sqrt(1 - transom ** 2)

    def half(x):
        if x < xa + stern_len:
            u = (xa + stern_len - x) / stern_len
            return B * math.sqrt(max(0.0, 1 - (u * k) ** 2))
        if x > xf - bow_len:
            u = (x - (xf - bow_len)) / bow_len
            return B * max(0.0, 1 - u ** 2.1) ** 0.5
        return B

    x0 = xa if cut is None else cut[0]
    x1 = xf if cut is None or cut[1] is None else cut[1]
    xs = [x0]
    xs += [xa + stern_len * i / n_s for i in range(1, n_s + 1) if x0 < xa + stern_len * i / n_s < x1]
    xs += [xf - bow_len + bow_len * i / n_b for i in range(0, n_b) if x0 < xf - bow_len + bow_len * i / n_b < x1]
    xs = sorted(set(round(v) for v in xs))
    side = [(x, round(half(x))) for x in xs]
    if x1 >= xf:
        pts = [(x, -y) for x, y in side] + [(xf, 0)] + [(x, y) for x, y in reversed(side)]
    else:
        y1 = round(half(x1))
        pts = [(x, -y) for x, y in side] + [(x1, -y1), (x1, y1)] + [(x, y) for x, y in reversed(side)]
    return pts


def bulk_carrier():
    sh = Sheet(400, A1)
    V = Views(sh, F=(24000, 150000), T=(24000, 90000), S=(252000, 150000))
    B = 16000
    # hull as four waterline layers (bread-and-butter / lift model): finer below, flared above
    layers = [(0, 3000, 11000, 176000, 14600, 0.30, 22000, 26000, "船体 0~3m 层"),
              (3000, 8000, 9500, 180000, B, 0.40, 24000, 24000, "船体 3~8m 层"),
              (8000, 13000, 3500, 183000, B, 0.52, 26000, 22000, "船体 8~13m 层"),
              (13000, 18000, 0, 185500, B, 0.62, 26000, 21000, "船体 13~18m 层")]
    for z0, z1, xa, xf, bb, tr, sl, bl, _ in layers:
        V.ext_z(_hull_layer(xa, xf, bb, tr, sl, bl), z0, z1, hid="" if z1 == 18000 else "t")
    V.cyl("X", (0, 0, 2800), 4400, 168000, 187000, hid="t")                      # bulbous bow
    V.box(2500, 6500, -600, 600, 900, 9800, hid="t")                              # rudder
    V.cyl("X", (0, 0, 3600), 6000, 7600, 8500, hid="t")                           # propeller (disc)
    # poop and forecastle follow the upper hull outline
    V.ext_z(_hull_layer(0, 185500, B, 0.62, 26000, 21000, cut=(0, 32000)), 18000, 21000)
    V.ext_z(_hull_layer(0, 185500, B, 0.62, 26000, 21000, cut=(170000, None)), 18000, 20800)
    # cargo hatches
    hatches = (45000, 69000, 93000, 117000, 141000)
    for xc in hatches:
        V.box(xc - 8000, xc + 8000, -8500, 8500, 18000, 19800, hid="t")         # coaming
        V.box(xc - 9000, xc + 9000, -9500, 9500, 19800, 20700)                  # hatch cover
    # deck cranes between the hatches: pedestal, house, raised jib
    a = math.radians(28)
    for xc in (57000, 81000, 105000, 129000):
        V.cyl("Z", (xc, 0, 0), 3200, 18000, 24500, hid="t")
        V.box(xc - 2000, xc + 2000, -2200, 2200, 24500, 28000)
        p1 = (xc + 1200, 26200)
        p2 = (p1[0] + 22000 * math.cos(a), p1[1] + 22000 * math.sin(a))
        n = (-1200 * math.sin(a), 1200 * math.cos(a))
        V.ext_y([p1, p2, (p2[0] + n[0], p2[1] + n[1]), (p1[0] + n[0], p1[1] + n[1])], -700, 700)
    # accommodation block, bridge, funnel
    tiers = [(9000, 29000, 13000, 21000, 24000, "A 甲板"), (10000, 28000, 12000, 24000, 27000, "B 甲板"),
             (11000, 27000, 11000, 27000, 30000, "C 甲板"), (12000, 26000, 10000, 30000, 33000, "D 甲板"),
             (13000, 25000, 9000, 33000, 36000, "驾驶室")]
    for x0, x1, hb, z0, z1, _ in tiers:
        V.box(x0, x1, -hb, hb, z0, z1)
    V.box(21000, 25000, -B, B, 35000, 36000)                                     # bridge wings
    V.box(16000, 24000, -6000, 6000, 36000, 37000)                               # compass deck
    V.ext_y([(2000, 21000), (8500, 21000), (6500, 38500), (500, 38500)], -3200, 3200)   # funnel
    for side in (-1, 1):                                                          # lifeboats
        y0, y1 = sorted((side * 13600, side * 15800))
        V.box(14000, 22000, y0, y1, 21300, 23800)
    V.cyl("Z", (20000, 0, 0), 1000, 37000, 44000)                                # radar mast
    V.cyl("Z", (178000, 0, 0), 1000, 20800, 31000)                               # foremast
    # ---- names (inside the parts) and callouts
    h = 900
    for z0, z1, xa, xf, *_, nm in layers:
        V.name("f", nm, 98000, (z0 + z1) / 2, h)
    for x0, x1, hb, z0, z1, nm in tiers:
        V.name("f", nm, x1 - 3600 if nm != "驾驶室" else 17500, (z0 + z1) / 2, h * 0.85)
    V.name("f", "艉楼", 15000, 19500, h)
    V.name("f", "艏楼", 176000, 19400, h * 0.85)
    V.name("f", "烟囱", 4600, 30000, h)
    V.name("f", "舵", 4500, 5000, h)
    V.name("f", "球鼻艏", 183000, 2800, h * 0.8)
    for i, xc in enumerate(hatches, 1):
        V.name("f", f"NO.{i} 舱口围", xc, 18900, h * 0.8)
        V.name("f", f"NO.{i} 舱口盖", xc, 20250, h * 0.62)
    for i, xc in enumerate((57000, 81000, 105000, 129000), 1):
        V.name("f", f"{i}#吊座", xc, 21250, h * 0.6)
        V.name("f", f"{i}#机房", xc, 26250, h * 0.6)
        p1 = (xc + 1200, 26200)
        mid = (p1[0] + 11000 * math.cos(a) - 600 * math.sin(a), p1[1] + 11000 * math.sin(a) + 600 * math.cos(a))
        V.name("f", f"{i}#吊臂", *mid, h * 0.6, rot=28)
    V.callout("f", "罗经甲板", 30500, 41000, 18000, 36600, h * 0.8)
    V.callout("f", "雷达桅", 26500, 45000, 20000, 42000, h * 0.8)
    V.callout("f", "前桅", 172500, 31500, 178000, 29000, h * 0.8)
    V.callout("f", "螺旋桨", 12000, -2200, 8050, 1500, h * 0.8)
    V.callout("t", "救生艇", 30500, 21000, 18000, 14700, h * 0.8)
    V.callout("t", "驾驶台翼", 30500, -21000, 23000, -14500, h * 0.8)
    # dimensions
    sh.dim_h(V.f(0, 0)[0], V.f(187000, 0)[0], V.f(0, 0)[1], V.f(0, -5200)[1])
    sh.dim_v(V.f(0, 0)[1], V.f(0, 18000)[1], V.f(187000, 0)[0], V.f(187000, 0)[0] + 5000)
    sh.dim_v(V.f(0, 18000)[1], V.f(0, 44000)[1], V.f(0, 0)[0], V.f(0, 0)[0] - 7000)
    sh.dim_h(V.t(45000, 0)[0], V.t(69000, 0)[0], V.t(0, B)[1], V.t(0, B + 4000)[1])
    sh.dim_v(V.t(0, -B)[1], V.t(0, B)[1], V.t(187000, 0)[0], V.t(187000, 0)[0] + 5000)
    sh.dim_h(V.s(B, 0)[0], V.s(-B, 0)[0], V.s(0, 0)[1], V.s(0, -5200)[1])
    sh.label("主视图（侧面）", *V.f(93000, 52000))
    sh.label("俯视图（甲板）", *V.t(93000, -B - 7000))
    sh.label("左视图（艏视）", *V.s(0, 52000))
    sh.table(V.s(0, 0)[0] - 30000, 108000, "主要尺度  PRINCIPAL PARTICULARS",
             [("总长 LOA", "187.0 m"), ("型宽 B", "32.0 m"), ("型深 D", "18.0 m"), ("货舱 / 舱口", "5 / 5"),
              ("甲板吊", "4 × 30 t"), ("船型", "超灵便型散货船")])
    sh.text("注：船体按水线分层（每层为平面轮廓拉伸体）简化表示，仅用于演示建模流程。",
            sh.S * 30, sh.S * 18, h=3.0 * sh.S, align=TextEntityAlignment.MIDDLE_LEFT)
    sh.frame("散货船总体模型", "BULK CARRIER GENERAL ARRANGEMENT", "DEMO-202", "BC-63-GA", "AH36 / DH36",
             "—", tag_label="船舶编号")
    sh.save("散货船总体模型.dxf")


if __name__ == "__main__":
    bollard()
    pump_seat()
    fairlead()
    pump_spool()
    manifold()
    double_bottom()
    bulk_carrier()
