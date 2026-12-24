"""Translate a modelling plan into AM12 (AVEVA Marine 12.1 Design) PML commands.

The macro is ASCII-only (safe for any AM12 code page) and split into steps so the
driver can run and show them one at a time.
"""
from __future__ import annotations

import math
import re
from datetime import datetime

from .plan import FRAMES, element_name

LETTER = {(1, 0, 0): "E", (-1, 0, 0): "W", (0, 1, 0): "N", (0, -1, 0): "S", (0, 0, 1): "U", (0, 0, -1): "D"}
PML_TYPE = {"BOX": "BOX", "CYLINDER": "CYLI", "EXTRUSION": "EXTR", "TORUS": "CTOR", "CONE": "CONE"}
NEG_TYPE = {"BOX": "NBOX", "CYLINDER": "NCYL", "EXTRUSION": "NXTR", "TORUS": "NCTO", "CONE": "NCON"}


def target_name(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value))


def approved_target(settings, site, zone, confirmed):
    am12 = settings["am12"]
    return (confirmed is True and target_name(site) and target_name(zone) and
            site == am12.get("test_site") and zone == am12.get("test_zone"))


def fmt(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _frame(p):
    if p["kind"] == "BOX":
        return FRAMES["Z"]
    return FRAMES[p["axis"]]


def _in_frame(vec, frame):
    """Express a world vector in the given local frame."""
    return tuple(_dot(vec, frame[i]) for i in range(3))


def _letter(vec) -> str:
    key = tuple(int(round(c)) for c in vec)
    return LETTER.get(key, "U")


def _direction(vec) -> str:
    """AVEVA direction text for a world vector, e.g. E, or E 30 N for a vector in the E-N plane."""
    key = tuple(int(round(c)) for c in vec)
    if all(abs(vec[i] - key[i]) < 1e-6 for i in range(3)) and key in LETTER:
        return LETTER[key]
    comps = [(i, c) for i, c in enumerate(vec) if abs(c) > 1e-6]
    if len(comps) != 2:
        return _letter(vec)
    (i, a), (j, b) = comps
    first = LETTER[tuple((1 if a > 0 else -1) if k == i else 0 for k in range(3))]
    second = LETTER[tuple((1 if b > 0 else -1) if k == j else 0 for k in range(3))]
    return f"{first} {fmt(math.degrees(math.atan2(abs(b), abs(a))))} {second}"


def _torus_ori(p) -> str:
    """CTOR lies in its own X-Y plane starting along +X: turn local X to the bend's start direction."""
    fx, fy, fz = FRAMES[p["axis"]]
    a = math.radians(p["start"])
    x_dir = [math.cos(a) * fx[k] + math.sin(a) * fy[k] for k in range(3)]
    return f"ORI X IS {_direction(x_dir)} AND Z IS {_letter(fz)}"


def _ori(p, owner=None) -> str | None:
    if p["kind"] == "TORUS":
        return _torus_ori(p)
    fr = _frame(p)
    ly, lz = fr[1], fr[2]
    if owner is not None:
        of = _frame(owner)
        ly, lz = _in_frame(ly, of), _in_frame(lz, of)
    ly_l, lz_l = _letter(ly), _letter(lz)
    if ly_l == "N" and lz_l == "U":
        return None
    return f"ORI Y IS {ly_l} AND Z IS {lz_l}"


def _pos(p, owner=None) -> str:
    x, y, z = p["pos"]
    if owner is not None:
        d = [p["pos"][i] - owner["pos"][i] for i in range(3)]
        x, y, z = _in_frame(d, _frame(owner))
    return f"POS E {fmt(x)}mm N {fmt(y)}mm U {fmt(z)}mm"


def _prim_commands(p, owner=None) -> list[str]:
    typ = NEG_TYPE[p["kind"]] if p["negative"] else PML_TYPE[p["kind"]]
    cmds = []
    if owner is not None:
        cmds.append(f"/{owner['name']}")
    cmds.append(f"NEW {typ} /{p['name']}")
    if p["kind"] == "BOX":
        cmds.append(f"XLEN {fmt(p['xlen'])}mm YLEN {fmt(p['ylen'])}mm ZLEN {fmt(p['zlen'])}mm")
    elif p["kind"] == "CYLINDER":
        cmds.append(f"DIAM {fmt(p['diameter'])}mm HEIG {fmt(p['height'])}mm")
    elif p["kind"] == "CONE":
        cmds.append(f"DTOP {fmt(p['top'])}mm DBOT {fmt(p['diameter'])}mm HEIG {fmt(p['height'])}mm")
    elif p["kind"] == "TORUS":
        r = p["diameter"] / 2
        cmds.append(f"RINS {fmt(p['radius'] - r)}mm ROUT {fmt(p['radius'] + r)}mm ANGL {fmt(p['angle'])}")
    else:
        cmds.append(f"HEIG {fmt(p['height'])}mm")
    cmds.append(_pos(p, owner))
    ori = _ori(p, owner)
    if ori:
        cmds.append(ori)
    if p["kind"] == "EXTRUSION":
        cmds.append("NEW LOOP")
        for u, v in p["verts"]:
            cmds.append(f"NEW VERT POS E {fmt(u)}mm N {fmt(v)}mm U 0mm")
        cmds.append(f"/{p['name']}")
    return cmds


def generate(plan: dict, *, site: str, zone: str, drawing_name: str = "",
             replace_existing: bool = True, savework: bool = True, graphics: bool = True,
             rvm_path: str = "", existing_target: bool = False) -> dict:
    # AM12 element names stay ASCII; a Chinese equipment name keeps its own field for display
    equip = plan.get("element_name") or element_name(plan.get("equipment_name", ""))
    by_id = {p["id"]: p for p in plan["primitives"]}
    steps: list[dict] = []

    hier = [
        f"$P AI 2D-3D: building /{equip}",
        f"/{site}",
        "HANDLE ANY",
        "  /*",
        f"  NEW SITE /{site}",
        "ENDHANDLE",
        f"/{zone}",
        "HANDLE ANY",
        f"  /{site}",
        f"  NEW ZONE /{zone}",
        "ENDHANDLE",
    ]
    if existing_target:
        # A field trial selects pre-created elements. Unhandled selection/creation errors stop the macro.
        hier = [f"$P AI 2D-3D: trial /{equip}", f"/{site}", f"/{zone}"]
    elif replace_existing:
        hier += [f"/{equip}", "HANDLE ANY", f"  $P New equipment /{equip}", "ELSEHANDLE NONE",
                 "  DELETE EQUI", "ENDHANDLE"]
    hier += [
        f"/{zone}",
        f"NEW EQUI /{equip}",
        f"DESC '{equip} generated from 2D drawing',",
        "POS E 0mm N 0mm U 0mm",
    ]
    if graphics:
        hier += ["ADD CE", "HANDLE ANY", "  $P (graphics not available)", "ENDHANDLE"]
    steps.append({"key": "hierarchy", "title": f"创建层级 SITE / ZONE / EQUI /{equip}", "commands": hier, "pid": None})

    for p in plan["primitives"]:
        owner = by_id.get(p["owner"]) if p["negative"] else None
        cmds = []
        if owner is None:
            cmds.append(f"/{equip}")
        cmds += _prim_commands(p, owner)
        kind_cn = {"BOX": "长方体", "CYLINDER": "圆柱体", "EXTRUSION": "拉伸体", "TORUS": "弯头", "CONE": "圆锥体"}[p["kind"]]
        title = f"{'切割孔' if p['negative'] else '创建' + kind_cn} {p['name']}"
        steps.append({"key": p["id"], "title": title, "commands": cmds, "pid": p["id"]})

    fin = [f"/{equip}"]
    if graphics:
        fin += ["AUTO CE", "HANDLE ANY", "  $P (graphics not available)", "ENDHANDLE"]
    if rvm_path:
        fin += [f"EXPORT FILE /{rvm_path}", f"EXPORT /{equip}", "EXPORT FINISH", "HANDLE ANY",
                "  $P RVM export failed", "ENDHANDLE"]
    if savework:
        fin.append("SAVEWORK")
    fin.append(f"$P AI 2D-3D: /{equip} done ({len(plan['primitives'])} primitives)")
    steps.append({"key": "finish", "title": "保存并完成" if savework else "完成", "commands": fin, "pid": None})

    header = [
        "-- ============================================================",
        "-- AI 2D->3D Modelling Assistant - generated PML macro",
        f"-- Part      : {equip}",
        f"-- Drawing   : {_ascii(drawing_name)}",
        f"-- Generated : {datetime.now():%Y-%m-%d %H:%M}",
        f"-- Elements  : {len(plan['primitives'])}",
        "-- Usage     : AM12 Design > Command Window >  $M/<path-to-this-file>",
        "-- ============================================================",
        "",
    ]
    body = []
    for s in steps:
        body.append(f"-- {s['key']}")
        body += s["commands"]
        body.append("")
    return {"steps": steps, "macro": "\n".join(header + body) + "\n"}


def _ascii(text: str) -> str:
    return "".join(ch if 32 <= ord(ch) < 127 and ch != "'" else " " for ch in (text or "")).strip()
