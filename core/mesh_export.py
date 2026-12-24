"""Triangulate a modelling plan and write OBJ / STL files (positive solids only).

Holes (negative primitives) are applied by AM12 itself; the exported preview meshes
contain only the positive solids.
"""
from __future__ import annotations

import math
import json
import struct
from pathlib import Path

from .plan import FRAMES, element_name

SEGMENTS = 48


def _area2(poly):
    return sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
               for i in range(len(poly)))


def _point_in_tri(p, a, b, c):
    def s(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
    neg = d1 < 0 or d2 < 0 or d3 < 0
    pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (neg and pos)


def triangulate(poly):
    """Ear clipping for a simple polygon; returns index triples (CCW)."""
    idx = list(range(len(poly)))
    if _area2(poly) < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        ear_found = False
        for i in range(len(idx)):
            a, b, c = idx[i - 1], idx[i], idx[(i + 1) % len(idx)]
            pa, pb, pc = poly[a], poly[b], poly[c]
            cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if cross <= 1e-12:
                continue
            if any(_point_in_tri(poly[j], pa, pb, pc) for j in idx if j not in (a, b, c)):
                continue
            tris.append((a, b, c))
            idx.pop(i)
            ear_found = True
            break
        if not ear_found:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def _local_to_world(p, u, v, w):
    fx, fy, fz = FRAMES[p["axis"]]
    x, y, z = p["pos"]
    return (x + u * fx[0] + v * fy[0] + w * fz[0],
            y + u * fx[1] + v * fy[1] + w * fz[1],
            z + u * fx[2] + v * fy[2] + w * fz[2])


def primitive_mesh(p):
    """Return (vertices, triangles) in world coordinates."""
    if p["kind"] == "BOX":
        hx, hy, hz = p["xlen"] / 2, p["ylen"] / 2, p["zlen"] / 2
        x, y, z = p["pos"]
        v = [(x + sx * hx, y + sy * hy, z + sz * hz) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
        f = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4),
             (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
        return v, f
    if p["kind"] in ("CYLINDER", "CONE"):
        h = p["height"]
        verts = []
        for w, r in ((-h / 2, p["diameter"] / 2), (h / 2, p.get("top", p["diameter"]) / 2 if p["kind"] == "CONE" else p["diameter"] / 2)):
            for i in range(SEGMENTS):
                a = 2 * math.pi * i / SEGMENTS
                verts.append(_local_to_world(p, r * math.cos(a), r * math.sin(a), w))
        c0 = len(verts)
        verts.append(_local_to_world(p, 0, 0, -h / 2))
        verts.append(_local_to_world(p, 0, 0, h / 2))
        tris = []
        n = SEGMENTS
        for i in range(n):
            j = (i + 1) % n
            tris += [(i, j, n + i), (j, n + j, n + i), (c0, j, i), (c0 + 1, n + i, n + j)]
        return verts, [t for t in tris if len({verts[v] for v in t}) == 3]        # the tip of a cone is one point
    if p["kind"] == "TORUS":
        r, big = p["diameter"] / 2, p["radius"]
        steps = max(4, int(math.ceil(p["angle"] / 7.5)))
        ring = 24
        verts = []
        for i in range(steps + 1):
            a = math.radians(p["start"] + p["angle"] * i / steps)
            for j in range(ring):
                b = 2 * math.pi * j / ring
                rr = big + r * math.cos(b)
                verts.append(_local_to_world(p, rr * math.cos(a), rr * math.sin(a), r * math.sin(b)))
        tris = []
        for i in range(steps):
            for j in range(ring):
                a0, a1 = i * ring + j, i * ring + (j + 1) % ring
                b0, b1 = a0 + ring, a1 + ring
                tris += [(a0, b0, a1), (a1, b0, b1)]
        # flat end caps
        for i, flip in ((0, True), (steps, False)):
            a = math.radians(p["start"] + p["angle"] * i / steps)
            c = len(verts)
            verts.append(_local_to_world(p, big * math.cos(a), big * math.sin(a), 0))
            for j in range(ring):
                v0, v1 = i * ring + j, i * ring + (j + 1) % ring
                tris.append((c, v1, v0) if flip else (c, v0, v1))
        return verts, tris
    # extrusion
    poly = p["verts"]
    if _area2(poly) < 0:
        poly = poly[::-1]
    n = len(poly)
    h = p["height"]
    verts = [_local_to_world(p, u, v, 0) for u, v in poly] + [_local_to_world(p, u, v, h) for u, v in poly]
    tris = []
    for a, b, c in triangulate(poly):
        tris.append((c, b, a))
        tris.append((n + a, n + b, n + c))
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i)]
    return verts, tris


def write_obj(plan: dict, path: Path) -> None:
    lines = [f"# AI 2D->3D - {plan['equipment_name']}", "# units: mm, Z up", ""]
    offset = 1
    for p in plan["primitives"]:
        if p["negative"]:
            continue
        verts, tris = primitive_mesh(p)
        lines.append(f"o {p['name']}")
        lines += [f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in verts]
        lines += [f"f {a + offset} {b + offset} {c + offset}" for a, b, c in tris]
        offset += len(verts)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_stl(plan: dict, path: Path) -> None:
    # STL is written as ASCII: the solid name must be ASCII too
    name = plan.get("element_name") or element_name(plan.get("equipment_name", ""))
    out = [f"solid {name}"]
    for p in plan["primitives"]:
        if p["negative"]:
            continue
        verts, tris = primitive_mesh(p)
        for a, b, c in tris:
            va, vb, vc = verts[a], verts[b], verts[c]
            ux, uy, uz = (vb[i] - va[i] for i in range(3))
            wx, wy, wz = (vc[i] - va[i] for i in range(3))
            nx, ny, nz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
            ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            out.append(f"  facet normal {nx / ln:.6f} {ny / ln:.6f} {nz / ln:.6f}")
            out.append("    outer loop")
            for v in (va, vb, vc):
                out.append(f"      vertex {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}")
            out.append("    endloop")
            out.append("  endfacet")
    out.append(f"endsolid {name}")
    path.write_text("\n".join(out) + "\n", encoding="ascii")


def weld_brep_mesh(points, faces):
    """Weld duplicated face boundary nodes before checking a closed CAD mesh."""
    vertices, remap, lookup = [], [], {}
    for x, y, z in points:
        point = (round(x, 7), round(y, 7), round(z, 7))
        if point not in lookup:
            lookup[point] = len(vertices)
            vertices.append(point)
        remap.append(lookup[point])
    triangles = [tuple(remap[i] for i in face) for face in faces]
    return vertices, triangles


def _normal(a, b, c):
    ux, uy, uz = (b[i] - a[i] for i in range(3))
    wx, wy, wz = (c[i] - a[i] for i in range(3))
    return uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx


def closed_mesh_volume(vertices, triangles):
    if not vertices or not triangles or not all(math.isfinite(n) for p in vertices for n in p):
        raise ValueError("CAD 网格为空或坐标无效。")
    origin = vertices[0]
    edges, signed = {}, []
    for ids in triangles:
        a, b, c = (vertices[i] for i in ids)
        normal = _normal(a, b, c)
        if len(set(ids)) != 3 or math.hypot(*normal) <= 1e-14:
            raise ValueError("CAD 网格存在退化三角形。")
        for i, j in zip(ids, (*ids[1:], ids[0])):
            key = (min(i, j), max(i, j))
            count, winding = edges.get(key, (0, 0))
            edges[key] = count + 1, winding + (1 if i < j else -1)
        signed.append(sum((a[i] - origin[i]) * normal[i] for i in range(3)))
    if any(pair != (2, 0) for pair in edges.values()):
        raise ValueError("CAD 网格存在开放边、重叠边或方向不一致。")
    volume = math.fsum(signed) / 6
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("CAD 网格没有正的封闭体积。")
    return volume


def write_brep_meshes(meshes, obj_path, stl_path):
    """Export the same validated vertices and triangle winding used by the browser."""
    with obj_path.open("w", encoding="ascii") as obj, stl_path.open("w", encoding="ascii") as stl:
        obj.write("# Tessellated CAD bodies; mm; Z up\n")
        stl.write("solid CAD\n")
        offset = 1
        for mesh in meshes:
            obj.write(f"o {mesh['name']}\n")
            vertices = mesh["vertices"]
            for x, y, z in vertices:
                obj.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
            for ia, ib, ic in mesh["triangles"]:
                obj.write(f"f {ia + offset} {ib + offset} {ic + offset}\n")
                a, b, c = (vertices[i] for i in (ia, ib, ic))
                normal = _normal(a, b, c)
                length = math.hypot(*normal)
                stl.write("  facet normal " + " ".join(f"{x / length:.9f}" for x in normal) + "\n")
                stl.write("    outer loop\n")
                for x, y, z in (a, b, c):
                    stl.write(f"      vertex {x:.7f} {y:.7f} {z:.7f}\n")
                stl.write("    endloop\n  endfacet\n")
            offset += len(vertices)
        stl.write("endsolid CAD\n")


def write_glb(preview, path):
    """Serialize the verified CAD tessellation as glTF 2.0 (Y up, metres)."""
    meshes, nodes, views, accessors = [], [], [], []
    binary = bytearray()

    def accessor(data, target, definition):
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data), "target": target})
        binary.extend(data)
        accessors.append({"bufferView": len(views) - 1, **definition})
        return len(accessors) - 1

    for body in preview["bodies"]:
        # (x,y,z) -> (x,z,-y) preserves winding under the right-handed rotation.
        points = bytearray()
        for x, y, z in body["vertices"]:
            points.extend(struct.pack("<3f", x / 1000, z / 1000, -y / 1000))
        low, high = [math.inf] * 3, [-math.inf] * 3
        for point in struct.iter_unpack("<3f", points):
            for axis, value in enumerate(point):
                low[axis], high[axis] = min(low[axis], value), max(high[axis], value)
        positions = accessor(points, 34962, {"componentType": 5126, "count": len(body["vertices"]),
                                              "type": "VEC3", "min": low, "max": high})
        indices = bytearray()
        for triangle in body["triangles"]:
            indices.extend(struct.pack("<3I", *triangle))
        faces = accessor(indices, 34963, {"componentType": 5125, "count": 3 * len(body["triangles"]), "type": "SCALAR"})
        nodes.append({"name": body["name"], "mesh": len(meshes),
                      "extras": {"body_id": body["id"], "part_id": body["part_id"]}})
        meshes.append({"primitives": [{"attributes": {"POSITION": positions}, "indices": faces}]})

    document = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
                "nodes": nodes, "meshes": meshes, "accessors": accessors, "bufferViews": views,
                "buffers": [{"byteLength": len(binary)}]}
    chunk = json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    chunk += b" " * (-len(chunk) % 4)
    with path.open("wb") as output:
        output.write(struct.pack("<4sII", b"glTF", 2, 28 + len(chunk) + len(binary)))
        output.write(struct.pack("<I4s", len(chunk), b"JSON"))
        output.write(chunk)
        output.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        output.write(binary)
