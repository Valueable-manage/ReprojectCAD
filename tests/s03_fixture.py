"""DXF acceptance fixture for two columns and three rows of holes."""
import argparse
from pathlib import Path

import ezdxf


def write_array(path: Path, *, symmetry=True, conflict=False, front_view=False, front_width=None):
    doc = ezdxf.new("R2010", units=ezdxf.units.MM)
    doc.layers.new("CENTER", dxfattribs={"linetype": "CENTER"})
    drawing = doc.modelspace()
    drawing.add_lwpolyline([(-600, -1050), (600, -1050), (600, 1050), (-600, 1050)], close=True)
    for x in (-450, 450):
        for y in (-800, 0, 800):
            drawing.add_circle((x, y), 20)
    drawing.add_line((-590, 0), (590, 0), dxfattribs={"layer": "CENTER"})
    drawing.add_line((0, -1020), (0, 1020), dxfattribs={"layer": "CENTER"})
    drawing.add_text("俯视图", dxfattribs={"insert": (-48, 980), "height": 22})
    if symmetry:
        drawing.add_text("孔阵列关于两条中心线对称", dxfattribs={"insert": (-260, 920), "height": 25})
        drawing.add_text("中心线交点为原点", dxfattribs={"insert": (-260, 880), "height": 25})
    if front_view or front_width is not None:
        drawing.add_lwpolyline([(-600, 2500), (600, 2500), (600, 2520), (-600, 2520)], close=True)
        drawing.add_line((-400, 2510), (400, 2510))
        drawing.add_text("主视图", dxfattribs={"insert": (-48, 2515 if front_width is not None else 2580), "height": 22})

    def linear(p1, p2, base, *, angle=0, text="<>"):
        drawing.add_linear_dim(p1=p1, p2=p2, base=base, angle=angle, text=text).render()

    linear((-450, -800), (450, -800), (0, -850))
    linear((-450, 0), (450, 0), (0, -55))
    linear((-450, -800), (-450, 0), (-490, 0), angle=90)
    linear((-600, -800), (600, -800), (0, -1130))
    linear((-600, -800), (-450, -800), (0, -920))
    linear((450, -800), (600, -800), (0, -920), text="180" if conflict else "<>")
    if front_width is not None:
        linear((-600, 2510), (600, 2510), (0, 2560), text=str(front_width))
    drawing.add_diameter_dim(center=(450, 800), radius=20, angle=35).render()
    doc.saveas(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--conflict", action="store_true")
    parser.add_argument("--no-symmetry", action="store_true")
    args = parser.parse_args()
    write_array(args.output, symmetry=not args.no_symmetry, conflict=args.conflict)
