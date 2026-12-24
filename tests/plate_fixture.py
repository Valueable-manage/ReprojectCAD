"""Hand-defined millimeter dimensions for the four-hole plate regression."""
from math import pi


PLATE_SIZE = (1200, 1000, 20)
HOLE_DIAMETER = 40
HOLE_CENTERS = ((-450, -400), (-450, 400), (450, -400), (450, 400))
UNCUT_VOLUME = PLATE_SIZE[0] * PLATE_SIZE[1] * PLATE_SIZE[2]
CUT_VOLUME = UNCUT_VOLUME - len(HOLE_CENTERS) * pi * (HOLE_DIAMETER / 2) ** 2 * PLATE_SIZE[2]


def legacy_plate_input():
    length, width, thickness = PLATE_SIZE
    plate = dict(id="PLATE", kind="BOX", pos=[0, 0, 0], xlen=length, ylen=width, zlen=thickness)
    holes = [dict(id=f"HOLE-{index}", kind="CYLINDER", owner="PLATE", negative=True,
                  axis="Z", pos=[x, y, 0], diameter=HOLE_DIAMETER, height=thickness)
             for index, (x, y) in enumerate(HOLE_CENTERS, 1)]
    return {"equipment_name": "S00-PLATE", "primitives": [plate, *holes]}


def write_plate_top_dxf(path):
    import ezdxf

    drawing = ezdxf.new("R2010", units=ezdxf.units.MM)
    view = drawing.modelspace()
    half_x, half_y = PLATE_SIZE[0] / 2, PLATE_SIZE[1] / 2
    view.add_lwpolyline([(-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y)], close=True)
    for center in HOLE_CENTERS:
        view.add_circle(center, HOLE_DIAMETER / 2)
    view.add_linear_dim(base=(0, -560), p1=(-450, -400), p2=(450, -400), angle=0).render()
    view.add_linear_dim(base=(-660, 0), p1=(-450, -400), p2=(-450, 400), angle=90).render()
    drawing.saveas(path)
