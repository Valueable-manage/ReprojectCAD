"""Generate the audited 100 x 100 x 10 mm CAD plan with a centred through-hole."""
import argparse
import json
from pathlib import Path

from core import modeling_plan

SOURCE = ["fixture:declared_dimensions"]


def single(name, geometry):
    return {"schema_version": "2.0", "page_id": "fixture:page", "unit": "mm",
            "world_frame": "X-East/Y-North/Z-Up",
            "assembly": {"id": "assembly", "name": name, "origin": [0, 0, 0], "source_ids": SOURCE},
            "parts": [{"id": "part", "kind": geometry["kind"], "name": name, "source_ids": SOURCE}],
            "placements": [{"id": "pose", "part_id": "part", "origin": [0, 0, 0],
                            "axes": modeling_plan.IDENTITY, "source_ids": SOURCE}],
            "bodies": [{"id": "body", "part_id": "part", "source_ids": SOURCE}],
            "features": [{"id": "blank", "part_id": "part", "body_id": "body", "kind": "body", "source_ids": SOURCE}],
            "parameters": [], "constraints": [], "source_issues": [],
            "operations": [{"id": "create", "kind": "create", "feature_id": "blank", "body_id": "body",
                            "depends_on": [], "geometry": geometry, "source_ids": SOURCE}]}


def operation(model, feature_id, feature_kind, kind, **inputs):
    model["features"].append({"id": feature_id, "part_id": "part", "body_id": "body",
                              "kind": feature_kind, "source_ids": SOURCE})
    model["operations"].append({"id": f"{feature_id}:{kind}", "body_id": "body", "feature_id": feature_id,
                                "kind": kind, "source_ids": SOURCE,
                                "depends_on": [model["operations"][-1]["id"]], **inputs})


def plate():
    model = single("100mm plate", {"kind": "box", "center": [0, 0, 0], "size": [100, 100, 10]})
    operation(model, "hole", "hole", "cut", geometry={"kind": "cylinder", "center": [0, 0, 0],
                                                     "diameter": 20, "height": 10})
    model["precheck"] = modeling_plan.check(model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(plate(), indent=2), encoding="utf-8")
