"""Generate the production-route three-view plate used to verify acceptance and retry."""
import argparse
from pathlib import Path

from tests.s06_fixture import write_sheet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--missing-thickness", action="store_true")
    args = parser.parse_args()
    write_sheet(args.output, declared=True, missing_thickness=args.missing_thickness)
