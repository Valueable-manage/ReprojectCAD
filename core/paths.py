"""Filesystem locations used by the app (all relative to the project folder)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
SAMPLES = ROOT / "samples"
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
JOBS = DATA / "jobs"
SETTINGS_FILE = DATA / "settings.json"


def ensure_dirs() -> None:
    for p in (DATA, UPLOADS, JOBS):
        p.mkdir(parents=True, exist_ok=True)
