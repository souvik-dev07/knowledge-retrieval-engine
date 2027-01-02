"""Filesystem defaults for the migrated engine; keep its publications separate from legacy stores."""
from pathlib import Path
import os

def data_root() -> Path:
    configured = os.getenv("KRE5_DATA_DIR")
    return Path(configured).resolve() if configured else Path(__file__).resolve().parents[3] / "data"
