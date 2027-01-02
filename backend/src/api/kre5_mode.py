"""The rebuilt branch selects the five-phase engine by default.

The legacy implementation is retained solely for an explicit rollback and for
compatibility contracts. Never fall back to it after a new-engine failure.
"""
from pathlib import Path
import os

def kre5_enabled() -> bool:
    mode = os.getenv("KRE_ENGINE_MODE", "kre5").strip().lower()
    if mode not in {"kre5", "legacy"}:
        raise RuntimeError("Invalid KRE_ENGINE_MODE")
    return mode == "kre5"

def configured_store() -> Path:
    value = os.getenv("KRE5_STORE_DIR")
    return Path(value).resolve() if value else (Path(__file__).resolve().parents[2] / "data" / "kre5_store").resolve()
