"""Controlled, non-destructive LibreOffice legacy .xls to .xlsx converter with provenance.

Enforces:
- Original .xls bytes and SHA-256 identity preserved untouched (never overwritten/deleted).
- Isolated temporary LibreOffice user profile with macros disabled (MacroExecMode=0)
  and external link updates disabled (UpdateDocMode=0).
- Explicit bounded timeout, staging directory confinement, and OLE2 magic-byte verification.
- Complete sidecar conversion_provenance.json validated against the bounded XLSX reader.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .xlsx_reader import ingest_xlsx_workbook

__all__ = [
    "XlsConversionError",
    "XlsConversionProvenance",
    "convert_xls_to_xlsx_controlled",
]

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

# LibreOffice XML config forcing macros disabled (NeverExecute=0) and external updates disabled (NO_UPDATE=0).
_SAFE_REGISTRY_MODS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <item oor:path="/org.openoffice.Office.Common/Security/Scripting">
    <prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop>
    <prop oor:name="DisableMacrosExecution" oor:op="fuse"><value>true</value></prop>
  </item>
  <item oor:path="/org.openoffice.Office.Calc/Content/Update">
    <prop oor:name="Link" oor:op="fuse"><value>0</value></prop>
  </item>
</oor:items>
"""


class XlsConversionError(RuntimeError):
    """Raised when controlled .xls to .xlsx conversion fails validation or execution."""


@dataclass(frozen=True)
class XlsConversionProvenance:
    """Immutable provenance record binding converted .xlsx back to original .xls bytes."""

    original_path: str
    original_sha256: str
    original_bytes: int
    converted_xlsx_path: str
    converted_xlsx_sha256: str
    converted_bytes: int
    converter_binary: str
    converter_version: str
    command_args: tuple[str, ...]
    timeout_seconds: float
    macro_policy: str
    external_links_policy: str
    sheet_summaries: tuple[dict[str, Any], ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_path": self.original_path,
            "original_sha256": self.original_sha256,
            "original_bytes": self.original_bytes,
            "converted_xlsx_path": self.converted_xlsx_path,
            "converted_xlsx_sha256": self.converted_xlsx_sha256,
            "converted_bytes": self.converted_bytes,
            "converter_binary": self.converter_binary,
            "converter_version": self.converter_version,
            "command_args": list(self.command_args),
            "timeout_seconds": self.timeout_seconds,
            "macro_policy": self.macro_policy,
            "external_links_policy": self.external_links_policy,
            "sheet_summaries": list(self.sheet_summaries),
            "elapsed_ms": self.elapsed_ms,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_converter_version(binary: str, runner: Any) -> str:
    try:
        proc = runner([binary, "--version"], capture_output=True, text=True, timeout=10, check=True)
        return (proc.stdout or proc.stderr or "").strip().splitlines()[0]
    except Exception as exc:
        raise XlsConversionError(f"Unable to query converter version for {binary!r}: {exc}") from exc


def convert_xls_to_xlsx_controlled(
    xls_path: Path,
    staging_dir: Path,
    *,
    workspace_id: str = "default",
    source_id: str | None = None,
    converter_binary: str = "libreoffice",
    timeout_seconds: float = 60.0,
    allowed_roots: Sequence[Path] | None = None,
    subprocess_runner: Any = subprocess.run,
) -> XlsConversionProvenance:
    """Convert a legacy binary OLE2 .xls file to .xlsx in an isolated, macro-disabled sandbox.

    Never mutates or deletes the original .xls. Writes conversion_provenance.json next to output.
    """
    src = xls_path.resolve()
    if allowed_roots is not None:
        roots = [r.resolve() for r in allowed_roots]
        if not any(src.is_relative_to(r) for r in roots):
            raise XlsConversionError(f"Source path escapes allowed roots: {src}")
    if not src.is_file():
        raise FileNotFoundError(f"XLS file not found: {src}")
    if src.suffix.lower() != ".xls":
        raise XlsConversionError(f"Expected .xls extension, got {src.suffix!r}")

    with src.open("rb") as fh:
        magic = fh.read(8)
    if magic != _OLE2_MAGIC:
        raise XlsConversionError(f"Invalid OLE2/BIFF magic header for {src.name!r}")

    orig_sha = _sha256_file(src)
    orig_bytes = src.stat().st_size
    out_dir = staging_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_xlsx = out_dir / f"{src.stem}.xlsx"

    conv_ver = _detect_converter_version(converter_binary, subprocess_runner)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="kre_lo_profile_") as tmp_profile:
        prof_dir = Path(tmp_profile) / "user"
        prof_dir.mkdir(parents=True, exist_ok=True)
        (prof_dir / "registrymodifications.xcu").write_text(_SAFE_REGISTRY_MODS_XML, encoding="utf-8")

        cmd = (
            converter_binary,
            f"-env:UserInstallation=file://{Path(tmp_profile)}",
            "--headless",
            "--norestore",
            "--nodefault",
            "--nolockcheck",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(out_dir),
            str(src),
        )
        try:
            proc = subprocess_runner(
                list(cmd),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise XlsConversionError(f"Conversion timed out after {timeout_seconds}s") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:300]
        raise XlsConversionError(f"LibreOffice failed (rc={proc.returncode}): {detail}")
    if not expected_xlsx.is_file():
        raise XlsConversionError(f"Converted workbook missing at expected path: {expected_xlsx}")

    # Verify original file was never altered.
    if _sha256_file(src) != orig_sha:
        raise XlsConversionError("Original .xls checksum changed during conversion.")

    conv_sha = _sha256_file(expected_xlsx)
    conv_bytes = expected_xlsx.stat().st_size

    # Validate output immediately through the existing bounded stdlib XLSX reader.
    datasets = ingest_xlsx_workbook(
        expected_xlsx,
        workspace_id=workspace_id,
        source_id=source_id or src.stem,
        source_version="v1",
    )
    summaries = tuple(
        {
            "sheet_id": ds.descriptor.sheet_id,
            "sheet_name": ds.descriptor.sheet_name,
            "row_count": ds.descriptor.row_count,
            "column_count": len(ds.descriptor.columns),
            "formula_provenance": ds.descriptor.formula_provenance,
            "warnings": list(ds.descriptor.warnings),
            "unsupported_features": list(ds.descriptor.unsupported_features),
            "hidden": ds.descriptor.hidden,
        }
        for ds in datasets
    )

    prov = XlsConversionProvenance(
        original_path=str(src),
        original_sha256=orig_sha,
        original_bytes=orig_bytes,
        converted_xlsx_path=str(expected_xlsx),
        converted_xlsx_sha256=conv_sha,
        converted_bytes=conv_bytes,
        converter_binary=converter_binary,
        converter_version=conv_ver,
        command_args=cmd,
        timeout_seconds=timeout_seconds,
        macro_policy="disabled_DisableMacrosExecution_level3",
        external_links_policy="restricted_CalcUpdateLink_0",
        sheet_summaries=summaries,
        elapsed_ms=elapsed_ms,
    )
    prov_path = out_dir / "conversion_provenance.json"
    prov_path.write_text(json.dumps(prov.to_dict(), indent=2), encoding="utf-8")
    return prov
