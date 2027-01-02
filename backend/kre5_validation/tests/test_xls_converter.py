"""Offline tests for controlled LibreOffice .xls to .xlsx converter (mocked subprocess, zero real conversion)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2.xls_converter import XlsConversionError, convert_xls_to_xlsx_controlled  # noqa: E402


def _write_minimal_xlsx(path: Path) -> None:
    ct = '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>'
    rels = '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>'
    wb = '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    wbrels = '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
    sh1 = '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>District</t></is></c><c r="B1" t="inlineStr"><is><t>Households</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>Nicobars</t></is></c><c r="B2"><v>540</v></c></row></sheetData></worksheet>'
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", ct)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", wb)
        zf.writestr("xl/_rels/workbook.xml.rels", wbrels)
        zf.writestr("xl/worksheets/sheet1.xml", sh1)


class TestXlsConverter(unittest.TestCase):
    def test_rejects_non_ole2_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "fake.xls"
            bad.write_bytes(b"NOT_AN_OLE2_FILE")
            with self.assertRaises(XlsConversionError):
                convert_xls_to_xlsx_controlled(bad, Path(td) / "out")

    def test_isolated_profile_macros_disabled_and_provenance_written(self) -> None:
        seen_cmds: list[list[str]] = []

        def fake_runner(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            if "--version" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="LibreOffice 26.8.3.1\n", stderr="")
            out_idx = cmd.index("--outdir") + 1
            out_dir = Path(cmd[out_idx])
            _write_minimal_xlsx(out_dir / "sample.xlsx")
            # Confirm safe registry profile disables macros & external links!
            prof_arg = next(a for a in cmd if a.startswith("-env:UserInstallation=file://"))
            prof_xml = Path(prof_arg.split("file://", 1)[1]) / "user" / "registrymodifications.xcu"
            text = prof_xml.read_text(encoding="utf-8")
            self.assertIn("DisableMacrosExecution", text)
            self.assertIn("<value>true</value>", text)
            self.assertIn("Calc/Content/Update", text)
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sample.xls"
            src.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
            out_dir = Path(td) / "staging"
            prov = convert_xls_to_xlsx_controlled(
                src, out_dir, workspace_id="ws1", subprocess_runner=fake_runner, allowed_roots=(Path(td),)
            )
            self.assertTrue(src.is_file())
            self.assertEqual(prov.original_bytes, 72)
            self.assertEqual(prov.converter_version, "LibreOffice 26.8.3.1")
            self.assertEqual(prov.sheet_summaries[0]["sheet_name"], "Sheet1")
            self.assertEqual(prov.sheet_summaries[0]["row_count"], 1)
            self.assertTrue((out_dir / "conversion_provenance.json").is_file())
            saved = json.loads((out_dir / "conversion_provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["original_sha256"], prov.original_sha256)
            self.assertIn("DisableMacrosExecution", saved["macro_policy"])
            self.assertIn("CalcUpdateLink_0", saved["external_links_policy"])

    def test_rejects_path_outside_allowed_roots_and_handles_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as other:
            src = Path(other) / "outside.xls"
            src.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 16)
            with self.assertRaises(XlsConversionError):
                convert_xls_to_xlsx_controlled(src, Path(td) / "out", allowed_roots=(Path(td),))

            def timeout_runner(cmd, **kwargs):
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="LibreOffice 26.8.3.1\n", stderr="")
                raise subprocess.TimeoutExpired(cmd, 1)

            with self.assertRaises(XlsConversionError):
                convert_xls_to_xlsx_controlled(src, Path(td) / "out", timeout_seconds=1.0, subprocess_runner=timeout_runner)


if __name__ == "__main__":
    unittest.main()
