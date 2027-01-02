import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.kre_core.main import WORKSPACE_ID, main as cli_main, run_phase_one
from src.kre_core.phase1.extractor import ExtractionEnvelope, Phase1Extractor, QualityStatus
from src.kre_core.phase1.pdf.pdf_extractor import ODLDocumentResult, ODLImageRef, ODLParseResponse
from src.kre_core.phase1.pdf.repair_pipeline import PipelineReport
from src.kre_core.phase1.upload import UploadService, UploadValidationError


class FakeS3Storage:
    """In-memory S3Storage fake counting uploads."""

    def __init__(self, bucket_name: str = "test-bucket") -> None:
        self.bucket_name = bucket_name
        self.uploads: list[tuple[str, str | None]] = []

    def upload_file(self, key: str, data: Any, *, content_type: str | None = None) -> str:
        _ = data.read()
        self.uploads.append((key, content_type))
        return key


class FakeODLExtractor:
    """Fake ODL Lambda extractor counting invocations."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def parse_documents(self, documents: Any, *, save_images: bool = True) -> ODLParseResponse:
        doc = documents[0]
        self.calls.append(doc.document_id)
        return ODLParseResponse(
            results=(
                ODLDocumentResult(
                    document_id=doc.document_id,
                    markdown=f"# {doc.document_id}\n\nHello world.",
                    elements={
                        "number of pages": 1,
                        "kids": [
                            {
                                "id": 1,
                                "type": "paragraph",
                                "page number": 1,
                                "bounding box": [50, 500, 300, 520],
                                "content": "Hello world.",
                            }
                        ],
                    },
                    image_s3_keys=(ODLImageRef("s3://img/a.png", "https://example.com/a.png"),),
                ),
            ),
            failed=(),
        )


class FakeRepairPipeline:
    """Fake 5-stage repair pipeline counting calls and emitting repaired.md + repair_report.json."""

    def __init__(self) -> None:
        self.calls: list[Path] = []

    def repair_document(self, doc_dir: Path, *, pdf_path: Path | None = None) -> tuple[PipelineReport, Path]:
        self.calls.append(doc_dir)
        repaired_path = doc_dir / "repaired.md"
        repaired_path.write_text("# Repaired\n\nHello world.\n", encoding="utf-8")
        report = PipelineReport(
            document_id=doc_dir.name,
            total_pages=1,
            multi_column_pages=0,
            headings_repaired=1,
            tables_deterministic=0,
            tables_textract=0,
            formulas_repaired=0,
            figures_total=0,
            figures_reused_caption=0,
            figures_described_by_llm=0,
        )
        (doc_dir / "repair_report.json").write_text(json.dumps(report.to_dict()), encoding="utf-8")
        return report, repaired_path


class TestUploadValidation(unittest.TestCase):
    def test_rejects_invalid_and_adversarial_files(self) -> None:
        svc = UploadService(storage=FakeS3Storage(), max_size_bytes=1024)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cases = [
                ("fake.pdf", b"not a real pdf"),
                ("fake.xlsx", b"not a zip archive"),
                ("fake.xls", b"not ole2"),
                ("bad.exe", b"MZ"),
                ("empty.csv", b""),
                ("nulls.csv", b"a,b\n1,\x002\n"),
                ("big.txt", b"x" * 2048),
            ]
            for name, content in cases:
                p = t / name
                p.write_bytes(content)
                with self.subTest(name=name):
                    with self.assertRaises(UploadValidationError):
                        svc.validate_and_upload(p, workspace_id="ws", upload_to_s3=False)

    def test_rejects_empty_workspace_id(self) -> None:
        svc = UploadService(storage=FakeS3Storage())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ok.txt"
            p.write_text("hello", encoding="utf-8")
            with self.assertRaises(UploadValidationError):
                svc.validate_and_upload(p, workspace_id="   ", upload_to_s3=False)

    def test_rejects_missing_file(self) -> None:
        svc = UploadService(storage=FakeS3Storage())
        with self.assertRaises(FileNotFoundError):
            svc.validate_and_upload(Path("/tmp/definitely_missing_kre_file.pdf"), workspace_id="ws")


class TestTabularExtraction(unittest.TestCase):
    def test_csv_precision_duplicates_empty_vs_null_and_header_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            csv_path = t / "data" / "finance.csv"
            csv_path.parent.mkdir()
            # UTF-8 BOM, duplicate header 'amount', huge Decimal precision, empty string, short row (null)
            csv_path.write_text(
                "\ufeffname,amount,amount,flag\n"
                "Alice,12345678901234567890.0050,,true\n"
                "Bob,-42.50\n",
                encoding="utf-8",
            )

            out_dir = t / "out"
            p1 = Phase1Extractor()
            env = p1.ingest_file(
                csv_path,
                out_dir,
                workspace_id="workspace_001",
                upload_to_s3=False,
                header_policy="first_row",
                include_samples=False,
            )
            self.assertEqual(env.quality_status, QualityStatus.COMPLETE)
            art_dir = out_dir / "finance"
            ds = json.loads((art_dir / "dataset.json").read_text(encoding="utf-8"))
            sheet = ds["sheets"][0]
            self.assertEqual(sheet["row_count"], 2)
            # Duplicate headers retain distinct positional column IDs
            self.assertEqual([c["column_id"] for c in sheet["columns"]], ["c001", "c002", "c003", "c004"])
            self.assertEqual([c["label"] for c in sheet["columns"]], ["name", "amount", "amount", "flag"])
            # No sample rows written when include_samples=False
            ds_md = (art_dir / "dataset.md").read_text(encoding="utf-8")
            self.assertNotIn("Alice", ds_md)

            lines = [json.loads(line) for line in (art_dir / "sheets" / "s001.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(lines[0]["record_type"], "header")
            alice = lines[1]["cells"]
            self.assertEqual(alice["c002"], {"type": "decimal", "value": "12345678901234567890.0050"})
            self.assertEqual(alice["c003"], {"type": "empty", "value": ""})
            self.assertEqual(alice["c004"], {"type": "bool", "value": True})
            bob = lines[2]["cells"]
            self.assertEqual(bob["c002"], {"type": "decimal", "value": "-42.50"})
            self.assertEqual(bob["c003"], {"type": "null", "value": None})

            # Conservative 'auto' policy retains row 1 as a data record (3 data rows total)
            auto_dir = t / "out_auto"
            p1.ingest_file(csv_path, auto_dir, workspace_id="workspace_001", upload_to_s3=False, header_policy="auto")
            auto_ds = json.loads((auto_dir / "finance" / "dataset.json").read_text(encoding="utf-8"))
            self.assertEqual(auto_ds["sheets"][0]["row_count"], 3)
            self.assertFalse(auto_ds["sheets"][0]["header_row_present"])

    def test_deferred_docx_raises_not_implemented(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            docx = t / "notes.docx"
            docx.write_bytes(b"PK\x03\x04fake-docx")
            p1 = Phase1Extractor()
            with self.assertRaises(NotImplementedError):
                p1.ingest_file(docx, t / "out", workspace_id="workspace_001", upload_to_s3=False)


class TestMainPhaseOnePipeline(unittest.TestCase):
    def _make_deps(self) -> tuple[FakeS3Storage, FakeODLExtractor, FakeRepairPipeline, UploadService, Phase1Extractor]:
        s3 = FakeS3Storage()
        odl = FakeODLExtractor()
        rep = FakeRepairPipeline()
        uploader = UploadService(storage=s3)
        extractor = Phase1Extractor(upload_service=uploader, pdf_extractor=odl, pdf_repairer=rep)
        return s3, odl, rep, uploader, extractor

    def test_reuses_uploads_and_extractions_and_appends_new_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data_dir = t / "data"
            out_dir = t / "output"
            (data_dir / "nested").mkdir(parents=True)
            (data_dir / "nested" / "paper.pdf").write_bytes(b"%PDF-1.4\nfake content")

            s3, odl, rep, uploader, extractor = self._make_deps()

            # Run 1: fresh upload + fresh extraction
            res1 = run_phase_one(
                ["paper.pdf"],
                workspace_id="workspace_001",
                data_dir=data_dir,
                output_dir=out_dir,
                upload_service=uploader,
                extractor=extractor,
            )
            self.assertEqual((res1["new_uploads"], res1["reused_uploads"]), (1, 0))
            self.assertEqual((res1["new_extractions"], res1["reused_extractions"]), (1, 0))
            self.assertEqual(len(s3.uploads), 1)
            self.assertEqual(len(odl.calls), 1)
            self.assertEqual(len(rep.calls), 1)

            # Run 2: same file -> 0 uploads, 0 extractions (100% reused)
            res2 = run_phase_one(
                ["paper.pdf"],
                workspace_id="workspace_001",
                data_dir=data_dir,
                output_dir=out_dir,
                upload_service=uploader,
                extractor=extractor,
            )
            self.assertEqual((res2["new_uploads"], res2["reused_uploads"]), (0, 1))
            self.assertEqual((res2["new_extractions"], res2["reused_extractions"]), (0, 1))
            self.assertEqual(len(s3.uploads), 1)
            self.assertEqual(len(odl.calls), 1)

            # Run 3: add a new CSV file -> preserves paper.pdf in uploaded_files.json
            (data_dir / "table.csv").write_text("k,v\na,1\n", encoding="utf-8")
            res3 = run_phase_one(
                ["table.csv"],
                workspace_id="workspace_001",
                data_dir=data_dir,
                output_dir=out_dir,
                upload_service=uploader,
                extractor=extractor,
            )
            self.assertEqual(res3["new_uploads"], 1)
            manifest = json.loads((out_dir / "uploaded_files.json").read_text(encoding="utf-8"))
            names = [d["file_name"] for d in manifest["documents"]]
            self.assertEqual(names, ["paper.pdf", "table.csv"])

            # Run 4: modify paper.pdf -> SHA-256 changes -> fresh upload & re-extraction
            (data_dir / "nested" / "paper.pdf").write_bytes(b"%PDF-1.4\nupdated content")
            res4 = run_phase_one(
                ["paper.pdf"],
                workspace_id="workspace_001",
                data_dir=data_dir,
                output_dir=out_dir,
                upload_service=uploader,
                extractor=extractor,
            )
            self.assertEqual((res4["new_uploads"], res4["new_extractions"]), (1, 1))
            self.assertEqual(len(s3.uploads), 3)

            # Run 5: delete repaired.md -> evidence.json detects missing artifact & re-extracts
            (out_dir / "paper" / "repaired.md").unlink()
            res5 = run_phase_one(
                ["paper.pdf"],
                workspace_id="workspace_001",
                data_dir=data_dir,
                output_dir=out_dir,
                upload_service=uploader,
                extractor=extractor,
            )
            self.assertEqual((res5["reused_uploads"], res5["new_extractions"]), (1, 1))

    def test_workspace_isolation_does_not_reuse_other_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data_dir = t / "data"
            out_dir = t / "output"
            data_dir.mkdir()
            (data_dir / "doc.txt").write_text("hello line\n", encoding="utf-8")

            s3, _, _, uploader, extractor = self._make_deps()
            run_phase_one(["doc.txt"], workspace_id="workspace_001", data_dir=data_dir, output_dir=out_dir, upload_service=uploader, extractor=extractor)
            res_other = run_phase_one(["doc.txt"], workspace_id="workspace_002", data_dir=data_dir, output_dir=out_dir, upload_service=uploader, extractor=extractor)
            self.assertEqual((res_other["new_uploads"], res_other["reused_uploads"]), (1, 0))
            self.assertEqual((res_other["new_extractions"], res_other["reused_extractions"]), (1, 0))
            self.assertEqual(len(s3.uploads), 2)

    def test_reuses_and_upgrades_legacy_manifest_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data_dir = t / "data"
            out_dir = t / "output"
            data_dir.mkdir()
            out_dir.mkdir()
            (data_dir / "old.pdf").write_bytes(b"%PDF-1.4\nlegacy")
            (out_dir / "uploaded_files.json").write_text(
                json.dumps({
                    "documents": [{
                        "document_id": "old",
                        "file_name": "old.pdf",
                        "s3_bucket": "kre-documents-dev",
                        "s3_key": "uploads/old.pdf",
                        "s3_url": "s3://kre-documents-dev/uploads/old.pdf",
                    }]
                }),
                encoding="utf-8",
            )
            s3, odl, _, uploader, extractor = self._make_deps()
            res = run_phase_one(
                ["old.pdf"],
                workspace_id=WORKSPACE_ID,
                data_dir=data_dir,
                output_dir=out_dir,
                upload_service=uploader,
                extractor=extractor,
            )
            self.assertEqual((res["reused_uploads"], res["new_uploads"]), (1, 0))
            self.assertEqual(len(s3.uploads), 0)
            self.assertEqual(len(odl.calls), 1)
            upgraded = json.loads((out_dir / "uploaded_files.json").read_text(encoding="utf-8"))["documents"][0]
            self.assertEqual(upgraded["workspace_id"], WORKSPACE_ID)
            self.assertEqual(len(upgraded["content_hash"]), 64)

    def test_filename_validation_and_corrupt_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data_dir = t / "data"
            out_dir = t / "output"
            (data_dir / "a").mkdir(parents=True)
            (data_dir / "b").mkdir(parents=True)
            (data_dir / "a" / "dup.pdf").write_bytes(b"%PDF-1.4\n1")
            (data_dir / "b" / "dup.pdf").write_bytes(b"%PDF-1.4\n2")

            _, _, _, uploader, extractor = self._make_deps()

            for bad_name in ("", "a/dup.pdf", "../secret.pdf"):
                with self.assertRaises(ValueError):
                    run_phase_one([bad_name], data_dir=data_dir, output_dir=out_dir, upload_service=uploader, extractor=extractor)
            with self.assertRaises(FileNotFoundError):
                run_phase_one(["nope.pdf"], data_dir=data_dir, output_dir=out_dir, upload_service=uploader, extractor=extractor)
            with self.assertRaises(ValueError):
                run_phase_one(["dup.pdf"], data_dir=data_dir, output_dir=out_dir, upload_service=uploader, extractor=extractor)

            # Corrupt manifest fails loudly rather than wiping prior history
            out_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "ok.txt").write_text("hi", encoding="utf-8")
            (out_dir / "uploaded_files.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_phase_one(["ok.txt"], data_dir=data_dir, output_dir=out_dir, upload_service=uploader, extractor=extractor)

    def test_phase_two_and_three_flags_wired_to_real_entrypoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # --phase-three requires a query string
            with self.assertRaises(ValueError):
                cli_main(["--phase-three", "--phase2-dir", tmp, "--workspace", "ws_empty"])
            # --phase-three on an empty workspace returns unauthorized cleanly (exit 0, no NotImplementedError)
            self.assertEqual(cli_main(["--phase-three", "--phase2-dir", tmp, "--workspace", "ws_empty", "--query", "hello"]), 0)
            # --phase-two with a missing --doc raises FileNotFoundError cleanly
            with self.assertRaises(FileNotFoundError):
                cli_main(["--phase-two", "--phase2-dir", tmp, "--workspace", "ws_empty", "--doc", "nonexistent_doc_xyz"])

    def test_extraction_envelope_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "evidence.json"
            env = ExtractionEnvelope(
                workspace_id="workspace_001",
                source_id="s1",
                source_version="v1",
                content_hash="abc",
                source_format="txt",  # type: ignore[arg-type]
                pipeline_version="phase1-v1",
                native_structure={"line_count": 1},
                blocks=({"id": "l00001", "content": "hi"},),
                tables=(),
                assets=(),
                coverage={"line_count": 1},
                exclusions=(),
                quality_status=QualityStatus.COMPLETE,
                artifacts={},
            )
            env.save(p)
            loaded = ExtractionEnvelope.load(p)
            self.assertEqual(loaded.source_id, "s1")
            self.assertEqual(loaded.quality_status, QualityStatus.COMPLETE)


if __name__ == "__main__":
    unittest.main()
