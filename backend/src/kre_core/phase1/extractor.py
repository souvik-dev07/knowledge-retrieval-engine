import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from .pdf.pdf_extractor import ODLDocumentRequest, ODLPdfExtractor
from .pdf.repair_pipeline import PDFRepairPipeline
from .tabular import HeaderPolicy, extract_tabular_dataset
from .upload import SourceFormat, UploadService, ValidatedUpload

__all__ = [
    "ExtractionEnvelope",
    "Phase1Extractor",
    "QualityStatus",
]

logger = logging.getLogger(__name__)

_PIPELINE_VERSION = "phase1-v1"


class QualityStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


@dataclass(frozen=True)
class ExtractionEnvelope:
    """Common Phase 1 extraction contract across all formats (REFACTOR.md §3.3)."""

    workspace_id: str
    source_id: str
    source_version: str
    content_hash: str
    source_format: SourceFormat
    pipeline_version: str
    native_structure: dict[str, Any]
    blocks: tuple[dict[str, Any], ...]
    tables: tuple[dict[str, Any], ...]
    assets: tuple[dict[str, Any], ...]
    coverage: dict[str, Any]
    exclusions: tuple[str, ...]
    quality_status: QualityStatus
    artifacts: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_id": self.workspace_id,
            "source_id": self.source_id,
            "source_version": self.source_version,
            "content_hash": self.content_hash,
            "source_format": str(self.source_format),
            "pipeline_version": self.pipeline_version,
            "native_structure": self.native_structure,
            "blocks": list(self.blocks),
            "tables": list(self.tables),
            "assets": list(self.assets),
            "coverage": self.coverage,
            "exclusions": list(self.exclusions),
            "quality_status": str(self.quality_status),
            "artifacts": self.artifacts,
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "ExtractionEnvelope":
        """Load and minimally validate a saved evidence.json envelope."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}")
        required = (
            "workspace_id",
            "source_id",
            "source_version",
            "content_hash",
            "source_format",
            "pipeline_version",
            "quality_status",
        )
        for key in required:
            if key not in data:
                raise ValueError(f"Missing required field {key!r} in {path}")
        return cls(
            workspace_id=str(data["workspace_id"]),
            source_id=str(data["source_id"]),
            source_version=str(data["source_version"]),
            content_hash=str(data["content_hash"]),
            source_format=SourceFormat(str(data["source_format"])),
            pipeline_version=str(data["pipeline_version"]),
            native_structure=dict(data.get("native_structure") or {}),
            blocks=tuple(data.get("blocks") or ()),
            tables=tuple(data.get("tables") or ()),
            assets=tuple(data.get("assets") or ()),
            coverage=dict(data.get("coverage") or {}),
            exclusions=tuple(data.get("exclusions") or ()),
            quality_status=QualityStatus(str(data["quality_status"])),
            artifacts={str(k): str(v) for k, v in (data.get("artifacts") or {}).items()},
        )


class Phase1Extractor:
    """Unified Phase 1 upload + format-routed extraction pipeline (PDF and CSV/Excel active)."""

    def __init__(
        self,
        *,
        upload_service: UploadService | None = None,
        pdf_extractor: ODLPdfExtractor | None = None,
        pdf_repairer: PDFRepairPipeline | None = None,
    ) -> None:
        self._upload_service = upload_service
        self._pdf_extractor = pdf_extractor
        self._pdf_repairer = pdf_repairer

    def _get_upload_service(self) -> UploadService:
        if self._upload_service is None:
            self._upload_service = UploadService()
        return self._upload_service

    def _get_pdf_extractor(self) -> ODLPdfExtractor:
        if self._pdf_extractor is None:
            self._pdf_extractor = ODLPdfExtractor()
        return self._pdf_extractor

    def _get_pdf_repairer(self, *, use_llm: bool, use_textract: bool) -> PDFRepairPipeline:
        if self._pdf_repairer is not None:
            return self._pdf_repairer
        return PDFRepairPipeline(
            use_llm=use_llm,
            use_textract=use_textract,
            upload_crops_to_s3=use_llm,
        )

    def ingest_file(
        self,
        file_path: Path,
        output_root: Path,
        *,
        workspace_id: str = "default",
        source_version: str = "v1",
        upload_to_s3: bool = True,
        header_policy: HeaderPolicy = "first_row",
        include_samples: bool = False,
        use_llm: bool = True,
        use_textract: bool = True,
        save_images: bool = True,
        reuse_existing: bool = True,
    ) -> ExtractionEnvelope:
        """Validate, optionally upload, route by actual format, and emit evidence.json."""
        upload = self._get_upload_service().validate_and_upload(
            file_path,
            workspace_id=workspace_id,
            source_version=source_version,
            upload_to_s3=upload_to_s3,
        )
        return self.extract(
            upload,
            output_root / upload.local_path.stem,
            header_policy=header_policy,
            include_samples=include_samples,
            use_llm=use_llm,
            use_textract=use_textract,
            save_images=save_images,
            reuse_existing=reuse_existing,
        )

    def _try_reuse_existing(
        self,
        upload: ValidatedUpload,
        artifact_dir: Path,
    ) -> ExtractionEnvelope | None:
        evidence_path = artifact_dir / "evidence.json"
        if not evidence_path.is_file():
            return None
        try:
            existing = ExtractionEnvelope.load(evidence_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable %s (%s); re-extracting.", evidence_path, exc)
            return None

        if existing.workspace_id != upload.workspace_id:
            return None
        if existing.content_hash != upload.content_hash:
            return None
        if existing.quality_status is QualityStatus.FAILED:
            return None
        # Ensure every recorded artifact file still exists on disk before reusing.
        if any(not Path(p).is_file() for p in existing.artifacts.values()):
            logger.info("Artifact missing for %s; re-extracting.", upload.file_name)
            return None

        logger.info("Reusing existing extraction for %s -> %s", upload.file_name, evidence_path)
        return existing

    def extract(
        self,
        upload: ValidatedUpload,
        artifact_dir: Path,
        *,
        header_policy: HeaderPolicy = "first_row",
        include_samples: bool = False,
        use_llm: bool = True,
        use_textract: bool = True,
        save_images: bool = True,
        reuse_existing: bool = True,
    ) -> ExtractionEnvelope:
        """Route a ValidatedUpload to its format-specific adapter and write evidence.json."""
        if reuse_existing:
            reused = self._try_reuse_existing(upload, artifact_dir)
            if reused is not None:
                return reused

        artifact_dir.mkdir(parents=True, exist_ok=True)
        fmt = upload.source_format

        if fmt is SourceFormat.PDF:
            envelope = self._extract_pdf(
                upload,
                artifact_dir,
                use_llm=use_llm,
                use_textract=use_textract,
                save_images=save_images,
            )
        elif fmt in {SourceFormat.CSV, SourceFormat.XLSX, SourceFormat.XLSM, SourceFormat.XLS}:
            envelope = self._extract_tabular(
                upload,
                artifact_dir,
                header_policy=header_policy,
                include_samples=include_samples,
            )
        elif fmt is SourceFormat.TXT:
            envelope = self._extract_txt(upload, artifact_dir)
        else:
            # DOCX / PPTX adapters are deferred while PDF and CSV/Excel are active.
            raise NotImplementedError(
                f"Format {fmt!r} adapter is deferred in this Phase 1 slice. "
                "Active formats: PDF, CSV, XLSX, XLSM, XLS, TXT."
            )

        evidence_path = envelope.save(artifact_dir / "evidence.json")
        logger.info(
            "Phase 1 finished %s (%s): status=%s -> %s",
            upload.file_name,
            fmt,
            envelope.quality_status,
            evidence_path,
        )
        return envelope

    def _extract_pdf(
        self,
        upload: ValidatedUpload,
        artifact_dir: Path,
        *,
        use_llm: bool,
        use_textract: bool,
        save_images: bool,
    ) -> ExtractionEnvelope:
        stem = upload.local_path.stem
        raw_md_path = artifact_dir / f"{stem}.md"
        raw_json_path = artifact_dir / f"{stem}.json"

        if not upload.s3_bucket or not upload.s3_key:
            raise ValueError("PDF extraction via ODL Lambda requires s3_bucket and s3_key.")

        odl_resp = self._get_pdf_extractor().parse_documents(
            [ODLDocumentRequest(upload.source_id, upload.s3_bucket, upload.s3_key)],
            save_images=save_images,
        )
        if not odl_resp.results:
            return ExtractionEnvelope(
                workspace_id=upload.workspace_id,
                source_id=upload.source_id,
                source_version=upload.source_version,
                content_hash=upload.content_hash,
                source_format=upload.source_format,
                pipeline_version=_PIPELINE_VERSION,
                native_structure={"pages": 0},
                blocks=(),
                tables=(),
                assets=(),
                coverage={"pages_extracted": 0},
                exclusions=(f"ODL failed: {odl_resp.failed}",),
                quality_status=QualityStatus.FAILED,
                artifacts={},
            )

        res = odl_resp.results[0]
        raw_md_path.write_text(res.markdown, encoding="utf-8")
        j_payload = res.to_dict()
        j_payload.pop("markdown", None)
        raw_json_path.write_text(json.dumps(j_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        report, repaired_path = self._get_pdf_repairer(
            use_llm=use_llm,
            use_textract=use_textract,
        ).repair_document(artifact_dir, pdf_path=upload.local_path)

        exclusions: list[str] = []
        if report.unverified_numbers:
            exclusions.append(f"{len(report.unverified_numbers)} unverified numeric discrepancy group(s)")
        status = QualityStatus.PARTIAL if exclusions else QualityStatus.COMPLETE

        kids = res.elements.get("kids", []) if isinstance(res.elements, dict) else res.elements
        return ExtractionEnvelope(
            workspace_id=upload.workspace_id,
            source_id=upload.source_id,
            source_version=upload.source_version,
            content_hash=upload.content_hash,
            source_format=upload.source_format,
            pipeline_version=_PIPELINE_VERSION,
            native_structure={"pages": report.total_pages, "page_layouts": report.page_layouts},
            blocks=tuple(k for k in kids if isinstance(k, dict)),
            tables=tuple(report.table_details),
            assets=tuple(report.figure_details),
            coverage={
                "total_pages": report.total_pages,
                "multi_column_pages": report.multi_column_pages,
                "headings_repaired": report.headings_repaired,
                "formulas_repaired": report.formulas_repaired,
                "raw_recall_vs_pdf": report.raw_recall_vs_pdf,
                "repaired_recall_vs_pdf": report.repaired_recall_vs_pdf,
            },
            exclusions=tuple(exclusions),
            quality_status=status,
            artifacts={
                "raw_md": str(raw_md_path),
                "raw_json": str(raw_json_path),
                "repaired_md": str(repaired_path),
                "repair_report": str(artifact_dir / "repair_report.json"),
                "evidence_json": str(artifact_dir / "evidence.json"),
            },
        )

    def _extract_tabular(
        self,
        upload: ValidatedUpload,
        artifact_dir: Path,
        *,
        header_policy: HeaderPolicy,
        include_samples: bool,
    ) -> ExtractionEnvelope:
        artifact = extract_tabular_dataset(
            upload,
            artifact_dir,
            header_policy=header_policy,
            include_samples=include_samples,
        )
        sheets = artifact.manifest["sheets"]
        unavailable = [s["sheet_id"] for s in sheets if s["status"] != "available"]
        status = QualityStatus.PARTIAL if unavailable else QualityStatus.COMPLETE
        exclusions = tuple(f"Sheet {sid} unavailable" for sid in unavailable)
        return ExtractionEnvelope(
            workspace_id=upload.workspace_id,
            source_id=upload.source_id,
            source_version=upload.source_version,
            content_hash=upload.content_hash,
            source_format=upload.source_format,
            pipeline_version=_PIPELINE_VERSION,
            native_structure={"sheet_count": len(sheets), "sheets": [s["sheet_id"] for s in sheets]},
            blocks=(),
            tables=tuple(sheets),
            assets=(),
            coverage={
                "sheet_count": len(sheets),
                "total_data_rows": sum(s["row_count"] for s in sheets),
                "header_policy": header_policy,
            },
            exclusions=exclusions,
            quality_status=status,
            artifacts={
                "dataset_json": str(artifact.manifest_path),
                "dataset_md": str(artifact.dataset_md_path),
                "index_md": str(artifact.index_md_path),
                "evidence_json": str(artifact_dir / "evidence.json"),
            },
        )

    def _extract_txt(self, upload: ValidatedUpload, artifact_dir: Path) -> ExtractionEnvelope:
        text = upload.local_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        out_md = artifact_dir / f"{upload.local_path.stem}.md"
        out_md.write_text(text, encoding="utf-8")
        blocks = tuple(
            {"id": f"l{idx:05d}", "type": "line", "line_number": idx, "content": line}
            for idx, line in enumerate(lines, start=1)
            if line.strip()
        )
        return ExtractionEnvelope(
            workspace_id=upload.workspace_id,
            source_id=upload.source_id,
            source_version=upload.source_version,
            content_hash=upload.content_hash,
            source_format=upload.source_format,
            pipeline_version=_PIPELINE_VERSION,
            native_structure={"line_count": len(lines)},
            blocks=blocks,
            tables=(),
            assets=(),
            coverage={"line_count": len(lines), "non_empty_lines": len(blocks)},
            exclusions=(),
            quality_status=QualityStatus.COMPLETE,
            artifacts={"markdown": str(out_md), "evidence_json": str(artifact_dir / "evidence.json")},
        )
