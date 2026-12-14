"""Command-line orchestration for extraction, repair and context-aware chunking."""

import argparse
import fcntl
import json
import logging
import mimetypes
import os
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

import requests

# Phase 1 modules use top-level imports also when run as `python -m src.main`.
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from aws.bedrock import BedrockClient
from aws.infra import AWSClient
from aws.payroll import Usage
from config import settings
from phase1.datasets import HeaderPolicy, TABULAR_EXTENSIONS, extract_dataset
from phase1.extraction.service import DocumentExtractor
from phase1.ingestion.upload import DocumentUploadService
from phase1.publication import publication_version
from phase1.publication.replay import recover_legacy
from phase1.repair.service import PDFRepair
from phase2.chunking.service import ContextAwareChunker

__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_OUTPUT_DIR",
    "SUPPORTED_EXTENSIONS",
    "discover_files",
    "main",
    "orchestrate_phase1",
    "process_document",
    "replay_document",
    "upload_document",
]

logger = logging.getLogger(__name__)

_BACKEND_DIR = _SRC_DIR.parent
_REPO_ROOT = _BACKEND_DIR.parent
DEFAULT_DATA_DIR = _REPO_ROOT / "data"
DEFAULT_OUTPUT_DIR = _BACKEND_DIR / "output"

SUPPORTED_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".txt",
        ".md",
        ".docx",
        ".pptx",
    }
) | TABULAR_EXTENSIONS


def _resolve_input_path(path: Path, data_dir: Path) -> Path:
    if path.is_absolute():
        return path
    for base in (Path.cwd(), _REPO_ROOT, data_dir):
        candidate = base / path
        if candidate.exists():
            return candidate
    return path


def discover_files(
    data_dir: Path = DEFAULT_DATA_DIR, files: list[Path] | None = None
) -> list[Path]:
    """Return sorted supported document paths from explicit files or data_dir."""
    if files:
        resolved: list[Path] = []
        for raw_path in files:
            path = _resolve_input_path(raw_path, data_dir)
            if not path.is_file():
                raise FileNotFoundError(f"Input file not found: {raw_path}")
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(
                    f"Unsupported file extension '{path.suffix}': {path.name}"
                )
            resolved.append(path)
        return resolved

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    return [
        path
        for path in sorted(data_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def _load_upload_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_upload_cache(cache_path: Path, cache: dict[str, dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def upload_document(
    upload_service: DocumentUploadService,
    workspace_id: str,
    file_path: Path,
) -> dict[str, Any]:
    """Upload a local PDF or non-PDF document to S3 and persist metadata."""
    if file_path.suffix.lower() == ".pdf":
        return upload_service.upload_local_pdf(workspace_id, file_path)

    content_type, _ = mimetypes.guess_type(file_path.name)
    effective_type = content_type or "application/octet-stream"
    presigned = upload_service.create_presigned_upload_url(
        workspace_id=workspace_id,
        filename=file_path.name,
        content_type=effective_type,
    )
    response = requests.put(
        presigned["upload_url"],
        data=file_path.read_bytes(),
        headers={"Content-Type": effective_type},
        timeout=300,
    )
    response.raise_for_status()
    return upload_service.complete_upload(
        workspace_id=workspace_id,
        document_id=presigned["document_id"],
        filename=file_path.name,
        s3_key=presigned["s3_key"],
        s3_bucket=presigned["s3_bucket"],
        content_type=effective_type,
    )


def _publish_artifacts(output: Path, markdown: str, blocks: dict[str, Any]) -> dict[str, Any]:
    chunked = ContextAwareChunker().chunk(markdown, blocks)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publication-", dir=output) as temporary:
        staging = Path(temporary)
        markdown_bytes = markdown.encode("utf-8")
        blocks_bytes = (json.dumps(blocks, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        chunked["inputs"] = {
            "markdown_sha256": sha256(markdown_bytes).hexdigest(),
            "blocks_sha256": sha256(blocks_bytes).hexdigest(),
        }
        (staging / "repaired.md").write_bytes(markdown_bytes)
        (staging / "blocks.json").write_bytes(blocks_bytes)
        (staging / "chunked.json").write_text(
            json.dumps(chunked, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        directory = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            # chunked.json is the commit record. Readers can verify both input
            # digests even if they opened the old record during a replacement.
            (output / "chunked.json").unlink(missing_ok=True)
            for name in ("repaired.md", "blocks.json", "chunked.json"):
                (staging / name).replace(output / name)
        finally:
            os.close(directory)
    return {
        "filename": blocks.get("filename"), "document_id": blocks.get("document_id"),
        "status": chunked["status"], "unresolved_count": len(chunked["unresolved"]),
        "markdown_path": str(output / "repaired.md"), "blocks_path": str(output / "blocks.json"),
        "chunked_path": str(output / "chunked.json"),
    }


def replay_document(source: Path, output: Path, *, source_pdf: Path | None = None) -> dict[str, Any]:
    """Republish Phase 1 and Phase 2 artifacts without constructing cloud clients."""
    markdown_bytes = (source / "repaired.md").read_bytes()
    blocks_bytes = (source / "blocks.json").read_bytes()
    markdown = markdown_bytes.decode("utf-8")
    blocks = json.loads(blocks_bytes)
    if not isinstance(blocks, dict) or not isinstance(blocks.get("blocks"), list):
        raise ValueError(f"Invalid blocks.json in {source}")
    if blocks.get("publication_schema") == 2 and (marker := source / "chunked.json").is_file():
        inputs = json.loads(marker.read_bytes()).get("inputs")
        if inputs is not None and inputs != {
            "markdown_sha256": sha256(markdown_bytes).hexdigest(), "blocks_sha256": sha256(blocks_bytes).hexdigest(),
        }:
            raise ValueError(f"Publication artifact digest mismatch in {source}")
    if blocks.get("publication_schema") != 2:
        if source_pdf is not None and source_pdf.name != blocks.get("filename"):
            raise ValueError("The source PDF filename does not match the extraction artifact")
        markdown, blocks = recover_legacy(markdown, blocks, source_pdf=source_pdf)
    if source_pdf is not None:
        from phase1.publication.grounding import ground_publication

        blocks = ground_publication(markdown, blocks, source_pdf)
    return {**_publish_artifacts(output, markdown, blocks), "llm_calls": 0}


def _process_local_dataset(
    file_path: Path,
    output_dir: Path,
    workspace_id: str,
    *,
    header_policy: HeaderPolicy = "auto",
    sheet_header_policies: Mapping[str | int, HeaderPolicy] | None = None,
    schema_authorized: bool = True,
    include_samples: bool = False,
) -> dict[str, Any]:
    document_id = str(uuid5(NAMESPACE_URL, f"local:{workspace_id}:{file_path.resolve()}"))
    artifact = extract_dataset(
        file_path,
        output_dir / "datasets",
        workspace_id=workspace_id,
        document_id=document_id,
        include_samples=include_samples,
        header_policy=header_policy,
        sheet_header_policies=sheet_header_policies,
        schema_authorized=schema_authorized,
    )
    manifest = artifact.manifest
    return {
        "filename": file_path.name,
        "document_id": document_id,
        "dataset_id": manifest.dataset_id,
        "source_version": manifest.source_version,
        "status": "COMPLETE" if manifest.coverage == "complete" else "PARTIAL",
        "dataset_manifest_path": str(artifact.directory / "dataset.json"),
        "markdown_path": str(artifact.directory / "dataset.md"),
        "index_path": str(artifact.directory / "index.md"),
        "llm_calls": 0,
    }


def process_document(
    file_path: Path,
    *,
    output_dir: Path,
    workspace_id: str,
    aws_client: AWSClient,
    upload_service: DocumentUploadService,
    bedrock_factory: Callable[[], BedrockClient],
    budget: Usage | None = None,
    deterministic_only: bool = False,
    hybrid: bool | str | None = None,
    save_images: bool | None = None,
    confidential: bool = False,
    upload_cache: dict[str, dict[str, Any]] | None = None,
    upload_cache_path: Path | None = None,
    header_policy: HeaderPolicy = "auto",
    sheet_header_policies: Mapping[str | int, HeaderPolicy] | None = None,
    schema_authorized: bool = True,
    include_samples: bool = False,
) -> dict[str, Any]:
    """Extract a local dataset or run upload, extraction and publication for a document."""
    if file_path.suffix.lower() in TABULAR_EXTENSIONS:
        return _process_local_dataset(
            file_path,
            output_dir,
            workspace_id,
            header_policy=header_policy,
            sheet_header_policies=sheet_header_policies,
            schema_authorized=schema_authorized,
            include_samples=include_samples,
        )

    cache = upload_cache if upload_cache is not None else {}
    file_digest = sha256(file_path.read_bytes()).hexdigest()
    cache_key = f"{workspace_id}:{file_digest}"
    cached = cache.get(cache_key)

    upload_started = time.perf_counter()
    if (
        isinstance(cached, dict)
        and cached.get("s3_key")
        and cached.get("s3_bucket")
        and cached.get("document_id")
    ):
        record = cached
        logger.info("upload.cache_hit file=%s s3_key=%s", file_path.name, record["s3_key"])
    else:
        logger.info("upload.starting file=%s bytes=%d", file_path.name, file_path.stat().st_size)
        record = upload_document(upload_service, workspace_id, file_path)
        cache[cache_key] = record
        if upload_cache_path is not None:
            _save_upload_cache(upload_cache_path, cache)
    upload_ms = (time.perf_counter() - upload_started) * 1000.0

    extractor = DocumentExtractor(
        s3_key=record["s3_key"],
        s3_bucket=record["s3_bucket"],
        document_id=record["document_id"],
        aws_client=aws_client,
        source_version=record.get("version_id"),
        confidential=confidential,
    )

    document_id = record["document_id"]
    filename = file_path.name
    doc_output_dir = output_dir / file_path.stem
    blocks_payload: dict[str, Any] = {
        "document_id": document_id, "filename": filename, "publication_schema": 2,
    }
    llm_calls = 0
    calls_successful = 0
    calls_failed = 0
    input_tokens = 0
    output_tokens = 0
    image_counts = {}
    image_requests_avoided = 0
    repair_cost_usd = None
    phase1_wall_ms = None

    if file_path.suffix.lower() == ".pdf":
        extraction_started = time.perf_counter()
        extraction = extractor.extract_pdf(hybrid=hybrid, save_images=save_images)
        odl_ms = (time.perf_counter() - extraction_started) * 1000.0

        repair_result = PDFRepair(bedrock_factory).repair(
            extraction,
            source_pdf=file_path,
            workspace_id=workspace_id,
            job_id=record.get("job_id"),
            source_version=record.get("version_id"),
            budget=budget,
            budget_state_path=(settings.PHASE1_REPAIR_BUDGET_STATE or output_dir / "repair-usage.json")
            if budget is not None else None,
            deterministic_only=deterministic_only,
            upload_ms=upload_ms,
            odl_ms=odl_ms,
        )
        markdown = repair_result.markdown
        status = repair_result.document_status
        image_counts = repair_result.image_counts
        image_requests_avoided = repair_result.image_requests_avoided
        reported = extraction.page_metadata.get("reported_page_count")
        source_pages = {page.page for page in repair_result.page_report}
        if type(reported) is int and 0 < reported <= 100_000:
            source_pages.update(range(1, reported + 1))
        unresolved = [asdict(issue) for issue in repair_result.unresolved]
        if repair_result.telemetry is not None:
            telemetry = repair_result.telemetry
            llm_calls = telemetry.calls_attempted
            calls_successful = telemetry.calls_successful
            calls_failed = telemetry.calls_failed
            input_tokens = sum(r.input_tokens or 0 for r in telemetry.call_records)
            output_tokens = sum(r.output_tokens or 0 for r in telemetry.call_records)
            repair_cost_usd = telemetry.repair_model_cost_usd
            phase1_wall_ms = telemetry.timings.end_to_end_ms
        blocks_payload.update(
            source_version=repair_result.source_version,
            published_version=repair_result.published_version,
            document_status=status,
            blocks=list(repair_result.blocks),
            headings=list(repair_result.headings),
            figures=repair_result.figure_descriptions,
            unresolved=unresolved,
            source_pages=sorted(source_pages),
            source_sha256=repair_result.source_sha256,
            image_counts=image_counts,
            image_requests_avoided=image_requests_avoided,
        )
    else:
        extracted = extractor.extract()
        markdown = extracted.content
        status = extracted.extraction_status
        blocks_payload.update(
            extension=extracted.extension,
            source_version=extracted.source_version,
            published_version=publication_version(
                document_id, extracted.source_version, markdown, extracted.ordered_blocks, {},
            ),
            extraction_status=status,
            blocks=list(extracted.ordered_blocks),
            native_structure=extracted.native_structure,
            unresolved=[{"kind": "extraction", "reason": reason} for reason in extracted.incomplete_reasons],
        )

    return {
        **_publish_artifacts(doc_output_dir, markdown, blocks_payload),
        "image_counts": image_counts,
        "image_requests_avoided": image_requests_avoided,
        "repair_cost_usd": repair_cost_usd,
        "phase1_wall_ms": phase1_wall_ms,
        "llm_calls": llm_calls,
        "calls_successful": calls_successful,
        "calls_failed": calls_failed,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def summarize_session_usage(summaries: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregate combined LLM calls and token usage across all processed documents."""
    llm_calls = sum(s.get("llm_calls", 0) for s in summaries)
    calls_successful = sum(s.get("calls_successful", 0) for s in summaries)
    calls_failed = sum(s.get("calls_failed", 0) for s in summaries)
    input_tokens = sum(s.get("input_tokens", 0) for s in summaries)
    output_tokens = sum(s.get("output_tokens", 0) for s in summaries)
    return {
        "documents": len(summaries),
        "llm_calls": llm_calls,
        "calls_successful": calls_successful,
        "calls_failed": calls_failed,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def orchestrate_phase1(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    files: list[Path] | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    workspace_id: str = "default",
    budget: Usage | None = None,
    deterministic_only: bool = False,
    hybrid: bool | str | None = None,
    save_images: bool | None = None,
    confidential: bool = False,
    aws_client: AWSClient | None = None,
    upload_service: DocumentUploadService | None = None,
    bedrock_factory: Callable[[], BedrockClient] | None = None,
    header_policy: HeaderPolicy = "auto",
    sheet_header_policies: Mapping[str | int, HeaderPolicy] | None = None,
    schema_authorized: bool = True,
    include_samples: bool = False,
) -> list[dict[str, Any]]:
    """Orchestrate Phase 1 for all selected files from data_dir and save outputs."""
    target_files = discover_files(data_dir=data_dir, files=files)
    if not target_files:
        logger.warning("orchestrate.no_files data_dir=%s", data_dir)
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    aws, uploader = aws_client, upload_service
    cache_path = output_dir / "uploaded_docs.json"
    upload_cache = _load_upload_cache(cache_path)

    summaries: list[dict[str, Any]] = []
    for file_path in target_files:
        logger.info("orchestrate.processing file=%s", file_path)
        if file_path.suffix.lower() in TABULAR_EXTENSIONS:
            summary = _process_local_dataset(
                file_path,
                output_dir,
                workspace_id,
                header_policy=header_policy,
                sheet_header_policies=sheet_header_policies,
                schema_authorized=schema_authorized,
                include_samples=include_samples,
            )
        else:
            aws = aws or AWSClient()
            uploader = uploader or DocumentUploadService(aws_client=aws)
            factory = bedrock_factory or (lambda: BedrockClient(aws.bedrock()))
            summary = process_document(
                file_path,
                output_dir=output_dir,
                workspace_id=workspace_id,
                aws_client=aws,
                upload_service=uploader,
                bedrock_factory=factory,
                budget=budget,
                deterministic_only=deterministic_only,
                hybrid=hybrid,
                save_images=save_images,
                confidential=confidential,
                upload_cache=upload_cache,
                upload_cache_path=cache_path,
            )
        summaries.append(summary)
        logger.info(
            "orchestrate.completed file=%s status=%s md=%s artifact=%s",
            file_path.name,
            summary["status"],
            summary["markdown_path"],
            summary.get("dataset_manifest_path") or summary["blocks_path"],
        )
    return summaries


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Extract local tabular datasets or upload, repair and chunk documents.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--files",
        type=Path,
        nargs="*",
        default=None,
        help="Specific file(s) to process",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--replay", type=Path, nargs="+", metavar="DOCUMENT_DIR",
                        help="Republish existing repaired.md and blocks.json without AWS calls")
    parser.add_argument("--source-pdfs", type=Path, nargs="+", metavar="PDF",
                        help="Optional local PDFs for verifying tables during replay")
    parser.add_argument("--workspace-id", default="default")
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction)
    parser.add_argument("--save-images", action=argparse.BooleanOptionalAction)
    parser.add_argument("--confidential", action="store_true")
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--max-cost-usd", default=None)
    parser.add_argument("--deterministic-only", action="store_true", help="Run deterministic repair only with zero LLM calls")
    parser.add_argument("--header-policy", choices=("auto", "first_row", "none"), default="auto")
    parser.add_argument(
        "--sheet-header-policy", action="append", default=[], metavar="SHEET=POLICY",
        help="Override header policy for an individual sheet (auto|first_row|none)",
    )
    parser.add_argument(
        "--schema-authorized", action=argparse.BooleanOptionalAction, default=True,
        help="Expose confirmed schema column names in dataset descriptors",
    )
    parser.add_argument("--include-samples", action="store_true", help="Include authorized sample rows in dataset descriptors")
    args = parser.parse_args(argv)

    sheet_header_policies: dict[str, HeaderPolicy] = {}
    for entry in args.sheet_header_policy:
        if "=" not in entry:
            parser.error(f"--sheet-header-policy must use SHEET=POLICY syntax, got {entry!r}")
        sheet_key, raw_policy = entry.rsplit("=", 1)
        if not sheet_key.strip() or raw_policy not in {"auto", "first_row", "none"}:
            parser.error(f"Invalid --sheet-header-policy {entry!r}; policy must be auto, first_row or none")
        sheet_header_policies[sheet_key.strip()] = cast(HeaderPolicy, raw_policy)

    budget = None
    if args.max_calls is not None or args.max_cost_usd is not None:
        budget = Usage(
            calls=args.max_calls if args.max_calls is not None else 1000,
            input_tokens=10_000_000,
            output_tokens=1_000_000,
            cost_usd=Decimal(args.max_cost_usd)
            if args.max_cost_usd is not None
            else Decimal("10.00"),
            image_requests=1000,
        )

    if args.replay:
        if args.files:
            parser.error("--replay and --files are mutually exclusive")
        pdfs = {path.stem: path for path in args.source_pdfs or ()}
        if len(pdfs) != len(args.source_pdfs or ()) or pdfs.keys() - {path.resolve().name for path in args.replay}:
            parser.error("--source-pdfs requires uniquely named PDFs that match the replay directories")
        summaries = [
            replay_document(path, args.output_dir / path.resolve().name, source_pdf=pdfs.get(path.resolve().name))
            for path in args.replay
        ]
        print(json.dumps(summaries, indent=2))
        return

    if args.source_pdfs:
        parser.error("--source-pdfs requires --replay")
    summaries = orchestrate_phase1(
        data_dir=args.data_dir,
        files=args.files,
        output_dir=args.output_dir,
        workspace_id=args.workspace_id,
        budget=budget,
        deterministic_only=args.deterministic_only,
        hybrid=args.hybrid,
        save_images=args.save_images,
        confidential=args.confidential,
        header_policy=cast(HeaderPolicy, args.header_policy),
        sheet_header_policies=sheet_header_policies or None,
        schema_authorized=args.schema_authorized,
        include_samples=args.include_samples,
    )
    session_totals = summarize_session_usage(summaries)
    print(json.dumps(summaries, indent=2))
    print(
        "\nSession Summary:"
        f"\n  Documents processed : {session_totals['documents']}"
        f"\n  LLM calls           : {session_totals['llm_calls']}"
        f" (ok={session_totals['calls_successful']}, failed={session_totals['calls_failed']})"
        f"\n  Input tokens        : {session_totals['input_tokens']}"
        f"\n  Output tokens       : {session_totals['output_tokens']}"
        f"\n  Combined tokens     : {session_totals['total_tokens']}"
    )


if __name__ == "__main__":
    main()
