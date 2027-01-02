import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.kre_core.phase1.extractor import ExtractionEnvelope, Phase1Extractor, QualityStatus
from src.kre_core.phase1.tabular import HeaderPolicy
from src.kre_core.phase1.upload import SourceFormat, UploadService, ValidatedUpload

logger = logging.getLogger(__name__)

# --- Pipeline configuration ---
WORKSPACE_ID: str = "workspace_001"

# Pass exact file names only (no directory paths).
FILE_NAMES: list[str] = [
    "SEC-Form-10Q.pdf",
    "1706.03762v7.pdf",
    "2304.10557v6.pdf",
    "2501.09166v1.pdf",
    "2212.14776v3.pdf",
    "2412.20875v1.pdf",
]

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parents[1]
from src.kre_core.paths import data_root
DATA_DIR = data_root()
OUTPUT_DIR = BASE_DIR / "output" / "kre5"
UPLOAD_MANIFEST_FILE = OUTPUT_DIR / "uploaded_files.json"
LEGACY_MANIFEST_FILES = ("unseen_uploaded_files.json",)


def _validate_file_name(file_name: str) -> str:
    if not file_name or not file_name.strip():
        raise ValueError("File name must not be empty.")
    if "/" in file_name or "\\" in file_name or file_name in {".", ".."}:
        raise ValueError(f"Pass only the exact file name, not a path: {file_name!r}")
    return file_name.strip()


def _find_files_by_name(file_names: Sequence[str], root: Path = DATA_DIR) -> list[Path]:
    resolved_root = root.resolve()
    index: dict[str, list[Path]] = {}
    for path in resolved_root.rglob("*"):
        if path.is_file() and path.resolve().is_relative_to(resolved_root):
            index.setdefault(path.name, []).append(path)

    matched: list[Path] = []
    for raw_name in file_names:
        name = _validate_file_name(raw_name)
        hits = index.get(name, [])
        if not hits:
            raise FileNotFoundError(f"File not found in {resolved_root}: {name!r}")
        if len(hits) > 1:
            locations = ", ".join(str(p.relative_to(resolved_root)) for p in hits)
            raise ValueError(f"Multiple files named {name!r} found in data/: {locations}")
        matched.append(hits[0])
    return matched


def _load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in upload manifest: {manifest_path}") from exc

    documents = data.get("documents") if isinstance(data, dict) else None
    if not isinstance(documents, list):
        raise ValueError(f"Upload manifest {manifest_path} must contain a 'documents' list.")
    for item in documents:
        if not isinstance(item, dict):
            raise ValueError(f"Each manifest entry must be an object in {manifest_path}")
    return documents


def _save_manifest_atomic(records: list[dict[str, Any]], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps({"documents": records}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(manifest_path)


def _find_reusable_upload(
    validated: ValidatedUpload,
    primary_records: list[dict[str, Any]],
    fallback_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match an existing S3 upload by (workspace_id, content_hash) or legacy file_name."""
    all_records = primary_records + fallback_records
    # Exact match: same workspace_id AND same SHA-256 content_hash.
    for rec in all_records:
        if (
            rec.get("workspace_id") == validated.workspace_id
            and rec.get("content_hash") == validated.content_hash
            and rec.get("s3_bucket")
            and rec.get("s3_key")
        ):
            return rec

    # Legacy pre-Phase-1 entry: no workspace_id/content_hash stored yet, only adopt in default WS.
    if validated.workspace_id == WORKSPACE_ID:
        for rec in all_records:
            if (
                not rec.get("workspace_id")
                and not rec.get("content_hash")
                and rec.get("file_name") == validated.file_name
                and rec.get("s3_bucket")
                and rec.get("s3_key")
            ):
                return rec
    return None


def _upsert_manifest_record(records: list[dict[str, Any]], entry: dict[str, Any]) -> None:
    ws = entry.get("workspace_id")
    fname = entry.get("file_name")
    for idx, rec in enumerate(records):
        rec_ws = rec.get("workspace_id")
        if rec.get("file_name") == fname and (rec_ws == ws or rec_ws is None):
            records[idx] = entry
            return
    records.append(entry)


def _evidence_matches(upload: ValidatedUpload, artifact_dir: Path) -> bool:
    evidence_path = artifact_dir / "evidence.json"
    if not evidence_path.is_file():
        return False
    try:
        env = ExtractionEnvelope.load(evidence_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        env.workspace_id == upload.workspace_id
        and env.content_hash == upload.content_hash
        and env.quality_status is not QualityStatus.FAILED
        and all(Path(p).is_file() for p in env.artifacts.values())
    )


def run_phase_one(
    file_names: Sequence[str] = FILE_NAMES,
    *,
    workspace_id: str = WORKSPACE_ID,
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    manifest_path: Path | None = None,
    upload_to_s3: bool = True,
    use_llm: bool = True,
    use_textract: bool = True,
    save_images: bool = True,
    header_policy: HeaderPolicy = "first_row",
    include_samples: bool = False,
    force: bool = False,
    upload_service: UploadService | None = None,
    extractor: Phase1Extractor | None = None,
) -> dict[str, Any]:
    """Run Phase 1 (validate -> reuse/upload -> reuse/extract -> evidence.json)."""
    if not file_names:
        raise ValueError("FILE_NAMES is empty. Add exact file names to process.")

    files = _find_files_by_name(file_names, data_dir)
    resolved_manifest = manifest_path or (output_dir / UPLOAD_MANIFEST_FILE.name)
    records = _load_manifest_records(resolved_manifest)

    fallback_records: list[dict[str, Any]] = []
    if manifest_path is None:
        for extra_name in LEGACY_MANIFEST_FILES:
            fallback_records.extend(_load_manifest_records(output_dir / extra_name))

    uploader = upload_service or UploadService()
    phase1 = extractor or Phase1Extractor(upload_service=uploader)

    reused_uploads = 0
    new_uploads = 0
    reused_extractions = 0
    new_extractions = 0
    envelopes: list[ExtractionEnvelope] = []

    total = len(files)
    for idx, file_path in enumerate(files, start=1):
        logger.info("[Phase 1] (%d/%d) %s", idx, total, file_path.name)

        # Always validate locally first (magic bytes, size, SHA-256).
        local_upload = uploader.validate_and_upload(
            file_path,
            workspace_id=workspace_id,
            upload_to_s3=False,
        )

        # Check upload registry for reusable S3 reference (PDF always needs S3 for ODL Lambda).
        matched = None if force else _find_reusable_upload(local_upload, records, fallback_records)
        if matched is not None:
            upload = replace(
                local_upload,
                source_id=str(matched.get("source_id") or matched.get("document_id") or local_upload.source_id),
                s3_bucket=str(matched["s3_bucket"]),
                s3_key=str(matched["s3_key"]),
                s3_url=str(matched.get("s3_url") or f"s3://{matched['s3_bucket']}/{matched['s3_key']}"),
            )
            reused_uploads += 1
            logger.info("  Reused S3 upload: %s", upload.s3_url)
        elif upload_to_s3 or local_upload.source_format is SourceFormat.PDF:
            if not upload_to_s3 and local_upload.source_format is SourceFormat.PDF:
                raise ValueError(
                    f"PDF {file_path.name!r} has no cached S3 upload and --no-upload was passed."
                )
            upload = uploader.validate_and_upload(
                file_path,
                workspace_id=workspace_id,
                upload_to_s3=True,
            )
            new_uploads += 1
        else:
            upload = local_upload

        # Persist/upgrade manifest entry atomically after each file.
        entry = upload.to_dict()
        entry["document_id"] = upload.local_path.stem
        _upsert_manifest_record(records, entry)
        _save_manifest_atomic(records, resolved_manifest)

        # Reuse extraction if evidence.json matches (workspace_id, content_hash).
        artifact_dir = output_dir / upload.local_path.stem
        was_reused = (not force) and _evidence_matches(upload, artifact_dir)
        env = phase1.extract(
            upload,
            artifact_dir,
            header_policy=header_policy,
            include_samples=include_samples,
            use_llm=use_llm,
            use_textract=use_textract,
            save_images=save_images,
            reuse_existing=not force,
        )
        envelopes.append(env)
        if was_reused:
            reused_extractions += 1
        else:
            new_extractions += 1

    summary = {
        "workspace_id": workspace_id,
        "manifest_path": str(resolved_manifest),
        "total_files": total,
        "reused_uploads": reused_uploads,
        "new_uploads": new_uploads,
        "reused_extractions": reused_extractions,
        "new_extractions": new_extractions,
        "envelopes": envelopes,
    }
    logger.info(
        "[Phase 1] Done: %d file(s) | uploads=(reused=%d, new=%d) | extractions=(reused=%d, new=%d)",
        total,
        reused_uploads,
        new_uploads,
        reused_extractions,
        new_extractions,
    )
    return summary


def upload_only(
    file_names: Sequence[str] = FILE_NAMES,
    *,
    workspace_id: str = WORKSPACE_ID,
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    manifest_path: Path | None = None,
    force: bool = False,
    upload_service: UploadService | None = None,
) -> dict[str, Any]:
    """Stage --s3: validate files and reuse/upload them to S3, updating uploaded_files.json."""
    if not file_names:
        raise ValueError("FILE_NAMES is empty. Add exact file names to process.")

    files = _find_files_by_name(file_names, data_dir)
    resolved_manifest = manifest_path or (output_dir / UPLOAD_MANIFEST_FILE.name)
    records = _load_manifest_records(resolved_manifest)
    fallback_records: list[dict[str, Any]] = []
    if manifest_path is None:
        for extra_name in LEGACY_MANIFEST_FILES:
            fallback_records.extend(_load_manifest_records(output_dir / extra_name))

    uploader = upload_service or UploadService()
    reused = 0
    uploaded = 0
    for idx, file_path in enumerate(files, start=1):
        logger.info("[--s3] (%d/%d) %s", idx, len(files), file_path.name)
        local_upload = uploader.validate_and_upload(file_path, workspace_id=workspace_id, upload_to_s3=False)
        matched = None if force else _find_reusable_upload(local_upload, records, fallback_records)
        if matched is not None:
            upload = replace(
                local_upload,
                source_id=str(matched.get("source_id") or matched.get("document_id") or local_upload.source_id),
                s3_bucket=str(matched["s3_bucket"]),
                s3_key=str(matched["s3_key"]),
                s3_url=str(matched.get("s3_url") or f"s3://{matched['s3_bucket']}/{matched['s3_key']}"),
            )
            reused += 1
            logger.info("  Reused S3 upload: %s", upload.s3_url)
        else:
            upload = uploader.validate_and_upload(file_path, workspace_id=workspace_id, upload_to_s3=True)
            uploaded += 1

        entry = upload.to_dict()
        entry["document_id"] = upload.local_path.stem
        _upsert_manifest_record(records, entry)
        _save_manifest_atomic(records, resolved_manifest)

    logger.info("[--s3] Done: %d file(s) | reused=%d, new=%d", len(files), reused, uploaded)
    return {"manifest_path": str(resolved_manifest), "reused_uploads": reused, "new_uploads": uploaded}


def extract_pdfs_only(
    manifest_path: Path = UPLOAD_MANIFEST_FILE,
    *,
    output_dir: Path = OUTPUT_DIR,
    save_images: bool = True,
    extractor: Phase1Extractor | None = None,
) -> list[dict[str, str]]:
    """Stage --pdf: extract raw .md and .json one-by-one for PDFs in uploaded_files.json."""
    records = _load_manifest_records(manifest_path)
    if not records:
        raise FileNotFoundError(f"No records found in {manifest_path}. Run with --s3 first.")

    from src.kre_core.phase1.pdf.pdf_extractor import ODLDocumentRequest, ODLPdfExtractor

    pdf_records = [
        r for r in records
        if str(r.get("file_name", "")).lower().endswith(".pdf")
        or str(r.get("s3_key", "")).lower().endswith(".pdf")
    ]
    if not pdf_records:
        logger.info("[--pdf] No PDF entries in %s.", manifest_path)
        return []

    odl = extractor._get_pdf_extractor() if extractor is not None else ODLPdfExtractor()
    written: list[dict[str, str]] = []
    for idx, rec in enumerate(pdf_records, start=1):
        s3_bucket = str(rec.get("s3_bucket", ""))
        s3_key = str(rec.get("s3_key", ""))
        if not s3_bucket or not s3_key:
            raise ValueError(f"Manifest entry missing s3_bucket/s3_key: {rec!r}")
        doc_id = str(rec.get("document_id") or rec.get("source_id") or Path(s3_key).stem)
        stem = Path(str(rec.get("file_name") or s3_key)).stem
        logger.info("[--pdf] Extracting (%d/%d): %s...", idx, len(pdf_records), stem)
        resp = odl.parse_documents([ODLDocumentRequest(doc_id, s3_bucket, s3_key)], save_images=save_images)
        for res in resp.results:
            doc_dir = output_dir / stem
            doc_dir.mkdir(parents=True, exist_ok=True)
            md_path = doc_dir / f"{stem}.md"
            json_path = doc_dir / f"{stem}.json"
            md_path.write_text(res.markdown, encoding="utf-8")
            payload = res.to_dict()
            payload.pop("markdown", None)
            json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            written.append({"document_id": doc_id, "md": str(md_path), "json": str(json_path)})
            logger.info("[--pdf] Saved (%d/%d) -> %s, %s (odl_images=%d)", idx, len(pdf_records), md_path, json_path, len(res.image_s3_keys))
    return written


def repair_pdfs_only(
    output_dir: Path = OUTPUT_DIR,
    *,
    data_dir: Path = DATA_DIR,
    doc_stem: str | None = None,
    use_llm: bool = True,
    use_textract: bool = True,
) -> int:
    """Stage --repair: repair extracted PDF folders into repaired.md + repair_report.json."""
    from src.kre_core.phase1.pdf.repair_pipeline import PDFRepairPipeline

    if not output_dir.is_dir():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")
    doc_dirs = sorted(
        p for p in output_dir.iterdir()
        if p.is_dir()
        and (p / f"{p.name}.json").is_file()
        and (p / f"{p.name}.md").is_file()
        and (doc_stem is None or p.name == doc_stem)
    )
    if doc_stem is not None and not doc_dirs:
        raise FileNotFoundError(f"No extracted output folder found for {doc_stem!r}")

    pipeline = PDFRepairPipeline(use_llm=use_llm, use_textract=use_textract, upload_crops_to_s3=use_llm)
    for doc_dir in doc_dirs:
        pdf_path = next(
            (p for p in data_dir.rglob(f"{doc_dir.name}.pdf") if p.is_file() and p.resolve().is_relative_to(data_dir.resolve())),
            None,
        )
        pipeline.repair_document(doc_dir, pdf_path=pdf_path)
    logger.info("[--repair] Done: repaired %d PDF(s).", len(doc_dirs))
    return len(doc_dirs)


def run_phase_two(
    *,
    workspace_id: str = WORKSPACE_ID,
    output_dir: Path = OUTPUT_DIR,
    phase2_dir: Path | None = None,
    doc_stem: str | None = None,
) -> dict[str, Any]:
    """Run Phase 2 offline indexing (normalize, chunk, BM25, graph, Knowledge Map; zero paid calls)."""
    from src.kre_core.phase2 import JsonVectorStore, Phase2Pipeline

    store_dir = phase2_dir or (output_dir / "phase2_v3")
    pipe = Phase2Pipeline(store_dir, vector_store=JsonVectorStore(store_dir), qdrant_status="local_json")
    doc_dirs = sorted(
        p for p in output_dir.iterdir()
        if p.is_dir()
        and p.name not in {"phase2", "phase2_v2", "phase2_v3"}
        and (p / f"{p.name}.json").is_file()
        and (doc_stem is None or p.name == doc_stem)
    )
    if doc_stem is not None and not doc_dirs:
        raise FileNotFoundError(f"No Phase 1 artifact folder found for {doc_stem!r} in {output_dir}")

    ingested: list[dict[str, Any]] = []
    for doc_dir in doc_dirs:
        res = pipe.ingest_phase1_dir(doc_dir, workspace_id=workspace_id)
        ingested.append({
            "source_id": res.source_id,
            "generation": res.generation,
            "chunks": res.chunk_count,
        })
        logger.info("[Phase 2] Ingested %s -> source_id=%s gen=%s", doc_dir.name, res.source_id, res.generation)

    reader = pipe.reader(workspace_id)
    summary = {
        "workspace_id": workspace_id,
        "phase2_dir": str(store_dir),
        "generation": reader.snapshot.generation if reader.snapshot else None,
        "ingested_count": len(ingested),
        "ingested": ingested,
    }
    logger.info("[Phase 2] Done: %d document(s) in workspace=%s (gen=%s)", len(ingested), workspace_id, summary["generation"])
    return summary


def run_phase_three(
    query: str,
    *,
    workspace_id: str = WORKSPACE_ID,
    output_dir: Path = OUTPUT_DIR,
    phase2_dir: Path | None = None,
    fusion_policy: str = "union_budget_interleave",
    enable_graph: bool = True,
    top_k: int = 10,
    emit_json: bool = False,
) -> dict[str, Any]:
    """Run Phase 3 Slice 3 retrieval & structured execution (zero paid calls, no generative answer)."""
    from src.kre_core.phase2 import JsonVectorStore, Phase2Pipeline
    from src.kre_core.phase3 import Phase3Slice3Engine, Slice3QueryRequest
    from src.kre_core.phase3.router import load_registered_datasets_from_reader

    if not query or not query.strip():
        raise ValueError("Provide a non-empty --query string for --phase3.")
    store_dir = phase2_dir or (output_dir / "phase2_v3")
    pipe = Phase2Pipeline(store_dir, vector_store=JsonVectorStore(store_dir), qdrant_status="local_json")
    try:
        reg_ds, vidx = load_registered_datasets_from_reader(pipe.reader(workspace_id))
    except (PermissionError, LookupError, ValueError, RuntimeError):
        reg_ds, vidx = (), None
    eng = Phase3Slice3Engine(pipe.reader, registered_datasets=reg_ds, value_index=vidx)
    res = eng.execute(
        Slice3QueryRequest(
            workspace_id=workspace_id,
            query=query.strip(),
            top_k=top_k,
            fusion_policy=fusion_policy,  # type: ignore[arg-type]
            enable_graph_context=enable_graph,
            selective_graph=True,
        )
    )
    payload = {
        "status": res.status.value,
        "workspace_id": res.workspace_id,
        "pinned_generation": res.pinned_generation,
        "query": res.query,
        "complete_coverage": res.complete_coverage,
        "semantic_verified": res.semantic_verified,
        "delivery_scope": res.delivery_scope,
        "total_primary_evidence": res.total_primary_evidence,
        "total_dependency_context": res.total_dependency_context,
        "total_dropped_primary": res.total_dropped_primary,
        "elapsed_ms": res.total_elapsed_ms,
        "provider_calls": res.provider_calls,
        "tokens_used": res.tokens_used,
        "requirements": [
            {
                "id": rr.requirement_id,
                "capability": rr.capability,
                "status": rr.status,
                "dense_status": rr.dense_status,
                "primary_count": len(rr.primary_evidence),
                "dependency_count": len(rr.dependency_context),
                "top_citations": [
                    {
                        "source_id": ev.citation.source_id,
                        "page": ev.citation.locator.get("pdf_page_number"),
                        "evidence_id": ev.citation.evidence_id,
                        "trust_level": ev.citation.trust_level,
                    }
                    for ev in rr.primary_evidence[:3]
                ],
            }
            for rr in res.requirement_results
        ],
    }
    if emit_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        logger.info(
            "[Phase 3] status=%s ws=%s gen=%s reqs=%d primary=%d deps=%d dropped=%d elapsed=%.2fms",
            payload["status"], payload["workspace_id"], payload["pinned_generation"],
            len(payload["requirements"]), payload["total_primary_evidence"],
            payload["total_dependency_context"], payload["total_dropped_primary"], payload["elapsed_ms"],
        )
    return payload


def run_phase_four(
    query: str,
    *,
    workspace_id: str = WORKSPACE_ID,
    output_dir: Path = OUTPUT_DIR,
    phase2_dir: Path | None = None,
    fusion_policy: str = "union_budget_interleave",
    enable_graph: bool = True,
    enable_recovery: bool = True,
    top_k: int = 10,
    token_budget: int = 4000,
    emit_json: bool = False,
) -> dict[str, Any]:
    """Run Phase 4 deterministic evidence verification and packet prep (zero paid calls)."""
    from src.kre_core.phase2 import JsonVectorStore, Phase2Pipeline
    from src.kre_core.phase3.router import load_registered_datasets_from_reader
    from src.kre_core.phase4 import Phase4VerificationRequest, Phase4VerifierEngine

    if not query or not query.strip():
        raise ValueError("Provide a non-empty --query string for --phase4.")
    store_dir = phase2_dir or (output_dir / "phase2_v3")
    pipe = Phase2Pipeline(store_dir, vector_store=JsonVectorStore(store_dir), qdrant_status="local_json")
    try:
        reg_ds, vidx = load_registered_datasets_from_reader(pipe.reader(workspace_id))
    except (PermissionError, LookupError, ValueError, RuntimeError):
        reg_ds, vidx = (), None
    engine = Phase4VerifierEngine(pipe.reader, registered_datasets=reg_ds, value_index=vidx)
    pkt = engine.verify(
        Phase4VerificationRequest(
            workspace_id=workspace_id,
            query=query.strip(),
            top_k=top_k,
            token_budget=token_budget,
            fusion_policy=fusion_policy,
            enable_graph_context=enable_graph,
            selective_graph=True,
            enable_recovery=enable_recovery,
            enable_semantic_verifier=False,
        )
    )
    payload = {
        "packet_version": pkt.packet_version,
        "workspace_id": pkt.workspace_id,
        "pinned_generation": pkt.pinned_generation,
        "live_generation": pkt.live_generation,
        "query": pkt.query,
        "decision": pkt.decision.value,
        "delivery_mode": pkt.delivery_mode,
        "ready_for_phase5": pkt.ready_for_phase5,
        "unresolved_contradiction_count": pkt.unresolved_contradiction_count,
        "abstention_reason": pkt.abstention_reason,
        "clarification_prompt": pkt.clarification_prompt,
        "verified_count": len(pkt.verified_evidence),
        "dependency_count": len(pkt.dependency_context),
        "structured_count": len(pkt.structured_results),
        "inspection_only_count": len(pkt.inspection_only_evidence),
        "rejected_count": len(pkt.rejected_or_excluded),
        "contradictions_count": len(pkt.contradictions),
        "unmet_requirement_ids": list(pkt.unmet_requirement_ids),
        "warnings": list(pkt.warnings),
        "estimated_tokens": pkt.estimated_tokens,
        "token_budget": pkt.token_budget,
        "truncated": pkt.truncated,
        "recovery_attempted": pkt.recovery.attempted,
        "recovered_count": len(pkt.recovery.recovered_evidence_ids),
        "semantic_provider_used": pkt.semantic_provider_used,
        "elapsed_ms": pkt.telemetry.total_elapsed_ms,
        "citation_manifest": list(pkt.citation_manifest[:10]),
    }
    if emit_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        logger.info(
            "[Phase 4] decision=%s ready=%s ws=%s gen=%s verified=%d insp=%d rej=%d ctr=%d tokens=%d/%d elapsed=%.2fms",
            payload["decision"], payload["ready_for_phase5"], payload["workspace_id"], payload["pinned_generation"],
            payload["verified_count"], payload["inspection_only_count"], payload["rejected_count"],
            payload["contradictions_count"], payload["estimated_tokens"], payload["token_budget"], payload["elapsed_ms"],
        )
    return payload


def run_phase_five(
    query: str,
    *,
    workspace_id: str = WORKSPACE_ID,
    output_dir: Path = OUTPUT_DIR,
    phase2_dir: Path | None = None,
    fusion_policy: str = "union_budget_interleave",
    enable_graph: bool = True,
    enable_recovery: bool = True,
    top_k: int = 10,
    token_budget: int = 4000,
    emit_json: bool = False,
) -> dict[str, Any]:
    """Run Phase 5 grounded answer engine (zero paid calls by default; structured answers bypass LLM)."""
    from src.kre_core.phase2 import JsonVectorStore, Phase2Pipeline
    from src.kre_core.phase3.router import load_registered_datasets_from_reader
    from src.kre_core.phase5 import AnswerRequest, Phase5AnswerEngine

    if not query or not query.strip():
        raise ValueError("Provide a non-empty --query string for --phase5.")
    store_dir = phase2_dir or (output_dir / "phase2_v3")
    pipe = Phase2Pipeline(store_dir, vector_store=JsonVectorStore(store_dir), qdrant_status="local_json")
    try:
        reg_ds, vidx = load_registered_datasets_from_reader(pipe.reader(workspace_id))
    except (PermissionError, LookupError, ValueError, RuntimeError):
        reg_ds, vidx = (), None
    engine = Phase5AnswerEngine(pipe.reader, registered_datasets=reg_ds, value_index=vidx)
    resp = engine.answer(
        AnswerRequest(
            workspace_id=workspace_id,
            query=query.strip(),
            top_k=top_k,
            token_budget=token_budget,
            fusion_policy=fusion_policy,
            enable_graph_context=enable_graph,
            selective_graph=True,
            enable_recovery=enable_recovery,
            enable_answer_generation=False,
        )
    )
    payload = {
        "response_version": resp.response_version,
        "workspace_id": resp.workspace_id,
        "pinned_generation": resp.pinned_generation,
        "status": resp.status.value,
        "answer_mode": resp.answer_mode,
        "delivery_mode": resp.delivery_mode,
        "decision": resp.decision,
        "answer_text": resp.answer_text,
        "citations_count": len(resp.citations),
        "invalid_citation_ids": list(resp.invalid_citation_ids),
        "ungrounded_numbers": list(resp.ungrounded_numbers),
        "warnings": list(resp.warnings),
        "provider_calls": resp.provider_calls,
        "latency_ms": resp.latency_ms,
    }
    if emit_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        logger.info(
            "[Phase 5] status=%s mode=%s delivery=%s cits=%d calls=%d elapsed=%.2fms",
            payload["status"], payload["answer_mode"], payload["delivery_mode"],
            payload["citations_count"], payload["provider_calls"], payload["latency_ms"],
        )
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KRE backend multi-phase pipeline (Phase 1 ingestion, Phase 2 indexing, Phase 3 retrieval, Phase 4 verification)."
    )
    parser.add_argument("--phase1", "--phase-one", dest="phase1", action="store_true", help="Run Phase 1 (all document types).")
    parser.add_argument("--phase2", "--phase-two", dest="phase2", action="store_true", help="Run Phase 2 offline indexing (no paid calls).")
    parser.add_argument("--phase3", "--phase-three", dest="phase3", action="store_true", help="Run Phase 3 Slice 3 retrieval (no paid calls).")
    parser.add_argument("--phase4", "--phase-four", dest="phase4", action="store_true", help="Run Phase 4 deterministic evidence verification (no paid calls).")
    parser.add_argument("--phase5", "--phase-five", dest="phase5", action="store_true", help="Run Phase 5 grounded answer engine (zero paid calls by default).")
    parser.add_argument("--workspace", default=WORKSPACE_ID, help="Workspace ID for Phase 1/2/3/4.")
    parser.add_argument("--phase2-dir", default=None, help="Optional Phase 2 store directory (default: src/output/phase2_v3).")
    parser.add_argument("--query", default="", help="User query string for --phase3 or --phase4.")
    parser.add_argument("--fusion-policy", default="union_budget_interleave", choices=("union_budget_interleave", "reserved_union_rrf", "typed_lanes", "rrf_legacy"), help="Candidate fusion policy for --phase3/--phase4.")
    parser.add_argument("--no-graph", action="store_true", help="Disable selective graph resolution for --phase3/--phase4.")
    parser.add_argument("--no-recovery", action="store_true", help="Disable bounded deterministic recovery for --phase4.")
    parser.add_argument("--token-budget", type=int, default=4000, help="EvidencePacket token budget for --phase4.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output for --phase3/--phase4.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k primary candidates per requirement for --phase3/--phase4.")
    parser.add_argument("--all", action="store_true", help="Run full Phase 1 pipeline for all document types.")
    parser.add_argument("--s3", action="store_true", help="Phase 1 stage: only validate & upload FILE_NAMES to S3.")
    parser.add_argument("--pdf", action="store_true", help="Phase 1 stage: only extract PDFs listed in uploaded_files.json.")
    parser.add_argument("--repair", action="store_true", help="Phase 1 stage: only repair extracted PDF folders.")
    parser.add_argument("--doc", default=None, help="Optional document stem for --repair or --phase2 (e.g. 1706.03762v7).")
    parser.add_argument("--no-llm", action="store_true", help="Skip Bedrock/Textract calls during Phase 1 PDF repair.")
    parser.add_argument("--no-upload", action="store_true", help="Do not upload new files to S3 (reuse cached S3 or local CSV/TXT).")
    parser.add_argument("--force", action="store_true", help="Ignore cached uploads and extractions.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    p2_dir = Path(args.phase2_dir) if args.phase2_dir else None

    if args.phase2:
        run_phase_two(workspace_id=args.workspace, output_dir=OUTPUT_DIR, phase2_dir=p2_dir, doc_stem=args.doc)
    if args.phase3:
        run_phase_three(
            args.query,
            workspace_id=args.workspace,
            output_dir=OUTPUT_DIR,
            phase2_dir=p2_dir,
            fusion_policy=args.fusion_policy,
            enable_graph=not args.no_graph,
            top_k=args.top_k,
            emit_json=args.json,
        )
    if args.phase4:
        run_phase_four(
            args.query,
            workspace_id=args.workspace,
            output_dir=OUTPUT_DIR,
            phase2_dir=p2_dir,
            fusion_policy=args.fusion_policy,
            enable_graph=not args.no_graph,
            enable_recovery=not args.no_recovery,
            top_k=args.top_k,
            token_budget=args.token_budget,
            emit_json=args.json,
        )
    if args.phase5:
        run_phase_five(
            args.query,
            workspace_id=args.workspace,
            output_dir=OUTPUT_DIR,
            phase2_dir=p2_dir,
            fusion_policy=args.fusion_policy,
            enable_graph=not args.no_graph,
            enable_recovery=not args.no_recovery,
            top_k=args.top_k,
            token_budget=args.token_budget,
            emit_json=args.json,
        )

    has_substage = args.s3 or args.pdf or args.repair
    if has_substage and not args.all:
        if args.s3:
            upload_only(FILE_NAMES, workspace_id=WORKSPACE_ID, force=args.force)
        if args.pdf:
            extract_pdfs_only(UPLOAD_MANIFEST_FILE, output_dir=OUTPUT_DIR)
        if args.repair:
            repair_pdfs_only(
                OUTPUT_DIR,
                doc_stem=args.doc,
                use_llm=not args.no_llm,
                use_textract=not args.no_llm,
            )
        return 0

    if args.phase1 or args.all or not (args.phase2 or args.phase3 or args.phase4 or args.phase5):
        run_phase_one(
            FILE_NAMES,
            workspace_id=WORKSPACE_ID,
            upload_to_s3=not args.no_upload,
            use_llm=not args.no_llm,
            use_textract=not args.no_llm,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
