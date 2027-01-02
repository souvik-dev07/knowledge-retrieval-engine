"""Compatibility adapter: old serving contracts, new evidence-grounded engine.

KRE5 mode intentionally bypasses legacy answer caches and never falls back to
legacy retrieval when a KRE5 source, snapshot or authorization check fails.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

from src.api.kre5_service import Kre5Service, ScopedAnswer, configured_store
from src.kre_core.phase5.contracts import AnswerDeliveryState
from src.schemas.contracts.boundary import CitationItem, QueryExecutionOutcome, StorageUnavailableError, WorkspaceAccessDeniedError
from src.schemas.contracts.location import DocumentLocation, SlideLocation, TableLocation, TextLineLocation


def build_kre5_service(repository=None) -> Kre5Service:
    from config import settings
    if str(settings.ENVIRONMENT).lower() in {"prod", "production"}:
        raise StorageUnavailableError("KRE5 local-store migration is not production-qualified")
    root = configured_store()
    if repository is None:
        from src.db.workspace_boundary_repo import get_workspace_boundary_repo
        repository = get_workspace_boundary_repo()
    return Kre5Service(root, repository, allow_cloud_pdf=os.getenv("KRE5_ENABLE_ODL", "false").lower() == "true")


def _citations(result: ScopedAnswer) -> list[CitationItem]:
    response = result.response
    items = {e.evidence_id: e for e in response.packet.verified_evidence}
    structured = {f"{s.dataset_id}:{s.sheet_id}": s for s in response.packet.structured_results if s.verified and s.direct_answer_eligible}
    out = []
    for c in response.citations:
        loc = c.locator
        if c.evidence_id in structured:
            sr = structured[c.evidence_id]
            location = DocumentLocation(page=int(loc["pdf_page_number"]),element_id=c.evidence_id) if loc.get("pdf_page_number") is not None else TableLocation(table_id=sr.dataset_id, row_id=None)
            snippet = json.dumps({"computed_values":sr.computed_values,"units":sr.units,"selection_digest":sr.selection_digest},default=str,ensure_ascii=False)
        else:
            e = items.get(c.evidence_id)
            if e is None or e.source_id != c.source_id or e.trust_level != "verified":
                raise StorageUnavailableError("Cannot map unverified citation to legacy contract")
            snippet = e.text
            if str(loc.get("kind", "")).startswith("pptx_") and loc.get("pdf_page_number") is not None:
                location = SlideLocation(slide_number=int(loc["pdf_page_number"]))
            elif loc.get("pdf_page_number") is not None:
                # Native PDF coordinates are bottom-left points, not the old
                # normalized top-left contract; omit rather than invent geometry.
                location = DocumentLocation(page=int(loc["pdf_page_number"]),element_id=c.evidence_id)
            elif loc.get("line_start") is not None:
                location = TextLineLocation(line_start=int(loc["line_start"]),line_end=int(loc.get("line_end") or loc["line_start"]))
            elif loc.get("sheet_id") is not None:
                location = TableLocation(table_id=c.source_id,row_id=loc.get("row_number"),column_id=loc.get("column_id"),sheet_name=loc.get("sheet_name"))
            else:
                raise StorageUnavailableError("Cannot map citation without physical or structured location")
        if not snippet.strip():
            raise StorageUnavailableError("Citation text is unavailable")
        out.append(CitationItem(evidence_id=c.evidence_id, source_id=c.source_id, source_version=1,
                                source_version_digest=c.source_version, snippet=snippet[:2048], location=location))
    return out


class Kre5BoundaryExecutionEngine:
    def __init__(self, service: Kre5Service):
        self.service = service

    def validate_cached_result(self, *args, **kwargs) -> bool:
        return False

    def recompute_query(self, workspace_id: str, query: Any, descriptor=None, table_store=None, auth_context=None, route="adaptive") -> QueryExecutionOutcome:
        if auth_context is None or auth_context.authorized_workspace_id != workspace_id:
            raise WorkspaceAccessDeniedError("Authenticated workspace context required")
        snapshot = getattr(descriptor,"snapshot_id", "snap_default")
        try:
            result = self.service.answer(auth_context, str(query), expected_generation=None if snapshot == "snap_default" else snapshot)
        except ValueError as exc:
            raise StorageUnavailableError("KRE5 request failed validation") from exc
        r = result.response
        verified = r.delivery_state is AnswerDeliveryState.VERIFIED_ANSWER and not r.invalid_citation_ids and not r.ungrounded_numbers
        citations = _citations(result) if verified else []
        return QueryExecutionOutcome(execution_id=str(uuid.uuid4()),status="SUCCESS" if verified else "INSUFFICIENT_COVERAGE",
            answer=r.answer_text,citations=tuple(citations),surviving_source_ids=tuple(result.source_metadata),tombstoned_source_ids=(),
            token_usage={"input_tokens":r.input_tokens,"output_tokens":r.output_tokens},execution_type="kre5",generation_calls=r.generation_calls)


def legacy_query_payload(result: ScopedAnswer) -> dict[str, Any]:
    r = result.response
    deliver = r.delivery_state in {AnswerDeliveryState.VERIFIED_ANSWER, AnswerDeliveryState.PARTIAL_ANSWER} and not r.invalid_citation_ids and not r.ungrounded_numbers
    verified_citations = _citations(result) if deliver else []
    citations = []
    for i,c in enumerate(verified_citations,1):
        source = result.source_metadata[c.source_id]
        citations.append({"id":i,"chunk_id":c.evidence_id,"document_id":c.source_id,
                          "document_filename":source.get("title",c.source_id),"source_format":source.get("source_format",""),
                          "text":c.snippet,"page_number":getattr(c.location,"page",None),"bounding_box":None,
                          "location_reference":c.location.model_dump_json()})
    return {"answer":r.answer_text if deliver or r.delivery_state in {AnswerDeliveryState.SOURCE_GUIDANCE,AnswerDeliveryState.CLARIFICATION_REQUIRED,AnswerDeliveryState.INSUFFICIENT_EVIDENCE} else "Could not deliver a verified answer.",
            "citations":citations,"delivery_state":r.delivery_state.value,"retrieval_path":"kre5","planned_path":"kre5","executed_path":"kre5",
            "confidence":0.0,"confidence_score":0.0,"latency_ms":r.latency_ms,"cached":False,"document_ids":list(result.source_metadata),
            "token_usage":{"input_tokens":r.input_tokens,"output_tokens":r.output_tokens},"latency_breakdown":r.stage_timings_ms}


def execute_legacy_query(request, authorization: str | None) -> dict[str, Any]:
    """Derive scope from the existing server auth registry, never client claims."""
    from fastapi import HTTPException
    from config import settings
    from src.security.auth import TestAuthRegistry, extract_bearer_token
    from src.db.workspace_boundary_repo import get_workspace_boundary_repo
    if os.getenv("KRE_AUTH_MODE", "").lower() != "test" or str(settings.ENVIRONMENT).lower() in {"production", "prod"}:
        raise HTTPException(status_code=503,detail="KRE5 migration requires a verified production identity adapter")
    token = extract_bearer_token(authorization)
    repo = get_workspace_boundary_repo()
    try:
        auth = TestAuthRegistry.resolve_caller(token=token,requested_workspace_id=request.workspace_id,workspace_repo=repo)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404,detail="Resource not found") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401,detail="Invalid authorization") from exc
    try:
        scoped = build_kre5_service(repo).answer(auth,request.query,source_ids=tuple(request.document_ids) if request.document_ids is not None else None)
        return legacy_query_payload(scoped)
    except WorkspaceAccessDeniedError as exc:
        raise HTTPException(status_code=404,detail="Resource not found") from exc
    except (StorageUnavailableError,LookupError,RuntimeError) as exc:
        raise HTTPException(status_code=503,detail="KRE5 evidence service unavailable") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400,detail="Invalid query request") from exc
