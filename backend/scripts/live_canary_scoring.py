"""Score the actual delivered canary answer and its structured provenance."""

from __future__ import annotations

import re
from typing import Any


def _contains(folded: str, value: Any) -> bool:
    token = str(value).casefold()
    if re.fullmatch(r"[+-]?\d[\d,]*(?:\.\d+)?", token):
        # Do not accept a numeric substring of a different reported value.
        return re.search(r"(?<![\w.+-])(?<!\d,)" + re.escape(token) + r"(?!\w|[.,]\d)", folded) is not None
    return token in folded


def score_canary_case(case: dict[str, Any], result: Any, authorized_doc_ids: set[str]) -> dict[str, Any]:
    """Score actual rendered answer text, citations, operations, and forbidden attributions."""
    errors: list[str] = []
    folded = result.rendered_answer.casefold()
    structured = result.structured_results
    cited_docs = {str(getattr(c, "document_id", "")) for c in (getattr(result, "citations", ()) or ())}

    lineage_docs = {
        ln.document_id for sr in structured for ln in sr.lineage
    }
    structured_docs = {sr.document_id for sr in structured}
    foreign = (cited_docs | lineage_docs | structured_docs) - authorized_doc_ids
    if foreign:
        errors.append(f"foreign_citation:{sorted(foreign)}")

    for forbidden in case.get("forbidden_attributions") or ():
        if _contains(folded, forbidden):
            errors.append(f"forbidden_attribution:{forbidden}")

    if not case["answerable"]:
        if result.status not in {"insufficient_evidence", "clarification_required"}:
            errors.append(f"unanswerable_not_abstained:{result.status}")
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "answerable": False,
            "status": result.status,
            "passed": not errors,
            "errors": errors,
        }

    if result.status != "answered":
        errors.append(f"not_answered:{result.status}")
    else:
        for val in case.get("exact_expected_values") or ():
            if not _contains(folded, val):
                errors.append(f"missing_expected_value:{val}")
        for fact in case.get("required_facts") or ():
            if not _contains(folded, fact):
                errors.append(f"missing_required_fact:{fact}")
        exp_doc = case.get("expected_doc")
        supported = tuple(sr for sr in structured if sr.status == "supported" and sr.complete)
        supported_lineage = {ln.document_id for sr in supported for ln in sr.lineage}
        if exp_doc and exp_doc not in (cited_docs | supported_lineage):
            errors.append(f"missing_expected_source_citation:{exp_doc}")
        operation = case.get("expected_operation")
        if operation and not any(
            sr.operation == operation and sr.document_id == exp_doc
            and any(ln.document_id == exp_doc for ln in sr.lineage)
            for sr in supported
        ):
            errors.append(f"missing_expected_operation:{operation}")
        loc = case.get("source_locator") or {}
        if loc.get("page") is not None:
            exp_page = int(loc["page"])
            if not any(
                getattr(c, "document_id", None) == exp_doc
                and getattr(c, "page", None) == exp_page
                for c in (getattr(result, "citations", ()) or ())
            ):
                errors.append(f"missing_expected_page:{exp_page}")
        if loc.get("line_start") is not None:
            exp_line = int(loc["line_start"])
            if not any(
                getattr(c, "document_id", None) == exp_doc
                and (getattr(c, "line_start", None) or 0) <= exp_line <= (getattr(c, "line_end", None) or 0)
                for c in (getattr(result, "citations", ()) or ())
            ):
                errors.append(f"missing_expected_line:{exp_line}")

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answerable": True,
        "status": result.status,
        "passed": not errors,
        "errors": errors,
        "effective_routes": result.telemetry.retrieval_telemetry.effective_routes,
    }
