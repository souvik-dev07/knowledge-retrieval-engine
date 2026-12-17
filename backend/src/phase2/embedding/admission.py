"""Version-bound evidence admission and upstream artifact verification."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from phase2.embedding.contracts import ApprovedInputGate, EvidenceRejectionSet
from phase2.embedding.sanitization import body_without_heading_prefix, sanitize_admitted_record

_GARBLED_KRUTIDEV_RE = re.compile(r"(?:fjiksVZ|rFkk|Hkkjr\s+ljdkj|¶yksj|fgUnqLrku)")
_WORD_RE = re.compile(r"[^\W\d_]{2,}|[A-Za-z0-9]{2,}")
_FORMULA_OP_RE = re.compile(r"[=+\-*/^_\\()]")

STRUCTURAL_EXCLUSION_REASONS = frozenset({
    "canonical_container",
    "standalone_caption",
    "unsupported_evidence_type",
    "source_display_component",
    "source_figure_component",
    "proof_end_symbol",
    "source_figure_axis",
    "source_table_component",
    "source_list_consumed_by_repair",
    "grouped_source_fragment",
    "empty_workbook_sheet",
})


@dataclass(frozen=True, slots=True)
class AdmissionSummary:
    """Result of screening eligible and unresolved inputs for a single document."""

    admitted_pairs: list[tuple[dict[str, Any], str]]
    by_type: dict[str, dict[str, int]]
    admission_reasons: dict[str, int]
    rejection_reasons: dict[str, int]
    unresolved_reasons: dict[str, int]
    structural_exclusions_count: int
    genuine_unresolved_count: int
    source_verified_count: int
    auto_admitted_count: int
    rejected_count: int
    pending_review_count: int


def evaluate_evidence_admission(rec: dict[str, Any]) -> tuple[bool, str]:
    """Evidence-type-specific automated admission check using provenance, integrity, and body quality."""
    text = str(rec.get("text", ""))
    if not text.strip():
        return False, "policy_empty_text"
    if "\ufffd" in text:
        return False, "policy_replacement_char"

    src = rec.get("source", {})
    if not src.get("source_version") or not src.get("published_version"):
        return False, "policy_missing_provenance"

    body = body_without_heading_prefix(rec)
    if _GARBLED_KRUTIDEV_RE.search(body):
        return False, "policy_garbled_body_text"

    kind = str(rec.get("type", ""))
    if kind == "table":
        non_empty_cells = [c for c in re.findall(r'"text":"([^"]*)"', body) if c.strip()]
        if '"text":' in body and len(non_empty_cells) < 2:
            return False, "policy_sparse_fragment_table"
        return True, "auto_admitted_table"

    if kind == "formula":
        if not _FORMULA_OP_RE.search(body):
            return False, "policy_invalid_formula_body"
        return True, "auto_admitted_formula"

    if kind == "figure":
        if len(_WORD_RE.findall(body)) < 4 or "unreadable" in body.casefold():
            return False, "policy_insufficient_figure_description"
        return True, "auto_admitted_figure"

    if kind == "dataset_schema":
        if "Column " not in body and "Data rows:" not in body:
            return False, "policy_invalid_dataset_schema"
        return True, "auto_admitted_dataset_schema"

    if kind in ("narrative", "code", "caption"):
        if len(_WORD_RE.findall(body)) < 2:
            return False, "policy_insufficient_body_tokens"
        return True, f"auto_admitted_{kind}"

    return False, "policy_unsupported_type"


def load_document_rejections(doc_dir: Path) -> EvidenceRejectionSet:
    """Load optional per-document version-bound rejection metadata."""
    rej_path = doc_dir / "evidence_rejections.json"
    if not rej_path.is_file():
        return EvidenceRejectionSet.empty()
    raw = json.loads(rej_path.read_text(encoding="utf-8"))
    return EvidenceRejectionSet.from_records(raw.get("rejections", []))


def load_verified_document_inputs(doc_dir: Path) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load the verified manifest digest and its eligible and excluded inputs."""
    manifest_sha, eligible, unresolved, _ = load_document_admission_inputs(doc_dir)
    return manifest_sha, eligible, unresolved


def load_document_admission_inputs(
    doc_dir: Path,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], tuple[str, ...]]:
    """Load embedding_inputs.json and verify upstream qualification and canonical digests."""
    emb_path = doc_dir / "embedding_inputs.json"
    qual_path = doc_dir / "qualification.json"
    if not emb_path.is_file():
        raise ValueError(f"missing_upstream_artifacts:{doc_dir.name}")
    raw_bytes = emb_path.read_bytes()
    manifest_sha = sha256(raw_bytes).hexdigest()
    if qual_path.is_file():
        q_data = json.loads(qual_path.read_text(encoding="utf-8"))
        if q_data.get("manifest_sha256") != manifest_sha:
            raise ValueError(f"qualification_manifest_mismatch:{doc_dir.name}")
    e_data = json.loads(raw_bytes)
    ca = e_data.get("canonical_artifact", {})
    chunked_path = doc_dir / "chunked.json"
    if chunked_path.is_file():
        if sha256(chunked_path.read_bytes()).hexdigest() != ca.get("sha256"):
            raise ValueError(f"canonical_artifact_digest_mismatch:{doc_dir.name}")
    elif ca.get("integrity") == "upstream_digests_verified":
        raise ValueError(f"missing_canonical_chunked:{doc_dir.name}")
    inputs = e_data.get("inputs", [])
    eligible = [r for r in inputs if r.get("status") == "eligible"]
    unresolved = [r for r in inputs if r.get("status") != "eligible"]
    # Offline visual gaps can have no canonical block or excluded input.
    coverage_blockers = tuple(sorted({
        issue["reason"] for issue in e_data.get("canonical_issues", ())
        if issue.get("reason") in {"offline_visual_layout_unverified", "offline_pdf_text_layer_missing"}
    }))
    return manifest_sha, eligible, unresolved, coverage_blockers


def admit_document_inputs(
    doc_name: str,
    manifest_sha: str,
    eligible: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    *,
    gate: ApprovedInputGate | None = None,
    rejections: EvidenceRejectionSet | None = None,
    require_manual_gate: bool = False,
) -> AdmissionSummary:
    """Screen eligible and unresolved inputs into admitted, rejected, unresolved, or pending review."""
    by_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {"source_verified": 0, "auto_admitted": 0, "rejected": 0, "structural_excluded": 0, "unresolved": 0, "pending_review": 0},
    )
    admission_reasons: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    unresolved_reasons: Counter[str] = Counter()
    structural_excl_cnt = 0
    genuine_unres_cnt = 0

    for rec in unresolved:
        tp = str(rec.get("type", "unknown"))
        reason = str(rec.get("reason") or "unresolved_upstream")
        unresolved_reasons[reason] += 1
        if reason in STRUCTURAL_EXCLUSION_REASONS:
            structural_excl_cnt += 1
            by_type[tp]["structural_excluded"] += 1
        else:
            genuine_unres_cnt += 1
            by_type[tp]["unresolved"] += 1

    admitted_pairs: list[tuple[dict[str, Any], str]] = []
    source_verified_cnt = 0
    auto_admitted_cnt = 0
    rejected_cnt = 0
    pending_review_cnt = 0

    for rec in eligible:
        rid = str(rec["id"])
        tp = str(rec.get("type", "unknown"))
        text = str(rec.get("text", ""))
        csha = rec.get("content_sha256")
        if not csha or sha256(text.encode("utf-8")).hexdigest() != csha:
            raise ValueError(f"content_sha256_mismatch:{rid}")

        rej_reason = rejections.match_reason(rec) if rejections is not None else None
        if rej_reason is None and gate is not None:
            rej_reason = gate.rejections.match_reason(rec)
        if rej_reason is not None:
            rejected_cnt += 1
            by_type[tp]["rejected"] += 1
            rejection_reasons[rej_reason] += 1
            continue

        if gate is not None and rid in gate.approved_by_id:
            pin = gate.approved_by_id[rid]
            if pin.document != doc_name:
                raise ValueError(f"approval_document_mismatch:{rid}")
            if pin.manifest_sha256 != manifest_sha:
                raise ValueError(f"stale_manifest_approval:{rid}")
            if csha != pin.content_sha256:
                raise ValueError(f"stale_content_approval:{rid}")
            src = rec.get("source", {})
            if str(src.get("source_version", "")) != pin.source_version:
                raise ValueError(f"stale_source_version_approval:{rid}")
            if str(src.get("published_version", "")) != pin.published_version:
                raise ValueError(f"stale_published_version_approval:{rid}")

        ok, policy_reason = evaluate_evidence_admission(rec)
        if not ok:
            rejected_cnt += 1
            by_type[tp]["rejected"] += 1
            rejection_reasons[policy_reason] += 1
            continue

        if gate is not None and rid in gate.approved_by_id:
            admitted_rec = {**rec, "original_content_sha256": csha, "sanitized": False}
            admitted_pairs.append((admitted_rec, "source_verified"))
            source_verified_cnt += 1
            by_type[tp]["source_verified"] += 1
            admission_reasons["source_verified"] += 1
            continue

        if require_manual_gate:
            pending_review_cnt += 1
            by_type[tp]["pending_review"] += 1
            continue

        sanitized_text, sanitized_sha, clean_hp, was_sanitized = sanitize_admitted_record(rec)
        admitted_rec = {
            **rec,
            "text": sanitized_text,
            "content_sha256": sanitized_sha,
            "original_content_sha256": csha,
            "sanitized": was_sanitized,
            "source": {**rec.get("source", {}), "heading_path": clean_hp},
        }
        admitted_pairs.append((admitted_rec, "auto_admitted"))
        auto_admitted_cnt += 1
        by_type[tp]["auto_admitted"] += 1
        admission_reasons[policy_reason] += 1

    return AdmissionSummary(
        admitted_pairs=admitted_pairs,
        by_type=dict(by_type),
        admission_reasons=dict(admission_reasons),
        rejection_reasons=dict(rejection_reasons),
        unresolved_reasons=dict(unresolved_reasons),
        structural_exclusions_count=structural_excl_cnt,
        genuine_unresolved_count=genuine_unres_cnt,
        source_verified_count=source_verified_cnt,
        auto_admitted_count=auto_admitted_cnt,
        rejected_count=rejected_cnt,
        pending_review_count=pending_review_cnt,
    )
