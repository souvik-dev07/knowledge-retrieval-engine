"""Normalize Phase 1 artifacts (evidence.json or frozen PDF dirs) into CanonicalDocument."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .contracts import (
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    compute_evidence_id,
    compute_source_doc_id,
)
from .outline import (
    extract_pdf_outline,
    is_figure_label_heading,
    is_probable_table_header_heading,
    match_outline_heading,
)
from .source_resolver import (
    AuthorizedSourceRecord,
    SourceResolutionResult,
    resolve_authorized_pdf,
    sha256_file_full,
)

__all__ = [
    "NormalizationError",
    "normalize_phase1_dir",
]

_PAGE_MARKER_RE = re.compile(r"^<!--\s*page:\s*(\d+)\s*(?:\|\s*layout:\s*([^>]+?))?\s*-->$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_IMG_URL_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)]+)\)")
_CAPTION_RE = re.compile(r"^(?:\*\*Original caption:\*\*\s*)?(?:figure|fig\.?|table)\s+\d+[:.\s–-]", re.IGNORECASE)
_AI_DESC_RE = re.compile(r"^\*\*AI-generated visual description(?:\s*\(full-page fallback\))?:\*\*\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_FOOTNOTE_RE = re.compile(r"^\d{1,2}[A-Z][a-z]")
_CHATTER_RE = re.compile(
    r"(?i)(blocked by our content filters?|content filter|i cannot (?:assist|process|describe|view|transcribe|fulfill)|"
    r"i am unable to|i'm unable to|i apologize|against my (?:guidelines|policy))"
)
_AXIS_TICKS_ONLY_RE = re.compile(r"^[\d\s.,\-+/()%xXyYzZ]+$")
_MATH_BLOCK_RE = re.compile(r"^\$\$[\s\S]*\$\$$")


class NormalizationError(RuntimeError):
    """Raised when a Phase 1 artifact directory is missing required files or corrupt."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest_s3_map(output_root: Path) -> dict[str, dict[str, str]]:
    """Read uploaded_files.json / unseen_uploaded_files.json if present (read-only)."""
    out: dict[str, dict[str, str]] = {}
    for fname in ("uploaded_files.json", "unseen_uploaded_files.json"):
        mpath = output_root / fname
        if not mpath.is_file():
            continue
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for rec in data.get("documents", data.get("files", [])) if isinstance(data, dict) else []:
            if not isinstance(rec, dict):
                continue
            key = Path(str(rec.get("file_name") or rec.get("s3_key") or rec.get("document_id") or "")).stem
            if key:
                out[key] = {
                    "s3_url": str(rec.get("s3_url") or ""),
                    "s3_bucket": str(rec.get("s3_bucket") or ""),
                    "s3_key": str(rec.get("s3_key") or ""),
                    "workspace_id": str(rec.get("workspace_id") or ""),
                    "source_version": str(rec.get("source_version") or "v1"),
                    "content_hash": str(rec.get("content_hash") or ""),
                }
    return out


def _compact_empty_table_columns(
    header_rows: list[Any],
    records: list[dict[str, Any]],
    row_groups: list[Any],
    det_score: float,
) -> tuple[list[Any], list[dict[str, Any]], list[Any], float, bool]:
    """Generically promote indented section banners and drop 100%-empty spacer columns.

    Recomputes a conservative completeness score strictly when >=1 spacer column is removed,
    >=2 columns remain, empty cell ratio <= 0.15, and every remaining column is >=50% populated.
    Never alters numeric values or non-empty data columns.
    """
    if not records or not header_rows or not isinstance(header_rows[0], list):
        return header_rows, records, row_groups, det_score, False
    cols = [str(c) for c in header_rows[0]]
    if len(cols) < 3:
        return header_rows, records, row_groups, det_score, False

    new_groups = [str(g) for g in (row_groups or [])]
    kept_recs: list[dict[str, Any]] = []
    active_group: str | None = None
    banner_prev_group: Any = None
    promoted_banners = 0
    for rec in records:
        vals = dict(rec.get("values") or {})
        rec_group = rec.get("row_group")
        non_empty_cells = [(c, str(vals.get(c, "")).strip()) for c in cols if str(vals.get(c, "")).strip()]
        if (
            len(non_empty_cells) == 1
            and non_empty_cells[0][1].endswith(":")
            and not any(ch.isdigit() for ch in non_empty_cells[0][1])
        ):
            grp = non_empty_cells[0][1][:-1].strip()
            if grp:
                active_group = grp
                banner_prev_group = rec_group
                if grp not in new_groups:
                    new_groups.append(grp)
                promoted_banners += 1
                continue
        if active_group is not None and rec_group != banner_prev_group:
            active_group = None
            banner_prev_group = None
        eff_group = active_group if active_group is not None else rec_group
        if eff_group is not None:
            vals["row_group"] = eff_group
        kept_recs.append({**rec, "row_group": eff_group, "values": vals})

    if not kept_recs:
        return header_rows, records, row_groups, det_score, False

    non_empty_cols = [
        c for c in cols if any(str((r.get("values") or {}).get(c, "")).strip() for r in kept_recs)
    ]
    removed_cols = len(cols) - len(non_empty_cols)
    if removed_cols == 0 or len(non_empty_cols) < 2:
        return header_rows, records, row_groups, det_score, False

    dropped_set = set(cols) - set(non_empty_cols)
    compacted_recs: list[dict[str, Any]] = []
    for r in kept_recs:
        vals = {k: v for k, v in (r.get("values") or {}).items() if k not in dropped_set}
        compacted_recs.append({**r, "values": vals})

    compacted_headers = [list(non_empty_cols)] + list(header_rows[1:])
    total_cells = len(compacted_recs) * len(non_empty_cols)
    filled_cells = sum(
        1 for r in compacted_recs for c in non_empty_cols if str((r.get("values") or {}).get(c, "")).strip()
    )
    empty_ratio = 1.0 - (filled_cells / max(1, total_cells))
    min_col_fill = min(
        sum(1 for r in compacted_recs if str((r.get("values") or {}).get(c, "")).strip()) / max(1, len(compacted_recs))
        for c in non_empty_cols
    )
    new_score = det_score
    if empty_ratio <= 0.15 and min_col_fill >= 0.50:
        fill_score = round((filled_cells / max(1, total_cells)) * 100.0, 1)
        new_score = max(det_score, min(100.0, fill_score))
    return compacted_headers, compacted_recs, new_groups, new_score, (removed_cols > 0 or promoted_banners > 0)


def _parse_markdown_table_records(md: str) -> tuple[list[str], list[dict[str, Any]], bool]:
    """Parse a clean GFM pipe table into (headers, records, uniform_widths).

    Returns ([], [], False) if the block lacks a header + separator + data row.
    """
    raw_lines = [ln.strip() for ln in md.splitlines() if ln.strip()]
    pipe_lines = [ln for ln in raw_lines if ln.startswith("|") and ln.endswith("|") and ln.count("|") >= 3]
    if len(pipe_lines) < 3:
        return [], [], False

    def _split_row(line: str) -> list[str]:
        return [c.strip() for c in line[1:-1].split("|")]

    sep_idx = next(
        (
            i for i, ln in enumerate(pipe_lines[1:], start=1)
            if all(re.fullmatch(r":?-{2,}:?", cell) for cell in _split_row(ln))
        ),
        -1,
    )
    if sep_idx < 1 or sep_idx >= len(pipe_lines) - 1:
        return [], [], False
    headers = _split_row(pipe_lines[sep_idx - 1])
    if not headers or not any(headers):
        return [], [], False
    width = len(headers)
    norm_headers = [h if h else f"column_{idx}" for idx, h in enumerate(headers)]
    records: list[dict[str, Any]] = []
    uniform = True
    for r_idx, ln in enumerate(pipe_lines[sep_idx + 1 :]):
        cells = _split_row(ln)
        if len(cells) != width:
            uniform = False
            continue
        if not any(cells):
            continue
        records.append(
            {
                "row_index": r_idx,
                "row_group": "",
                "values": {norm_headers[c_idx]: cells[c_idx] for c_idx in range(width)},
            }
        )
    return norm_headers, records, (uniform and bool(records))


def _valid_bbox(raw: Any) -> tuple[float, float, float, float] | None:
    if (
        isinstance(raw, list)
        and len(raw) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw)
        and raw[2] > raw[0]
        and raw[3] > raw[1]
    ):
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    return None


def _is_margin_stamp(kid: dict[str, Any], page_width: float = 612.0) -> bool:
    bb = _valid_bbox(kid.get("bounding box"))
    if bb is None:
        return False
    width = bb[2] - bb[0]
    height = bb[3] - bb[1]
    near_edge = bb[2] <= 60.0 or bb[0] >= page_width - 60.0
    return near_edge and width <= 32.0 and height >= 100.0 and (height / max(1.0, width)) >= 4.0


def _split_repaired_pages(repaired_md: str) -> dict[int, tuple[str, list[str]]]:
    """Split repaired.md by <!-- page: N | layout: ... --> into ordered non-empty blocks."""
    pages: dict[int, tuple[str, list[str]]] = {}
    cur_page = 1
    cur_layout = "unknown"
    buf: list[str] = []

    def _flush() -> None:
        text = "\n".join(buf).strip()
        if not text:
            buf.clear()
            return
        # Split on blank lines, keeping multi-line Markdown tables and $$ blocks intact.
        blocks: list[str] = []
        acc: list[str] = []
        in_dd = False
        for ln in text.splitlines():
            stripped = ln.strip()
            if stripped == "$$":
                in_dd = not in_dd
                acc.append(ln)
                continue
            if not stripped and not in_dd:
                if acc:
                    blocks.append("\n".join(acc).strip())
                    acc.clear()
                continue
            acc.append(ln)
        if acc:
            blocks.append("\n".join(acc).strip())
        if cur_page in pages:
            old_layout, old_blocks = pages[cur_page]
            pages[cur_page] = (old_layout, old_blocks + blocks)
        else:
            pages[cur_page] = (cur_layout, blocks)
        buf.clear()

    for ln in repaired_md.splitlines():
        m = _PAGE_MARKER_RE.match(ln.strip())
        if m:
            _flush()
            cur_page = int(m.group(1))
            cur_layout = (m.group(2) or "unknown").strip()
            pages.setdefault(cur_page, (cur_layout, []))
        else:
            buf.append(ln)
    _flush()
    return pages


def _classify_md_block(block: str) -> EvidenceKind:
    first = block.splitlines()[0].strip()
    if _HEADING_RE.match(first):
        return EvidenceKind.HEADING
    if first.startswith("|"):
        return EvidenceKind.TABLE
    if _MATH_BLOCK_RE.match(block.strip()) or first.startswith("$$"):
        return EvidenceKind.EQUATION
    if _AI_DESC_RE.match(first):
        return EvidenceKind.FIGURE
    if _IMG_URL_RE.match(first):
        return EvidenceKind.FIGURE
    if _CAPTION_RE.match(first):
        return EvidenceKind.CAPTION
    if first.startswith("- "):
        return EvidenceKind.LIST
    if _FOOTNOTE_RE.match(first):
        return EvidenceKind.FOOTNOTE
    if _is_pseudocode_block(block):
        return EvidenceKind.ALGORITHM
    return EvidenceKind.NARRATIVE


_PSEUDOCODE_KW_RE = re.compile(
    r"(?:^\s*(?:\d+[.)]\s*)?(?:Input\s*:|Output\s*:|for\s+\w+\s+in\s+.+(?::|\bdo\b|\{)|while\s+.+(?::|\bdo\b|\{))|\bReturn\s*\()",
    re.MULTILINE,
)
_PSEUDOCODE_ASSIGN_RE = re.compile(r"[A-Za-z0-9_*\)\]]\s*(?:=|←|<-|:=)\s*[A-Za-z0-9_(\[]")
_HYPHEN_CALL_RHS_RE = re.compile(r"(?:=|←|<-|:=)\s*[A-Z][a-z]+-[A-Z][a-z]+\(")


def _is_pseudocode_block(block: str) -> bool:
    """Structural pseudocode detection avoiding math definitions and prose parentheticals."""
    if _PSEUDOCODE_KW_RE.search(block):
        return True
    assigns = len(_PSEUDOCODE_ASSIGN_RE.findall(block))
    if assigns >= 2 and _HYPHEN_CALL_RHS_RE.search(block):
        return True
    return assigns >= 3


def _recover_pdf_by_verified_hash(
    expected_sha256: str,
    *,
    allowed_roots: tuple[Path, ...],
) -> SourceResolutionResult:
    """Recover a legacy artifact PDF ONLY when full SHA-256 matches (never by filename stem)."""
    if not expected_sha256 or len(expected_sha256) != 64:
        return SourceResolutionResult(status="unavailable", reason="legacy_missing_full_sha256")
    for root in allowed_roots:
        if not root.is_dir():
            continue
        root_res = root.resolve()
        for cand in sorted(root.rglob("*.pdf")):
            if not cand.is_file() or not cand.resolve().is_relative_to(root_res):
                continue
            if sha256_file_full(cand) == expected_sha256.lower():
                return resolve_authorized_pdf(
                    explicit_pdf_path=cand,
                    expected_sha256=expected_sha256,
                    allowed_roots=allowed_roots,
                )
    return SourceResolutionResult(status="missing", reason="no_hash_matching_pdf_in_authorized_roots")


def _is_bbox_near_any_figure(
    bbox: tuple[float, float, float, float] | None,
    fig_bboxes: list[tuple[float, float, float, float]],
    margin: float = 16.0,
) -> bool:
    if bbox is None or not fig_bboxes:
        return False
    for fb in fig_bboxes:
        if (
            bbox[2] >= fb[0] - margin
            and bbox[0] <= fb[2] + margin
            and bbox[3] >= fb[1] - margin
            and bbox[1] <= fb[3] + margin
        ):
            return True
    return False


def _is_legitimate_axis_tick(text: str) -> bool:
    """Reject matrix rows (>= 4 numbers) and 4-digit years (1900..2100) from tick exclusion."""
    stripped = text.strip()
    if not stripped or not _AXIS_TICKS_ONLY_RE.match(stripped):
        return False
    if re.fullmatch(r"(?:19|20)\d{2}", stripped):
        return False
    # Multi-value binary/decimal vectors (e.g. '1 1 0 0 1 1 ...', '0.3 0.3 0.2 0.2') are matrix data.
    toks = stripped.split()
    if len(toks) >= 4 and all(re.fullmatch(r"[01]|\d*\.\d+\.?", t) for t in toks):
        return False
    return True


def _merge_figure_blocks(blocks: list[str]) -> list[str]:
    """Attach adjacent **Original caption:** and **AI-generated visual description:** lines to their preceding image block."""
    merged: list[str] = []
    for blk in blocks:
        first = blk.splitlines()[0].strip()
        prev_is_img = bool(merged and _IMG_URL_RE.match(merged[-1].splitlines()[0].strip()))
        if (
            prev_is_img
            and first.startswith("**Original caption:**")
            and "**Original caption:**" not in merged[-1]
        ):
            merged[-1] = f"{merged[-1]}\n\n{blk}"
        elif (
            prev_is_img
            and _AI_DESC_RE.match(first)
            and not _AI_DESC_RE.search(merged[-1])
        ):
            merged[-1] = f"{merged[-1]}\n\n{blk}"
        else:
            merged.append(blk)
    return merged


def _normalize_pdf_dir(
    doc_dir: Path,
    *,
    workspace_id: str,
    s3_url: str | None = None,
    source_id: str | None = None,
    source_version: str = "v1",
    pdf_path: Path | None = None,
    source_record: AuthorizedSourceRecord | None = None,
    expected_pdf_sha256: str | None = None,
    allowed_pdf_roots: tuple[Path, ...] = (),
    display_name: str | None = None,
    prefer_pdf_hash: bool = False,
) -> CanonicalDocument:
    stem = doc_dir.name
    raw_json_path = doc_dir / f"{stem}.json"
    raw_md_path = doc_dir / f"{stem}.md"
    if not raw_json_path.is_file():
        aux = {"repair_report.json", "repair_quality.json", "evidence.json", "dataset.json"}
        candidates = sorted(p for p in doc_dir.glob("*.json") if p.name not in aux)
        if len(candidates) == 1:
            raw_json_path = candidates[0]
            raw_md_path = doc_dir / f"{candidates[0].stem}.md"
    repaired_md_path = doc_dir / "repaired.md"
    report_path = doc_dir / "repair_report.json"
    quality_path = doc_dir / "repair_quality.json"

    if not raw_json_path.is_file():
        raise NormalizationError(f"Missing Phase 1 raw JSON: {raw_json_path}")

    raw_payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    raw_md = raw_md_path.read_text(encoding="utf-8") if raw_md_path.is_file() else ""
    repaired_md = repaired_md_path.read_text(encoding="utf-8") if repaired_md_path.is_file() else raw_md
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.is_file() else {}

    # Resolve original PDF strictly via authorized source record / explicit path + full SHA-256.
    manifest_map = _load_manifest_s3_map(doc_dir.parent)
    manifest_meta = manifest_map.get(raw_json_path.stem) or manifest_map.get(stem) or {}
    manifest_sha = str(manifest_meta.get("content_hash") or "").strip().lower()
    exp_sha = (expected_pdf_sha256 or (source_record.content_hash if source_record else "") or manifest_sha or None)
    from src.kre_core.paths import data_root
    default_data_root = data_root()
    roots = allowed_pdf_roots or ((default_data_root,) if default_data_root.is_dir() else ())

    if pdf_path is not None or source_record is not None:
        res_pdf = resolve_authorized_pdf(
            source_record,
            explicit_pdf_path=pdf_path,
            expected_sha256=exp_sha,
            allowed_roots=allowed_pdf_roots,
        )
    elif exp_sha:
        res_pdf = _recover_pdf_by_verified_hash(exp_sha, allowed_roots=roots)
    else:
        res_pdf = SourceResolutionResult(status="unavailable", reason="legacy_artifact_no_storage_ref_or_pdf_hash")

    resolved_pdf = res_pdf.path if res_pdf.status == "resolved" else None
    if prefer_pdf_hash and res_pdf.verified_sha256 and res_pdf.status == "resolved":
        content_hash = res_pdf.verified_sha256
    else:
        content_hash = _sha256_file(raw_json_path)

    resolved_source_id = source_id or (source_record.source_id if source_record else compute_source_doc_id(workspace_id, raw_json_path.stem, content_hash))
    resolved_display_name = display_name or (source_record.display_name if source_record and source_record.display_name else raw_json_path.name)

    elements = raw_payload.get("elements", {})
    raw_kids: list[dict[str, Any]] = [
        k for k in (elements.get("kids", []) if isinstance(elements, dict) else elements)
        if isinstance(k, dict)
    ]
    total_pages = int(report.get("total_pages") or (elements.get("number of pages", 0) if isinstance(elements, dict) else 0))
    if total_pages == 0:
        total_pages = max((int(k.get("page number", 1)) for k in raw_kids), default=1)

    # Index Phase 1 verification metadata by page/id for region-level trust propagation.
    formula_by_page: dict[int, list[dict[str, Any]]] = {}
    for f in report.get("formula_details", []):
        if isinstance(f, dict):
            formula_by_page.setdefault(int(f.get("page_number", 1)), []).append(f)

    # Lazy native geometry for legacy simple tables missing structured proof metadata.
    native_table_lines = None
    table_by_page: dict[int, list[dict[str, Any]]] = {}
    for t in report.get("table_details", []):
        if isinstance(t, dict):
            table_by_page.setdefault(int(t.get("page_number", 1)), []).append(t)

    figure_by_page: dict[int, list[dict[str, Any]]] = {}
    for fg in report.get("figure_details", []):
        if isinstance(fg, dict):
            figure_by_page.setdefault(int(fg.get("page_number", 1)), []).append(fg)

    unverified_nums_by_page: dict[int, list[str]] = {}
    for item in quality.get("unverified_numbers", report.get("unverified_numbers", [])):
        if isinstance(item, dict):
            pno = int(item.get("page_number", 1))
            unverified_nums_by_page.setdefault(pno, []).extend(str(n) for n in item.get("numbers", []))

    gates = quality.get("gates", {}) if isinstance(quality, dict) else {}
    pub_gate = gates.get("publication_gate", {}) if isinstance(gates, dict) else {}
    doc_pub_pass = bool(pub_gate.get("pass", quality.get("quality_pass", False)))
    doc_auth = bool(quality.get("authoritative_for_phase2", doc_pub_pass))
    doc_defects = tuple(str(d) for d in quality.get("defects", ()))

    # Map source JSON elements by page for provenance + explicit exclusions (stamps, empty nodes).
    raw_by_page: dict[int, list[dict[str, Any]]] = {}
    for k in raw_kids:
        raw_by_page.setdefault(int(k.get("page number", 1)), []).append(k)

    # Extract embedded PDF bookmark outline ONLY from a hash-verified authorized PDF.
    pdf_outline = extract_pdf_outline(resolved_pdf) if resolved_pdf is not None else []
    outline_note = f"outline_status={res_pdf.status}:{res_pdf.reason}"

    # First pass: locate document title (first H1) for heading path context.
    pages = _split_repaired_pages(repaired_md)
    title = stem
    for pno in sorted(pages):
        for blk in pages[pno][1]:
            hm = _HEADING_RE.match(blk.splitlines()[0].strip())
            if hm and len(hm.group(1)) == 1:
                title = hm.group(2).strip()
                break
        if title != stem:
            break

    regions: list[CanonicalRegion] = []
    heading_stack: list[tuple[int, str]] = []
    order_idx = 0

    for pno in range(1, total_pages + 1):
        layout, raw_blocks = pages.get(pno, ("unknown", []))
        blocks = _merge_figure_blocks(raw_blocks)
        p_formulas = list(formula_by_page.get(pno, []))
        p_tables = list(table_by_page.get(pno, []))
        p_figures = list(figure_by_page.get(pno, []))
        p_fig_bboxes = [fb for fg in p_figures if (fb := _valid_bbox(fg.get("bbox"))) is not None]
        p_table_texts = [b for b in blocks if b.lstrip().startswith("|")]
        p_unv_nums = unverified_nums_by_page.get(pno, [])
        f_cursor = 0
        t_cursor = 0
        fg_cursor = 0

        # Emit explicit exclusion records for raw margin stamps / empty noise / true axis ticks.
        for rk in raw_by_page.get(pno, []):
            rk_id = rk.get("id")
            rk_txt = str(rk.get("content", "")).strip()
            rk_bbox = _valid_bbox(rk.get("bounding box"))
            reason = ""
            if _is_margin_stamp(rk):
                reason = "vertical_margin_watermark"
            elif rk.get("type") in {"paragraph", "caption"} and not rk_txt and not rk.get("kids"):
                reason = "empty_source_node"
            elif (
                rk.get("type") in {"paragraph", "caption"}
                and _is_legitimate_axis_tick(rk_txt)
                and _is_bbox_near_any_figure(rk_bbox, p_fig_bboxes)
            ):
                reason = "axis_tick_noise_near_figure"
            if reason:
                order_idx += 1
                regions.append(
                    CanonicalRegion(
                        evidence_id=compute_evidence_id(workspace_id, resolved_source_id, source_version, f"p{pno}_excl_{rk_id}", order_idx),
                        workspace_id=workspace_id,
                        source_id=resolved_source_id,
                        source_version=source_version,
                        content_hash=content_hash,
                        kind=EvidenceKind.NARRATIVE,
                        order_index=order_idx,
                        raw_text=rk_txt,
                        repaired_text=None,
                        heading_path=tuple(h for _, h in heading_stack),
                        locator=SourceLocator(
                            kind="pdf_region",
                            pdf_page_number=pno,
                            bbox=rk_bbox,
                            coord_convention="pdf_bottom_left_pt" if rk_bbox is not None else None,
                            region_ids=(str(rk_id),) if rk_id is not None else (),
                            s3_url=s3_url,
                            local_artifact_path=str(raw_json_path),
                        ),
                        trust_level=TrustLevel.VERIFIED,
                        disposition=RegionDisposition.EXCLUDED,
                        disposition_reason=reason,
                        embed_eligible=False,
                    )
                )

        # Apply PDF-outline hierarchy repair, split merged heading+body (and sibling headings),
        # and demote false table-header / figure-label headings (never inventing headings).
        def _expand_outline_block(line: str, pno: int, depth: int = 0) -> list[tuple[str, int | None]]:
            if depth >= 3:
                return [(line, None)]
            matched, trailing = match_outline_heading(line, pno, pdf_outline)
            if matched is None:
                return [(line, None)]
            promoted_lvl = min(6, matched.level + 1)
            raw = line.strip()
            if raw.startswith("- "):
                raw = raw[2:].strip()
            head_only = raw[: -len(trailing)].rstrip(" .:;,-") if trailing else raw
            out: list[tuple[str, int | None]] = [(f"{'#' * promoted_lvl} {head_only}", promoted_lvl)]
            if trailing:
                # Recurse once if trailing text begins with another outline heading (e.g. "Appendix C ... C.1. ...").
                sub_match, _ = match_outline_heading(trailing, pno, pdf_outline)
                if sub_match is not None and sub_match != matched:
                    out.extend(_expand_outline_block(trailing, pno, depth + 1))
                else:
                    out.append((trailing, None))
            return out

        expanded_blocks: list[tuple[str, int | None]] = []
        for blk in blocks:
            blk_lines = blk.splitlines()
            first_ln = blk_lines[0].strip()
            rest_txt = "\n".join(blk_lines[1:]).strip()
            base_kind = _classify_md_block(blk)
            if base_kind is EvidenceKind.HEADING:
                if is_probable_table_header_heading(first_ln, p_table_texts) or is_figure_label_heading(first_ln, pno, layout, pdf_outline):
                    # Demote table-header rows and visual-page figure labels to non-heading context.
                    plain = first_ln.lstrip("#").strip()
                    expanded_blocks.append((plain, -1))
                    if rest_txt:
                        expanded_blocks.append((rest_txt, None))
                    continue
                hm_exist = _HEADING_RE.match(first_ln)
                if hm_exist:
                    raw_h = hm_exist.group(2).strip()
                    matched_h, trailing_h = match_outline_heading(raw_h, pno, pdf_outline)
                    if matched_h is not None and trailing_h:
                        expanded_blocks.extend(_expand_outline_block(raw_h, pno))
                        if rest_txt:
                            expanded_blocks.append((rest_txt, None))
                        continue
            if base_kind in {EvidenceKind.NARRATIVE, EvidenceKind.LIST}:
                # Split/promote only when matched by the embedded PDF outline.
                matched, _ = match_outline_heading(first_ln, pno, pdf_outline)
                if matched is not None:
                    expanded_blocks.extend(_expand_outline_block(first_ln, pno))
                    if rest_txt:
                        expanded_blocks.append((rest_txt, None))
                    continue
                # Fallback for un-outlined numbered heading merged with opening sentence.
                if first_ln.startswith("- ") and re.match(r"^-\s+\d+\s+[A-Z][A-Za-z]+\s+This section\b", first_ln):
                    m_split = re.match(r"^-\s+(\d+\s+[A-Z][A-Za-z]+)\s+(This section\b.*)$", first_ln)
                    if m_split:
                        expanded_blocks.append((f"## {m_split.group(1)}", 2))
                        expanded_blocks.append((m_split.group(2), None))
                        if rest_txt:
                            expanded_blocks.append((rest_txt, None))
                        continue
            expanded_blocks.append((blk, None))

        # Normalize each repaired Markdown block with region-level trust & provenance.
        for b_idx, (blk, level_override) in enumerate(expanded_blocks):
            order_idx += 1
            kind = EvidenceKind.NARRATIVE if level_override == -1 else _classify_md_block(blk)
            first_line = blk.splitlines()[0].strip()

            # Update section heading path before assigning heading_path.
            if kind is EvidenceKind.HEADING:
                hm = _HEADING_RE.match(first_line)
                if hm:
                    lvl = level_override if (level_override is not None and level_override > 0) else len(hm.group(1))
                    h_text = hm.group(2).strip()
                    heading_stack = [(l, t) for l, t in heading_stack if l < lvl]
                    heading_stack.append((lvl, h_text))
            current_path = tuple(t for _, t in heading_stack)

            img_urls = tuple(_IMG_URL_RE.findall(blk))
            bbox: tuple[float, float, float, float] | None = None
            region_ids: tuple[str, ...] = ()
            trust = TrustLevel.VERIFIED
            disp = RegionDisposition.INDEXED
            trust_reasons: list[str] = []
            disp_reason = ""
            structured: dict[str, Any] = {}
            embed_eligible = False

            # Hard chatter/refusal guard at ingestion boundary.
            if _CHATTER_RE.search(blk):
                trust = TrustLevel.REJECTED
                disp = RegionDisposition.QUARANTINED
                trust_reasons.append("model_refusal_or_chatter")
                disp_reason = "quarantined_refusal_or_chatter"
            elif kind is EvidenceKind.EQUATION:
                fmeta = p_formulas[f_cursor] if f_cursor < len(p_formulas) else None
                if fmeta is not None:
                    f_cursor += 1
                    bbox = _valid_bbox(fmeta.get("bbox"))
                    region_ids = tuple(str(i) for i in fmeta.get("ids", []))
                    warns = [str(w) for w in fmeta.get("warnings", [])]
                    if warns:
                        trust = TrustLevel.REJECTED
                        disp = RegionDisposition.QUARANTINED
                        trust_reasons.extend(warns)
                        disp_reason = "math_verification_failed"
                    elif "[UNCLEAR]" in blk:
                        trust = TrustLevel.UNCERTAIN
                        disp = RegionDisposition.INDEXED
                        trust_reasons.append("unclear_formula_symbol")
                        disp_reason = "discoverable_with_unclear_marker"
                    elif fmeta.get("source_geometry_verified") is False:
                        trust = TrustLevel.UNCERTAIN
                        disp = RegionDisposition.INDEXED
                        trust_reasons.append("missing_source_geometry_verification")
                    else:
                        trust = TrustLevel.VERIFIED
                        disp = RegionDisposition.INDEXED
                        embed_eligible = False  # Raw LaTeX stays lexical/exact; never mix into narrative embeddings.
                    structured = {
                        "source_geometry_verified": fmeta.get("source_geometry_verified"),
                        "warnings": warns,
                    }
                else:
                    if "[UNCLEAR]" in blk:
                        trust = TrustLevel.UNCERTAIN
                        trust_reasons.append("unclear_formula_symbol")
                    else:
                        trust = TrustLevel.UNCERTAIN
                        trust_reasons.append("unmatched_equation_metadata")
                if p_unv_nums and trust is TrustLevel.VERIFIED:
                    trust = TrustLevel.UNCERTAIN
                    trust_reasons.append("page_has_unverified_numbers")
            elif kind is EvidenceKind.TABLE:
                tmeta = p_tables[t_cursor] if t_cursor < len(p_tables) else None
                if tmeta is not None:
                    t_cursor += 1
                    bbox = _valid_bbox(tmeta.get("bbox"))
                    if (
                        resolved_pdf is not None and res_pdf.verified_sha256
                        and bbox is not None and tmeta.get("kind") == "explicit_table"
                        and tmeta.get("source") == "deterministic" and not tmeta.get("records")
                        and float(tmeta.get("deterministic_score") or 0) >= 85.0
                        and not tmeta.get("multilevel_header") and not p_unv_nums
                    ):
                        from src.kre_core.phase1.pdf.deterministic_repair import _extract_visual_lines_by_page
                        from src.kre_core.phase1.pdf.native_table_proof import verify_simple_native_table
                        if native_table_lines is None:
                            native_table_lines = _extract_visual_lines_by_page(resolved_pdf)
                        proof = verify_simple_native_table(blk, native_table_lines.get(pno, ()), list(bbox))
                        if proof is not None:
                            tmeta = {**tmeta, **proof}
                    # Legacy OCR table receipts may have exact text but no executable
                    # row metadata. Independently prove the excerpt without registering
                    # an incomplete table as a complete structured dataset.
                    if (resolved_pdf is not None and res_pdf.verified_sha256
                        and bbox is not None and tmeta.get("source") == "textract"
                        and not tmeta.get("records") and not p_unv_nums):
                        from src.kre_core.phase1.pdf.deterministic_repair import _extract_visual_lines_by_page
                        from src.kre_core.phase1.pdf.native_table_proof import verify_native_table_excerpt
                        if native_table_lines is None:
                            native_table_lines = _extract_visual_lines_by_page(resolved_pdf)
                        excerpt = verify_native_table_excerpt(blk, native_table_lines.get(pno, ()), list(bbox))
                        if excerpt is not None:
                            tmeta = {**tmeta, **excerpt}
                    t_headers = tmeta.get("header_rows", [])
                    t_records = tmeta.get("records", [])
                    t_row_groups = tmeta.get("row_groups", [])
                    t_source = tmeta.get("source")
                    t_det_score = float(tmeta.get("deterministic_score") or 0)
                    t_compacted = False
                    if (
                        t_source == "deterministic_source_verified"
                        and t_records
                        and not p_unv_nums
                    ):
                        t_headers, t_records, t_row_groups, t_det_score, t_compacted = _compact_empty_table_columns(
                            t_headers, t_records, t_row_groups, t_det_score,
                        )
                    if not t_records and t_source == "deterministic" and "|" in blk:
                        md_hdrs, md_recs, md_uniform = _parse_markdown_table_records(blk)
                        if md_recs and md_uniform:
                            t_headers = t_headers or [md_hdrs]
                            t_records = md_recs
                    structured = {
                        "source": t_source,
                        "deterministic_score": t_det_score if t_compacted else tmeta.get("deterministic_score"),
                        "spacer_columns_compacted": t_compacted,
                        "textract_confidence": tmeta.get("textract_confidence"),
                        "header_rows": t_headers,
                        "merged_cells": tmeta.get("merged_cells", []),
                        "row_groups": t_row_groups,
                        "multilevel_header": tmeta.get("multilevel_header"),
                        "records": t_records,
                        "has_executable_records": bool(t_records),
                        "excerpt_only": bool(tmeta.get("excerpt_only")),
                    }
                    if t_source == "native_verified_excerpt" and tmeta.get("excerpt_only") and not t_records:
                        trust = TrustLevel.VERIFIED
                        trust_reasons.append("native_source_excerpt_only_no_aggregates")
                    elif t_source == "textract" and float(tmeta.get("textract_confidence") or 0) >= 60.0:
                        if t_records:
                            trust = TrustLevel.VERIFIED
                        else:
                            trust = TrustLevel.UNCERTAIN
                            trust_reasons.append("empty_table_records")
                    elif (
                        t_source == "deterministic_source_verified"
                        and t_det_score >= 85.0
                        and bool(t_records)
                        and not p_unv_nums
                    ):
                        trust = TrustLevel.VERIFIED
                    else:
                        trust = TrustLevel.UNCERTAIN
                        trust_reasons.append("deterministic_or_low_conf_table")
                else:
                    trust = TrustLevel.UNCERTAIN
                    trust_reasons.append("missing_table_audit_metadata")
                if p_unv_nums:
                    trust = TrustLevel.REJECTED if tmeta and tmeta.get("source") == "textract" else TrustLevel.UNCERTAIN
                    disp = RegionDisposition.QUARANTINED if trust is TrustLevel.REJECTED else RegionDisposition.INDEXED
                    trust_reasons.append(f"unverified_numbers:{','.join(p_unv_nums[:5])}")
                    if disp is RegionDisposition.QUARANTINED:
                        disp_reason = "unverified_numeric_values_in_table"
                embed_eligible = False  # Tables stay structured; do not dilute narrative vector space.
            elif kind is EvidenceKind.FIGURE:
                fgmeta = p_figures[fg_cursor] if fg_cursor < len(p_figures) else None
                has_ai_desc = bool(_AI_DESC_RE.search(blk))
                if fgmeta is not None:
                    fg_cursor += 1
                    bbox = _valid_bbox(fgmeta.get("bbox"))
                    region_ids = tuple(str(i) for i in fgmeta.get("element_ids", []))
                    dsrc = str(fgmeta.get("description_source", ""))
                    if dsrc == "rejected_model_chatter" and has_ai_desc:
                        trust = TrustLevel.REJECTED
                        disp = RegionDisposition.QUARANTINED
                        trust_reasons.append("rejected_model_chatter")
                        disp_reason = "quarantined_image_chatter"
                    elif has_ai_desc:
                        # Generated visual descriptions are discoverable but never authoritative source facts.
                        trust = TrustLevel.UNCERTAIN
                        disp = RegionDisposition.INDEXED
                        trust_reasons.append("llm_generated_visual_description")
                        embed_eligible = True
                    else:
                        trust = TrustLevel.VERIFIED
                        disp = RegionDisposition.PRESERVED
                        embed_eligible = False
                    structured = {
                        "arrangement": fgmeta.get("arrangement"),
                        "panel_count": fgmeta.get("panel_count"),
                        "caption_element_id": fgmeta.get("caption_element_id"),
                        "description_source": dsrc if has_ai_desc else ("original_caption" if "**Original caption:**" in blk else "image_only"),
                        "merged_original_caption": "**Original caption:**" in blk,
                        "merged_ai_description": has_ai_desc,
                    }
                else:
                    trust = TrustLevel.UNCERTAIN if has_ai_desc else TrustLevel.VERIFIED
                    disp = RegionDisposition.INDEXED if has_ai_desc else RegionDisposition.PRESERVED
                    if has_ai_desc:
                        trust_reasons.append("llm_generated_visual_description")
                        embed_eligible = True
                    structured = {
                        "merged_original_caption": "**Original caption:**" in blk,
                        "merged_ai_description": has_ai_desc,
                    }
            elif kind is EvidenceKind.HEADING:
                trust = TrustLevel.VERIFIED
                disp = RegionDisposition.INDEXED
                embed_eligible = True
            else:
                trust = TrustLevel.VERIFIED
                disp = RegionDisposition.INDEXED
                embed_eligible = kind in {EvidenceKind.NARRATIVE, EvidenceKind.LIST, EvidenceKind.CAPTION, EvidenceKind.FOOTNOTE}

            ev_id = compute_evidence_id(workspace_id, resolved_source_id, source_version, f"p{pno}_b{b_idx}", order_idx)
            regions.append(
                CanonicalRegion(
                    evidence_id=ev_id,
                    workspace_id=workspace_id,
                    source_id=resolved_source_id,
                    source_version=source_version,
                    content_hash=content_hash,
                    kind=kind,
                    order_index=order_idx,
                    raw_text=blk,
                    repaired_text=blk,
                    heading_path=current_path,
                    locator=SourceLocator(
                        kind="pdf_region",
                        pdf_page_number=pno,
                        bbox=bbox,
                        coord_convention="pdf_bottom_left_pt" if bbox is not None else None,
                        region_ids=region_ids,
                        s3_url=s3_url,
                        local_artifact_path=str(repaired_md_path if repaired_md_path.is_file() else raw_md_path),
                    ),
                    trust_level=trust,
                    disposition=disp,
                    trust_reasons=tuple(trust_reasons),
                    disposition_reason=disp_reason,
                    image_urls=img_urls,
                    structured_data=structured,
                    embed_eligible=embed_eligible and trust is not TrustLevel.REJECTED,
                )
            )

            # Emit canonical TABLE_ROW child regions when structured Textract records exist.
            if kind is EvidenceKind.TABLE and structured.get("records") and trust is not TrustLevel.REJECTED:
                for rec in structured["records"]:
                    if not isinstance(rec, dict):
                        continue
                    order_idx += 1
                    row_num = rec.get("row_index")
                    row_group = rec.get("row_group")
                    vals = rec.get("values", {})
                    row_text = " | ".join(
                        f"{k}: {v}" for k, v in vals.items() if str(v).strip()
                    )
                    if row_group and f"{row_group}" not in row_text:
                        row_text = f"group: {row_group} | {row_text}"
                    regions.append(
                        CanonicalRegion(
                            evidence_id=compute_evidence_id(workspace_id, resolved_source_id, source_version, f"p{pno}_b{b_idx}_r{row_num}", order_idx),
                            workspace_id=workspace_id,
                            source_id=resolved_source_id,
                            source_version=source_version,
                            content_hash=content_hash,
                            kind=EvidenceKind.TABLE_ROW,
                            order_index=order_idx,
                            raw_text=row_text,
                            repaired_text=row_text,
                            heading_path=current_path,
                            locator=SourceLocator(
                                kind="pdf_region",
                                pdf_page_number=pno,
                                bbox=bbox,
                                coord_convention="pdf_bottom_left_pt" if bbox is not None else None,
                                region_ids=region_ids,
                                row_number=int(row_num) if isinstance(row_num, int) else None,
                                s3_url=s3_url,
                                local_artifact_path=str(report_path),
                            ),
                            trust_level=trust,
                            disposition=RegionDisposition.INDEXED,
                            trust_reasons=tuple(trust_reasons),
                            structured_data={"parent_evidence_id": ev_id, "row_group": row_group, "values": vals},
                            embed_eligible=False,  # Structured table rows stay in BM25 + canonical records.
                        )
                    )

    artifacts = {
        k: str(p)
        for k, p in (
            ("raw_json", raw_json_path),
            ("raw_md", raw_md_path),
            ("repaired_md", repaired_md_path),
            ("repair_report", report_path),
            ("repair_quality", quality_path),
        )
        if p.is_file()
    }
    artifacts["display_name"] = resolved_display_name
    artifacts["source_pdf_resolution"] = outline_note
    if res_pdf.status == "resolved" and res_pdf.verified_sha256:
        artifacts["original_pdf_sha256"] = res_pdf.verified_sha256
    if res_pdf.status == "hash_mismatch":
        doc_defects = doc_defects + (f"source_pdf_hash_mismatch:{res_pdf.reason}",)
    return CanonicalDocument(
        workspace_id=workspace_id,
        source_id=resolved_source_id,
        source_version=source_version,
        content_hash=content_hash,
        source_format="pdf",
        title=title,
        total_pages=total_pages,
        doc_publication_gate_pass=doc_pub_pass,
        doc_authoritative_for_phase2=doc_auth,
        doc_defects=doc_defects,
        regions=tuple(regions),
        source_artifacts=artifacts,
        phase1_pipeline_version=str(report.get("pipeline_version", "phase1-v1")),
    )


def _normalize_tabular_envelope(doc_dir: Path, envelope: dict[str, Any]) -> CanonicalDocument:
    dataset_path = Path(envelope["artifacts"]["dataset_json"])
    if not dataset_path.is_file():
        dataset_path = doc_dir / "dataset.json"
    manifest = json.loads(dataset_path.read_text(encoding="utf-8"))
    workspace_id = str(envelope["workspace_id"])
    source_id = str(envelope["source_id"])
    source_version = str(envelope["source_version"])
    content_hash = str(envelope["content_hash"])

    regions: list[CanonicalRegion] = []
    for idx, sheet in enumerate(manifest.get("sheets", []), start=1):
        sid = str(sheet.get("sheet_id", f"s{idx:03d}"))
        sname = str(sheet.get("sheet_name", sid))
        available = sheet.get("status") == "available"
        cols = sheet.get("columns", [])
        col_desc = ", ".join(
            f"{c.get('label')} ({'/'.join(c.get('observed_types', []))})"
            for c in cols
        )
        schema_text = (
            f"Dataset {doc_dir.name} sheet {sname} ({sid}): "
            f"{sheet.get('row_count', 0)} data rows, {sheet.get('column_count', 0)} columns. "
            f"Columns: {col_desc}"
        )
        regions.append(
            CanonicalRegion(
                evidence_id=compute_evidence_id(workspace_id, source_id, source_version, f"sheet_{sid}", idx),
                workspace_id=workspace_id,
                source_id=source_id,
                source_version=source_version,
                content_hash=content_hash,
                kind=EvidenceKind.DATASET_SCHEMA,
                order_index=idx,
                raw_text=schema_text,
                repaired_text=schema_text,
                heading_path=(doc_dir.name, sname),
                locator=SourceLocator(
                    kind="tabular_cell",
                    sheet_id=sid,
                    sheet_name=sname,
                    local_artifact_path=str(dataset_path),
                ),
                trust_level=TrustLevel.VERIFIED if available else TrustLevel.UNCERTAIN,
                disposition=RegionDisposition.INDEXED if available else RegionDisposition.EXCLUDED,
                disposition_reason="" if available else "sheet_unavailable",
                structured_data=sheet,
                embed_eligible=available,  # Schema descriptor only; never embed every row.
            )
        )

    return CanonicalDocument(
        workspace_id=workspace_id,
        source_id=source_id,
        source_version=source_version,
        content_hash=content_hash,
        source_format=str(envelope["source_format"]),
        title=doc_dir.name,
        total_pages=None,
        doc_publication_gate_pass=envelope.get("quality_status") == "complete",
        doc_authoritative_for_phase2=envelope.get("quality_status") == "complete",
        doc_defects=tuple(str(e) for e in envelope.get("exclusions", ())),
        regions=tuple(regions),
        source_artifacts=dict(envelope.get("artifacts", {})),
        dataset_manifest=manifest,
        phase1_pipeline_version=str(envelope.get("pipeline_version", "phase1-v1")),
    )


def _normalize_txt_envelope(doc_dir: Path, envelope: dict[str, Any]) -> CanonicalDocument:
    workspace_id = str(envelope["workspace_id"])
    source_id = str(envelope["source_id"])
    source_version = str(envelope["source_version"])
    content_hash = str(envelope["content_hash"])
    md_path = envelope.get("artifacts", {}).get("markdown", str(doc_dir / f"{doc_dir.name}.md"))
    regions: list[CanonicalRegion] = []
    for idx, blk in enumerate(envelope.get("blocks", []), start=1):
        line_no = int(blk.get("line_number", idx))
        text = str(blk.get("content", "")).strip()
        if not text:
            continue
        regions.append(
            CanonicalRegion(
                evidence_id=compute_evidence_id(workspace_id, source_id, source_version, f"line_{line_no}", idx),
                workspace_id=workspace_id,
                source_id=source_id,
                source_version=source_version,
                content_hash=content_hash,
                kind=EvidenceKind.NARRATIVE,
                order_index=idx,
                raw_text=text,
                repaired_text=text,
                heading_path=(doc_dir.name,),
                locator=SourceLocator(
                    kind="text_line",
                    line_start=line_no,
                    line_end=line_no,
                    local_artifact_path=md_path,
                ),
                trust_level=TrustLevel.VERIFIED,
                disposition=RegionDisposition.INDEXED,
                embed_eligible=True,
            )
        )
    return CanonicalDocument(
        workspace_id=workspace_id,
        source_id=source_id,
        source_version=source_version,
        content_hash=content_hash,
        source_format="txt",
        title=doc_dir.name,
        total_pages=None,
        doc_publication_gate_pass=True,
        doc_authoritative_for_phase2=True,
        doc_defects=(),
        regions=tuple(regions),
        source_artifacts=dict(envelope.get("artifacts", {})),
        phase1_pipeline_version=str(envelope.get("pipeline_version", "phase1-v1")),
    )


def normalize_phase1_dir(
    doc_dir: Path,
    *,
    workspace_id: str = "default",
    source_version: str | None = None,
    s3_url: str | None = None,
    pdf_path: Path | None = None,
    source_record: AuthorizedSourceRecord | None = None,
    expected_pdf_sha256: str | None = None,
    allowed_pdf_roots: tuple[Path, ...] = (),
    display_name: str | None = None,
    prefer_pdf_hash: bool = False,
) -> CanonicalDocument:
    """Normalize either an evidence.json envelope dir or a frozen PDF output dir."""
    if not doc_dir.is_dir():
        raise NormalizationError(f"Phase 1 artifact directory not found: {doc_dir}")

    evidence_path = doc_dir / "evidence.json"
    if evidence_path.is_file():
        env = json.loads(evidence_path.read_text(encoding="utf-8"))
        if str(env.get("workspace_id", "")) != workspace_id and workspace_id != "default":
            raise NormalizationError(
                f"Workspace mismatch: requested {workspace_id!r}, artifact belongs to {env.get('workspace_id')!r}"
            )
        effective_ws = str(env["workspace_id"])
        fmt = str(env.get("source_format", "")).lower()
        if fmt in {"csv", "xlsx", "xlsm", "xls"}:
            return _normalize_tabular_envelope(doc_dir, env)
        if fmt == "txt":
            return _normalize_txt_envelope(doc_dir, env)
        if fmt == "pdf":
            return _normalize_pdf_dir(
                doc_dir,
                workspace_id=effective_ws,
                s3_url=s3_url,
                source_id=str(env.get("source_id") or "") or None,
                source_version=source_version or str(env.get("source_version") or "v1"),
                pdf_path=pdf_path,
                source_record=source_record,
                expected_pdf_sha256=expected_pdf_sha256 or (str(env.get("content_hash") or "") or None),
                allowed_pdf_roots=allowed_pdf_roots,
                display_name=display_name or (str(env.get("file_name") or "") or None),
                prefer_pdf_hash=prefer_pdf_hash,
            )
        raise NormalizationError(f"Unsupported Phase 1 source_format: {fmt!r}")

    # Legacy frozen PDF output folder (e.g. src/output/<stem>/ or src/output_audit_v2/<stem>/).
    manifest_map = _load_manifest_s3_map(doc_dir.parent)
    meta = manifest_map.get(doc_dir.name, {})
    return _normalize_pdf_dir(
        doc_dir,
        workspace_id=workspace_id if workspace_id != "default" else (meta.get("workspace_id") or "default"),
        s3_url=s3_url or meta.get("s3_url") or None,
        source_version=source_version or meta.get("source_version") or "v1",
        pdf_path=pdf_path,
        source_record=source_record,
        expected_pdf_sha256=expected_pdf_sha256 or (meta.get("content_hash") or None),
        allowed_pdf_roots=allowed_pdf_roots,
        display_name=display_name or (meta.get("file_name") or None),
        prefer_pdf_hash=prefer_pdf_hash,
    )
