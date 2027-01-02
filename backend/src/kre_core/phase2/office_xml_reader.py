"""Bounded, security-hardened stdlib zipfile/XML readers for .docx and .pptx documents.

Reuses zip-bomb, path-traversal, and XXE/XML-depth protections from xlsx_reader.py.
Zero external dependencies. Preserves native headings, paragraphs, tables, slides, and notes.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from .contracts import (
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    compute_evidence_id,
)
from .structured import StructuredDataError
from .xlsx_reader import _parse_xml_safe, _read_zip_member_bounded

__all__ = [
    "extract_docx_to_canonical",
    "extract_pptx_to_canonical",
]

_NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_NS_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_NS_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_NS_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_SLIDE_NUM_RE = re.compile(r"slide(\d+)\.xml$")
_HEADING_STYLE_RE = re.compile(r"^(?:Heading|Title)(\d*)$", re.IGNORECASE)
_DEFAULT_MAX_MEMBER_BYTES = 16 * 1024 * 1024
_DEFAULT_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_DEFAULT_MAX_RATIO = 50.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_open_zip_check(path: Path, *, max_total_bytes: int = _DEFAULT_MAX_TOTAL_BYTES) -> int:
    with zipfile.ZipFile(path) as zf:
        total = sum(info.file_size for info in zf.infolist())
        if total > max_total_bytes:
            raise StructuredDataError(f"Archive uncompressed size ({total}) exceeds limit ({max_total_bytes}).")
        return total


def _paragraph_text_w(p_elem: ET.Element) -> str:
    parts: list[str] = []
    for node in p_elem.iter():
        if node.tag == f"{_NS_W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_NS_W}tab":
            parts.append("\t")
        elif node.tag == f"{_NS_W}br":
            parts.append("\n")
    return "".join(parts).strip()


def _heading_level_w(p_elem: ET.Element) -> int:
    pstyle = p_elem.find(f"{_NS_W}pPr/{_NS_W}pStyle")
    if pstyle is None:
        return 0
    val = pstyle.attrib.get(f"{_NS_W}val", "").strip()
    m = _HEADING_STYLE_RE.match(val)
    if not m:
        return 0
    if val.lower() == "title":
        return 1
    return int(m.group(1)) if m.group(1) else 1


def _table_rows_to_md(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    clean = [[c.replace("|", "\\|").replace("\n", " ").strip() for c in r] for r in norm]
    header = "| " + " | ".join(clean[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in clean[1:]]
    return "\n".join([header, sep, *body])


def extract_docx_to_canonical(
    file_path: Path,
    *,
    workspace_id: str,
    source_id: str,
    source_version: str = "v1",
    max_member_bytes: int = _DEFAULT_MAX_MEMBER_BYTES,
    max_total_bytes: int = _DEFAULT_MAX_TOTAL_BYTES,
    max_ratio: float = _DEFAULT_MAX_RATIO,
) -> CanonicalDocument:
    """Extract headings, paragraphs, and tables from a .docx archive using stdlib XML."""
    path = file_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {path}")
    content_hash = _sha256_file(path)
    _safe_open_zip_check(path, max_total_bytes=max_total_bytes)

    with zipfile.ZipFile(path) as zf:
        if "word/document.xml" not in zf.namelist():
            raise StructuredDataError(f"Missing word/document.xml in {path.name}.")
        doc_xml = _read_zip_member_bounded(
            zf,
            zf.getinfo("word/document.xml"),
            max_member_bytes=max_member_bytes,
            max_ratio=max_ratio,
        )

    root = _parse_xml_safe(doc_xml, label="word/document.xml")
    body = root.find(f"{_NS_W}body")
    if body is None:
        raise StructuredDataError(f"Missing w:body in {path.name}.")

    regions: list[CanonicalRegion] = []
    heading_stack: list[tuple[int, str]] = []
    order = 0
    section_idx = 1

    for child in body:
        if child.tag == f"{_NS_W}p":
            txt = _paragraph_text_w(child)
            if not txt:
                continue
            order += 1
            lvl = _heading_level_w(child)
            if lvl > 0:
                while heading_stack and heading_stack[-1][0] >= lvl:
                    heading_stack.pop()
                heading_stack.append((lvl, txt))
                section_idx += 1
                kind = EvidenceKind.HEADING
                embed_ok = False
            else:
                kind = EvidenceKind.NARRATIVE
                embed_ok = True
            hpath = tuple(h for _, h in heading_stack) or (path.name,)
            eid = compute_evidence_id(workspace_id, source_id, source_version, f"docx_p_{order}", order)
            regions.append(
                CanonicalRegion(
                    evidence_id=eid,
                    workspace_id=workspace_id,
                    source_id=source_id,
                    source_version=source_version,
                    content_hash=content_hash,
                    kind=kind,
                    order_index=order,
                    raw_text=txt,
                    repaired_text=txt,
                    heading_path=hpath,
                    locator=SourceLocator(
                        kind="docx_block",
                        pdf_page_number=None,
                        line_start=order,
                        line_end=order,
                        region_ids=(f"docx_p_{order}",),
                        local_artifact_path=str(path),
                    ),
                    trust_level=TrustLevel.VERIFIED,
                    disposition=RegionDisposition.INDEXED if kind is EvidenceKind.NARRATIVE else RegionDisposition.PRESERVED,
                    embed_eligible=embed_ok,
                    structured_data={"heading_level": lvl, "section_index": section_idx} if lvl > 0 else {},
                )
            )
        elif child.tag == f"{_NS_W}tbl":
            rows: list[list[str]] = []
            for tr in child.findall(f"{_NS_W}tr"):
                row_vals: list[str] = []
                for tc in tr.findall(f"{_NS_W}tc"):
                    cell_txt = " ".join(_paragraph_text_w(p) for p in tc.findall(f"{_NS_W}p")).strip()
                    row_vals.append(cell_txt)
                if any(row_vals):
                    rows.append(row_vals)
            if not rows:
                continue
            order += 1
            md = _table_rows_to_md(rows)
            hpath = tuple(h for _, h in heading_stack) or (path.name,)
            eid = compute_evidence_id(workspace_id, source_id, source_version, f"docx_tbl_{order}", order)
            regions.append(
                CanonicalRegion(
                    evidence_id=eid,
                    workspace_id=workspace_id,
                    source_id=source_id,
                    source_version=source_version,
                    content_hash=content_hash,
                    kind=EvidenceKind.TABLE,
                    order_index=order,
                    raw_text=md,
                    repaired_text=md,
                    heading_path=hpath,
                    locator=SourceLocator(
                        kind="docx_table",
                        line_start=order,
                        line_end=order,
                        region_ids=(f"docx_tbl_{order}",),
                        local_artifact_path=str(path),
                    ),
                    trust_level=TrustLevel.VERIFIED,
                    disposition=RegionDisposition.INDEXED,
                    embed_eligible=False,
                    structured_data={"source": "docx_xml", "rows": rows, "row_count": len(rows)},
                )
            )

    return CanonicalDocument(
        workspace_id=workspace_id,
        source_id=source_id,
        source_version=source_version,
        content_hash=content_hash,
        source_format="docx",
        title=path.name,
        total_pages=1,
        doc_publication_gate_pass=bool(regions),
        doc_authoritative_for_phase2=bool(regions),
        doc_defects=() if regions else ("empty_docx_body",),
        regions=tuple(regions),
        source_artifacts={"local_docx": str(path)},
    )


def _slide_text_blocks(root: ET.Element) -> tuple[str, list[str], list[list[list[str]]]]:
    title = ""
    paras: list[str] = []
    tables: list[list[list[str]]] = []

    for sp in root.findall(f".//{_NS_P}sp"):
        ph = sp.find(f"{_NS_P}nvSpPr/{_NS_P}nvPr/{_NS_P}ph")
        ph_type = ph.attrib.get("type", "") if ph is not None else ""
        sp_paras: list[str] = []
        for p in sp.findall(f".//{_NS_A}p"):
            txt = "".join(t.text or "" for t in p.findall(f".//{_NS_A}t")).strip()
            if txt:
                sp_paras.append(txt)
        if not sp_paras:
            continue
        if ph_type in {"title", "ctrTitle"} and not title:
            title = " ".join(sp_paras)
        paras.extend(sp_paras)

    for tbl in root.findall(f".//{_NS_A}tbl"):
        rows: list[list[str]] = []
        for tr in tbl.findall(f"{_NS_A}tr"):
            row_vals: list[str] = []
            for tc in tr.findall(f"{_NS_A}tc"):
                cell_txt = " ".join(
                    "".join(t.text or "" for t in p.findall(f".//{_NS_A}t")).strip()
                    for p in tc.findall(f".//{_NS_A}p")
                ).strip()
                row_vals.append(cell_txt)
            if any(row_vals):
                rows.append(row_vals)
        if rows:
            tables.append(rows)

    return title, paras, tables


def extract_pptx_to_canonical(
    file_path: Path,
    *,
    workspace_id: str,
    source_id: str,
    source_version: str = "v1",
    max_member_bytes: int = _DEFAULT_MAX_MEMBER_BYTES,
    max_total_bytes: int = _DEFAULT_MAX_TOTAL_BYTES,
    max_ratio: float = _DEFAULT_MAX_RATIO,
) -> CanonicalDocument:
    """Extract ordered slides, tables, and speaker notes from a .pptx archive using stdlib XML."""
    path = file_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PPTX file not found: {path}")
    content_hash = _sha256_file(path)
    _safe_open_zip_check(path, max_total_bytes=max_total_bytes)

    regions: list[CanonicalRegion] = []
    order = 0
    slide_count = 0

    with zipfile.ZipFile(path) as zf:
        slide_entries: list[tuple[int, str]] = []
        for name in zf.namelist():
            if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                m = _SLIDE_NUM_RE.search(name)
                if m:
                    slide_entries.append((int(m.group(1)), name))
        slide_entries.sort(key=lambda x: x[0])
        slide_count = len(slide_entries)

        for slide_num, member_name in slide_entries:
            raw = _read_zip_member_bounded(
                zf,
                zf.getinfo(member_name),
                max_member_bytes=max_member_bytes,
                max_ratio=max_ratio,
            )
            root = _parse_xml_safe(raw, label=member_name)
            title, paras, tables = _slide_text_blocks(root)

            # Check corresponding speaker notes slide if present.
            notes_text = ""
            notes_member = f"ppt/notesSlides/notesSlide{slide_num}.xml"
            if notes_member in zf.namelist():
                nraw = _read_zip_member_bounded(
                    zf,
                    zf.getinfo(notes_member),
                    max_member_bytes=max_member_bytes,
                    max_ratio=max_ratio,
                )
                nroot = _parse_xml_safe(nraw, label=notes_member)
                nparas = [
                    "".join(t.text or "" for t in p.findall(f".//{_NS_A}t")).strip()
                    for p in nroot.findall(f".//{_NS_A}p")
                ]
                nparas = [t for t in nparas if t and t != str(slide_num)]
                notes_text = "\n".join(nparas)

            heading = f"Slide {slide_num}: {title}" if title else f"Slide {slide_num}"
            hpath = (path.name, heading)
            body_parts = list(paras)
            if notes_text:
                body_parts.append(f"Speaker notes: {notes_text}")
            combined = "\n".join(body_parts).strip()
            if combined:
                order += 1
                eid = compute_evidence_id(workspace_id, source_id, source_version, f"slide_{slide_num}", order)
                regions.append(
                    CanonicalRegion(
                        evidence_id=eid,
                        workspace_id=workspace_id,
                        source_id=source_id,
                        source_version=source_version,
                        content_hash=content_hash,
                        kind=EvidenceKind.NARRATIVE,
                        order_index=order,
                        raw_text=combined,
                        repaired_text=combined,
                        heading_path=hpath,
                        locator=SourceLocator(
                            kind="pptx_slide",
                            pdf_page_number=slide_num,
                            printed_page_label=f"Slide {slide_num}",
                            region_ids=(f"slide_{slide_num}",),
                            local_artifact_path=str(path),
                        ),
                        trust_level=TrustLevel.VERIFIED,
                        disposition=RegionDisposition.INDEXED,
                        embed_eligible=True,
                        structured_data={"slide_number": slide_num, "slide_title": title, "has_notes": bool(notes_text)},
                    )
                )

            for tidx, rows in enumerate(tables, start=1):
                order += 1
                md = _table_rows_to_md(rows)
                eid = compute_evidence_id(workspace_id, source_id, source_version, f"slide_{slide_num}_tbl_{tidx}", order)
                regions.append(
                    CanonicalRegion(
                        evidence_id=eid,
                        workspace_id=workspace_id,
                        source_id=source_id,
                        source_version=source_version,
                        content_hash=content_hash,
                        kind=EvidenceKind.TABLE,
                        order_index=order,
                        raw_text=md,
                        repaired_text=md,
                        heading_path=hpath,
                        locator=SourceLocator(
                            kind="pptx_table",
                            pdf_page_number=slide_num,
                            printed_page_label=f"Slide {slide_num}",
                            region_ids=(f"slide_{slide_num}_tbl_{tidx}",),
                            local_artifact_path=str(path),
                        ),
                        trust_level=TrustLevel.VERIFIED,
                        disposition=RegionDisposition.INDEXED,
                        embed_eligible=False,
                        structured_data={"source": "pptx_xml", "slide_number": slide_num, "rows": rows},
                    )
                )

    return CanonicalDocument(
        workspace_id=workspace_id,
        source_id=source_id,
        source_version=source_version,
        content_hash=content_hash,
        source_format="pptx",
        title=path.name,
        total_pages=max(1, slide_count),
        doc_publication_gate_pass=bool(regions),
        doc_authoritative_for_phase2=bool(regions),
        doc_defects=() if regions else ("empty_pptx_slides",),
        regions=tuple(regions),
        source_artifacts={"local_pptx": str(path)},
    )
