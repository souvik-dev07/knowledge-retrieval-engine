"""Shared publication states for structured source evidence."""

import re
from math import isfinite
from hashlib import sha256
from unicodedata import category

from phase1.publication import DESCRIPTION_LABEL, FIGURE_TYPES
from phase1.repair.vision.eligibility import unreadable


def _cell_text(cell):
    if isinstance(cell, dict):
        val = cell.get("text", cell.get("content", ""))
    else:
        val = cell
    return str(val).strip() if val is not None else ""


def _has_meaningful_table_content(block):
    for row in block.get("rows") or ():
        if isinstance(row, dict):
            if any(_cell_text(cell) or (
                isinstance(cell, dict) and any(_cell_text(child) for child in cell.get("kids", ()))
            ) for cell in row.get("cells", ())):
                return True
        elif isinstance(row, (list, tuple)) and any(_cell_text(cell) for cell in row):
            return True
    for cell in block.get("headers") or ():
        if _cell_text(cell):
            return True
    return False


def verified_visual_description(record, block, source_version, source_sha256):
    verification = record.get("verification")
    description = record.get("description")
    bbox = block.get("bbox")
    return (isinstance(source_sha256, str) and bool(re.fullmatch(r"[0-9a-f]{64}", source_sha256))
            and isinstance(verification, dict)
            and record.get("generation_origin") == "source_crop"
            and verification.get("kind") == "source_transcription"
            and verification.get("pdf_sha256") == source_sha256
            and record.get("source_version") == source_version
            and verification.get("figure_id") == record.get("figure_id") == str(block.get("figure_id", block["id"]))
            and verification.get("page") == record.get("page") == block["page"]
            and isinstance(crop_digest := verification.get("crop_sha256"), str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", crop_digest))
            and record.get("crop_sha256") == record.get("image_sha256") == crop_digest
            and isinstance(bbox, (list, tuple)) and len(bbox) == 4
            and list(bbox) == record.get("crop_bbox") == verification.get("bbox")
            and isinstance(description, str)
            and verification.get("description_sha256") == sha256(description.encode("utf-8")).hexdigest())


def source_text_issue(block):
    if block.get("formula_provenance") == "source_positioned_glyphs":
        return "formula_structure_unverified"
    content = block.get("content")
    if isinstance(content, str) and any(char == "\ufffd" or category(char) == "Co" for char in content):
        return "undecodable_source_glyphs"
    return None


def _native_text_proof_valid(block, source_sha256):
    proof=block.get("native_text_source_proof")
    content=block.get("content")
    if not (
        isinstance(proof,dict) and isinstance(content,str)
        and proof.get("kind") in {"unique_native_page_text","unique_native_child_text",
                                  "unique_native_positioned_row","identical_native_page_occurrences",
                                  "recovered_positioned_page_text"}
        and isinstance(digest:=proof.get("pdf_sha256"),str) and re.fullmatch(r"[0-9a-f]{64}",digest)
        and (source_sha256 is None or source_sha256==digest)
        and isinstance(page_hash:=proof.get("page_text_sha256"),str) and re.fullmatch(r"[0-9a-f]{64}",page_hash)
        and type(proof.get("page")) is int and proof["page"]==block.get("page")
        and isinstance(box:=block.get("bbox"),(list,tuple)) and len(box)==4
        and all(type(v) in (int,float) and isfinite(v) for v in box)
        and box[0]<box[2] and box[1]<box[3] and proof.get("bbox")==list(box)
        and proof.get("text_sha256")==sha256(content.encode("utf-8")).hexdigest()
        and block.get("native_search_text")==" ".join(content.split())
        and ("logical_heading" not in block or (block.get("type")=="heading"
             and isinstance(label:=block["logical_heading"],str)
             and "".join(label.split())=="".join(content.split())))
    ):
        return False
    if proof["kind"]=="identical_native_page_occurrences":
        offsets=proof.get("candidate_offsets")
        if (not isinstance(offsets,list) or not 2<=len(offsets)<=64
                or offsets!=block.get("physical_page_text_offset_candidates")
                or "physical_page_text_offsets" in block or "start" in proof or "end" in proof):
            return False
        previous=0
        for offset in offsets:
            if (not isinstance(offset,list) or len(offset)!=2
                    or any(type(v) is not int for v in offset)):
                return False
            a,b=offset
            if not previous<=a<b or b-a!=len(content):return False
            previous=b
        return True
    a,b=proof.get("start"),proof.get("end")
    return (type(a) is int and type(b) is int and 0<=a<b and b-a==len(content)
            and block.get("physical_page_text_offsets")==[a,b])


def classify_block(block, figures, source_version, *, attach_description=False, source_sha256=None):
    kind = block.get("type")
    content = block.get("content")
    has_text = isinstance(content, str) and bool(content.strip())
    if block.get("exclusion_reason"):
        return "excluded", block["exclusion_reason"]
    if reason := block.get("structural_unresolved_reason"):
        return "unresolved", reason
    if block.get("proof_scope")=="discovery_only" or block.get("native_text_source_proof_status")=="unverified":
        return "unresolved", "native_text_source_unverified"
    if ("native_text_source_proof" in block or block.get("native_text_source_proof_status")=="verified") and not _native_text_proof_valid(block,source_sha256):
        return "unresolved", "native_text_source_proof_mismatch"
    if reason := source_text_issue(block):
        return "unresolved", reason
    if block.get("figure_axis_ticks"):
        return "excluded", "figure_axis_ticks"
    if block.get("running_header_footer"):
        return "excluded", "running_header_footer"
    if kind == "list":
        return ("container", None) if block.get("child_ids") else ("unresolved", "list_children_unavailable")
    if kind in FIGURE_TYPES:
        if attach_description:
            block.pop("description", None)
            block.pop("description_provenance", None)
            block.pop("description_verification", None)
            if has_text and content.startswith(DESCRIPTION_LABEL):
                block.pop("content")
        if block.get("unverified_tick_glyphs"):
            return "unresolved", "axis_tick_glyphs_need_visual_verification"
        if (
            block.get("figure_provenance") == "source_layout" and block.get("page")
            and block.get("bbox") and block.get("caption") and block.get("source_fragments")
            and block.get("source_labels") and not block.get("figure_description_required")
            and block.get("source_version", source_version) == source_version
        ):
            return "evidence", None
        figure_id = str(block.get("figure_id", block["id"]))
        accepted = figures.get(figure_id)
        unverified_description = False
        if accepted:
            description = accepted.get("description")
            if (
                accepted.get("figure_id") == figure_id and block["page"] is not None
                and block["page"] == accepted.get("page")
                and source_version == accepted.get("source_version", source_version)
                and isinstance(description, str) and description.strip() and not unreadable(description)
            ):
                if attach_description or source_sha256 is not None:
                    if verified_visual_description(accepted, block, source_version, source_sha256):
                        if attach_description:
                            block["description"] = description
                            block["description_provenance"] = "source_transcription"
                            block["description_verification"] = accepted["verification"]
                        return "evidence", None
                    if attach_description:
                        block["description_provenance"] = "generated_unverified"
                    unverified_description = True
                else:
                    return "evidence", None
        if isinstance(block.get("alt_text"), str) and block["alt_text"].strip() and not unreadable(block["alt_text"]):
            return "evidence", None
        return "unresolved", "visual_description_unverified" if unverified_description else "figure_description_missing_or_unbound"
    if kind == "table":
        if (
            block.get("header_source") == "empty"
            and not block.get("headers")
            and not block.get("rows")
            and block.get("row_count") == 0
        ):
            return "excluded", "empty_workbook_sheet"
        if not block.get("rows") and not (block.get("headers") and block.get("row_count") == 0):
            return "unresolved", "table_grid_missing"
        if block.get("rows") and not _has_meaningful_table_content(block):
            return "unresolved", "table_cells_empty"
        if block.get("table_provenance") == "markdown" and not block.get("grid_verified"):
            return "unresolved", "native_table_structure_unverified"
        return "evidence", None
    if kind in {"sheet", "chart"} and (block.get("rows") or block.get("title")):
        return "evidence", None
    if not has_text:
        if block.get("child_ids"):
            return "container", None
        return "unresolved", "content_missing"
    if kind == "heading" and (type(block.get("level")) is not int or not 1 <= block["level"] <= 6):
        return "unresolved", "heading_alignment_missing"
    return "evidence", None



def annotate_blocks(blocks, figures, source_version, *, source_sha256=None, attach_description=False):
    for block in blocks:
        if block.get("reason") == "visual_description_unverified":
            block.pop("reason")
        status, reason = classify_block(
            block, figures, source_version, attach_description=attach_description, source_sha256=source_sha256,
        )
        block["status"] = status
        if reason:
            block["reason"] = reason
