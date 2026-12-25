"""Assemble typed evidence and deterministic narrative chunks from Phase 1."""

import json
import logging
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from phase1.extraction.offline_prose import physical_canonical_prose
from phase1.publication import HEADING, active_lines, reconcile_markdown
from phase1.publication.heading_text import heading_navigation_text
from phase1.publication.coverage import classify_block
from phase1.publication.replay import recover_legacy
from phase2.chunking.narrative import build_narrative_chunks
from phase2.contracts import BlockStatus, CanonicalIssue

logger = logging.getLogger(__name__)
_NARRATIVE = {"paragraph", "text block", "text", "list item"}
_STATUSES = {status.value for status in BlockStatus}


def _markdown_only(markdown):
    """Handle standalone text; without a source inventory every PDF page is unknown."""
    blocks = []
    prose = []
    lines = markdown.splitlines()
    headings = dict(active_lines(lines))
    for index, raw in enumerate([*lines, ""]):
        heading = HEADING.fullmatch(headings.get(index, ""))
        if (heading or not raw.strip()) and prose:
            blocks.append({"id": f"line-{prose[0][0] + 1}", "type": "paragraph",
                           "content": "\n".join(line for _, line in prose), "page": None})
            prose = []
        if heading:
            blocks.append({"id": f"heading-{index + 1}", "type": "heading",
                           "content": heading[2], "level": len(heading[1]), "page": None})
        elif raw.strip():
            prose.append((index, raw))
    return blocks




class ContextAwareChunker:
    def __init__(self, max_tokens=2048, overlap_tokens=192):
        if max_tokens < 4 or not 0 <= overlap_tokens <= max_tokens - 4:
            raise ValueError("Invalid narrative chunk or overlap token bound")
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def chunk(self, text, blocks_data=None):
        data = blocks_data or {}
        if (digest := data.get("markdown_sha256")) is not None and digest != sha256(text.encode("utf-8")).hexdigest():
            raise ValueError("blocks.json does not match repaired.md")
        supplied = data.get("blocks")
        if supplied is not None and not isinstance(supplied, (list, tuple)):
            raise ValueError("Malformed structured blocks")
        if supplied is not None and any(not isinstance(block, dict) or "id" not in block for block in supplied):
            raise ValueError("Invalid structured block identity")
        if supplied and data.get("publication_schema") == 2:
            raw_blocks = deepcopy(list(supplied))
        elif supplied:
            _, recovered = recover_legacy(text, data) if data.get("figures") is not None else (text, {
                **data, "blocks": reconcile_markdown(text, supplied)[1],
            })
            data = recovered
            raw_blocks = data["blocks"]
        elif supplied is None:
            raw_blocks = _markdown_only(text)
        else:
            raw_blocks = []

        blocks = {}
        pages = defaultdict(list)
        sections = []
        section_stack = []
        root_ids = []
        chunks = []
        evidence_ids = []
        run = []
        identity = [data.get(field) for field in ("document_id", "source_version", "published_version")]
        coverage = Counter(dict.fromkeys(sorted(_STATUSES), 0))
        issues: list[CanonicalIssue] = list(data.get("unresolved") or ())
        if supplied is None:
            issues.append({"kind": "extraction", "reason": "canonical_blocks_missing"})

        def flush():
            if run:
                chunks.extend(build_narrative_chunks(
                    run, identity=identity, heading_ids=[section["id"] for section in section_stack],
                    heading_path=[heading_navigation_text(blocks[str(section["id"])]) for section in section_stack],
                    max_tokens=self.max_tokens, overlap_tokens=self.overlap_tokens,
                ))
                run.clear()

        native = data.get("native_structure") or {}
        sheets = {sheet["name"]: sheet for sheet in native.get("sheets", ())}
        for sequence, block in enumerate(raw_blocks, 1):
            if block.get("type") == "table" and "rows" not in block and native:
                origin = sheets.get(block.get("sheet_name")) if "sheet_name" in block else native
                if origin and "rows" in origin and origin.get("row_count") == block.get("row_count"):
                    block["rows"] = origin["rows"]
            block_id = block["id"]
            key = str(block_id)
            if key in blocks:
                raise ValueError(f"Duplicate structured block ID: {key}")
            for field, expected in zip(("source_version", "published_version"), identity[1:], strict=True):
                if expected is not None and block.get(field, expected) != expected:
                    raise ValueError(f"Structured block {field} mismatch: {key}")
            page = block.get("page")
            block["page"] = page if type(page) is int and page > 0 else None
            block["sequence"] = sequence
            status, reason = classify_block(
                block, data.get("figures") or {}, identity[1], attach_description=True,
                source_sha256=data.get("source_sha256"),
            )
            if status == "evidence" and block.get("line_group_provenance") == "positioned_contiguous_text_lines":
                try:
                    block = physical_canonical_prose(block)
                except (TypeError, ValueError, AttributeError):
                    status, reason = "unresolved", "positioned_prose_source_mismatch"
            block["status"] = status
            if reason:
                block["reason"] = reason
            coverage[status] += 1
            blocks[key] = block
            if block["page"] is not None:
                pages[block["page"]].append(block_id)

            if status == "evidence" and block["type"] == "heading":
                flush()
                level = block["level"]
                while section_stack and section_stack[-1]["level"] >= level:
                    section_stack.pop()
                parent = section_stack[-1] if section_stack else None
                section = {"id": block_id, "level": level, "parent_id": parent["id"] if parent else None,
                           "block_ids": [], "child_ids": [], "page_refs": []}
                sections.append(section)
                if parent:
                    parent["child_ids"].append(block_id)
                section_stack.append(section)
            else:
                target = section_stack[-1]["block_ids"] if section_stack else root_ids
                target.append(block_id)

            if block["page"] is not None:
                for section in section_stack:
                    if block["page"] not in section["page_refs"]:
                        section["page_refs"].append(block["page"])

            if status == "evidence" and block["type"] in _NARRATIVE:
                if (block.get("native_cell_prose_provenance") == "independent_child_text_only"
                        or block.get("native_recovery_origin") == "original_positioned_words"
                        or block.get("proof_scope") == "literal_only"):
                    # Never concatenate independent rich-text table cells as if
                    # they were one paragraph or a verified row relationship.
                    flush()
                    run.append(block)
                    flush()
                else:
                    run.append(block)
            elif status != "container":
                flush()
                if status == "evidence" and block["type"] != "heading":
                    evidence_ids.append(block_id)
                if status == "unresolved":
                    issues.append({"kind": block.get("type"), "target_id": block_id,
                                   "page": block["page"], "reason": reason})
        flush()

        for index, chunk in enumerate(chunks):
            chunk["previous_chunk_id"] = chunks[index - 1]["id"] if index else None
            chunk["next_chunk_id"] = chunks[index + 1]["id"] if index + 1 < len(chunks) else None

        dispositions = data.get("page_dispositions") or {}
        for page in data.get("source_pages") or ():
            if dispositions.get(str(page)) in {"verified_blank", "verified_page_furniture"}:
                pages.setdefault(page, [])
        missing_pages = sorted(
            set(data.get("source_pages") or ()) - pages.keys()
            | {page for issue in issues if issue.get("kind") == "missing_page" and (page := issue.get("page"))}
        )
        for block in blocks.values():
            key = str(block["id"])
            references = {
                str(ident) for ident in [*block.get("child_ids", ()), block.get("parent_id"), block.get("caption_id")]
                if ident is not None
            }
            if references - blocks.keys() or key in references:
                issues.append({"kind": block.get("type"), "target_id": block["id"], "page": block["page"],
                               "reason": "invalid_structural_reference"})

        status = data.get("document_status", data.get("extraction_status"))
        status_value = str(status or "").upper()
        offline_review = status_value == "PARTIAL" and bool(blocks) and any(
            issue.get("reason") == "offline_visual_layout_unverified" for issue in issues
        )
        if status_value in {"FAILED", "FAILURE", "ERROR"} or (not coverage["evidence"] and not offline_review):
            final_status = "FAILED"
        elif (
            status_value in {"PARTIAL", "INCOMPLETE"} or issues or missing_pages
            or (str(data.get("filename") or "").lower().endswith(".pdf")
                and any(row["page"] is None and row["status"] == "evidence" for row in blocks.values()))
        ):
            final_status = "PARTIAL"
        else:
            final_status = "COMPLETE"

        return {
            "schema_version": "2.0", "document_id": identity[0],
            "filename": data.get("filename"), "source_version": identity[1], "published_version": identity[2],
            "document_status": status, "status": final_status, "total_pages": len(pages),
            **({"page_dispositions": dispositions} if dispositions else {}),
            "missing_pages": missing_pages, "total_blocks": len(blocks), "coverage": dict(coverage),
            "unresolved": issues, "blocks": blocks, "sections": sections, "root_block_ids": root_ids,
            "pages": [{"page": page, "block_ids": ids} for page, ids in sorted(pages.items())],
            "unknown_page_block_ids": [row["id"] for row in blocks.values() if row["page"] is None],
            "chunks": chunks, "typed_evidence_ids": evidence_ids,
            "token_budget": {"count": "utf8_bpe_upper_bound", "max_tokens": self.max_tokens,
                             "overlap_tokens": self.overlap_tokens},
        }


def chunk_document_dir(doc_dir, output_filename="chunked.json"):
    markdown = (doc_dir / "repaired.md").read_bytes().decode("utf-8")
    blocks = json.loads((doc_dir / "blocks.json").read_text(encoding="utf-8"))
    result = ContextAwareChunker().chunk(markdown, blocks)
    output_path = doc_dir / output_filename
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path


def chunk_output_directory(output_dir: Path, docs=None):
    target_dirs = [output_dir / name for name in docs] if docs else [
        path for path in sorted(output_dir.iterdir())
        if path.is_dir() and (path / "repaired.md").is_file() and (path / "blocks.json").is_file()
    ]
    return [chunk_document_dir(path) for path in target_dirs]
