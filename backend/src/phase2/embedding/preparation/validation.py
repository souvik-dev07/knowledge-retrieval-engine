"""Checks for the Phase 2 identity, source spans, and references."""

from collections import defaultdict

from phase1.publication.coverage import source_text_issue
from phase1.publication.heading_text import heading_navigation_text

NARRATIVE = {"paragraph", "text block", "text", "list item"}


def required_id(value):
    return type(value) in (str, int) and bool(str(value).strip())


def validate_document(doc):
    if doc.get("schema_version") != "2.0":
        raise ValueError("Expected chunked.json schema 2.0")
    for field in ("document_id", "source_version", "published_version", "filename"):
        if not required_id(doc.get(field)):
            raise ValueError(f"Missing canonical {field}")
    blocks = doc["blocks"]
    if not isinstance(blocks, dict):
        raise ValueError("Expected canonical block mapping")

    def block_for(ref):
        if not required_id(ref) or str(ref) not in blocks:
            raise ValueError(f"Invalid canonical block reference: {ref!r}")
        return blocks[str(ref)]

    invalid = set()
    unsafe = set()
    for issue in doc.get("unresolved", []):
        target = str(issue.get("target_id"))
        if issue.get("reason") == "invalid_structural_reference":
            invalid.add(target)
        elif target in blocks:
            unsafe.add(target)

    section_map = {str(section["id"]): section for section in doc["sections"]}
    if len(section_map) != len(doc["sections"]):
        raise ValueError("Duplicate section ID")
    memberships = {}
    paths = {}
    for key, section in section_map.items():
        heading = block_for(key)
        if heading["type"] != "heading" or heading["status"] != "evidence":
            raise ValueError(f"Invalid section heading: {key}")
        path = [section["id"]]
        parent = section.get("parent_id")
        while parent is not None:
            ancestor = section_map.get(str(parent))
            if ancestor is None or str(parent) in map(str, path):
                raise ValueError(f"Invalid section ancestry: {key}")
            if str(path[-1]) not in map(str, ancestor["child_ids"]):
                raise ValueError(f"Inconsistent section ancestry: {key}")
            path.append(parent)
            parent = ancestor.get("parent_id")
        paths[key] = list(reversed(path))
        for child in section["child_ids"]:
            if str(child) not in section_map or str(section_map[str(child)].get("parent_id")) != key:
                raise ValueError(f"Invalid section child: {child}")
        for member in section["block_ids"]:
            block_for(member)
            if str(member) in memberships:
                raise ValueError(f"Duplicate section membership: {member}")
            memberships[str(member)] = paths[key]

    for ref in doc.get("root_block_ids", []):
        block_for(ref)
        if str(ref) in memberships or str(ref) in section_map:
            raise ValueError(f"Invalid root membership: {ref}")

    for key, block in blocks.items():
        if source_text_issue(block):
            unsafe.add(key)
        if not required_id(block.get("id")) or str(block["id"]) != key:
            raise ValueError(f"Block identity mismatch: {key}")
        for field in ("source_version", "published_version"):
            if block.get(field, doc[field]) != doc[field]:
                raise ValueError(f"Block {field} mismatch: {key}")
        if block["status"] not in {"evidence", "unresolved", "excluded", "container"}:
            raise ValueError(f"Invalid block status: {key}")
        refs = [block.get("parent_id"), block.get("caption_id"), block.get("continues_block_id"),
                *block.get("child_ids", ()), *block.get("fragment_ids", ())]
        for ref in refs:
            if ref is not None and (str(ref) not in blocks or str(ref) == key):
                invalid.add(key)
        seen = {key}
        parent = block.get("parent_id")
        while parent is not None and str(parent) in blocks:
            if str(parent) in seen:
                invalid.add(key)
                break
            seen.add(str(parent))
            parent = blocks[str(parent)].get("parent_id")
        for span in block.get("source_spans", []):
            content = block.get("content")
            if not isinstance(content, str) or not 0 <= span["start"] < span["end"] <= len(content):
                raise ValueError(f"Invalid source span: {key}")

    page_refs = [page["page"] for page in doc["pages"]]
    if len(page_refs) != len(set(page_refs)) or any(type(page) is not int or page < 1 for page in page_refs):
        raise ValueError("Invalid page index")
    for page in doc["pages"]:
        for ref in page["block_ids"]:
            if block_for(ref).get("page") != page["page"]:
                raise ValueError(f"Block page mismatch: {ref}")

    typed = doc["typed_evidence_ids"]
    if len(set(map(str, typed))) != len(typed):
        raise ValueError("Duplicate typed evidence ID")
    typed_keys = set(map(str, typed))
    for ref in typed:
        block = block_for(ref)
        if block["status"] != "evidence" or block["type"] in NARRATIVE | {"heading"}:
            raise ValueError(f"Invalid typed evidence ID: {ref}")

    chunks = doc["chunks"]
    ids = [chunk["id"] for chunk in chunks]
    if len(set(ids)) != len(ids) or set(ids) & blocks.keys() or not all(map(required_id, ids)):
        raise ValueError("Invalid or duplicate narrative chunk ID")
    intervals = defaultdict(list)
    high_water = defaultdict(int)
    for i, chunk in enumerate(chunks):
        for field in ("source_version", "published_version"):
            if chunk.get(field) != doc[field]:
                raise ValueError(f"Chunk {field} mismatch: {chunk['id']}")
        for name, offset in (("previous_chunk_id", -1), ("next_chunk_id", 1)):
            if chunk.get(name) != (ids[i + offset] if 0 <= i + offset < len(ids) else None):
                raise ValueError(f"Invalid chunk neighbor: {chunk['id']}")
        heading_ids = chunk["heading_ids"]
        if heading_ids and paths.get(str(heading_ids[-1])) != heading_ids:
            raise ValueError("Invalid chunk heading hierarchy")
        if chunk["heading_path"] != [heading_navigation_text(block_for(ref)) for ref in heading_ids]:
            raise ValueError("Chunk heading path differs from canonical headings")
        spans = chunk["spans"]
        if not spans or [span["block_id"] for span in spans] != chunk["source_block_ids"]:
            raise ValueError("Invalid chunk span references")
        if len(set(map(str, chunk["source_block_ids"]))) != len(spans):
            raise ValueError("Repeated block in one chunk span list")
        overlapping = new_bytes = 0
        for span in spans:
            ref, start, end = span["block_id"], span["start"], span["end"]
            row = block_for(ref)
            if (row["status"] != "evidence" or row["type"] not in NARRATIVE
                    or not isinstance(row.get("content"), str) or type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(row["content"])):
                raise ValueError(f"Invalid narrative span: {span}")
            if memberships.get(str(ref), []) != heading_ids:
                raise ValueError(f"Chunk section differs from source span: {ref}")
            overlap_end = min(end, max(start, high_water[str(ref)]))
            overlapping += len(row["content"][start:overlap_end].encode())
            new_bytes += len(row["content"][overlap_end:end].encode())
            high_water[str(ref)] = max(high_water[str(ref)], end)
            intervals[str(ref)].append((start, end))
        bound = chunk.get("overlap_token_upper_bound")
        configured = doc.get("token_budget", {}).get("overlap_tokens")
        if (type(bound) is not int or type(configured) is not int
                or not 0 <= overlapping <= bound <= configured or not new_bytes):
            raise ValueError(f"Invalid narrative overlap: {chunk['id']}")

    for key, block in blocks.items():
        if block["status"] != "evidence":
            continue
        if block["type"] not in NARRATIVE:
            if block["type"] != "heading" and key not in typed_keys:
                raise ValueError(f"Evidence absent from typed evidence index: {key}")
            continue
        covered = 0
        for start, end in sorted(intervals[key]):
            if start > covered:
                raise ValueError(f"Missing eligible narrative span: {key}")
            covered = max(covered, end)
        if covered != len(block["content"]):
            raise ValueError(f"Missing eligible narrative span: {key}")
    return memberships, invalid, unsafe
