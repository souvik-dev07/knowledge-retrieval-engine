"""Resolve authorized source identities, committed schema columns and exact row labels."""

from __future__ import annotations

from .named_source import source_name_matches

from collections.abc import Iterable

from pathlib import PurePath

from phase2.knowledge_map.contracts import DocumentMap

from phase2.pipeline import PublicationCommitStore

from phase2.pipeline.contracts import CommitPointer

import re

Source = tuple[CommitPointer, DocumentMap]

class _BindingError(ValueError):
    pass

def _name(value: str) -> str:
    return " ".join(re.sub(r"[_-]", " ", value.strip().strip("\042'")).casefold().split())

def _unique(items: Iterable, absent: str, ambiguous: str):
    matches = tuple(items)
    if len(matches) != 1:
        raise _BindingError(ambiguous if matches else absent)
    return matches[0]

def _source_name(value: str) -> str:
    stripped = re.sub(r"^the\s+", "", value.strip(), flags=re.I)
    return _name(re.sub(r"\s+(?:csv\s+dataset|csv|dataset|pdf|workbook)$", "", stripped, flags=re.I))

def _header_aliases(block, headers):
    """Expose exact verified group/leaf labels; collisions stay ambiguous."""
    extra=block.model_extra or {}
    levels=extra.get("header_rows") or []
    if not extra.get("grid_verified") or len(levels)!=2 or not all(isinstance(r,list) for r in levels):
        return [() for _ in headers]
    aliases=[];leaf_index=0
    for group in levels[0]:
        if not isinstance(group,dict) or not isinstance(group.get("text"),str):
            return [() for _ in headers]
        width=group.get("colspan",1);height=group.get("rowspan",1)
        if type(width) is not int or not 1<=width<=len(headers) or height not in (1,2):
            return [() for _ in headers]
        if height==2:
            if width!=1:return [() for _ in headers]
            aliases.append((group["text"],));continue
        for _ in range(width):
            if leaf_index>=len(levels[1]):return [() for _ in headers]
            leaf=levels[1][leaf_index];leaf_index+=1
            if not isinstance(leaf,dict) or not isinstance(leaf.get("text"),str) or leaf.get("colspan",1)!=1:
                return [() for _ in headers]
            aliases.append((group["text"],leaf["text"]))
    if len(aliases)!=len(headers) or leaf_index!=len(levels[1]):
        return [() for _ in headers]
    return aliases

def _column_key(value):
    return _name(re.sub(r"[()]"," ",re.sub(r"\^\{\d+\}","",value)))

def _matches_column(column, name, *, quantity=False):
    aliases=(column[0],*(column[3] if len(column)>3 else ()))
    wanted=_column_key(name)
    if not wanted:return False
    if str(column[1])==name.strip():return True
    for alias in aliases:
        label=_column_key(alias)
        if wanted==label or (quantity and label==f"number of {wanted}"):
            return True
    return False

def _columns(source: str, sources: tuple[Source, ...], commits: PublicationCommitStore, hard_scoped: bool,
             *, explicit_structured: bool = False):
    table = re.search(r"\s+table(?:\s+(.+))?$", source, re.I)
    sheet = re.search(r"\s+sheet\s+(.+)$", source, re.I)
    part = table or sheet
    doc_name = _source_name(source[:part.start()] if part else source)
    matches = tuple(
        (p, d) for p, d in sources if doc_name in {
            _name(p.document_id), _name(PurePath(d.filename).stem), _name(d.filename),
        } or (not doc_name and hard_scoped and len(sources) == 1)
    )
    if not matches and doc_name:
        matches = source_name_matches(doc_name, sources)
    if not matches and not explicit_structured and not part:
        return None, ()
    pointer, doc = _unique(matches, "structured_source_unavailable", "ambiguous_structured_source")
    if pointer.kind == "dataset" and not table:
        if not doc.dataset or doc.dataset.artifact_id != pointer.dataset_artifact_id:
            raise _BindingError("structured_source_unavailable")
        choice = _unique(
            (s for s in doc.sheets if not sheet or _name(sheet[1]) in {_name(s.name), _name(s.id)}),
            "structured_sheet_unavailable", "ambiguous_structured_sheet",
        )
        return (
            {"source_kind": "dataset", "document_id": pointer.document_id, "sheet_id": choice.id},
            tuple((c.name, c.id, c.types) for c in choice.columns),
        )
    if pointer.kind != "document" or sheet or not table:
        raise _BindingError("explicit_table_required")
    # Block IDs and physical pages are committed locators. A visible table label
    # can only identify a table through its committed caption or label.
    from phase2.contracts import CanonicalArtifact

    retained = commits.canonical_publication(pointer)
    if retained is None or retained.digest != pointer.canonical_digest:
        raise _BindingError("canonical_artifact_unavailable")
    artifact = CanonicalArtifact.model_validate_json(retained.chunked)
    locator = _name(table[1] or "")
    page = re.fullmatch(r"(?:on )?page (\d+)", locator)

    def matches(ref):
        block = artifact.blocks.get(ref.id)
        if ref.type != "table" or ref.status != "evidence" or block is None or block.status != "evidence":
            return False
        if page:
            return ref.page == int(page[1])
        extra = block.model_extra or {}
        if locator == _name(ref.id) or locator == _name(str(extra.get("table_number", ""))):
            return True
        caption = artifact.blocks.get(str(extra.get("caption_id", "")))
        if caption and caption.status == "evidence" and caption.type == "caption":
            if locator and locator == _name(caption.content or ""):
                return True
            label = re.match(r"^table\s+([\w.-]+)", caption.content or "", re.I)
            return bool(label and locator == _name(label[1].rstrip(".")))
        return False

    ref = _unique(filter(matches, doc.blocks), "structured_table_unavailable", "ambiguous_structured_table")
    block = artifact.blocks[ref.id]
    headers = (block.model_extra or {}).get("headers") or ()
    chain: list[str] = []
    previous = ref.id
    while True:
        next_ids = [
            edge.source.id for edge in doc.edges
            if edge.kind == "continues_block_id" and edge.strength == "explicit" and edge.target.id == previous
            and edge.source.kind in {"block", "evidence"} and edge.target.kind in {"block", "evidence"}
        ]
        if not next_ids:
            break
        if len(next_ids) != 1 or next_ids[0] in {ref.id, *chain}:
            raise _BindingError("ambiguous_table_continuation")
        previous = next_ids[0]
        chain.append(previous)
    return (
        {"source_kind": "pdf_table", "document_id": pointer.document_id, "block_id": ref.id,
         "continuation_block_ids": tuple(chain)},
        tuple((str(name), idx, (), aliases) for idx,(name,aliases) in
              enumerate(zip(headers,_header_aliases(block,headers),strict=True),1)),
    )

def _hierarchical_row_lookup(target, leaf_value, columns, identity, sources, commits):
    """Choose a unique exact group/leaf column and a unique source row label.

    A leading adjective may qualify the whole table only when that modifier is
    explicitly present in its committed caption and the value selection is unique.
    """
    matches=[]
    for c in columns:
        if len(c)<4 or len(c[3])!=2:
            continue
        group,leaf=c[3]
        group_key=_column_key(group)
        if not group_key or _column_key(leaf)!=_column_key(leaf_value):
            continue
        target_key=_column_key(target)
        if target_key.startswith(group_key+" "):
            matches.append((c,target_key[len(group_key):].strip()))
    if not matches:
        return None
    selected,label=_unique(matches,"unknown_column","ambiguous_column")
    pointer,doc=_unique(((p,d) for p,d in sources if p.document_id==identity["document_id"]),
                        "structured_source_unavailable","ambiguous_structured_source")
    retained=commits.canonical_publication(pointer)
    if retained is None:
        raise _BindingError("canonical_artifact_unavailable")
    from phase2.contracts import CanonicalArtifact
    from .structured_grid import load_verified_pdf_grid
    from .support import _stem_match
    artifact=CanonicalArtifact.model_validate_json(retained.chunked)
    block=artifact.blocks.get(identity["block_id"])
    caption=artifact.blocks.get(str((block.model_extra or {}).get("caption_id"))) if block else None
    names={label}
    first,_,rest=label.partition(" ")
    if rest and first.endswith("ed") and caption and caption.status=="evidence" and _stem_match(first, _column_key(caption.content or "")):
        names.add(rest)
    grid,reason=load_verified_pdf_grid(pointer,retained,block_id=identity["block_id"],
          continuation_block_ids=identity.get("continuation_block_ids",()),max_rows=1000)
    if not grid:
        raise _BindingError(reason or "structured_table_unavailable")
    rows=[row for row in grid.rows if _column_key(row.cells[0].raw) in names]
    row=_unique(rows,"row_label_not_found","ambiguous_row_label")
    return selected,row.cells[0].raw
