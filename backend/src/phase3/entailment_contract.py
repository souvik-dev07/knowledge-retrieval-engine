"""A single, bounded entailment verdict with independently bound answer slots.

This contract is opt-in for qualification; corpus targets are never inputs.
The model judges interpretation. The server fixes the acceptable evidence
interval, the raw answer text, and which facts may leave the boundary.
"""
from __future__ import annotations
from hashlib import sha256

VERSION = "single-entailment-v1"


def context_labels(candidate, parts, *, max_bytes=400):
    """Only source-bound navigation from the same publication. Never answer proof."""
    if not parts:
        return []
    key = lambda c: (c.document_id, c.publication_id, c.source_version,
                     c.published_version, c.artifact_sha256)
    identity = key(parts[0].citation)
    records = []
    used = 0
    seen = set()
    for p in candidate.passages:
        if p.role not in {"parent_section", "caption"} or key(p.citation) != identity:
            continue
        if p.role == "caption" and p.citation.page != parts[0].citation.page:
            continue
        if p.citation.passage_sha256 != sha256(p.text.encode()).hexdigest():
            continue
        size = len(p.text.encode())
        if not size or p.citation.citation_id in seen or used + size > max_bytes:
            continue
        records.append({"role":p.role, "label":p.text})
        seen.add(p.citation.citation_id)
        used += size
    # Table cells/headers are not a prose shortcut: a value and its header
    # require the structured executor's canonical, verified physical grid.
    return records


def bind_answer_slots(raw, selected):
    """Reject a floating or invented answer; preserve original bytes and units."""
    if raw.get("contract_version") != VERSION or not selected:
        return None
    values = raw.get("answer_spans")
    if (not isinstance(values, list) or not 1 <= len(values) <= 3
            or any(type(v) is not str or not v.strip() or len(v) > 500 for v in values)
            or len(set(values)) != len(values)):
        return None
    anchors = []
    for value in values:
        matches = []
        for p,a,b in selected:
            c = p.citation
            if (p.role != "primary" or p.proof_scope != "claim" or not 0<=a<b<=len(p.text)
                    or c.passage_sha256 != sha256(p.text.encode()).hexdigest()
                    or c.start is None or c.end is None or c.end-c.start != len(p.text)):
                return None
            left=a
            while (pos:=p.text.find(value,left,b))>=0:
                end=pos+len(value)
                # '5' cannot be grounded by '15'; do not accept a partial
                # decimal value or a short value that drops its attached unit.
                numeric = any(x.isdigit() for x in value)
                glued = ((pos and value[0].isalnum() and p.text[pos-1].isalnum())
                         or (end<len(p.text) and value[-1].isalnum() and p.text[end].isalnum())
                         or (numeric and end<len(p.text) and p.text[end] in "%‰")
                         or (numeric and end+1<len(p.text) and p.text[end] in ".," and p.text[end+1].isdigit())
                         or (numeric and pos>1 and p.text[pos-1] in ".," and p.text[pos-2].isdigit()))
                # This is quantity integrity, not a linguistic proof rule.
                if numeric and value[-1].isdigit():
                    following = p.text[end:].lstrip().split(maxsplit=1)
                    if following and following[0].strip(".,;:()[]").casefold() in {
                            "kg","g","mg","km","cm","mm","m","kpa","pa","hz","khz","ms","s",
                            "kg/s","m/s","mph","kwh","kw","w","v","a","percent","percentage",
                            "kilograms","grams","milligrams","metres","meters","centimetres",
                            "millimetres","litres","liters","minutes","hours","days","seconds",
                            "euros","dollars","degrees","%","‰"}:
                        glued = True
                if not glued:
                    matches.append((c.citation_id,c.start+pos,c.start+end))
                left=pos+1
        if len(matches)!=1:
            return None
        anchors.append(matches[0])
    return tuple(anchors)
