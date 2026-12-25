"""Join physically consecutive PDF text-line fragments before prose admission.

Never infer missing characters or move lines across columns. Keep every recovered
source fragment and its physical locator in the resulting canonical block.
"""
from collections.abc import Callable
import re

_WORD = re.compile(r"[^\W\d_]{3,}")
_TERMINAL = re.compile(r"[.!?][\"'”’)\]]*\s*$")


def _paragraph(block: dict) -> bool:
    return (block.get('type') == 'paragraph' and block.get('text_provenance') == 'pdf_text_layer'
            and isinstance(block.get('content'), str) and bool(block.get('bbox'))
            and not block.get('parent_id') and not block.get('child_ids'))


def _edge_line(block: dict, last: bool) -> dict | None:
    lines=block.get('source_line_fragments') or []
    if lines:return lines[-1 if last else 0]
    if '\n' not in block['content']:return {'text':block['content'],'bbox':block['bbox']}
    return None


def _continues(previous: dict, following: dict) -> bool:
    if not _paragraph(previous) or not _paragraph(following) or previous['page'] != following['page']:
        return False
    a,b=_edge_line(previous,True),_edge_line(following,False)
    if a is None or b is None:return False
    ax, ay, ar, at = a['bbox']; bx, by, br, bt = b['bbox']
    ah, bh = at - ay, bt - by
    if min(ah, bh) <= 0 or max(ah, bh) / min(ah, bh) > 1.35:
        return False
    # Use actual edge-line positions even where Poppler groups one continuation
    # into a multi-line block. Mixed-script glyph heights can vary modestly.
    gap = ay - bt
    if abs(ax - bx) > max(3.0, .18 * ah) or not (-.15 * ah <= gap <= .65 * ah):
        return False
    if ar - ax < 8 * ah or len(_WORD.findall(a['text'])) < 5:
        return False
    if _TERMINAL.search(a['text']):return False
    return bool(b['text'].strip())


def _fragment_group(group: list[dict], start: int, end: int, suffix: str, content: str, *, accepted: bool) -> dict:
    """Preserve literal text and source fragment offsets; exclude nonintersecting boxes."""
    slices=[];box=[];pos=0
    for block in group:
        text=block['content'];bstart,bend=max(0,start-pos),min(len(text),end-pos)
        if bstart<bend:
            slices.append({'block_id':block['id'],'text':text[bstart:bend],'bbox':list(block['bbox']),
                           'locator':dict(block['locator']),'offset_start':bstart,'offset_end':bend})
            offset=0
            for line in block.get('source_line_fragments',[]) or [{'text':text,'bbox':block['bbox']}]:
                stop=offset+len(line['text'])
                if offset<bend and stop>bstart:box.append(line['bbox'])
                offset=stop+1
        pos+=len(text)+1
    bounds=[min(b[0] for b in box),min(b[1] for b in box),max(b[2] for b in box),max(b[3] for b in box)]
    # Restore logical words split by physical line wrapping. Keep the printed
    # hyphen (never guess discretionary hyphen removal), and preserve the raw
    # source fragment text and offsets for an independent glyph audit.
    breaks=[m.start() for m in re.finditer(r'(?<=[A-Za-z0-9]-)\n(?=[a-z0-9])|(?<=[\u3400-\u9fff])\n(?=[\u3400-\u9fff])',content)]
    logical=''.join(ch for i,ch in enumerate(content) if i not in set(breaks))
    merged={**group[0],'id':group[0]['id']+suffix,'content':logical,'bbox':bounds,'source_fragments':slices,
            'line_group_provenance':'positioned_contiguous_text_lines'}
    if breaks:merged['physical_wrap_offsets']=breaks
    merged.pop('source_line_fragments',None)
    if accepted:merged.pop('structural_unresolved_reason',None)
    else:merged['structural_unresolved_reason']='offline_text_requires_layout_review'
    return merged


def merge_prose_fragments(blocks: list[dict], is_prose: Callable[[list[str]], bool]) -> list[dict]:
    """Only publish a merged group when the original strict prose test passes."""
    output: list[dict] = []
    i = 0
    while i < len(blocks):
        group = [blocks[i]]
        while i + len(group) < len(blocks) and _continues(group[-1], blocks[i + len(group)]):
            group.append(blocks[i + len(group)])
            # Bounded source region; no arbitrary cross-page joining.
            if len(group) >= 80:
                break
        if len(group) > 1:
            text='\n'.join(b['content'] for b in group)
            if is_prose(text.splitlines()):
                output.append(_fragment_group(group,0,len(text),'',text,accepted=True))
            else:
                # Withhold an incomplete trailing clause/formula introduction,
                # but do not discard earlier complete, physically positioned prose.
                ends=[m.start() for m in re.finditer(r'(?<=[.!?])\s+(?=[A-Z])',text)]
                end=next((e for e in reversed(ends) if is_prose(text[:e].splitlines())),None)
                if end is not None and text[end:].strip():
                    tail_start=end+len(text[end:])-len(text[end:].lstrip())
                    output.append(_fragment_group(group,0,end,'',text[:end],accepted=True))
                    output.append(_fragment_group(group,tail_start,len(text),'-unresolved-tail',text[tail_start:],accepted=False))
                else:output.extend(group)
        else:output.extend(group)
        i += len(group)
    return output


def physical_prose_slice(block: dict, start: int, end: int) -> tuple[str,int,int]:
    """Recover printed text and physical offsets from a validated prose slice.

    Only explicit positioned-line wrap removals are allowed. All other
    characters, including printed hyphens, must exactly match the fragments.
    Offsets are into the reconstructed raw fragment stream, not PDF bytes.
    """
    if block.get("line_group_provenance")!="positioned_contiguous_text_lines":
        raise ValueError("missing positioned prose provenance")
    content=block.get("content")
    fragments=block.get("source_fragments")
    if not isinstance(content,str) or not isinstance(fragments,list) or not fragments:
        raise ValueError("missing positioned prose fragments")
    if not (type(start) is int and type(end) is int and 0<=start<end<=len(content)):
        raise ValueError("invalid logical span")
    raw_parts=[]
    for f in fragments:
        if not isinstance(f,dict) or not isinstance(f.get("text"),str):
            raise ValueError("invalid positioned fragment")
        a,b=f.get("offset_start"),f.get("offset_end")
        if type(a) is not int or type(b) is not int or not 0<=a<b or b-a!=len(f["text"]):
            raise ValueError("invalid fragment offsets")
        if not isinstance(f.get("locator"),dict) or f["locator"].get("page")!=block.get("page"):
            raise ValueError("fragment page mismatch")
        raw_parts.append(f["text"])
    raw="\n".join(raw_parts)
    wraps=block.get("physical_wrap_offsets",[])
    if not isinstance(wraps,list) or any(type(i) is not int for i in wraps) or len(set(wraps))!=len(wraps):
        raise ValueError("invalid wrap offsets")
    allowed={m.start() for m in re.finditer(r'(?<=[A-Za-z0-9]-)\n(?=[a-z0-9])|(?<=[\u3400-\u9fff])\n(?=[\u3400-\u9fff])',raw)}
    if not set(wraps)<=allowed:
        raise ValueError("unproven physical wrap removal")
    removed=set(wraps)
    positions=[i for i in range(len(raw)) if i not in removed]
    physical = block.get("canonical_text_representation") == "physical"
    logical = block.get("logical_content") if physical else content
    if "".join(raw[i] for i in positions) != logical:
        raise ValueError("logical text disagrees with positioned source")
    if physical:
        if content != raw:
            raise ValueError("physical canonical text disagrees with source fragments")
        return raw[start:end], start, end
    left,right=positions[start],positions[end-1]+1
    return raw[left:right],left,right


def physical_canonical_prose(block: dict) -> dict:
    """Publish printed source characters/spacing; keep logical text as derived metadata."""
    content = block.get("content")
    if not isinstance(content, str) or not content:
        raise ValueError("missing positioned prose content")
    raw, left, right = physical_prose_slice(block, 0, len(content))
    if left != 0 or right != len(raw):
        raise ValueError("incomplete physical source binding")
    if block.get("canonical_text_representation") == "physical" or raw == content:
        return block
    result = {**block, "content": raw, "logical_content": content,
              "canonical_text_representation": "physical"}
    if block.get("source_spans") is not None:
        ranges = []
        for span in block["source_spans"]:
            if span.get("page") != block.get("page"):
                raise ValueError("positioned prose source range crosses physical page")
            _, start, end = physical_prose_slice(block, span.get("start"), span.get("end"))
            ranges.append({**span, "start": start, "end": end})
        result["source_spans"] = ranges
    return result
