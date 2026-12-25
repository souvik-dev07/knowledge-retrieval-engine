"""Bind an explicit single-requirement source reference inside an authorized snapshot."""
from __future__ import annotations

import re
from pathlib import PurePath

from .contracts import QueryPlan
from .planner import decompose_query

_PREFIX = re.compile(r"^according to\s+(?P<source>[^,]+),\s*(?P<claim>.+)$", re.I)
_SUFFIX = re.compile(r"^(?P<claim>.+?)\s+according to\s+(?P<source>[^,?]+)\??$", re.I)
_SECTION_SUFFIX = re.compile(
    r"^(?P<claim>.+?)\s+(?:in|from)\s+(?P<source>.+?\s+section\s+\d+(?:\.\d+)*)\??$", re.I,
)
_DOC_SUFFIX = re.compile(r"^(?P<claim>what\s+is\s+(?:.+?\s+for\s+.+|.+?\s+and\s+(?:position|index)\s+mapping))\s+(?:in|from)\s+(?P<source>[^,?]+)\??$",re.I)
_FIGURE_SOURCE = re.compile(
    r"^what does (?:figure|chart)\s+[A-Z]?\d+(?:\.\d+)*[a-z]?\s+(?:in|from)\s+"
    r"(?:the\s+)?(?P<source>.+?)\s+(?:show|illustrate|depict)\??$", re.I)
_FILE_EXTENSIONS = {".pdf", ".txt", ".log", ".md", ".csv", ".xlsx", ".xls", ".xlsm", ".docx", ".pptx"}


def _key(text: str) -> str:
    value = text.strip().strip('\"“”\'').casefold()
    suffix = PurePath(value).suffix
    if suffix in _FILE_EXTENSIONS:
        value = value[:-len(suffix)]
    return re.sub(r"[\s_-]+", "", value)


def _cover_identifier_keys(doc):
    """Exact bibliographic identifiers visible in the committed cover headings."""
    out=set()
    for section in doc.sections:
        if not set(section.page_refs).intersection({1,2}):
            continue
        title=" ".join(section.title.split())
        # A bare identifier title, or an explicit publication series followed
        # by its identifier. Do not extract references from prose or later headings.
        bare=re.fullmatch(r"([A-Z][A-Z0-9/&-]{1,15})\s+([0-9][A-Za-z0-9.-]*)",title)
        series=re.match(r"^([A-Z][A-Z0-9/&-]{1,15})\s+"
                        r"((?:[A-Z][a-z]+\s+){0,3}(?:Publication|Bulletin|Standard|Report|Specification))"
                        r"\s+([0-9][A-Za-z0-9.-]*)(?=\s|$)",title)
        if bare:
            out.add(_key(title))
        if series:
            owner,kind,number=series.groups()
            out.add(_key(f"{owner} {kind} {number}"))
            out.add(_key(f"{owner} {''.join(w[0] for w in kind.split())} {number}"))
    return out


def source_name_matches(label, pairs):
    """Resolve an exact file/id or unique verified first-page title.

    Titles are already authorized Knowledge Map metadata. No content scan or
    fuzzy search can narrow an explicit source reference.
    """
    key = _key(label)
    if not key:
        return ()
    direct = tuple((p,d) for p,d in pairs if key in {_key(p.document_id),_key(d.filename)})
    if direct:
        return direct
    titles = tuple((p,d) for p,d in pairs if any(
        s.level==1 and s.parent_id is None and 1 in s.page_refs and _key(s.title)==key
        for s in d.sections))
    identifiers = tuple((p,d) for p,d in pairs if key in _cover_identifier_keys(d))
    named = tuple(pair for pair in pairs if pair in titles or pair in identifiers)
    if named:
        return named
    # A multi-token filename reference may omit a date/version prefix or
    # suffix. Match a contiguous whole-token sequence only, never a substring.
    # Return every match so the caller can reject ambiguity.
    tokens = re.findall(r"[a-z0-9]+", label.casefold())
    if len(tokens) < 2:
        return ()
    def contains(name):
        words = re.findall(r"[a-z0-9]+", PurePath(name).stem.casefold())
        return any(words[i:i+len(tokens)] == tokens for i in range(len(words)-len(tokens)+1))
    return tuple((p,d) for p,d in pairs if contains(d.filename) or contains(p.document_id))


def _matching_sections(doc, number):
    return [section for section in doc.sections if re.match(
        rf"^(?:section\s+)?{re.escape(number)}(?:\.?\s+|$)", section.title, re.I)]


def section_input_ids(req, documents) -> frozenset[str] | None:
    """Return only committed input IDs whose evidence belongs to the named section."""
    if not req.section_hint:
        return None
    if len(documents) != 1:
        return frozenset()
    _, doc = next(iter(documents.values()))
    matches = _matching_sections(doc, req.section_hint)
    if len(matches) != 1:
        return frozenset()
    path = matches[0].heading_path
    descendants = {section.id for section in doc.sections if section.heading_path[:len(path)] == path}
    return frozenset(iid for ref in doc.evidence if descendants.intersection(ref.heading_ids)
                     for iid in ref.embedding_input_ids)


def bind_named_source(plan: QueryPlan, discovery):
    """Keep original request offsets while separating an exact source name from its claim.

    Only names uniquely matching the already authorized metadata may narrow the
    claim. Explicit user document IDs continue to limit discovery. An unmatched
    document-like name is an ambiguity, never permission to answer from a decoy.
    """
    eligible, scopes, missing_auth = discovery
    if missing_auth or len(plan.requirements) != 1:
        return plan, discovery
    req = plan.requirements[0]
    if req.planning_reason or req.document_hints or req.dependencies or req.kind == "compare":
        return plan, discovery
    figure_source = _FIGURE_SOURCE.fullmatch(req.text)
    doc_suffix = _DOC_SUFFIX.fullmatch(req.text)
    if doc_suffix and re.search(r"\b(?:where|group by|order by|sorted by|sort by)\b",doc_suffix["source"],re.I):
        doc_suffix = None
    match = figure_source or _PREFIX.fullmatch(req.text) or _SUFFIX.fullmatch(req.text) or _SECTION_SUFFIX.fullmatch(req.text) or doc_suffix
    if not match:
        return plan, discovery
    label = match["source"].strip().strip('\"“”\'')
    section = re.fullmatch(r"(.+?)\s+section\s+(\d+(?:\.\d+)*)", label, re.I)
    source_name = section[1] if section else label
    section_number = section[2] if section else None
    # Table-qualified references still have a hard document boundary. Keep
    # the original requirement for the typed binder after resolving the source.
    table_source = re.fullmatch(r"table\s+[\w.-]+\s+of\s+(.+)", source_name, re.I)
    if table_source:
        source_name = table_source[1]
    matched = source_name_matches(source_name, tuple(eligible.values()))
    if figure_source and not matched:
        source_name = re.sub(r"\s+(?:paper|report|document|manual)$","",source_name,flags=re.I)
        matched = source_name_matches(source_name, tuple(eligible.values()))
    matching = {key: pair for key, pair in eligible.items() if pair in matched}
    if len(matching) != 1:
        # A temporal row criterion is not an unnamed numeric document.
        # Preserve an actual exact source match, quoted identifiers, explicit
        # extensions and explicit source clauses. An unlabelled four-digit
        # year following a loose "in/from" does not establish source intent.
        if (not matching and match is doc_suffix
                and not match["source"].strip().startswith(('"', '“', "'"))
                and re.fullmatch(r"(?:year\s+)?[0-9]{4}", label, re.I)):
            return plan, discovery
        document_like = bool(re.search(r"\d", label) or PurePath(label).suffix.lower() in _FILE_EXTENSIONS
                             or match["source"].strip().startswith(('"', '“')))
        if matching or document_like or figure_source:
            rejected = req.model_copy(update={"kind": "unbound", "planning_reason": "ambiguous_requirement",
                                               "document_hints": (label,)})
            return plan.model_copy(update={"requirements": (rejected,)}), ({}, {}, False)
        return plan, discovery
    if section_number and len(_matching_sections(next(iter(matching.values()))[1], section_number)) != 1:
        rejected = req.model_copy(update={"kind": "unbound", "planning_reason": "ambiguous_requirement",
                                           "document_hints": (label,)})
        return plan.model_copy(update={"requirements": (rejected,)}), ({}, {}, False)
    if table_source or figure_source:
        bound = req.model_copy(update={"document_hints": (label,)})
        return plan.model_copy(update={"requirements": (bound,)}), (matching, {req.id: list(matching)}, False)
    claim = match["claim"].strip()
    sub = decompose_query(claim, max_requirements=1, query_id=plan.query_id, preserve_structured_operands=True)
    if len(sub.requirements) != 1:
        rejected = req.model_copy(update={"kind": "unbound", "planning_reason": "ambiguous_requirement",
                                           "document_hints": (label,)})
        return plan.model_copy(update={"requirements": (rejected,)}), ({}, {}, False)
    subreq = sub.requirements[0]
    start = req.offset_start + match.start("claim") + subreq.offset_start
    bound = subreq.model_copy(update={"id": req.id, "offset_start": start,
                                        "offset_end": start + len(subreq.text), "document_hints": (label,),
                                        "section_hint": section_number})
    # The filtered snapshot, not an LLM hint, controls both initial and wider search.
    return plan.model_copy(update={"requirements": (bound,)}), (matching, {req.id: list(matching)}, False)
