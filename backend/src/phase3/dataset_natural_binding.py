"""Schema-anchored natural aggregate grammar over authorized datasets.

This compiler never scans rows, calls a provider, guesses a field, or treats
an arbitrary category/number as a column. Every consumed phrase is an
operation, an exact committed schema/source label, a bounded grammar token, or
an explicit typed predicate value. The existing typed executor retains all
publication, authorization, complete-scan and numeric guarantees.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import PurePath
import re

from .structured_binding_sources import Source, _BindingError, _name, _source_name
from .structured_contracts import ColumnPredicate, StructuredPlan
from .structured_executor import _to_decimal

_OPS = {
    "average": "avg", "avg": "avg", "mean": "avg",
    "minimum": "min", "min": "min", "lowest": "min", "smallest": "min",
    "maximum": "max", "max": "max", "highest": "max", "largest": "max",
    "sum": "sum", "total": "sum", "count": "count", "number of": "count", "total number of": "count",
}
_REQUEST = re.compile(
    r"^(?:(?:what\s+(?:is|are|was|were)|calculate|compute|find|show(?:\s+me)?|give\s+me|tell\s+me)\s+)?(?:the\s+)?",
    re.I,
)
_OP = re.compile(r"^(total\s+number\s+of|average|avg|mean|minimum|min|lowest|smallest|maximum|max|highest|largest|sum|total|count|number\s+of)\b\s*(?:of\s+)?", re.I)
_HOW_MANY = re.compile(r"^how\s+many\s+", re.I)
_COUNT_ROWS = re.compile(r"^(?:data\s+)?(?:rows?|records?|entries|observations?)\b", re.I)
_AFTER_COUNT = re.compile(r"^\s*(?:are\s+there|were\s+there|is\s+there|was\s+there|are\s+present|exist)\b", re.I)
_EXPLICIT_FILE = re.compile(r"\.(?:csv|xlsx|xlsm|xls|tsv)\b|\b(?:csv|dataset|spreadsheet|workbook)\b", re.I)
_CLAUSE = re.compile(r"(?<!\w)(grouped\s+by|group\s+by|for\s+each|that\s+have|that\s+has|where|having|whose|have|has|among|for|with|during|in|on|by|per)(?!\w)", re.I)
_SOURCE_CONNECTOR = re.compile(r"(?<!\w)(?:in|from)(?!\w)", re.I)
_SOURCE_PREFIX = re.compile(r"^(?:according\s+to|in|from)\s+(.+?),\s*(.+)$", re.I)
_SOURCE_ACCORDING = re.compile(r"\s+according\s+to\s+(.+)$", re.I)
_CLAUSE_BOUNDARY = re.compile(r"(?<!\w)(?:where|for\s+each|for|with|among|having|whose|that\s+have|that\s+has|have|has|grouped\s+by|group\s+by|by|per|during|on|in|from|are\s+there|were\s+there|is\s+there|was\s+there)(?!\w)", re.I)
_ARTICLE = re.compile(r"^(?:the\s+)",re.I)
_QUALIFIERS = re.compile(r"\b(?:or|and|approximately|about|roughly|not|except|unless|all|any|from)\b", re.I)
_HEADER_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_OPERATOR = (
    (re.compile(r"^(?:is\s+not\s+null|not\s+null)\b",re.I),"is_not_null"),
    (re.compile(r"^(?:is\s+null|null)\b",re.I),"is_null"),
    (re.compile(r"^(?:(?:is\s+)?(?:not\s+equal\s+to|not\s+equals)|is\s+not)\b|^!=",re.I),"ne"),
    (re.compile(r"^(?:is\s+)?(?:at\s+least|greater\s+than\s+or\s+equal\s+to)\b|^>=",re.I),"gte"),
    (re.compile(r"^(?:is\s+)?(?:at\s+most|less\s+than\s+or\s+equal\s+to)\b|^<=",re.I),"lte"),
    (re.compile(r"^(?:is\s+)?(?:greater\s+than|more\s+than|above|over|after)\b|^>",re.I),"gt"),
    (re.compile(r"^(?:is\s+)?(?:less\s+than|below|under|before)\b|^<",re.I),"lt"),
    (re.compile(r"^contains\b",re.I),"contains"),
    (re.compile(r"^(?:is|equal\s+to|equals)\b|^=",re.I),"eq"),
)


def _unquoted(text: str) -> str:
    """Keep offsets while hiding quoted values from grammar/source matching."""
    out=list(text);quote=None
    for i,c in enumerate(text):
        if quote:
            out[i]=" "
            if c==quote:
                quote=None
        elif c in ('"',"'") and (c=='"' or i==0 or not text[i-1].isalnum()):
            quote=c;out[i]=" "
    if quote:
        raise _BindingError("ambiguous_predicate_value")
    return "".join(out)


def _source_match(label: str, sources: tuple[Source,...]):
    """Full exact source/sheet aliases; no substrings or row values."""
    label=label.strip().strip('"\'').strip()
    sheet=None
    parts=re.fullmatch(r"(.+?)\s+sheet\s+(.+)",label,re.I)
    if parts:
        label,sheet=parts.groups()
        sheet=sheet.strip().strip('"\'')
    name=_source_name(label)
    matches=[]
    for p,d in sources:
        aliases={_name(str(p.document_id)),_name(d.filename),_name(PurePath(d.filename).stem),
                 _source_name(d.filename)}
        if name in aliases:
            matches.append((p,d))
    if len(matches)>1:
        raise _BindingError("ambiguous_structured_source")
    if not matches:
        return None
    p,d=matches[0]
    if sheet is not None and p.kind=="dataset":
        sheets=[s for s in d.sheets if _name(str(s.id))==_name(sheet) or _name(s.name)==_name(sheet)]
        if len(sheets)!=1:
            raise _BindingError("ambiguous_structured_sheet" if sheets else "structured_sheet_unavailable")
        return p,d,sheets[0].id
    return p,d,None


def _looks_structured_source(label):
    return bool(_EXPLICIT_FILE.search(label))


def _explicit_scope(text,req,sources,hard_scoped):
    """Return (body, source/sheet scope, explicit dataset declaration).

    A source modifier is consumed only if the complete label binds exact
    authorized metadata. Unknown explicit dataset/file sources fail closed.
    Unquoted bare temporal suffixes and filter values stay in the claim.
    """
    mask=_unquoted(text)
    named=None;explicit=False
    def choose(label):
        nonlocal named,explicit
        resolved=_source_match(label,sources)
        if resolved is None:
            if _looks_structured_source(label):
                raise _BindingError("structured_source_unavailable")
            return False
        if named is not None and (named[0].document_id,named[2])!=(resolved[0].document_id,resolved[2]):
            raise _BindingError("ambiguous_structured_source")
        named=resolved;explicit=True
        return True
    if len(req.document_hints)>1:
        raise _BindingError("ambiguous_structured_source")
    if req.document_hints:
        hint=req.document_hints[0]
        if not choose(hint):
            # The outer source binder handles unknown non-dataset hints.
            return text,(),False
    if (m:=_SOURCE_PREFIX.fullmatch(mask)) is not None:
        label=text[m.start(1):m.end(1)]
        # Because masking preserves offsets, trim from the comma, not from
        # the spaces replacing an entirely quoted label.
        comma=mask.find(",")
        prefix=re.match(r"^(?:according\s+to|in|from)\b",mask,re.I)
        if prefix and comma>prefix.end():
            label=text[prefix.end():comma].strip()
        if choose(label):
            text=text[comma+1:].strip()
            mask=_unquoted(text)
        elif _schema_anchored(text[comma+1:].strip(),sources):
            raise _BindingError("structured_source_unavailable")
    if (m:=_SOURCE_ACCORDING.search(mask)) is not None:
        connector=re.match(r"\s+according\s+to\b",mask[m.start():],re.I)
        label=text[m.start()+connector.end():].strip() if connector else ""
        if choose(label):
            text=text[:m.start()].strip()
            mask=_unquoted(text)
        elif _schema_anchored(text[:m.start()].strip(),sources):
            raise _BindingError("structured_source_unavailable")
    # Every source connector is reserved grammar outside quotation marks.
    # Try exact authorized source labels ending at a real grammar boundary,
    # without consuming a following temporal/group/filter clause. This also
    # works when an exact source is placed after an explicit filter.
    for _ in range(8):
        mask=_unquoted(text)
        removed=False
        for m in _SOURCE_CONNECTOR.finditer(mask):
            if m.start()==0:
                continue
            ends=tuple(k.start() for k in _CLAUSE_BOUNDARY.finditer(mask,m.end()) if k.start()>m.end())+(len(text),)
            labels=[(text[m.end():end].strip(),end) for end in ends]
            candidates=[]
            for label,end in labels:
                if not label:
                    continue
                if (m[0].casefold()=="in" and re.fullmatch(r"(?:year\s+)?[0-9]{4}",label,re.I)):
                    continue
                resolved=_source_match(label,sources)
                if resolved is not None:
                    candidates.append((label,end,resolved))
            if len(candidates)>1:
                raise _BindingError("ambiguous_structured_source")
            if candidates:
                label,end,_=candidates[0]
                choose(label)
                text=(text[:m.start()]+" "+text[end:]).strip()
                removed=True
                break
            # An unbound explicit dataset/file source is never treated as
            # a categorical value or silently dropped.
            if any(_looks_structured_source(label) for label,_ in labels):
                raise _BindingError("structured_source_unavailable")
        if not removed:
            break
    else:
        raise _BindingError("unsupported_structured_clause")
    if named is not None:
        if named[0].kind!="dataset":
            return text,(),False
        return text,(named,),explicit
    if req.document_hints:
        return text,(),False
    return text,tuple((p,d,None) for p,d in sources if p.kind=="dataset"),explicit


def _header_words(name: str):
    # Preserve non-separator punctuation; a symbol, decimal, or unit is
    # meaningful rather than silently discarded by tokenization.
    key=re.sub(r"[_\-]+"," ",name.strip()).casefold()
    if not key or any(c not in " " and not c.isalnum() for c in key):
        return ()
    return tuple(key.split())


def _inflected(word: str):
    """Conservative one-token number morphology; no stemming or synonyms."""
    if len(word)<3 or not word.isalpha():
        return ()
    values=set()
    if word.endswith("ies") and len(word)>4:
        values.add(word[:-3]+"y")
    elif word.endswith(("ches","shes","xes","zes","sses")):
        values.add(word[:-2])
    elif word.endswith("s") and not word.endswith(("ss","us","is","series","species")) and len(word)>4:
        values.add(word[:-1])
    elif word.endswith("y") and len(word)>3 and word[-2] not in "aeiou":
        values.add(word[:-1]+"ies")
    elif word.endswith(("ch","sh","x","z","ss")):
        values.add(word+"es")
    elif not word.endswith(("s","us","is")):
        values.add(word+"s")
    return tuple(sorted(values))


def _aliases(column):
    words=_header_words(column.name)
    # Exact source spelling also remains valid for punctuation-bearing
    # headers. No fabricated aliases are produced for them.
    name=column.name.strip()
    aliases={name}
    if words:
        aliases.add(" ".join(words))
        aliases.update(" ".join((*words[:-1],word)) for word in _inflected(words[-1]))
    return tuple(sorted(aliases,key=lambda x:(-len(x),x)))


def _column_matches(text,columns):
    """Return all exact-prefix bindings; require full downstream grammar."""
    text=text.lstrip()
    if text.startswith(('"',"'")):
        quote=text[0];end=text.find(quote,1)
        if end<=0:return ()
        label=text[1:end]
        return tuple((col,text[end+1:].strip()) for col in columns
                     if any(_name(a)==_name(label) for a in _aliases(col)))
    matches={}
    for col in columns:
        for alias in _aliases(col):
            expr=r"[\s_\-]+".join(re.escape(word) for word in re.split(r"[\s_\-]+",alias))
            if m:=re.match(expr+r"(?![\w-])",text,re.I):
                matches[(str(col.id),m.end())]=(col,text[m.end():].strip())
    return tuple(matches.values())


def _kinds(column):
    return frozenset("number" if t in ("integer","decimal") else "text" if t=="string" else t
                     for t in column.types if t!="null")


def _operand(value,col,op,*,role_only=False):
    value=value.strip()
    if op in ("is_null","is_not_null"):
        if value:
            raise _BindingError("unsupported_structured_predicate")
        return None
    if not value:
        raise _BindingError("unbound_structured_filter_value")
    quoted=False
    if value[0] in ('"',"'"):
        q=value[0]
        if len(value)<2 or value[-1]!=q or q in value[1:-1]:
            raise _BindingError("ambiguous_predicate_value")
        value=value[1:-1];quoted=True
    if not value.strip():
        raise _BindingError("unbound_structured_filter_value")
    if not quoted and (_QUALIFIERS.search(value) or re.search(r"[=<>;]",value)):
        raise _BindingError("ambiguous_predicate_value")
    if role_only:
        return value
    kind=_kinds(col)
    if len(kind)!=1:
        raise _BindingError("mixed_predicate_column_types")
    kind=next(iter(kind))
    if kind=="number":
        if op=="contains" or _to_decimal(value) is None:
            raise _BindingError("invalid_predicate_type")
    elif kind=="boolean":
        if value.casefold() not in ("true","false") or op not in ("eq","ne"):
            raise _BindingError("invalid_predicate_type")
        return value.casefold()=="true"
    elif kind in ("date","datetime"):
        try:
            (date.fromisoformat if kind=="date" else datetime.fromisoformat)(value)
        except (ValueError,TypeError):
            raise _BindingError("invalid_predicate_type") from None
        if op=="contains":
            raise _BindingError("invalid_predicate_type")
    elif kind!="text":
        raise _BindingError("unsupported_predicate_type")
    elif op in ("gt","gte","lt","lte"):
        # Natural numeric/date comparisons must not be interpreted as
        # arbitrary lexicographic ordering of text.
        raise _BindingError("invalid_predicate_type")
    return value


def _filter(text,columns,*,role_only=False):
    text=_ARTICLE.sub("",text.strip())
    plans=[];errors=[]
    for col,rest in _column_matches(text,columns):
        op="eq"
        for regex,name in _OPERATOR:
            if m:=regex.match(rest):
                rest=rest[m.end():].strip();op=name;break
        try:
            value=_operand(rest,col,op,role_only=role_only)
        except _BindingError as exc:
            errors.append(str(exc));continue
        plans.append(ColumnPredicate(column=col.id,op=op,value=value))
    distinct={p.model_dump_json():p for p in plans}
    if len(distinct)>1:
        raise _BindingError("ambiguous_structured_filter_column")
    if not distinct:
        raise _BindingError(errors[0] if errors else "unbound_structured_filter_column")
    return next(iter(distinct.values()))


def _temporal(text,columns,connector,*,role_only=False):
    # A bare temporal literal can bind only a uniquely explicit conventional
    # Year/date header; never search arbitrary numeric/categorical columns.
    text=text.strip()
    if re.fullmatch(r"[0-9]{4}",text) and connector in ("in","during"):
        candidates=[c for c in columns if _header_words(c.name)==("year",)]
        competing=[c for c in columns if c not in candidates and _kinds(c)&{"date","datetime"}]
        if len(candidates)!=1 or competing:
            raise _BindingError("ambiguous_temporal_filter_column")
        if not role_only and _kinds(candidates[0])!={"number"}:
            raise _BindingError("invalid_predicate_type")
        return ColumnPredicate(column=candidates[0].id,op="eq",value=text)
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}",text) and connector=="on":
        candidates=[c for c in columns if _header_words(c.name)==("date",)]
        competing=[c for c in columns if c not in candidates and _kinds(c)&{"date","datetime"}]
        if len(candidates)!=1 or competing:
            raise _BindingError("ambiguous_temporal_filter_column")
        if not role_only and _kinds(candidates[0])!={"date"}:
            raise _BindingError("invalid_predicate_type")
        return ColumnPredicate(column=candidates[0].id,op="eq",value=_operand(text,candidates[0],"eq",role_only=role_only))
    return _filter(text,columns,role_only=role_only)


def _split_values(text,pattern):
    mask=_unquoted(text)
    parts=[];last=0
    for m in pattern.finditer(mask):
        parts.append(text[last:m.start()].strip());last=m.end()
    parts.append(text[last:].strip())
    if any(not p for p in parts):
        raise _BindingError("unsupported_structured_clause")
    return parts


def _group(text,columns,*,role_only=False):
    choices=[]
    for field in _split_values(text,re.compile(r"\s+and\s+|,",re.I)):
        field=_ARTICLE.sub("",field)
        matches={str(c.id):c for c,rest in _column_matches(field,columns) if not rest}
        if len(matches)!=1:
            raise _BindingError("ambiguous_group_column" if matches else "unknown_group_column")
        c=next(iter(matches.values()))
        if not role_only and len(_kinds(c))>1:
            raise _BindingError("mixed_group_key_types")
        choices.append(c.id)
    if len(choices)!=len(set(choices)):
        raise _BindingError("ambiguous_group_column")
    return tuple(choices)


def _parse_clauses(text,columns,*,role_only=False):
    text=text.strip()
    if not text:
        return (),()
    # Explicit row/record nouns may introduce the following labelled filter
    # but do not alter aggregation or create a guessed condition.
    text=re.sub(r"^of\s+(?:rows?|records?|entries|observations?)\s+(?=(?:where|with|whose|having|that have)\b)","",text,flags=re.I)
    mask=_unquoted(text)
    clauses=list(_CLAUSE.finditer(mask))
    if not clauses or clauses[0].start()!=0:
        raise _BindingError("unbound_structured_selector_qualifier")
    predicates=[];groups=()
    for i,m in enumerate(clauses):
        connector=" ".join(m[0].casefold().split())
        value=text[m.end():clauses[i+1].start() if i+1<len(clauses) else len(text)].strip()
        if not value:
            raise _BindingError("unsupported_structured_clause")
        if connector=="for" and re.fullmatch(r"(?:rows?|records?|entries|observations?)",value,re.I) and i+1<len(clauses):
            if " ".join(clauses[i+1][0].casefold().split()) in ("where","with","whose","having","that have","that has"):
                continue
        if connector in ("by","group by","grouped by","per","for each"):
            if groups:
                raise _BindingError("ambiguous_structured_clause")
            groups=_group(value,columns,role_only=role_only)
        elif connector in ("in","on","during"):
            predicates.append(_temporal(value,columns,connector,role_only=role_only))
        else:
            for part in _split_values(value,re.compile(r"\s+and\s+",re.I)):
                predicates.append(_filter(part,columns,role_only=role_only))
    # Repeated constraints on a column are legal (e.g. lower and upper
    # bounds), but exact duplicate filters do not add information.
    return tuple(dict.fromkeys(p.model_dump_json() for p in predicates)),groups


@dataclass(frozen=True)
class _Operation:
    op: str
    remainder: str
    how_many: bool=False


def _operation(text):
    body=_REQUEST.sub("",text.strip(),count=1)
    if m:=_HOW_MANY.match(body):
        return _Operation("count",body[m.end():].strip(),True)
    if m:=_OP.match(body):
        keyword = " ".join(m[1].casefold().split())
        # "number of [field]" may ask for a sum or distinct entity count,
        # unlike explicit COUNT(field). Require an explicit row declaration
        # or a non-null value count for both natural formulations.
        return _Operation(_OPS[keyword], body[m.end():].strip(), keyword == "number of")
    return None


def _schema_anchored(body,sources):
    operation=_operation(body)
    if operation is None:
        return False
    target=_ARTICLE.sub("",operation.remainder)
    if operation.op=="count" and _COUNT_ROWS.match(target):
        return True
    return any(_column_matches(target,s.columns) for p,d in sources if p.kind=="dataset" for s in d.sheets)


def _plans_for_sheet(req,body,source,sheet,capabilities,explicit_source):
    operation=_operation(body)
    if operation is None:
        return (),(),False,set(),False
    op=operation.op
    text=_ARTICLE.sub("",operation.remainder)
    columns=sheet.columns
    candidates=[];errors=[];anchored=False
    if op=="count" and not operation.how_many and re.match(r"^(?:group(?:ed)?\s+by|by|per|for\s+each)\b",text,re.I):
        candidates.append((None,text))
    if op=="count" and (m:=_COUNT_ROWS.match(text)):
        remainder=_AFTER_COUNT.sub("",text[m.end():]).strip()
        if operation.how_many:
            # A trailing unquoted existential phrase is grammar, not part of
            # a labelled categorical value. A literal containing these words
            # must be quoted, where masking protects it.
            tail=re.search(r"\s+(?:are|were|is|was)\s+there$",_unquoted(remainder),re.I)
            if tail:
                remainder=remainder[:tail.start()].strip()
        if explicit_source:
            # Removing a uniquely bound "in/from dataset" clause can
            # legitimately leave the preceding count subject's copula.
            remainder=re.sub(r"^(?:are|were)\b\s*","",remainder,flags=re.I)
        candidates.append((None,remainder))
    # Explicit COUNT(column) follows established typed non-null semantics.
    # Natural "how many X" without a row/record declaration is not a
    # distinct-entity count. Only explicit values/non-null wording qualifies.
    if op=="count" and (m:=re.match(r"^(?:non[- ]null\s+)",text,re.I)):
        for col,rest in _column_matches(text[m.end():],columns):
            candidates.append((col,re.sub(r"^values?\b\s*","",rest,flags=re.I)))
    ambiguous_count = False
    for col,rest in _column_matches(text,columns):
        if operation.how_many:
            if _COUNT_ROWS.match(text):
                continue
            value_suffix=re.match(r"^values?\s+(?:are\s+)?(?:non[- ]null|not\s+null)\b",rest,re.I)
            if not value_suffix:
                ambiguous_count = True
                continue
            rest=rest[value_suffix.end():].strip()
        candidates.append((col,rest))
    plans={};compatible=set();ambiguous=ambiguous_count
    if ambiguous_count:
        anchored=True
        errors.append("ambiguous_count_semantics")
    for col,remainder in candidates:
        anchored=True
        try:
            role_preds,role_groups=_parse_clauses(remainder,columns,role_only=True)
        except _BindingError as exc:
            errors.append(str(exc))
            if str(exc).startswith("ambiguous"):
                ambiguous=True
            continue
        key=(str(source.document_id),str(sheet.id),str(col.id) if col is not None else None,role_preds,role_groups)
        compatible.add(key)
        if capabilities is None:
            errors.append("structured_source_unavailable");continue
        if sheet.coverage!="complete" or getattr(capabilities,"record_streaming",None) is not True:
            errors.append("dataset_incomplete_or_streaming_disabled");continue
        # CSV profiles may represent empty strings alongside numeric values.
        # A numeric type must exist; the typed executor independently checks
        # every matched non-null cell and refuses incompatible values/units.
        if col is not None and op!="count" and "number" not in _kinds(col):
            errors.append("non_numeric_target_cell");continue
        try:
            raw_preds,groups=_parse_clauses(remainder,columns)
            preds=tuple(ColumnPredicate.model_validate_json(p) for p in raw_preds)
            if (col is not None or preds or groups) and getattr(capabilities,"exact_calculations",None) is not True:
                raise _BindingError("exact_calculations_unavailable")
            if groups and (op not in ("count","sum") or op=="count" and col is not None):
                raise _BindingError("unsupported_group_operation")
            plan=StructuredPlan(plan_id=req.id,source_kind="dataset",document_id=source.document_id,
                sheet_id=sheet.id,operation="group_by" if groups else op,
                target_column=col.id if col is not None else None,predicates=preds,group_by_columns=groups)
            plans[plan.model_dump_json()]=plan
        except _BindingError as exc:
            errors.append(str(exc))
    return tuple(plans.values()),tuple(errors),anchored,compatible,ambiguous


def bind_natural_dataset(requirement, sources: tuple[Source,...], *, hard_scoped: bool) -> StructuredPlan|None:
    """Compile only a fully bound unique natural dataset aggregate.

    Returns None for unrelated/unanchored prose or unsupported grammar;
    returns an explicit binding error for recognized structured/schema/source
    intent that cannot be established safely. Do not catch ambiguity and
    silently execute a PDF or unfiltered dataset fallback.
    """
    if (requirement.kind=="compare" or (requirement.planning_reason and requirement.planning_reason!="unsupported_execution")
            or requirement.dependencies or requirement.section_hint):
        return None
    if getattr(requirement,"value_slots",()):
        return None
    text=requirement.text.strip().rstrip("?").strip().replace("“",'"').replace("”",'"')
    if not text or len(text)>2000 or any(c in text for c in (";","\n","\x00")):
        return None
    # Do not preempt explicit SQL-like SELECT/arithmetic, or unrelated
    # named-source/prose questions. Source-binding errors apply only when
    # some aggregate operation is actually requested.
    if not any(p.kind=="dataset" for p,_ in sources):
        return None
    group_prefix=re.match(r"^for\s+each\b",text,re.I)
    if group_prefix:
        mask=_unquoted(text);comma=mask.find(",")
        if comma>group_prefix.end() and _operation(text[comma+1:].strip()) is not None:
            text=text[comma+1:].strip()+" group by "+text[group_prefix.end():comma].strip()
    if _operation(text) is None:
        # Only an explicit prefix-source clause can precede the aggregate.
        mask=_unquoted(text)
        prefix=_SOURCE_PREFIX.fullmatch(mask)
        comma=mask.find(",")
        if prefix is None or comma<0 or _operation(text[comma+1:].strip()) is None:
            return None
    body,scope,explicit=_explicit_scope(text,requirement,sources,hard_scoped)
    if scope==() or _operation(body) is None:
        return None
    plans=[];errors=[];anchored=False;compatible=set();ambiguous=False
    for p,d,sid in scope:
        dataset=getattr(d,"dataset",None)
        capabilities=(getattr(dataset,"capabilities",None) if dataset is not None
                      and dataset.artifact_id==p.dataset_artifact_id else None)
        if capabilities is None and explicit:
            raise _BindingError("structured_source_unavailable")
        # A malformed/unavailable publication may still have committed
        # schema labels. Count a fully compatible source as blocked rather
        # than manufacturing uniqueness by ignoring its known roles.
        sheets=tuple(s for s in d.sheets if sid is None or str(s.id)==str(sid))
        for sheet in sheets:
            matches,issues,found,roles,uncertain=_plans_for_sheet(requirement,body,p,sheet,capabilities,explicit)
            plans.extend(matches);errors.extend(issues);anchored|=found
            compatible.update(roles);ambiguous|=uncertain
    unique={plan.model_dump_json():plan for plan in plans}
    if len(unique)>1 or len(compatible)>1 or unique and ambiguous:
        # Preserve the established explicit single-sheet duplicate-column
        # diagnostic, distinguishing it from cross-source ambiguity.
        if len(compatible)>1 and len({key[:2] for key in compatible})==1 and not ambiguous:
            raise _BindingError("ambiguous_column")
        raise _BindingError("ambiguous_structured_dataset_or_column")
    if unique:
        return next(iter(unique.values()))
    if anchored:
        raise _BindingError(errors[0] if errors else "unbound_structured_selector")
    if explicit:
        raise _BindingError("unknown_column")
    return None
