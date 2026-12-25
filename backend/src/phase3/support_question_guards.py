"""Preserve source-bound qualifiers and explicit semantic roles.

These gates apply to deterministic and model-assisted claims. They neither
supply an answer nor weaken an exact source/citation check.
"""
import re
from .support_text import normalized, _stem_match, literal_present

_ROMAN = dict(zip(('I','II','III','IV','V','VI','VII','VIII','IX','X','XI','XII','XIII','XIV','XV','XVI','XVII','XVIII','XIX','XX'),range(1,21)))
# Generic titled/numbered references and conventional document/version labels.
# The letter boundary excludes alphanumeric model names, measurements and dates.
_NUMBERED_NAME = re.compile(r'(?<![\w])(?P<label>(?:[A-Z][a-zA-Z-]+[ \t]+){1,4})(?P<n>\d{1,3}|[IVX]{1,6})(?![\w.])')
_NUMBERED_LABEL = re.compile(r'\b(?P<label>phase|stage|version|chapter|section|edition|article|revision|step|round|module)\s+(?P<n>\d{1,3}|[IVX]{1,6})(?![\w.])',re.I)
_ROLE_QUERY = re.compile(r'^(?:what|which|who)\s+.+?\s+(?:is|are|was|were)\s+(?P<verb>[a-z]+(?:ed|en))\s+as\s+(?P<role>.+?)(?:\s+(?:by|in|for|within|under|during)\s+.+)?[?.]?$',re.I)


def _number(value: str) -> int | None:
    return int(value) if value.isdigit() else _ROMAN.get(value.upper())


def _refs(question: str) -> dict[str,set[int]]:
    refs: dict[str,set[int]] = {}
    matches=list(_NUMBERED_NAME.finditer(question))+list(_NUMBERED_LABEL.finditer(question))
    for match in matches:
        label=normalized(match['label']);value=_number(match['n'])
        # Strip sentence-initial interrogatives from a capitalized label.
        label=re.sub(r'^(?:what|which|who|when|where|how|why|the)\s+', '', label)
        if label and value is not None:
            refs.setdefault(label,set()).add(value)
    return refs


def numbered_references_match(question: str, evidence: str) -> bool:
    for label, expected in _refs(question).items():
        found=set()
        for match in re.finditer(r'(?<!\w)'+re.escape(label)+r'\s+(\d{1,3}|[IVX]{1,6})(?![\w.])', normalized(evidence), re.I):
            value=_number(match[1])
            if value is not None:found.add(value)
        if found != expected:
            return False
    return True


def explicit_role_matches(question: str, evidence: str) -> bool:
    """Do not confuse 'distinguished from X' with 'classified as X'."""
    match=_ROLE_QUERY.fullmatch(question.strip())
    if not match:return True
    role=normalized(match['role']).rstrip('?. ');verb=match['verb'].casefold()
    # Only require the role when explicit; other open-ended paraphrases can
    # still reach the semantic path rather than being falsely accepted.
    return bool(role and _stem_match(verb,normalized(evidence)) and literal_present('as '+role,evidence))


def explicit_question_constraints_match(question: str, evidence: str) -> bool:
    return numbered_references_match(question,evidence) and explicit_role_matches(question,evidence)


def semantic_fallback_eligible(requirement) -> bool:
    """A numbered entity inside a natural question is not a literal lookup."""
    if requirement.planning_reason or requirement.kind not in {"narrative", "lookup"}:
        return False
    if requirement.kind == "narrative":
        return True
    text = requirement.text.strip()
    if not re.match(r"^(?:(?:at|in|on|under|from|by|for|with)\s+)?(?:what|who|which|where|when|why|how|does|did|is|are|can)\b", text, re.I):
        return False
    # Keep exact technical code and quote retrieval deterministic.
    if re.search(r'\b[a-z]{2,}[-_][a-z0-9_-]*\d+[a-z0-9_-]*\b|[“”"]', text, re.I):
        return False
    return True


_NEG_RELATION=re.compile(r"\b(?:no|never|not|cannot|without|lack(?:s|ed|ing)?|absent|exclud(?:e|es|ed|ing))\b",re.I)
_NEGATED_HEAD=re.compile(r"\b(?:cannot|can't|does\s+not|doesn't|do\s+not|don't|did\s+not|didn't|is\s+not|are\s+not|never|does\s+not)\s+(?:be\s+)?([a-z]+)",re.I)
_EPISTEMIC_ABSTENTION=re.compile(r"\b(?:no\s+evidence|cannot\s+determine|not\s+applicable|unverified)\b",re.I)

def question_requests_negative_relation(question: str) -> bool:
    # A compound descriptor such as non-violent/not-violent is not by itself
    # a negation of the requested main predicate.
    plain=re.sub(r"\b(?:not|non)-[a-z]+\b","",question,flags=re.I)
    return bool(_NEG_RELATION.search(plain))

def negative_evidence_conflicts(question: str, predicate: str, evidence: str) -> bool:
    """Reject denial of the asked relation, not every negative subordinate clause."""
    if _EPISTEMIC_ABSTENTION.search(evidence):return True
    heads=[m[1].casefold() for m in _NEGATED_HEAD.finditer(evidence)]
    requested=normalized(question+' '+predicate)
    return any(_stem_match(head,requested) for head in heads)


# A terminology request asks for an equivalence/naming predicate, not merely
# an activity or property which happens to repeat the question's words.
_TERMINOLOGY_REQUEST=re.compile(
    r"\b(?:another\s+(?:word|term|name)\s+for|synonym\s+for|(?:the\s+)?term\s+for|"
    r"(?:known|referred\s+to|called|termed)\s+as\s+what|what\s+(?:is|are)\s+.+?\s+called)\b",re.I)
_NAMING_RELATION=re.compile(
    r"\b(?:is|are|was|were|be)\s+(?:also\s+)?(?:called|known\s+as|referred\s+to\s+as|termed|named|defined\s+as)|"
    r"\b(?:known\s+as|called|termed|named|means|denotes|refers\s+to|stands\s+for)\b|"
    r"\b\w[\w -]{0,65}\s*\(\s*(?:the\s+)?(?:study|practice|process|science|term|method|act)\s+of\b",re.I)

def terminology_relation_matches(question: str, evidence: str) -> bool:
    """An explicit naming request requires a source-backed naming construction."""
    return not bool(_TERMINOLOGY_REQUEST.search(question)) or bool(_NAMING_RELATION.search(evidence))
