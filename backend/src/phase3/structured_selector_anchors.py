"""Exact question anchors for source-verified single-cell table selectors.

This parser does not infer a header, record, synonym or answer. It accounts
for every substantive question token using already canonical field/row labels.
"""
from __future__ import annotations
from dataclasses import dataclass
import re

from .support_text import normalized
from .support_tables import _TABLE_INTERVAL_QUESTION, _TABLE_ROW_QUESTION
from .structured_binding_sources import _column_key

# The closed-class glue does not express a new fact, quantity or constraint.
_GLUE=frozenset('what which is are was were did does do has have had the a an of for with in on at from by please me give show find value column row record entry cell table according to'.split())
_WORD=re.compile(r"[\w]+(?:[-./,][\w]+)*|[%±$€£¥=<>+]",re.UNICODE)
_START=re.compile(r"^(?:what|which|give|show|find)\b|^(?:for|in|from|according to)\b[^?]*\b(?:what|which)\b")
_NEG=re.compile(r"\b(?:not|no|never|without|neither|nor|cannot|except|unless)\b")
_BARE_NUMBER=re.compile(r"[-+]?\d+(?:[.,]\d+)*\b")


def _spans(q,label):
    text=normalized(label)
    if not text:return ()
    return tuple(m.span() for m in re.finditer(r"(?<![\w-])"+re.escape(text)+r"(?![\w-])",q))


def _overlap(a,b):return a[0]<b[1] and b[0]<a[1]


def _covered(a,spans):return any(left<=a[0]<a[1]<=right for left,right in spans)


@dataclass(frozen=True)
class SelectorRequest:
    question:str
    table_hint:bool
    direct_row_shape:bool

    @classmethod
    def from_requirement(cls,req):
        q=normalized(req.text).rstrip("?. ")
        if (req.kind not in {"narrative","lookup"} or req.planning_reason or req.dependencies
                or req.section_hint or not _START.search(q)):
            return None
        # Existing source-proven interval and uncertainty contracts have
        # additional typed roles and remain separate, not flattened to a cell.
        explicit=_TABLE_ROW_QUESTION.fullmatch(req.text.strip())
        if _TABLE_INTERVAL_QUESTION.fullmatch(req.text.strip()) or (
                explicit and re.search(r"\s+and\s+uncertainty$",explicit[1],re.I)):
            return None
        if req.intent in {"comparison","cause","list"} or _NEG.search(q):return None
        tokens=[m[0] for m in _WORD.finditer(q) if m[0] not in _GLUE]
        if len(tokens)<2:return None
        return cls(q,bool(re.search(r"\b(?:table|column|row|record|entry|cell)\b",q)),bool(explicit))

    def field_spans(self,column):
        labels=(column[0],*(column[3] if len(column)>3 else ()))
        result=set()
        for label in labels:
            if not isinstance(label,str) or not label.strip():continue
            # Do not treat an ordinal, number, or grammatical article as
            # the field name of an implicit natural-language selector.
            tokens=[m[0] for m in _WORD.finditer(normalized(label))]
            if not tokens or all(t in _GLUE or _BARE_NUMBER.fullmatch(t) for t in tokens):continue
            result.update(_spans(self.question,label));result.update(_spans(self.question,_column_key(label)))
        return tuple(sorted(result))

    def row_spans(self,label):
        return _spans(self.question,label)

    def check(self,column,row_label,*,row_header,context_labels=()):
        """complete / partial / none; never use rank or selected cell value."""
        fields=self.field_spans(column);rows=self.row_spans(row_label)
        if not fields or not rows:return "none"
        # An actual one-character/article/numeric row key is eligible only
        # when the query names its independently confirmed row-key header
        # immediately before the key. This prevents accidental date/count/A.
        row_tokens=[m[0] for m in _WORD.finditer(normalized(row_label))]
        needs_key=(not row_tokens or len(normalized(row_label))==1
                   or all(t in _GLUE or _BARE_NUMBER.fullmatch(t) for t in row_tokens))
        key_spans=_spans(self.question,row_header)
        contexts=tuple(span for label in context_labels for span in _spans(self.question,label))
        tokens=tuple((m[0],m.span()) for m in _WORD.finditer(self.question))
        complete=[]
        for f in fields:
            for r in rows:
                if _overlap(f,r):continue
                direct_key=tuple(k for k in key_spans if k[1]<=r[0]
                    and re.fullmatch(r"\s*[:=]?\s*",self.question[k[1]:r[0]]) and not _overlap(k,f))
                if needs_key and not direct_key:continue
                # Additional context must be real exact labels of this same
                # table, never a general source guess or arbitrary modifier.
                # Verified grouped/leaf aliases of this same physical column
                # may be separately named. Competing columns do not inherit
                # the other column's alias or consume unmatched tokens.
                aliases=tuple(a for a in fields if not _overlap(a,r))
                admitted=(f,r,*aliases,*direct_key,*(c for c in contexts if not _overlap(c,f) and not _overlap(c,r)))
                if all(word in _GLUE or _covered(span,admitted) for word,span in tokens):complete.append((f,r))
        return "complete" if complete else "partial"
