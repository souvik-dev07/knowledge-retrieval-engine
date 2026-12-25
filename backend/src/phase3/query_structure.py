"""Conservative top-level query boundaries, without rewriting source text."""
from __future__ import annotations

import re

_MASK='\x00'
_QUOTES={'"':'"',"'":"'",'“':'”','‘':'’'}
_BRACKETS={'(':')','[':']','{':'}'}
_AUX=r'(?:am|is|are|was|were|be|do|does|did|has|have|had|can|could|will|would|should|shall|may|might|must)'
_WH=r'(?:how|what|which|who|whom|whose|when|where|why)'
_COMMAND=r'(?:compare|find|show|quote|describe|explain|count|sum|average|calculate|list|identify|give|tell|define|select|total)'
_COORD=re.compile(rf'\s+and\s+(?=(?:{_WH}|{_COMMAND}|{_AUX})\b)',re.I)
_EMBEDDED_GOVERNOR=re.compile(rf"\b(?:say(?:s|ing)?|explain(?:s|ed|ing)?|describe(?:s|d)?|specif(?:y|ies|ied)|know(?:s|n)?|mention(?:s|ed)?|indicate(?:s|d)?|determine(?:s|d)?|ask(?:s|ed)?|show(?:s|ed)?|report(?:s|ed)?|state(?:s|d)?|discuss(?:es|ed)?|identify|understand)\s+(?:about\s+)?{_WH}\b",re.I)
_EMBEDDED_DIRECTIVE=re.compile(rf'^\s*(?:please\s+)?(?:tell\s+me|show\s+me|find\s+out|explain|describe|identify|indicate)\s+{_WH}\b',re.I)
_ARITHMETIC_START=re.compile(r'^\s*(?:(?:what (?:is|was)|calculate)\s+)?(?:the\s+)?(?:difference|delta|ratio|percent(?:age)? change)\b',re.I)
_ARITHMETIC=re.compile(r'\b(?:calculate|subtract|difference|delta|ratio|percent(?:age)? change)\b',re.I)
# Irregular finite forms are a language grammar cue, not a domain vocabulary.
_PAST=frozenset('began broke brought built bought came caught cut dealt did drew drank drove fell felt flew found gave got grew had heard held kept knew laid led left lent let lost made meant met paid put ran read rode rose said saw sent set shook sang sat sold spoke stood swam taught thought threw took told understood went won wore wrote'.split())


def delimiter_view(text: str) -> str:
    """Mask quoted/grouped text at identical character offsets.

    Quote/apostrophe handling is intentionally conservative: contractions and
    possessive apostrophes do not open a quote. An unmatched opener shields its
    remaining text rather than silently inventing a second independent question.
    No masked text is ever returned as evidence or query content.
    """
    chars=list(text); quote=None; stack=[];escaped=False
    for i,ch in enumerate(text):
        prev=text[i-1] if i else ''
        nxt=text[i+1] if i+1<len(text) else ''
        if quote is not None:
            chars[i]=_MASK
            if escaped:escaped=False;continue
            if ch=='\\':escaped=True;continue
            if ch==quote and not (ch in "'’" and prev.isalnum() and nxt.isalnum()):
                quote=None
            continue
        if ch in _QUOTES and not (ch in "'‘" and prev.isalnum()):
            chars[i]=_MASK;quote=_QUOTES[ch];continue
        if ch in _BRACKETS:
            chars[i]=_MASK;stack.append(_BRACKETS[ch]);continue
        if stack:
            chars[i]=_MASK
            if ch==stack[-1]:stack.pop()
    return ''.join(chars)


def split_original(text: str, view: str, pattern: re.Pattern) -> list[str]:
    """Split only unmasked delimiters, retaining original characters exactly."""
    parts=[];cursor=0
    for match in pattern.finditer(view):
        parts.append(text[cursor:match.start()]);cursor=match.end()
    parts.append(text[cursor:]);return parts


def _finite_cue(word: str, *, trailing: bool) -> bool:
    return bool(re.fullmatch(_AUX,word,re.I) or word in _PAST
                or (len(word)>3 and word.endswith('ed'))
                or (trailing and len(word)>3 and word.endswith('s')))


def _independent_clause(text: str) -> bool:
    """Recognize explicit prompts/interrogatives, refusing elliptical WH tails.

    This is a conservative syntax cue, not a semantic parser. WH adjuncts need
    an inverted auxiliary; WH subject/object clauses need a finite-verb cue.
    Embedded WH clauses are preserved in their governing request.
    """
    raw=text.strip(' ,;.?'); low=delimiter_view(raw).strip().casefold()
    words=re.findall(r"[a-z]+(?:'[a-z]+)?|\d+",low)
    if not words:return False
    if re.match(rf'^(?:please\s+)?{_COMMAND}\b',low):
        return len(re.findall(r'\w+',raw))>=2
    if re.match(rf'^{_AUX}\b',low):return len(words)>=3
    first=words[0]
    if first in {'when','where','why'}:
        return bool(re.match(rf'^{first}\s+(?:(?:exactly|specifically)\s+)?{_AUX}\b',low)) and len(words)>=3
    if first=='how':
        # Extent questions permit an intervening adjective/noun phrase before
        # the inverted auxiliary; an embedded 'how it works' has no such cue.
        return bool(re.match(rf'^how\s+(?:{_AUX}\b|(?:many|much|long|far|often|well|quickly|late|early|high|low|deep|wide|tall|fast|old)\b[^?;]*?\b{_AUX}\b)',low)) and len(words)>=3
    if first in {'who','whom','whose','what','which'}:
        return len(words)>=2 and any(_finite_cue(word,trailing=i<len(words)-1)
                                    for i,word in enumerate(words[1:6],1))
    return False


def modern_parts(text: str) -> list[str]:
    """Break explicit top-level clause separators; only split independent ANDs."""
    view=delimiter_view(text)
    parts=[]
    for clause in split_original(text,view,re.compile(rf';|(?<=\?)\s+(?=(?:{_WH}|{_COMMAND}|{_AUX})\b)',re.I)):
        clause=re.sub(r'^\s*and\s+','',clause,flags=re.I)
        if _ARITHMETIC_START.match(delimiter_view(clause)):
            parts.append(clause);continue
        view_clause=delimiter_view(clause)
        cuts=list(_COORD.finditer(view_clause));cursor=0
        for i,cut in enumerate(cuts):
            left=clause[cursor:cut.start()]
            right=clause[cut.end():cuts[i+1].start() if i+1<len(cuts) else len(clause)]
            left_view,right_view=delimiter_view(left),delimiter_view(right)
            embedded=bool((_EMBEDDED_DIRECTIVE.match(left_view) or _EMBEDDED_GOVERNOR.search(left_view))
                          and re.match(rf'^\s*{_WH}\b',right_view,re.I))
            # A repeated WH+auxiliary with a pronominal subject is commonly a
            # coordinated complement of the same explicit subject, not a new
            # independent request. Preserve it rather than drop antecedents.
            first=re.match(rf'^\s*({_WH})\s+({_AUX})\b',left_view,re.I)
            follow=re.match(rf'^\s*({_WH})\s+({_AUX})\s+(?:it|they|he|she|we|you|this|that)\b',right_view,re.I)
            dependent=bool(first and follow and tuple(x.casefold() for x in first.groups())==tuple(x.casefold() for x in follow.groups()))
            if not embedded and not dependent and _independent_clause(left) and _independent_clause(right):
                parts.append(left);cursor=cut.end()
        parts.append(clause[cursor:])
    return parts


def _clean_slot(value: str) -> str:
    return value.strip(' ?.,;:')


def _left_subject(text: str) -> str:
    view=delimiter_view(text)
    if not re.match(rf'^\s*(?:{_WH}|(?:at|in|on|from|for|under|by|with)\s+{_WH})\b',view,re.I):
        return _clean_slot(text)
    # A colon explicitly introduces operands. Otherwise remove only a clear
    # interrogative lead-in and its last operand-introducing preposition.
    colons=list(re.finditer(r':\s+',view))
    if colons:
        return _clean_slot(text[colons[-1].end():])
    anchors=list(re.finditer(r'\b(?:between|for|among|amongst|in|of|from|on|at)\s+',view,re.I))
    if anchors:
        return _clean_slot(text[anchors[-1].end():])
    prefix=re.match(rf'^\s*{_WH}\s+{_AUX}\s+',view,re.I)
    return _clean_slot(text[prefix.end():]) if prefix else ''


def _right_subject(text: str, *, question_view: str) -> str:
    view=delimiter_view(text)
    # A finite inverted question's shared predicate belongs to the whole
    # requirement, not the second label. Never strip arbitrary trailing nouns
    # or prepositional qualifiers that could distinguish the operands.
    match=re.search(rf'\s+{_AUX}\s+\S.*$',view,re.I)
    if match:
        return _clean_slot(text[:match.start()])
    if re.match(rf'^\s*how\s+{_AUX}\b',question_view,re.I):
        # In How-do/did questions, a bare final general relation verb often
        # marks the shared predicate. A restricted syntactic list avoids
        # mistaking plural topic nouns for verbs.
        match=re.search(r'\s+(?:differ|compare|vary|change|perform|rank|cost|measure|behave|fare|respond|result|score|look|stand|relate|operate|work)\s*[?.]?$',view,re.I)
        if match:return _clean_slot(text[:match.start()])
    return _clean_slot(text)


_OPPOSITE=(('minimum','maximum'),('min','max'),('lowest','highest'),('smallest','largest'),
           ('least','greatest'),('earliest','latest'),('lower','upper'))


def observation_slots(text: str) -> tuple[str,...]:
    """Extract two explicit labels while preserving one original requirement.

    A comparison cue alone is not an arithmetic request. If a pair is not
    clearly identified, leave the whole requirement intact with no slots.
    """
    view=delimiter_view(text)
    if _ARITHMETIC.search(view):return ()
    command=re.match(r'^\s*compare\s+',view,re.I)
    if command:
        start=command.end();body=view[start:]
        strong=list(re.finditer(r'\s+(?:versus|vs\.?|against)\s+',body,re.I))
        with_marks=list(re.finditer(r'\s+with\s+',body,re.I))
        weak=list(re.finditer(r'\s+and\s+',body,re.I))
        # 'with' is often an operand qualifier, not a delimiter. Do not pick
        # it over an equally possible coordination; prefer only explicit
        # versus/against or a single otherwise unambiguous connector.
        marks=strong or [*with_marks,*weak]
        if len(marks)!=1:return ()
        m=marks[0];slots=(_clean_slot(text[start:start+m.start()]),_clean_slot(text[start+m.end():]))
        return slots if all(slots) else ()
    marks=list(re.finditer(r'\s+(?:versus|vs\.?)\s+',view,re.I))
    if len(marks)==1:
        m=marks[0];slots=(_left_subject(text[:m.start()]),_right_subject(text[m.end():],question_view=view))
        return slots if all(slots) else ()
    if marks:return ()
    # Explicit interrogative comparison, with relation and operands in a
    # known syntactic frame rather than arbitrary conjunction fragments.
    natural=re.fullmatch(rf'\s*how\s+{_AUX}\s+(.+?)\s+(?:compare|contrast)\s+(?:with|to|against)\s+(.+?)\s*[?.]?',view,re.I)
    if natural:
        slots=tuple(_clean_slot(text[natural.start(i):natural.end(i)]) for i in (1,2))
        return slots if all(slots) else ()
    natural=re.fullmatch(rf'\s*how\s+{_AUX}\s+(.+?)\s+and\s+(.+?)\s+(?:compare|contrast|differ|vary)\s*[?.]?',view,re.I)
    if natural and len(list(re.finditer(r'\s+and\s+',view,re.I)))==1:
        slots=tuple(_clean_slot(text[natural.start(i):natural.end(i)]) for i in (1,2))
        return slots if all(slots) else ()
    choice=re.fullmatch(r'\s*which\b[^,;:]*\b(?:higher|lower|larger|smaller|greater|less|faster|slower|earlier|later)\s*[:,]\s+(.+?)\s+or\s+(.+?)\s*[?.]?',view,re.I)
    if choice and len(list(re.finditer(r'\s+or\s+',view,re.I)))==1:
        slots=tuple(_clean_slot(text[choice.start(i):choice.end(i)]) for i in (1,2))
        return slots if all(slots) else ()
    if re.search(r'\b(?:range|comparison|contrast|similarities|differences)\b',view,re.I):
        openings=list(re.finditer(r'\b(between|from)\s+',view,re.I))
        if len(openings)==1:
            opener=openings[0];closer='and' if opener[1].casefold()=='between' else 'to'
            marks=list(re.finditer(rf'\s+{closer}\s+',view[opener.end():],re.I))
            if len(marks)==1:
                m=marks[0];slots=(_clean_slot(text[opener.end():opener.end()+m.start()]),
                                 _right_subject(text[opener.end()+m.end():],question_view=view))
                return slots if all(slots) else ()
    for a,b in _OPPOSITE:
        match=re.search(rf'\b({a}|{b})\s+and\s+({a}|{b})\b',view,re.I)
        if match and match[1].casefold()!=match[2].casefold():
            return tuple(text[match.start(i):match.end(i)] for i in (1,2))
    return ()


def comparison_requested(text: str) -> bool:
    """Recognize explicit comparison intent even when its operand pair fails.

    An unresolved explicit pair must not become a single ordinary answer claim.
    Explicit arithmetic stays in its existing typed execution route.
    """
    view=delimiter_view(text)
    if _ARITHMETIC.search(view):return False
    return bool(re.match(r'^\s*compare\b',view,re.I)
                or re.search(r'\s+(?:versus|vs\.?)\s+',view,re.I)
                or re.match(rf'^\s*how\s+{_AUX}\b.*\b(?:compare|contrast|differ)\b',view,re.I)
                or re.search(r'\b(?:comparison|contrast|similarities|differences)\b.*\bbetween\b',view,re.I)
                or re.search(r'\brange\b.*\b(?:between|from)\b',view,re.I)
                or re.match(r'^\s*which\b[^,;:]*\b(?:higher|lower|larger|smaller|greater|less|faster|slower|earlier|later)\s*[:,]',view,re.I))
