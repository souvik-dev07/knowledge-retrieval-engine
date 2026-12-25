"""Markdown markers shared by repair planning and publication."""

import re
from collections.abc import Iterator

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*)$")
_IMAGE = re.compile(r'^ {0,3}!\[((?:\\.|[^\]\\])*)\]\((<[^>]+>|[^\s)]+)(?:\s+"[^"]*")?\)[ \t]*$')

_LIST_ITEM = re.compile(r"^ {0,3}([-*+])[ \t]+(\S.*)$")
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*\.?)[ \t]+[^\W\d_]")
_MERGED_HEADING = re.compile(r"\s(?:This|We|The|In|Our|Here)\s.+[.!?:]$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_GENERIC_ALT = re.compile(
    r"(?:image|figure|fig\.?|photo|diagram|plot|chart)(?:\s+\d+)?|\S+\.(?:png|jpe?g|gif|webp)",
    re.IGNORECASE,
)
_FORMULA_HINT = re.compile(r"(?:PE\(|=\s*(?:sin|cos|softmax|max|Concat|LayerNorm|FFN)\(|[=∑√∈∀∃])")
_FLATTENED_TABLE_CAPTION = re.compile(r"^ {0,3}(?:[-*]\s+)?Table\s+\d+\s*:", re.IGNORECASE)
# Expanded caption recognition is for source-bound repair only.
_TABLE_CAPTION = re.compile(r"^ {0,3}(?:(?:#{1,6}|[-*+])\s+)?Table\s+\d+\s*[:.](?=\s|$)", re.IGNORECASE)
_FIGURE_CAPTION = re.compile(r"^ {0,3}(?:[-*+]\s+)?(Fig(?:ure|\.)\s+\d+\s*[:.].*)$", re.IGNORECASE)


def _active_lines(lines: list[str]) -> Iterator[tuple[int, str]]:
    fence = ""
    for index, line in enumerate(lines):
        text = line.rstrip("\r\n")
        marker = _FENCE.fullmatch(text)
        if marker:
            token, info = marker.groups()
            if not fence and (token[0] == "~" or "`" not in info):
                fence = token
                continue
            if fence and token[0] == fence[0] and len(token) >= len(fence) and not info.strip():
                fence = ""
                continue
        if not fence:
            yield index, text
