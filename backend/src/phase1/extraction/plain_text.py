"""Deterministic Phase 1 extraction for plain-text (.txt) and log (.log) files."""

from __future__ import annotations

import re
from collections import Counter
from hashlib import sha256
from typing import Any

from phase1.extraction.tabular import _decode_text

_LOG_EVENT_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)"
    r"(?:\s+(?P<severity>TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL))?"
    r"(?:\s+\[?(?P<service>[A-Za-z0-9_.-]{2,64})\]?:?)?"
    r"(?:\s+(?P<rest>.*))?$"
)
_SYSLOG_EVENT_RE = re.compile(
    r"^(?P<timestamp>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})"
    r"(?:\s+(?P<service>[A-Za-z0-9_.-]{2,64}))?"
    r"(?:\s+(?P<severity>TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL))?"
    r"(?:\s+(?P<rest>.*))?$"
)
_SEVERITY_ONLY_RE = re.compile(
    r"^(?P<severity>TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\b[:\s]+(?P<rest>.*)$"
)
_CODE_RE = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z]+[-_]\d+[A-Za-z0-9-]*(?![A-Za-z0-9_-])")
_CONTINUATION_RE = re.compile(r"^(?:\s+|Traceback\b|Caused by:|at\s+|File\s+\")")

# Plain text technical documents often use explicit numbered title lines,
# separated from their body by blank lines. A lone list item is not a section.
_NUMBERED_TITLE = re.compile(r"^(?P<number>\d+(?:\.\d+)*\.)[ \t]{2,}(?P<title>[A-Z][^\r\n]{0,119})$")


def _numbered_titles(records):
    candidates = {}
    for idx, record in enumerate(records):
        match = _NUMBERED_TITLE.fullmatch(record[3])
        if not match or match["title"].endswith((".", "?", "!", ":")):
            continue
        if (idx and records[idx-1][3].strip()) or (idx+1 < len(records) and records[idx+1][3].strip()):
            continue
        candidates[record[0]] = match["number"]
    counts = Counter(candidates.values())
    unique = {line: min(6, len(number.rstrip(".").split(".")) + 1)
              for line, number in candidates.items() if counts[number] == 1}
    return unique if len(unique) >= 2 else {}



def _extract_codes(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_CODE_RE.findall(text)))


def _event_metadata(first_line: str, full_text: str) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    match = _LOG_EVENT_RE.match(first_line) or _SYSLOG_EVENT_RE.match(first_line)
    if match:
        if match.group("timestamp"):
            meta["timestamp"] = match.group("timestamp")
        if match.group("severity"):
            meta["severity"] = match.group("severity").upper()
        service = match.groupdict().get("service")
        if service and service.upper() not in {"TRACE", "DEBUG", "INFO", "WARN", "WARNING", "ERROR", "FATAL", "CRITICAL"}:
            if not _CODE_RE.fullmatch(service):
                meta["service"] = service.rstrip(":")
    elif sev_match := _SEVERITY_ONLY_RE.match(first_line):
        meta["severity"] = sev_match.group("severity").upper()
    codes = _extract_codes(full_text)
    if codes:
        meta["error_codes"] = list(codes)
    return meta


def extract_plain_text_or_log(
    raw: bytes,
    *,
    extension: str,
    max_lines: int = 100_000,
) -> tuple[str, dict[str, Any], tuple[dict[str, Any], ...]]:
    """Deterministically decode and segment .txt or .log bytes with exact line and char offsets."""
    if b"\x00" in raw:
        raise ValueError(f"Binary content detected in {extension} payload")
    text, encoding = _decode_text(raw)
    raw_lines = text.splitlines(keepends=True)
    if len(raw_lines) > max_lines:
        raise ValueError(f"File exceeds bounded line limit ({max_lines} lines)")

    line_records: list[tuple[int, int, int, str]] = []
    cursor = 0
    for lineno, raw_line in enumerate(raw_lines, start=1):
        clean = raw_line.rstrip("\r\n")
        start = cursor
        cursor += len(raw_line)
        end = start + len(clean)
        line_records.append((lineno, start, end, clean))

    blocks: list[dict[str, Any]] = []
    if extension == ".log":
        groups: list[list[tuple[int, int, int, str]]] = []
        for rec in line_records:
            _lineno, _s, _e, line = rec
            if not line.strip():
                continue
            starts_new = bool(_LOG_EVENT_RE.match(line) or _SYSLOG_EVENT_RE.match(line) or _SEVERITY_ONLY_RE.match(line))
            is_cont = bool(_CONTINUATION_RE.match(line))
            if not groups or (starts_new and not is_cont):
                groups.append([rec])
            elif is_cont or not starts_new:
                if starts_new:
                    groups.append([rec])
                else:
                    groups[-1].append(rec)
        for idx, grp in enumerate(groups, start=1):
            content = "\n".join(r[3] for r in grp)
            meta = _event_metadata(grp[0][3], content)
            blocks.append({
                "id": f"log-{idx}",
                "type": "log_event",
                "content": content,
                "line_start": grp[0][0],
                "line_end": grp[-1][0],
                "offset_start": grp[0][1],
                "offset_end": grp[-1][2],
                "status": "evidence",
                **meta,
            })
    else:
        titles = _numbered_titles(line_records)
        groups = []
        current: list[tuple[int, int, int, str]] = []
        for rec in line_records:
            if rec[0] in titles:
                if current:
                    groups.append(current)
                    current = []
                groups.append([rec])
                continue
            if not rec[3].strip():
                if current:
                    groups.append(current)
                    current = []
                continue
            current.append(rec)
            if sum(len(r[3]) + 1 for r in current) >= 4000:
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        for idx, grp in enumerate(groups, start=1):
            content = "\n".join(r[3] for r in grp)
            blocks.append({
                "id": f"txt-{idx}",
                "type": "heading" if grp[0][0] in titles else "paragraph",
                **({"level": titles[grp[0][0]]} if grp[0][0] in titles else {}),
                "content": content,
                "line_start": grp[0][0],
                "line_end": grp[-1][0],
                "offset_start": grp[0][1],
                "offset_end": grp[-1][2],
                "status": "evidence",
            })

    structure = {
        "format": extension.lstrip("."),
        "encoding": encoding,
        "offset_unit": "unicode_chars",
        "raw_sha256": sha256(raw).hexdigest(),
        "line_count": len(raw_lines),
        "block_count": len(blocks),
    }
    return text, structure, tuple(blocks)
