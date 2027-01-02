"""Format adapters/contracts for TXT prose, structured logs (profiles A/B/JSONL), and deferred formats."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Sequence

__all__ = [
    "FORMAT_CAPABILITIES",
    "LOG_PROFILES",
    "LogEvent",
    "LogParseResult",
    "LogProfile",
    "detect_and_parse_logs",
]

# Anchored, bounded, backtracking-safe log templates (no universal regex, no user-supplied regex).
_ISO_LOG_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)\s+"
    r"(?P<level>DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\s+"
    r"(?:\[(?P<service>[^\]]{1,64})\]\s+)?"
    r"(?P<message>[^\r\n]{0,2000})$"
)
_SYSLOG_RE = re.compile(
    r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+"
    r"(?P<service>[A-Za-z0-9_.\-]{1,64})(?:\[\d+\])?:\s+"
    r"(?P<message>[^\r\n]{0,2000})$"
)
_STACK_CONT_RE = re.compile(r"^(?:\s+at\s|\s+File\s+\"|Traceback\s+\(|Caused\s+by:|\s{2,}\S)")


class LogProfile(StrEnum):
    ISO_STRUCTURED = "iso_structured"
    SYSLOG = "syslog"
    JSONL = "jsonl"


LOG_PROFILES: tuple[str, ...] = tuple(p.value for p in LogProfile)

FORMAT_CAPABILITIES: dict[str, dict[str, Any]] = {
    "pdf": {"status": "offline_qualified_partial", "locators": "pdf_page_number + optional pdf_bottom_left_pt bbox"},
    "csv": {"status": "offline_qualified", "engine": "stdlib_csv_streaming"},
    "xlsx": {"status": "offline_qualified_bounded", "engine": "stdlib_zipfile_xml"},
    "xls": {"status": "unsupported_explicit", "reason": "legacy binary format; requires approved dependency"},
    "xlsb": {"status": "unsupported_explicit", "reason": "binary workbook unsupported"},
    "txt_prose": {"status": "contract_ready", "locators": "line_start..line_end"},
    "txt_logs": {"status": "contract_and_profiles_ready", "profiles": list(LOG_PROFILES)},
    "docx": {"status": "offline_qualified_bounded", "engine": "stdlib_zipfile_xml", "locators": "docx_block/docx_table"},
    "pptx": {"status": "offline_qualified_bounded", "engine": "stdlib_zipfile_xml", "locators": "pptx_slide/pptx_table + speaker_notes"},
    "parquet": {"status": "deferred", "reason": "requires approved columnar dependency"},
    "sql_readonly": {"status": "deferred", "reason": "requires registered read-only connector and lineage"},
}


@dataclass(frozen=True)
class LogEvent:
    line_start: int
    line_end: int
    profile: str
    timestamp: str | None
    level: str | None
    service: str | None
    message: str
    raw_lines: tuple[str, ...]
    parsed: bool


@dataclass(frozen=True)
class LogParseResult:
    profile_detected: str | None
    events: tuple[LogEvent, ...]
    parsed_count: int
    unparsed_count: int
    coverage: float


def detect_and_parse_logs(lines: Sequence[str], *, max_line_len: int = 4096) -> LogParseResult:
    """Parse bounded log lines via explicit anchored profiles, preserving unparsed lines and stacktraces."""
    events: list[LogEvent] = []
    profile_hits = {p.value: 0 for p in LogProfile}
    current: dict[str, Any] | None = None

    def _flush() -> None:
        nonlocal current
        if current is None:
            return
        events.append(
            LogEvent(
                line_start=current["line_start"],
                line_end=current["line_end"],
                profile=current["profile"],
                timestamp=current["timestamp"],
                level=current["level"],
                service=current["service"],
                message="\n".join(current["raw_lines"]),
                raw_lines=tuple(current["raw_lines"]),
                parsed=current["parsed"],
            )
        )
        current = None

    for idx, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if len(line) > max_line_len:
            _flush()
            events.append(LogEvent(idx, idx, "oversized_unparsed", None, None, None, line[:max_line_len], (line[:max_line_len],), False))
            continue

        # JSONL profile
        if line.lstrip().startswith("{") and line.rstrip().endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    _flush()
                    profile_hits[LogProfile.JSONL.value] += 1
                    current = {
                        "line_start": idx, "line_end": idx, "profile": LogProfile.JSONL.value,
                        "timestamp": str(obj.get("timestamp") or obj.get("ts") or "") or None,
                        "level": str(obj.get("level") or obj.get("severity") or "") or None,
                        "service": str(obj.get("service") or obj.get("logger") or "") or None,
                        "raw_lines": [line], "parsed": True,
                    }
                    continue
            except json.JSONDecodeError:
                pass

        m_iso = _ISO_LOG_RE.match(line)
        if m_iso:
            _flush()
            profile_hits[LogProfile.ISO_STRUCTURED.value] += 1
            current = {
                "line_start": idx, "line_end": idx, "profile": LogProfile.ISO_STRUCTURED.value,
                "timestamp": m_iso.group("ts"), "level": m_iso.group("level"),
                "service": m_iso.group("service"), "raw_lines": [line], "parsed": True,
            }
            continue

        m_sys = _SYSLOG_RE.match(line)
        if m_sys:
            _flush()
            profile_hits[LogProfile.SYSLOG.value] += 1
            current = {
                "line_start": idx, "line_end": idx, "profile": LogProfile.SYSLOG.value,
                "timestamp": m_sys.group("ts"), "level": None,
                "service": m_sys.group("service"), "raw_lines": [line], "parsed": True,
            }
            continue

        if current is not None and current["parsed"] and _STACK_CONT_RE.match(line):
            current["raw_lines"].append(line)
            current["line_end"] = idx
            continue

        _flush()
        if line.strip():
            events.append(LogEvent(idx, idx, "unparsed", None, None, None, line, (line,), False))

    _flush()
    parsed = sum(1 for e in events if e.parsed)
    unparsed = len(events) - parsed
    best = max(profile_hits.items(), key=lambda kv: kv[1])
    detected = best[0] if best[1] > 0 else None
    cov = round(parsed / max(1, len(events)), 4)
    return LogParseResult(
        profile_detected=detected,
        events=tuple(events),
        parsed_count=parsed,
        unparsed_count=unparsed,
        coverage=cov,
    )
