"""Shared data models for Phase One PDF repair."""

import json
import re
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Literal, NotRequired, TypedDict
from urllib.parse import unquote, urlsplit

from phase1.audit.pages import PageAuditRecord
from phase1.audit.telemetry import JobTelemetry

__all__ = [
    "PDFRepairResult",
    "RepairIssue",
    "RepairPatch",
    "_DamagedRegion",
    "_Heading",
    "_ImageAsset",
]

_S3_HOST = r"s3(?:[.-][a-z0-9-]+)*\.amazonaws\.com"

RepairKind = Literal["heading", "image", "extraction", "table", "formula", "key_value", "missing_page", "ocr"]
DocumentStatus = Literal["COMPLETE", "PARTIAL", "FAILED"]
BoundingBox = list[float] | tuple[float, float, float, float]


class FigureDescriptionRecord(TypedDict):
    figure_id: str
    page: int | None
    description: str
    source_version: str
    caption: NotRequired[str]
    caption_id: NotRequired[int | str]
    fragment_ids: NotRequired[list[str]]
    generation_origin: NotRequired[Literal["source_crop", "source_page", "source_asset", "published_markdown"]]
    source_asset: NotRequired[str]
    image_sha256: NotRequired[str]
    crop_sha256: NotRequired[str]
    crop_bbox: NotRequired[BoundingBox]


class RepairTarget(TypedDict):
    kind: RepairKind | Literal["deterministic"]
    page: int | None
    line: NotRequired[int | None]
    end_line: NotRequired[int]
    bbox: NotRequired[BoundingBox | None]
    path: NotRequired[str | None]
    skip_reason: NotRequired[str]
    rule_id: NotRequired[str]


class RepairTargetOutcome(RepairTarget):
    target_id: str
    queued: bool
    sent: bool
    accepted: bool
    unresolved: bool
    outcome: Literal["accepted", "rejected", "skipped"]
    reason: str | None


@dataclass(frozen=True, slots=True)
class RepairIssue:
    kind: RepairKind
    line: int | None = None
    page: int | None = None
    target_id: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RegionAttestation:
    """An independent transcription of the identified source pixels."""
    pdf_sha256: str
    page: int
    bbox: BoundingBox
    crop_sha256: str
    transcription: str


@dataclass(frozen=True, slots=True)
class SourceFigureTarget:
    page: int | None
    bbox: BoundingBox | None
    issues: list[RepairIssue]


@dataclass(frozen=True, slots=True)
class RepairPatch:
    target_id: str
    workspace_id: str
    source_version: str
    kind: str
    replacement: str
    evidence_text: str | None = None


@dataclass(frozen=True, slots=True)
class PDFRepairResult:
    markdown: str
    unresolved: tuple[RepairIssue, ...] = ()
    source_version: str | None = None
    published_version: str | None = None
    blocks: tuple[dict[str, Any], ...] = ()
    headings: tuple[dict[str, Any], ...] = ()
    figure_descriptions: dict[str, FigureDescriptionRecord] = field(default_factory=dict, compare=False)
    telemetry: JobTelemetry | None = field(default=None, compare=False)
    page_report: tuple[PageAuditRecord, ...] = field(default=(), compare=False)
    source_sha256: str | None = field(default=None, compare=False)
    document_status: DocumentStatus = field(default="COMPLETE", compare=False)
    target_outcomes: tuple[RepairTargetOutcome, ...] = field(default=(), compare=False)

    image_counts: dict[str, int] = field(default_factory=dict, compare=False)
    image_requests_avoided: int = field(default=0, compare=False)

    def blocks_payload(self, *, filename: str | None = None, reported_page_count: int | None = None) -> dict[str, Any]:
        source_pages = {page.page for page in self.page_report}
        if type(reported_page_count) is int and 0 < reported_page_count <= 100_000:
            source_pages.update(range(1, reported_page_count + 1))
        return {
            "run_id": self.telemetry.job_id if self.telemetry else None,
            "document_id": self.telemetry.document_id if self.telemetry else None,
            "filename": filename,
            "source_version": self.source_version,
            "source_sha256": self.source_sha256,
            "published_version": self.published_version,
            "publication_schema": 2,
            "document_status": self.document_status,
            "source_pages": sorted(source_pages),
            **({"page_dispositions": dispositions} if (dispositions := {
                str(row.page): row.reasons[0] for row in self.page_report
                if row.reasons in {("verified_blank",), ("verified_page_furniture",)}
            }) else {}),
            "unresolved": [asdict(issue) for issue in self.unresolved],
            "blocks": self.blocks,
            "headings": self.headings,
            "figures": self.figure_descriptions,
        }

    def write_blocks(self, path: Path, *, filename: str, reported_page_count: int | None = None) -> None:
        blocks = self.blocks_payload(filename=filename, reported_page_count=reported_page_count)
        blocks["markdown_sha256"] = sha256(self.markdown.encode("utf-8")).hexdigest()
        self._write_artifact(path, json.dumps(blocks, ensure_ascii=False, indent=2) + "\n")

    def write_run(self, root: Path, raw_markdown: str, *, run_sha: str | None = None,
                  filename: str | None = None, reported_page_count: int | None = None) -> Path:
        """Publish the report and all outputs together in a single run directory."""
        telemetry = self.telemetry
        if telemetry is None:
            raise ValueError("Run telemetry is required")
        run_id = telemetry.job_id
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
            raise ValueError("Invalid run ID")
        root.mkdir(parents=True, exist_ok=True)
        destination = root / run_id
        counts: dict[str, dict[str, int]] = {}
        for target in self.target_outcomes:
            kind_counts = counts.setdefault(str(target["kind"]), dict.fromkeys(
                ("detected", "queued", "sent", "accepted", "unresolved"), 0,
            ))
            kind_counts["detected"] += 1
            for flag in ("queued", "sent", "accepted", "unresolved"):
                kind_counts[flag] += int(bool(target.get(flag)))
        outcomes = {
            "run_id": run_id,
            "run_sha": run_sha,
            "source_sha256": self.source_sha256,
            "published_version": self.published_version,
            "status": self.document_status,
            "counts": counts,
            "image_counts": self.image_counts,
            "image_requests_avoided": self.image_requests_avoided,
            "targets": self.target_outcomes,
            "unresolved": [asdict(issue) for issue in self.unresolved],
            "page_report": [asdict(page) for page in self.page_report],
        }
        blocks = self.blocks_payload(filename=filename, reported_page_count=reported_page_count)
        report = [telemetry.format_summary(), f"  Publication: {self.document_status}"]
        report.extend(f"    {kind}: " + ", ".join(f"{key}={value}" for key, value in row.items())
                      for kind, row in sorted(counts.items()))
        with TemporaryDirectory(prefix=".pending-", dir=root) as staging_dir:
            staging = Path(staging_dir)
            self.write_markdown(staging / "published.md")
            (staging / "raw.md").write_text(raw_markdown, encoding="utf-8")
            (staging / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
            for name, data in (("blocks", blocks), ("outcomes", outcomes), ("telemetry", telemetry.to_dict())):
                (staging / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            staging.rename(destination)
        return destination

    def write_markdown(self, path: Path) -> None:
        """Publish the complete Markdown with an atomic replacement."""
        self._write_artifact(path, self.markdown)

    @staticmethod
    def _write_artifact(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as pending:
            staged = Path(pending.name)
            try:
                pending.write(content)
                pending.close()
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class HeadingProposal:
    level: int
    title: str

    @classmethod
    def from_provider(cls, payload: object) -> "HeadingProposal | None":
        if not isinstance(payload, dict):
            return None
        level, title = payload.get("level"), payload.get("title")
        if type(level) is not int or not 0 <= level <= 6 or not isinstance(title, str):
            return None
        return cls(level, title)


@dataclass(frozen=True, slots=True)
class _Heading:
    line: int
    level: int
    text: str
    page: int | None
    odl_level: int | None
    target_id: str = ""
    bbox: BoundingBox | None = None

    @property
    def markdown(self) -> str:
        return f"{'#' * self.level} {self.text}" if self.level else self.text

    def repair_with(self, proposal: HeadingProposal | None) -> str | None:
        if proposal is None:
            return None
        level, title = proposal.level, proposal.title
        if level:
            import re
            numbered = re.match(r"^(\d+(?:\.\d+)*)\.?\s+\S", title)
            if numbered and level != min(6, 2 + numbered[1].count(".")):
                return None
        if title == self.text:
            return f"{'#' * level} {title}" if level else title
        rest = self.text.removeprefix(title)
        if level and title.strip() == title and title and rest != self.text and rest[:1].isspace():
            return f"{'#' * level} {title}\n\n{rest.lstrip()}"
        return None


@dataclass(frozen=True, slots=True)
class _DamagedRegion:
    target_id: str
    kind: Literal["table", "formula", "key_value", "missing_page", "ocr"]
    start_line: int  # 0-based inclusive
    end_line: int    # 0-based exclusive
    suspect_text: str
    page: int | None
    bbox: BoundingBox | None = None


@dataclass(frozen=True, slots=True)
class _ImageAsset:
    uri: str
    url: str = field(compare=False, repr=False)

    @classmethod
    def from_odl(cls, data: dict[str, object]) -> "_ImageAsset | None":
        uri, url = data.get("s3_uri"), data.get("url")
        if not isinstance(uri, str) or not isinstance(url, str):
            return None
        try:
            source, target = urlsplit(uri), urlsplit(url)
            if (source.scheme != "s3" or not source.hostname or not source.path
                    or target.scheme != "https" or target.username or target.password
                    or target.port not in (None, 443)):
                return None
        except ValueError:
            return None
        host = target.hostname or ""
        path = unquote(target.path)
        source_path = unquote(source.path)
        if (re.fullmatch(rf"{re.escape(source.hostname)}\.{_S3_HOST}", host) and path == source_path
                or re.fullmatch(_S3_HOST, host) and path == f"/{source.hostname}{source_path}"):
            return cls(uri, url)
        return None
