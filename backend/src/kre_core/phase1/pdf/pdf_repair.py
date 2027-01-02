import json
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.kre_core.aws.bedrock import Bedrock, HeadingCandidate

__all__ = [
    "PDFRepairError",
    "PDFRepairSummary",
    "PDFRepairer",
    "strip_markdown_from_json",
]

logger = logging.getLogger(__name__)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_PAGE_SIZE_RE = re.compile(r"Page\s+(?:\d+\s+)?size:\s*([0-9.]+)\s*x\s*([0-9.]+)\s*pts")
_FENCE_RE = re.compile(r"^```(?:markdown|md|latex)?\s*\n(.*?)\n```$", re.DOTALL)
_MATH_CHARS_RE = re.compile(r"[∑∫∏√∇∂∞≈≠≤≥∈∉∀∃±×÷ϵαβγδθλμσΩπ]")
_FORMULA_KEYWORDS_RE = re.compile(r"(softmax\(|LayerNorm\(|Attention\(|arg\s*max|arg\s*min)")

_TABLE_REPAIR_PROMPT = (
    "Transcribe this cropped PDF table accurately into clean GitHub-Flavored Markdown. "
    "Preserve every column header, row, numeric value, sign, and unit exactly as shown. "
    "Do NOT summarize, invent missing values, or wrap the output in code fences. "
    "Return only the Markdown table."
)

_FORMULA_REPAIR_PROMPT = (
    "Transcribe this cropped PDF mathematical formula or equation accurately into "
    "clean Markdown LaTeX using $$...$$ block notation. "
    "Preserve every symbol, subscript, superscript, fraction, and equation number exactly as shown. "
    "Do NOT explain the formula or wrap it in code fences. Return only the formula."
)


class PDFRepairError(RuntimeError):
    """Raised when cropping a PDF region or applying repairs fails."""


@dataclass(frozen=True)
class PDFRepairSummary:
    """Summary of repairs applied to a single extracted PDF directory."""

    document_dir: Path
    total_headings: int = 0
    updated_json: int = 0
    updated_md: int = 0
    demoted_to_paragraph: int = 0
    removed_markdown_key: bool = False
    tables_repaired: int = 0
    formulas_repaired: int = 0


def strip_markdown_from_json(json_path: Path) -> bool:
    """Remove the redundant top-level 'markdown' field from an extracted JSON file."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "markdown" not in payload:
        return False
    payload.pop("markdown", None)
    _write_json(json_path, payload)
    return True


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    match = _FENCE_RE.match(cleaned)
    return match.group(1).strip() if match else cleaned


def _get_kids(payload: dict[str, Any]) -> list[Any] | None:
    elements = payload.get("elements")
    kids = elements.get("kids") if isinstance(elements, dict) else elements
    return kids if isinstance(kids, list) else None


def _is_valid_bbox(bbox: Any) -> bool:
    return (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
        and bbox[2] > bbox[0]
        and bbox[3] > bbox[1]
    )


def _is_formula_candidate(kid: dict[str, Any]) -> bool:
    kid_type = str(kid.get("type", "")).lower()
    if kid_type in {"formula", "equation"}:
        return True
    if kid_type != "paragraph":
        return False
    content = str(kid.get("content", "")).strip()
    if not content or len(content) > 260:
        return False
    return bool(_MATH_CHARS_RE.search(content) or _FORMULA_KEYWORDS_RE.search(content))


def _get_pdf_page_size(pdf_path: Path, page_number: int) -> tuple[float, float]:
    """Return (width_pts, height_pts) for a 1-indexed PDF page using pdfinfo."""
    try:
        proc = subprocess.run(
            ["pdfinfo", "-f", str(page_number), "-l", str(page_number), str(pdf_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PDFRepairError(
            f"Failed to read page size for {pdf_path.name} page {page_number}."
        ) from exc

    match = _PAGE_SIZE_RE.search(proc.stdout)
    if not match:
        raise PDFRepairError(
            f"Could not parse page size from pdfinfo for {pdf_path.name} page {page_number}."
        )
    return float(match.group(1)), float(match.group(2))


def crop_pdf_region(
    pdf_path: Path,
    page_number: int,
    bbox: list[float],
    *,
    dpi: int = 200,
    padding_pts: float = 6.0,
    padding_x: float | None = None,
    padding_y: float | None = None,
) -> bytes:
    """Render a cropped PDF bounding box ([x0, y0, x1, y1], bottom-left origin) to PNG bytes."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if not _is_valid_bbox(bbox):
        raise ValueError(f"Invalid bounding box: {bbox!r}")

    pad_x = padding_pts if padding_x is None else padding_x
    pad_y = padding_pts if padding_y is None else padding_y

    page_width_pts, page_height_pts = _get_pdf_page_size(pdf_path, page_number)
    x0, y0, x1, y1 = (float(v) for v in bbox)
    scale = dpi / 72.0

    # Convert PDF bottom-left origin coordinates to pdftoppm top-left pixel coordinates.
    crop_x = max(0, int((x0 - pad_x) * scale))
    crop_y = max(0, int((page_height_pts - y1 - pad_y) * scale))
    max_w = int(page_width_pts * scale)
    max_h = int(page_height_pts * scale)
    crop_w = min(max_w - crop_x, max(1, int((x1 - x0 + 2 * pad_x) * scale)))
    crop_h = min(max_h - crop_y, max(1, int((y1 - y0 + 2 * pad_y) * scale)))

    with tempfile.TemporaryDirectory() as tmp:
        out_prefix = Path(tmp) / "crop"
        try:
            subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-singlefile",
                    "-r",
                    str(dpi),
                    "-f",
                    str(page_number),
                    "-l",
                    str(page_number),
                    "-x",
                    str(crop_x),
                    "-y",
                    str(crop_y),
                    "-W",
                    str(crop_w),
                    "-H",
                    str(crop_h),
                    str(pdf_path),
                    str(out_prefix),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise PDFRepairError(
                f"Failed to crop page {page_number} bbox {bbox} from {pdf_path.name}."
            ) from exc

        png_path = out_prefix.with_suffix(".png")
        if not png_path.is_file():
            raise PDFRepairError(f"pdftoppm did not produce output image for {pdf_path.name}.")
        return png_path.read_bytes()


def _extract_heading_candidates(payload: dict[str, Any]) -> list[HeadingCandidate]:
    kids = _get_kids(payload)
    if kids is None:
        return []

    candidates: list[HeadingCandidate] = []
    for kid in kids:
        if not isinstance(kid, dict) or kid.get("type") != "heading":
            continue
        raw_id = kid.get("id")
        content = str(kid.get("content", "")).strip()
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or not content:
            continue
        raw_level = kid.get("heading level", 6)
        current_level = int(raw_level) if isinstance(raw_level, (int, float)) else 6
        raw_page = kid.get("page number", 1)
        page_number = int(raw_page) if isinstance(raw_page, (int, float)) else 1
        raw_size = kid.get("font size")
        font_size = float(raw_size) if isinstance(raw_size, (int, float)) else None
        font = str(kid["font"]) if kid.get("font") else None
        candidates.append(
            HeadingCandidate(
                id=raw_id,
                content=content,
                page_number=page_number,
                current_level=current_level,
                font_size=font_size,
                font=font,
            )
        )
    return candidates


def _apply_heading_decisions_to_json(
    payload: dict[str, Any],
    decisions: dict[int, int],
) -> tuple[int, int]:
    kids = _get_kids(payload)
    if kids is None:
        return 0, 0

    updated = 0
    demoted = 0
    for kid in kids:
        if not isinstance(kid, dict) or kid.get("type") != "heading":
            continue
        raw_id = kid.get("id")
        if raw_id not in decisions:
            continue
        new_level = decisions[raw_id]
        if new_level == 0:
            kid["type"] = "paragraph"
            kid.pop("heading level", None)
            kid.pop("pdfua_tag", None)
            demoted += 1
            updated += 1
        else:
            new_tag = f"H{new_level}"
            if kid.get("heading level") != new_level or kid.get("pdfua_tag") != new_tag:
                kid["heading level"] = new_level
                kid["pdfua_tag"] = new_tag
                updated += 1
    return updated, demoted


def _apply_heading_decisions_to_markdown(
    markdown_text: str,
    candidates: list[HeadingCandidate],
    decisions: dict[int, int],
) -> tuple[str, int]:
    queues: dict[str, list[int]] = {}
    for candidate in candidates:
        if candidate.id in decisions:
            queues.setdefault(_normalize_text(candidate.content), []).append(
                decisions[candidate.id]
            )

    updated = 0
    new_lines: list[str] = []
    for line in markdown_text.splitlines():
        match = _MD_HEADING_RE.match(line)
        if not match:
            new_lines.append(line)
            continue

        hashes, heading_text = match.group(1), match.group(2)
        queue = queues.get(_normalize_text(heading_text))
        if not queue:
            new_lines.append(line)
            continue

        new_level = queue.pop(0)
        if new_level == 0:
            new_lines.append(heading_text)
            updated += 1
        else:
            new_hashes = "#" * new_level
            if new_hashes != hashes:
                updated += 1
            new_lines.append(f"{new_hashes} {heading_text}")

    trailing_newline = "\n" if markdown_text.endswith("\n") else ""
    return "\n".join(new_lines) + trailing_newline, updated


def _replace_markdown_table_blocks(
    markdown_text: str,
    replacements: dict[int, str],
) -> str:
    """Replace sequential Markdown table blocks by 0-based index."""
    if not replacements:
        return markdown_text

    lines = markdown_text.splitlines()
    out: list[str] = []
    table_idx = 0
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            start = i
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                i += 1
            if table_idx in replacements:
                out.extend(replacements[table_idx].splitlines())
            else:
                out.extend(lines[start:i])
            table_idx += 1
        else:
            out.append(lines[i])
            i += 1

    trailing_newline = "\n" if markdown_text.endswith("\n") else ""
    return "\n".join(out) + trailing_newline


class PDFRepairer:
    """Repairs extracted PDF headings, tables, and mathematical formulas using Bedrock."""

    def __init__(
        self,
        *,
        bedrock: Bedrock | None = None,
        dpi: int = 200,
        padding_pts: float = 6.0,
    ) -> None:
        self._bedrock: Bedrock | None = bedrock
        self.dpi: int = dpi
        self.padding_pts: float = padding_pts

    def _get_bedrock(self) -> Bedrock:
        if self._bedrock is None:
            self._bedrock = Bedrock()
        return self._bedrock

    def _load_doc_files(self, doc_dir: Path) -> tuple[Path, Path, dict[str, Any], str]:
        stem = doc_dir.name
        json_path = doc_dir / f"{stem}.json"
        md_path = doc_dir / f"{stem}.md"
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing JSON file: {json_path}")
        if not md_path.is_file():
            raise FileNotFoundError(f"Missing Markdown file: {md_path}")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {json_path}")
        md_text = md_path.read_text(encoding="utf-8")
        return json_path, md_path, payload, md_text

    def repair_headings(self, doc_dir: Path) -> PDFRepairSummary:
        """Repair heading levels in both <stem>.json and <stem>.md and strip redundant 'markdown'."""
        json_path, md_path, payload, md_text = self._load_doc_files(doc_dir)
        removed_md = "markdown" in payload
        payload.pop("markdown", None)

        candidates = _extract_heading_candidates(payload)
        if not candidates:
            if removed_md:
                _write_json(json_path, payload)
            return PDFRepairSummary(document_dir=doc_dir, removed_markdown_key=removed_md)

        decisions = self._get_bedrock().repair_headings(candidates)
        updated_json, demoted = _apply_heading_decisions_to_json(payload, decisions)
        repaired_md, updated_md = _apply_heading_decisions_to_markdown(
            md_text, candidates, decisions
        )

        _write_json(json_path, payload)
        md_path.write_text(repaired_md, encoding="utf-8")

        logger.info(
            "Repaired headings for %s: %d total (%d json, %d md, %d demoted, markdown_removed=%s)",
            doc_dir.name,
            len(candidates),
            updated_json,
            updated_md,
            demoted,
            removed_md,
        )
        return PDFRepairSummary(
            document_dir=doc_dir,
            total_headings=len(candidates),
            updated_json=updated_json,
            updated_md=updated_md,
            demoted_to_paragraph=demoted,
            removed_markdown_key=removed_md,
        )

    def repair_tables(
        self,
        doc_dir: Path,
        pdf_path: Path,
        *,
        max_items: int | None = None,
    ) -> int:
        """Crop table bounding boxes from the PDF, transcribe to Markdown via Bedrock, and replace."""
        json_path, md_path, payload, md_text = self._load_doc_files(doc_dir)
        kids = _get_kids(payload)
        if kids is None:
            return 0

        tables = [
            (idx, kid)
            for idx, kid in enumerate(
                k for k in kids if isinstance(k, dict) and k.get("type") == "table"
            )
            if _is_valid_bbox(kid.get("bounding box")) and isinstance(kid.get("page number"), int)
        ]
        if max_items is not None:
            tables = tables[:max_items]
        if not tables:
            return 0

        bedrock = self._get_bedrock()
        md_replacements: dict[int, str] = {}
        for table_idx, kid in tables:
            png_bytes = crop_pdf_region(
                pdf_path,
                int(kid["page number"]),
                kid["bounding box"],
                dpi=self.dpi,
                padding_pts=self.padding_pts,
            )
            repaired_table = _strip_code_fence(
                bedrock.describe_image(
                    png_bytes,
                    image_format="png",
                    prompt=_TABLE_REPAIR_PROMPT,
                    max_tokens=2048,
                )
            )
            if not repaired_table:
                continue
            kid["repaired_markdown"] = repaired_table
            kid["repaired"] = True
            md_replacements[table_idx] = repaired_table

        if md_replacements:
            _write_json(json_path, payload)
            md_path.write_text(
                _replace_markdown_table_blocks(md_text, md_replacements),
                encoding="utf-8",
            )
        logger.info("Repaired %d table(s) for %s", len(md_replacements), doc_dir.name)
        return len(md_replacements)

    def repair_formulas(
        self,
        doc_dir: Path,
        pdf_path: Path,
        *,
        max_items: int | None = None,
    ) -> int:
        """Crop formula bounding boxes from the PDF, transcribe to LaTeX Markdown via Bedrock, and replace."""
        json_path, md_path, payload, md_text = self._load_doc_files(doc_dir)
        kids = _get_kids(payload)
        if kids is None:
            return 0

        formulas = [
            kid
            for kid in kids
            if isinstance(kid, dict)
            and _is_formula_candidate(kid)
            and _is_valid_bbox(kid.get("bounding box"))
            and isinstance(kid.get("page number"), int)
        ]
        if max_items is not None:
            formulas = formulas[:max_items]
        if not formulas:
            return 0

        bedrock = self._get_bedrock()
        updated_md = md_text
        repaired_count = 0
        for kid in formulas:
            original_text = str(kid.get("content", "")).strip()
            png_bytes = crop_pdf_region(
                pdf_path,
                int(kid["page number"]),
                kid["bounding box"],
                dpi=self.dpi,
                padding_pts=self.padding_pts,
            )
            repaired_formula = _strip_code_fence(
                bedrock.describe_image(
                    png_bytes,
                    image_format="png",
                    prompt=_FORMULA_REPAIR_PROMPT,
                    max_tokens=1024,
                )
            )
            if not repaired_formula:
                continue
            kid["repaired_markdown"] = repaired_formula
            kid["repaired"] = True
            if original_text and original_text in updated_md:
                updated_md = updated_md.replace(original_text, repaired_formula, 1)
            repaired_count += 1

        if repaired_count:
            _write_json(json_path, payload)
            md_path.write_text(updated_md, encoding="utf-8")
        logger.info("Repaired %d formula(s) for %s", repaired_count, doc_dir.name)
        return repaired_count

    def repair_document(
        self,
        doc_dir: Path,
        *,
        pdf_path: Path | None = None,
        fix_headings: bool = True,
        fix_tables: bool = True,
        fix_formulas: bool = True,
        max_items: int | None = None,
    ) -> PDFRepairSummary:
        """Run requested heading, table, and formula repairs on one extracted PDF directory."""
        summary = PDFRepairSummary(document_dir=doc_dir)
        if fix_headings:
            summary = self.repair_headings(doc_dir)

        tables_repaired = 0
        formulas_repaired = 0
        if pdf_path is not None and (fix_tables or fix_formulas):
            if fix_tables:
                tables_repaired = self.repair_tables(doc_dir, pdf_path, max_items=max_items)
            if fix_formulas:
                formulas_repaired = self.repair_formulas(doc_dir, pdf_path, max_items=max_items)

        return PDFRepairSummary(
            document_dir=doc_dir,
            total_headings=summary.total_headings,
            updated_json=summary.updated_json,
            updated_md=summary.updated_md,
            demoted_to_paragraph=summary.demoted_to_paragraph,
            removed_markdown_key=summary.removed_markdown_key,
            tables_repaired=tables_repaired,
            formulas_repaired=formulas_repaired,
        )
