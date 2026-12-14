"""Bounded, typed dispatcher for the pinned PDF qualification batch."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from aws.bedrock import BedrockClient, BedrockError, BedrockImage, BedrockModelName
from aws.payroll import BudgetExceeded, Scope, Usage, UsageLedger
from aws.payroll_persistence import PersistentUsageLedger
from config import settings
from phase1.audit.pricing import calculate_token_cost_usd, lookup_rate
from phase1.repair.contracts import RepairPatch
from phase1.repair.dispatch import (
    _LedgerAdapter,
    _request_failure,
    estimate_image_tokens,
    reserve_image_tokens,
)
from phase1.repair.provider_responses import parse_repair_json
from phase1.repair.verification import verify_source_patch
from phase1.repair.vision.eligibility import unreadable
from phase1.repair.vision.qualification import (
    BoundedRegion,
    QualificationCrop,
    QualificationPlan,
    QualificationRequest,
    RepairKind,
)
from phase1.repair.vision.rendering import (
    CropRequest,
    inspect_pdf_pages,
    normalize_odl_bbox,
    render_page_crops,
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_FORMULA_OP_RE = re.compile(r"[=+\-*/^_\\()]")
_WORD_RE = re.compile(r"[A-Za-z0-9]{2,}")

_SCHEMAS: dict[RepairKind, tuple[str, str, str]] = {
    RepairKind.FORMULA: (
        "submit_formula_repair",
        "latex",
        "Transcribe the displayed equation crop into complete LaTeX display math. Return unreadable if illegible.",
    ),
    RepairKind.TABLE: (
        "submit_table_repair",
        "markdown",
        "Transcribe the table crop into GitHub-flavored Markdown preserving all headers, cells, and numbers. Return unreadable if illegible.",
    ),
    RepairKind.FIGURE: (
        "submit_figure_repair",
        "description",
        "Describe the figure in 2-3 plain-text sentences: type, visible labels, and trends. Only state legible values. Return unreadable if illegible.",
    ),
    RepairKind.OCR: (
        "submit_ocr_repair",
        "text",
        "Transcribe all legible text in the crop in reading order. Do not invent words. Return unreadable if illegible.",
    ),
}


def _tool_config(kind: RepairKind, *, batched: bool = False) -> tuple[str, str, dict[str, Any]]:
    tool_name, value_key, _ = _SCHEMAS[kind]
    if batched:
        tool_name = f"{tool_name}_batch"
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "patches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "string"},
                            "status": {"type": "string", "enum": ["repaired", "unreadable"]},
                            value_key: {"type": "string"},
                        },
                        "required": ["target_id", "status", value_key],
                    },
                },
            },
            "required": ["patches"],
        }
    else:
        schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["repaired", "unreadable"]},
                value_key: {"type": "string"},
            },
            "required": ["status", value_key],
        }
    cfg: dict[str, Any] = {
        "tools": [{"toolSpec": {"name": tool_name, "description": f"Submit {kind.value} repair.", "inputSchema": {"json": schema}}}],
        "toolChoice": {"tool": {"name": tool_name}},
    }
    return tool_name, value_key, cfg


@dataclass(frozen=True, slots=True)
class VerifiedCacheEntry:
    cache_key: str
    kind: str
    replacement: str
    source_version: str
    crop_sha256: str
    model: str
    prompt_version: str


class VerifiedRepairCache:
    """In-memory/JSON cache storing only independently accepted repair results."""

    def __init__(self, entries: dict[str, VerifiedCacheEntry] | None = None) -> None:
        self._entries: dict[str, VerifiedCacheEntry] = dict(entries or {})

    def get(self, cache_key: str) -> VerifiedCacheEntry | None:
        return self._entries.get(cache_key)

    def put_accepted(self, entry: VerifiedCacheEntry) -> None:
        self._entries[entry.cache_key] = entry

    def keys(self) -> frozenset[str]:
        return frozenset(self._entries)

    @classmethod
    def load(cls, path: Path) -> VerifiedRepairCache:
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls({k: VerifiedCacheEntry(**v) for k, v in raw.items()})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: asdict(v) for k, v in self._entries.items()}, indent=2), encoding="utf-8")


@dataclass(frozen=True, slots=True)
class QualificationItemResult:
    target_ids: tuple[str, ...]
    kind: str
    page: int
    cache_key: str
    crop_sha256: str
    status: str  # "accepted" | "rejected" | "cached" | "failed" | "planned"
    replacement: str | None = None
    reason: str | None = None
    attempts: int = 0
    retries: int = 0
    uncertain_calls: int = 0
    latency_ms: float = 0.0
    reserved_input_tokens: int = 0
    reserved_output_tokens: int = 0
    estimated_input_tokens: int = 0
    actual_input_tokens: int | None = None
    actual_output_tokens: int | None = None
    cost_usd: str | None = None
    confirmed_cost_usd: str = "0"
    max_possible_cost_usd: str | None = None


@dataclass(frozen=True, slots=True)
class QualificationDocumentResult:
    pdf_name: str
    source_version: str
    items: tuple[QualificationItemResult, ...]
    accepted_count: int
    rejected_count: int
    cache_hits: int
    failed_count: int
    uncertain_calls: int
    total_latency_ms: float
    reserved_input_tokens: int
    estimated_input_tokens: int
    actual_input_tokens: int | None
    actual_output_tokens: int | None
    cost_usd: str | None
    confirmed_cost_usd: str
    max_possible_cost_usd: str | None
    coverage_ratio: float


@dataclass(frozen=True, slots=True)
class QualificationBatchResult:
    executed: bool
    documents: dict[str, QualificationDocumentResult]
    total_requests: int
    total_attempts: int
    total_retries: int
    uncertain_calls: int
    total_latency_ms: float
    reserved_input_tokens: int
    estimated_input_tokens: int
    actual_input_tokens: int | None
    actual_output_tokens: int | None
    total_cost_usd: str | None
    confirmed_cost_usd: str
    max_possible_cost_usd: str | None
    accepted_count: int
    total_targets: int


def load_qualification_manifest(manifest_path: Path) -> dict[str, QualificationPlan]:
    """Parse a pinned qualification batch manifest into typed QualificationPlans."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    plans: dict[str, QualificationPlan] = {}
    for pdf_name, entry in raw.get("plans", {}).items():
        reqs: list[QualificationRequest] = []
        for req in entry.get("requests", []):
            crops: list[QualificationCrop] = []
            for rc in req.get("regions", []):
                r = rc["region"]
                region = BoundedRegion(
                    target_id=str(r["target_id"]),
                    page=int(r["page"]),
                    bbox=tuple(float(v) for v in r["bbox"]),  # type: ignore[arg-type]
                    kind=RepairKind(r["kind"]),
                )
                crops.append(QualificationCrop(
                    region=region,
                    crop_sha256=str(rc["crop_sha256"]),
                    cache_key=str(rc["cache_key"]),
                    crop_width=int(rc["crop_width"]),
                    crop_height=int(rc["crop_height"]),
                    dpi=int(rc["dpi"]),
                ))
            reqs.append(QualificationRequest(
                regions=tuple(crops),
                estimated_input_tokens=int(req["estimated_input_tokens"]),
                max_output_tokens=int(req["max_output_tokens"]),
            ))
        plans[pdf_name] = QualificationPlan(
            source_version=str(entry["source_version"]),
            model=str(entry["model"]),
            prompt_version=str(entry["prompt_version"]),
            requests=tuple(reqs),
            duplicates_avoided=int(entry.get("duplicates_avoided", 0)),
            cache_hits=int(entry.get("cache_hits", 0)),
            deferred_ids=tuple(entry.get("deferred_ids", ())),
        )
    return plans


def _extract_crop_source_text(pdf_path: Path, crop: QualificationCrop) -> str:
    page = crop.region.page
    page_info = inspect_pdf_pages(pdf_path).get(page)
    if page_info is None or (norm := normalize_odl_bbox(crop.region.bbox, page_info)) is None:
        return ""
    try:
        result = subprocess.run(
            ["pdftotext", "-cropbox", "-bbox", "-f", str(page), "-l", str(page), str(pdf_path.resolve()), "-"],
            check=True, capture_output=True, timeout=15,
        )
        layout = ElementTree.fromstring(result.stdout).find(".//{*}page")
        if layout is None:
            return ""
        width, height = float(layout.attrib["width"]), float(layout.attrib["height"])
        coords = [(norm[0] * width, norm[2] * width), (norm[1] * height, norm[3] * height)]
        words = [
            word.text for word in layout.findall("{*}word") if word.text
            and all(low <= (float(word.attrib[f"{axis}Min"]) + float(word.attrib[f"{axis}Max"])) / 2 <= high
                    for axis, (low, high) in zip(("x", "y"), coords, strict=True))
        ]
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError, KeyError, ValueError):
        return ""
    return " ".join(words)


def _verify_crop_result(
    pdf_path: Path,
    crop: QualificationCrop,
    replacement: str,
    source_version: str,
    workspace_id: str,
    original_text: str = "",
    source_table_markdown: str | None = None,
) -> tuple[bool, str | None]:
    text = replacement.strip()
    if not text:
        return False, "empty_replacement"
    if unreadable(text):
        return False, "model_reported_unreadable"

    crop_text = _extract_crop_source_text(pdf_path, crop)
    kind = crop.region.kind

    if kind is RepairKind.FORMULA:
        if not _FORMULA_OP_RE.search(text):
            return False, "invalid_formula_syntax"
        if original_text.strip() or crop_text.strip():
            patch = RepairPatch(crop.region.target_id, workspace_id, source_version, "formula", text)
            return verify_source_patch(
                patch, original_text or crop_text,
                expected_target_id=crop.region.target_id,
                expected_workspace_id=workspace_id,
                expected_source_version=source_version,
                independent_source_text=crop_text,
            )
        return True, None

    if kind is RepairKind.TABLE:
        patch = RepairPatch(crop.region.target_id, workspace_id, source_version, "table", text)
        return verify_source_patch(
            patch, original_text or crop_text,
            expected_target_id=crop.region.target_id,
            expected_workspace_id=workspace_id,
            expected_source_version=source_version,
            independent_source_text=crop_text,
            source_table_markdown=source_table_markdown,
        )

    if kind is RepairKind.FIGURE:
        if len(_WORD_RE.findall(text)) < 4:
            return False, "insufficient_figure_description"
        source_pool = f"{original_text}\n{crop_text}".strip()
        source_nums = set(_NUMBER_RE.findall(source_pool))
        for num in _NUMBER_RE.findall(text):
            if num not in source_nums and num not in source_pool:
                return False, "ungrounded_numeric_value"
        return True, None

    # RepairKind.OCR
    if len(_WORD_RE.findall(text)) < 2:
        return False, "insufficient_ocr_text"
    if crop_text.strip():
        patch = RepairPatch(crop.region.target_id, workspace_id, source_version, "paragraph", text)
        return verify_source_patch(
            patch, original_text or crop_text,
            expected_target_id=crop.region.target_id,
            expected_workspace_id=workspace_id,
            expected_source_version=source_version,
            independent_source_text=crop_text,
        )
    return True, None


def _validate_and_render_crop(pdf_path: Path, plan: QualificationPlan, crop: QualificationCrop) -> bytes:
    actual_source = sha256(pdf_path.read_bytes()).hexdigest()
    if actual_source != plan.source_version:
        raise ValueError(f"source_version_mismatch:{pdf_path.name}")
    pages = inspect_pdf_pages(pdf_path)
    page_info = pages.get(crop.region.page)
    if page_info is None:
        raise ValueError(f"missing_page:{crop.region.page}")
    images, _ = render_page_crops(
        pdf_path, crop.region.page, page_info,
        [CropRequest(crop.region.target_id, crop.region.bbox)], dpi=crop.dpi,
    )
    rendered = images.get(crop.region.target_id)
    if rendered is None or rendered.used_full_page:
        raise ValueError(f"crop_render_failed:{crop.region.target_id}")
    crop_hash = sha256(rendered.image_bytes).hexdigest()
    if crop_hash != crop.crop_sha256:
        raise ValueError(f"crop_hash_mismatch:{crop.region.target_id}")
    identity = f"{plan.source_version}\0{crop_hash}\0{crop.region.kind}\0{plan.model}\0{plan.prompt_version}"
    expected_key = sha256(identity.encode()).hexdigest()
    if expected_key != crop.cache_key:
        raise ValueError(f"cache_key_mismatch:{crop.region.target_id}")
    return rendered.image_bytes


def _validate_live_budgets(batch_budget: Usage | None, doc_budget: Usage | None) -> None:
    for name, budget in (("batch_budget", batch_budget), ("doc_budget", doc_budget)):
        if budget is None:
            raise ValueError(f"Explicit {name} is required for live execution")
        if budget.calls <= 0 or budget.input_tokens <= 0 or budget.output_tokens <= 0 or budget.cost_usd <= 0:
            raise ValueError(f"{name} must specify positive calls, token limits, and cost_usd")


def _call_accounting(
    call_slice: list[Any],
    res_input: int,
    max_output_tokens: int,
    rate: Any,
) -> tuple[int, int, int, int | None, int | None, str | None, str, str | None]:
    attempts = len(call_slice)
    retries = sum(1 for c in call_slice if c.retry)
    uncertain = sum(1 for c in call_slice if c.status == "uncertain" or c.input_tokens is None or c.output_tokens is None)
    confirmed_in = sum(c.input_tokens for c in call_slice if c.input_tokens is not None)
    confirmed_out = sum(c.output_tokens for c in call_slice if c.output_tokens is not None)
    confirmed_cost = calculate_token_cost_usd(confirmed_in, confirmed_out, rate) if rate is not None else None
    confirmed_str = str(confirmed_cost) if confirmed_cost is not None else "0"
    in_tok = confirmed_in if attempts > 0 and uncertain == 0 else None
    out_tok = confirmed_out if attempts > 0 and uncertain == 0 else None
    cost_str = confirmed_str if attempts > 0 and uncertain == 0 and confirmed_cost is not None else None
    max_cost_str: str | None = None
    if rate is not None:
        unc_unit = calculate_token_cost_usd(res_input, max_output_tokens, rate) or Decimal(0)
        max_cost_str = str((confirmed_cost or Decimal(0)) + unc_unit * uncertain)
    return attempts, retries, uncertain, in_tok, out_tok, cost_str, confirmed_str, max_cost_str


def execute_qualification_batch(
    plans: dict[str, QualificationPlan],
    pdf_paths: dict[str, Path],
    *,
    execute: bool = False,
    cache: VerifiedRepairCache | None = None,
    bedrock_factory: Callable[[], BedrockClient] | None = None,
    ledger: UsageLedger | None = None,
    budget_state_path: Path | None = None,
    batch_budget: Usage | None = None,
    doc_budget: Usage | None = None,
    region: str = settings.AWS_REGION,
    workspace_id: str = "qualification",
    original_texts: dict[str, str] | None = None,
    source_tables: dict[str, str] | None = None,
) -> QualificationBatchResult:
    """Validate and optionally execute pinned qualification plans with mandatory live budgets."""
    if execute:
        _validate_live_budgets(batch_budget, doc_budget)

    active_cache = cache if cache is not None else VerifiedRepairCache()
    state_path = budget_state_path or (settings.PHASE1_REPAIR_BUDGET_STATE if execute and ledger is None else None)
    if state_path is not None and ledger is not None:
        raise ValueError("Supply either a repair ledger or a budget state path")
    if execute and state_path is None and not isinstance(ledger, PersistentUsageLedger):
        raise ValueError("Live qualification requires a persistent budget state path")
    active_ledger = ledger if ledger is not None else (
        PersistentUsageLedger(state_path) if state_path is not None else UsageLedger()
    )
    if batch_budget is not None:
        active_ledger.configure_global(batch_budget)

    client = bedrock_factory() if (execute and bedrock_factory is not None) else (BedrockClient() if execute else None)
    doc_results: dict[str, QualificationDocumentResult] = {}
    total_attempts = 0
    total_retries = 0
    total_requests = 0

    for pdf_name, plan in plans.items():
        pdf_path = pdf_paths[pdf_name]
        if doc_budget is not None:
            active_ledger.configure(Scope(workspace_id, pdf_name), doc_budget)

        adapter = (
            _LedgerAdapter(
                client,
                region=region,
                workspace_id=workspace_id,
                job_id=pdf_name,
                ledger=active_ledger if doc_budget is not None else None,
                dispatch_limit=max(1, len(plan.requests) * 3),
                deadline=time.perf_counter() + 300.0,
            )
            if execute and client is not None
            else None
        )
        rate = lookup_rate(plan.model, region)
        items: list[QualificationItemResult] = []

        for req in plan.requests:
            total_requests += 1
            rendered_list: list[tuple[QualificationCrop, bytes]] = [
                (crop, _validate_and_render_crop(pdf_path, plan, crop)) for crop in req.regions
            ]

            pending_crops: list[tuple[QualificationCrop, bytes]] = []
            for crop, img_bytes in rendered_list:
                cached_entry = active_cache.get(crop.cache_key)
                if cached_entry is not None:
                    est = estimate_image_tokens(crop.crop_width, crop.crop_height)
                    res = reserve_image_tokens(crop.crop_width, crop.crop_height)
                    items.append(QualificationItemResult(
                        target_ids=crop.target_ids, kind=crop.region.kind.value, page=crop.region.page,
                        cache_key=crop.cache_key, crop_sha256=crop.crop_sha256, status="cached",
                        replacement=cached_entry.replacement, reserved_input_tokens=res,
                        reserved_output_tokens=req.max_output_tokens, estimated_input_tokens=est,
                    ))
                else:
                    pending_crops.append((crop, img_bytes))

            if not pending_crops:
                continue

            batched = len(pending_crops) > 1
            primary_kind = pending_crops[0][0].region.kind
            tool_name, value_key, tool_cfg = _tool_config(primary_kind, batched=batched)
            _, _, system_prompt = _SCHEMAS[primary_kind]
            user_prompt = (
                "targets:" + ",".join(c.region.target_id for c, _ in pending_crops)
                if batched else f"target:{pending_crops[0][0].region.target_id}"
            )
            schema_chars = len(json.dumps(tool_cfg))
            est_in = (
                sum(estimate_image_tokens(c.crop_width, c.crop_height) for c, _ in pending_crops)
                + (len(user_prompt) + len(system_prompt) + schema_chars) // 4 + 32
            )
            res_in = (
                sum(reserve_image_tokens(c.crop_width, c.crop_height) for c, _ in pending_crops)
                + len(user_prompt) + len(system_prompt) + schema_chars + 128
            )
            all_target_ids = tuple(tid for c, _ in pending_crops for tid in c.target_ids)

            if not execute or adapter is None:
                for idx, (crop, _) in enumerate(pending_crops):
                    items.append(QualificationItemResult(
                        target_ids=crop.target_ids, kind=crop.region.kind.value, page=crop.region.page,
                        cache_key=crop.cache_key, crop_sha256=crop.crop_sha256, status="planned",
                        reserved_input_tokens=res_in if idx == 0 else 0,
                        reserved_output_tokens=req.max_output_tokens if idx == 0 else 0,
                        estimated_input_tokens=est_in if idx == 0 else 0,
                    ))
                continue

            before_calls = len(adapter.calls)
            t0 = time.perf_counter()
            try:
                bedrock_images = [BedrockImage.from_bytes(b) for _, b in pending_crops]
                reply = adapter.invoke(
                    model=BedrockModelName(plan.model),
                    repair_kind=primary_kind.value,
                    prompt=user_prompt,
                    system=system_prompt,
                    max_output_tokens=req.max_output_tokens,
                    images=bedrock_images,
                    tool_config=tool_cfg,
                    target_ids=all_target_ids,
                )
                call_slice = adapter.calls[before_calls:]
                attempts, retries, uncertain, in_tok, out_tok, cost_str, conf_str, max_cost_str = _call_accounting(
                    call_slice, res_in, req.max_output_tokens, rate,
                )
                total_attempts += attempts
                total_retries += retries
                latency_ms = (time.perf_counter() - t0) * 1000

                data, reason = parse_repair_json(reply.text, tool_use=reply.tool_use, expected_tool_name=tool_name)
                if data is None:
                    for idx, (crop, _) in enumerate(pending_crops):
                        items.append(QualificationItemResult(
                            target_ids=crop.target_ids, kind=crop.region.kind.value, page=crop.region.page,
                            cache_key=crop.cache_key, crop_sha256=crop.crop_sha256, status="rejected",
                            reason=reason or "malformed_response",
                            attempts=attempts if idx == 0 else 0, retries=retries if idx == 0 else 0,
                            uncertain_calls=uncertain if idx == 0 else 0, latency_ms=latency_ms if idx == 0 else 0.0,
                            reserved_input_tokens=res_in if idx == 0 else 0,
                            reserved_output_tokens=req.max_output_tokens if idx == 0 else 0,
                            estimated_input_tokens=est_in if idx == 0 else 0,
                            actual_input_tokens=in_tok if idx == 0 else None,
                            actual_output_tokens=out_tok if idx == 0 else None,
                            cost_usd=cost_str if idx == 0 else None,
                            confirmed_cost_usd=conf_str if idx == 0 else "0",
                            max_possible_cost_usd=max_cost_str if idx == 0 else None,
                        ))
                    continue

                patch_map: dict[str, dict[str, Any]] = {}
                if batched:
                    raw_patches = data.get("patches")
                    if isinstance(raw_patches, list):
                        for entry in raw_patches:
                            if isinstance(entry, dict) and entry.get("target_id"):
                                patch_map[str(entry["target_id"])] = entry
                else:
                    patch_map[pending_crops[0][0].region.target_id] = data

                for idx, (crop, _) in enumerate(pending_crops):
                    entry = patch_map.get(crop.region.target_id)
                    common = {
                        "target_ids": crop.target_ids, "kind": crop.region.kind.value, "page": crop.region.page,
                        "cache_key": crop.cache_key, "crop_sha256": crop.crop_sha256,
                        "attempts": attempts if idx == 0 else 0, "retries": retries if idx == 0 else 0,
                        "uncertain_calls": uncertain if idx == 0 else 0, "latency_ms": latency_ms if idx == 0 else 0.0,
                        "reserved_input_tokens": res_in if idx == 0 else 0,
                        "reserved_output_tokens": req.max_output_tokens if idx == 0 else 0,
                        "estimated_input_tokens": est_in if idx == 0 else 0,
                        "actual_input_tokens": in_tok if idx == 0 else None,
                        "actual_output_tokens": out_tok if idx == 0 else None,
                        "cost_usd": cost_str if idx == 0 else None,
                        "confirmed_cost_usd": conf_str if idx == 0 else "0",
                        "max_possible_cost_usd": max_cost_str if idx == 0 else None,
                    }
                    if entry is None:
                        items.append(QualificationItemResult(status="rejected", reason="target_patch_omitted", **common))
                        continue
                    if entry.get("status") == "unreadable":
                        items.append(QualificationItemResult(status="rejected", reason="model_reported_unreadable", **common))
                        continue
                    replacement = str(entry.get(value_key, ""))
                    ok, verify_reason = _verify_crop_result(
                        pdf_path, crop, replacement, plan.source_version, workspace_id,
                        original_text=(original_texts or {}).get(crop.region.target_id, ""),
                        source_table_markdown=(source_tables or {}).get(crop.region.target_id),
                    )
                    if not ok:
                        adapter.mark_last_rejected(plan.model, primary_kind.value, crop.region.target_id)
                        items.append(QualificationItemResult(status="rejected", replacement=replacement, reason=verify_reason, **common))
                        continue
                    active_cache.put_accepted(VerifiedCacheEntry(
                        cache_key=crop.cache_key, kind=crop.region.kind.value, replacement=replacement,
                        source_version=plan.source_version, crop_sha256=crop.crop_sha256,
                        model=plan.model, prompt_version=plan.prompt_version,
                    ))
                    items.append(QualificationItemResult(status="accepted", replacement=replacement, **common))
            except (BedrockError, BudgetExceeded, ValueError) as exc:
                call_slice = adapter.calls[before_calls:]
                attempts, retries, uncertain, in_tok, out_tok, cost_str, conf_str, max_cost_str = _call_accounting(
                    call_slice, res_in, req.max_output_tokens, rate,
                )
                total_attempts += attempts
                total_retries += retries
                latency_ms = (time.perf_counter() - t0) * 1000
                reason_str = _request_failure(exc, "dispatch_failed")
                for idx, (crop, _) in enumerate(pending_crops):
                    items.append(QualificationItemResult(
                        target_ids=crop.target_ids, kind=crop.region.kind.value, page=crop.region.page,
                        cache_key=crop.cache_key, crop_sha256=crop.crop_sha256, status="failed",
                        reason=reason_str, attempts=attempts if idx == 0 else 0, retries=retries if idx == 0 else 0,
                        uncertain_calls=uncertain if idx == 0 else 0, latency_ms=latency_ms if idx == 0 else 0.0,
                        reserved_input_tokens=res_in if idx == 0 else 0,
                        reserved_output_tokens=req.max_output_tokens if idx == 0 else 0,
                        estimated_input_tokens=est_in if idx == 0 else 0,
                        actual_input_tokens=in_tok if idx == 0 else None,
                        actual_output_tokens=out_tok if idx == 0 else None,
                        cost_usd=cost_str if idx == 0 else None,
                        confirmed_cost_usd=conf_str if idx == 0 else "0",
                        max_possible_cost_usd=max_cost_str if idx == 0 else None,
                    ))

        acc = sum(len(i.target_ids) for i in items if i.status in ("accepted", "cached"))
        tot = sum(len(i.target_ids) for i in items)
        doc_unc = sum(i.uncertain_calls for i in items)
        doc_att = sum(i.attempts for i in items)
        doc_in = sum(i.actual_input_tokens for i in items if i.actual_input_tokens is not None) if doc_att > 0 and doc_unc == 0 else None
        doc_out = sum(i.actual_output_tokens for i in items if i.actual_output_tokens is not None) if doc_att > 0 and doc_unc == 0 else None
        doc_conf = sum((Decimal(i.confirmed_cost_usd) for i in items), Decimal(0))
        doc_max = sum((Decimal(i.max_possible_cost_usd) for i in items if i.max_possible_cost_usd is not None), Decimal(0)) if any(i.max_possible_cost_usd is not None for i in items) else None
        doc_results[pdf_name] = QualificationDocumentResult(
            pdf_name=pdf_name,
            source_version=plan.source_version,
            items=tuple(items),
            accepted_count=sum(1 for i in items if i.status == "accepted"),
            rejected_count=sum(1 for i in items if i.status == "rejected"),
            cache_hits=sum(1 for i in items if i.status == "cached"),
            failed_count=sum(1 for i in items if i.status == "failed"),
            uncertain_calls=doc_unc,
            total_latency_ms=sum(i.latency_ms for i in items),
            reserved_input_tokens=sum(i.reserved_input_tokens for i in items),
            estimated_input_tokens=sum(i.estimated_input_tokens for i in items),
            actual_input_tokens=doc_in,
            actual_output_tokens=doc_out,
            cost_usd=str(doc_conf) if doc_att > 0 and doc_unc == 0 else None,
            confirmed_cost_usd=str(doc_conf),
            max_possible_cost_usd=str(doc_max) if doc_max is not None else None,
            coverage_ratio=(acc / tot) if tot else 0.0,
        )

    batch_unc = sum(d.uncertain_calls for d in doc_results.values())
    batch_in = sum(d.actual_input_tokens for d in doc_results.values() if d.actual_input_tokens is not None) if total_attempts > 0 and batch_unc == 0 else None
    batch_out = sum(d.actual_output_tokens for d in doc_results.values() if d.actual_output_tokens is not None) if total_attempts > 0 and batch_unc == 0 else None
    batch_conf = sum((Decimal(d.confirmed_cost_usd) for d in doc_results.values()), Decimal(0))
    batch_max = sum((Decimal(d.max_possible_cost_usd) for d in doc_results.values() if d.max_possible_cost_usd is not None), Decimal(0)) if any(d.max_possible_cost_usd is not None for d in doc_results.values()) else None
    return QualificationBatchResult(
        executed=execute,
        documents=doc_results,
        total_requests=total_requests,
        total_attempts=total_attempts,
        total_retries=total_retries,
        uncertain_calls=batch_unc,
        total_latency_ms=sum(d.total_latency_ms for d in doc_results.values()),
        reserved_input_tokens=sum(d.reserved_input_tokens for d in doc_results.values()),
        estimated_input_tokens=sum(d.estimated_input_tokens for d in doc_results.values()),
        actual_input_tokens=batch_in,
        actual_output_tokens=batch_out,
        total_cost_usd=str(batch_conf) if total_attempts > 0 and batch_unc == 0 else None,
        confirmed_cost_usd=str(batch_conf),
        max_possible_cost_usd=str(batch_max) if batch_max is not None else None,
        accepted_count=sum(len(i.target_ids) for d in doc_results.values() for i in d.items if i.status in ("accepted", "cached")),
        total_targets=sum(len(i.target_ids) for d in doc_results.values() for i in d.items),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or execute the pinned PDF qualification batch.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Execute live Bedrock calls (requires explicit budgets).")
    parser.add_argument("--budget-state", type=Path, help="Durable cumulative repair budget journal")
    parser.add_argument("--max-batch-calls", type=int, default=14)
    parser.add_argument("--max-batch-input", type=int, default=30_000)
    parser.add_argument("--max-batch-output", type=int, default=4_352)
    parser.add_argument("--max-batch-cost-usd", type=Decimal, default=Decimal("0.01"))
    parser.add_argument("--max-doc-calls", type=int, default=4)
    parser.add_argument("--max-doc-input", type=int, default=10_000)
    parser.add_argument("--max-doc-output", type=int, default=1_024)
    parser.add_argument("--max-doc-cost-usd", type=Decimal, default=Decimal("0.005"))
    parser.add_argument("--cache-file", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    plans = load_qualification_manifest(args.manifest)
    pdfs = {name: next(args.data_dir.rglob(f"{name}.pdf")) for name in plans}
    cache = VerifiedRepairCache.load(args.cache_file) if args.cache_file else VerifiedRepairCache()
    batch_budget = Usage(calls=args.max_batch_calls, input_tokens=args.max_batch_input, output_tokens=args.max_batch_output, cost_usd=args.max_batch_cost_usd)
    doc_budget = Usage(calls=args.max_doc_calls, input_tokens=args.max_doc_input, output_tokens=args.max_doc_output, cost_usd=args.max_doc_cost_usd)

    result = execute_qualification_batch(
        plans, pdfs, execute=args.execute, cache=cache, batch_budget=batch_budget, doc_budget=doc_budget,
        budget_state_path=(args.budget_state or settings.PHASE1_REPAIR_BUDGET_STATE
                           or args.manifest.with_suffix(".repair-usage.json")) if args.execute else None,
    )
    if args.cache_file and args.execute:
        cache.save(args.cache_file)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    print(json.dumps({
        "executed": result.executed,
        "total_requests": result.total_requests,
        "total_attempts": result.total_attempts,
        "total_retries": result.total_retries,
        "uncertain_calls": result.uncertain_calls,
        "estimated_input_tokens": result.estimated_input_tokens,
        "reserved_input_tokens": result.reserved_input_tokens,
        "actual_input_tokens": result.actual_input_tokens,
        "actual_output_tokens": result.actual_output_tokens,
        "confirmed_cost_usd": result.confirmed_cost_usd,
        "max_possible_cost_usd": result.max_possible_cost_usd,
        "accepted_count": result.accepted_count,
        "total_targets": result.total_targets,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
