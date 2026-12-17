"""Experimental feature-flagged Knowledge Map assisted LLM planning arm (disabled by default)."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from aws.payroll import BudgetExceeded, Model, Pricing, Scope, Usage, UsageLedger
from phase2.knowledge_map import KnowledgeMapStore
from phase2.pipeline.contracts import CommitPointer
from pydantic import BaseModel, ConfigDict, Field
from src.db.workspace_boundary_repo import WorkspaceBoundaryRepositoryBase

from .contracts import RetrievalRoute

AllowedOp = Literal["bm25", "dense", "hybrid_rrf", "structured"]
AllowedStructuredOp = Literal["select", "count", "sum", "avg", "min", "max", "group_by", "arithmetic"]


class KMapSourceProjection(BaseModel, frozen=True):
    """Bounded authorized projection of a single committed source's Knowledge Map."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    filename: str
    kind: str
    source_version: str
    published_version: str
    section_titles: tuple[str, ...] = ()
    sheet_names: tuple[str, ...] = ()
    column_names: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()


class KMapProjection(BaseModel, frozen=True):
    """Authorized workspace Knowledge Map projection supplied to the optional planner."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: str
    sources: tuple[KMapSourceProjection, ...] = ()
    allowed_routes: tuple[RetrievalRoute, ...] = ("bm25", "dense", "hybrid_rrf")
    allowed_structured_ops: tuple[AllowedStructuredOp, ...] = (
        "select",
        "count",
        "sum",
        "avg",
        "min",
        "max",
        "group_by",
        "arithmetic",
    )


class KMapLLMPredicate(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    column: str
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains", "is_null", "is_not_null"]
    value: str | int | float | bool | None = None


class KMapLLMRequirement(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_ids: tuple[str, ...] = ()
    route: AllowedOp = "hybrid_rrf"
    structured_op: AllowedStructuredOp | None = None
    columns: tuple[str, ...] = ()
    predicates: tuple[KMapLLMPredicate, ...] = ()
    depends_on: tuple[str, ...] = ()


class KMapLLMPlan(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    requirements: tuple[KMapLLMRequirement, ...] = Field(min_length=1, max_length=8)


@dataclass(frozen=True)
class KMapPlannerConfig:
    """Disabled by default until an independent live qualification establishes value."""

    enabled: bool = False
    max_attempts: int = 1
    max_section_titles: int = 12
    max_columns: int = 24


@dataclass(frozen=True)
class KMapPlanAttempt:
    plan: KMapLLMPlan | None
    status: Literal["disabled", "ok", "rejected", "budget_exceeded", "deadline_exceeded", "unavailable"]
    confirmed_usage: Usage = Usage()
    uncertain_usage: Usage = Usage()
    reason: str | None = None


def build_kmap_projection(
    workspace_id: str,
    pointers: Sequence[CommitPointer],
    knowledge: KnowledgeMapStore,
    boundary: WorkspaceBoundaryRepositoryBase,
    *,
    hard_document_ids: Sequence[str] = (),
    config: KMapPlannerConfig | None = None,
) -> KMapProjection:
    """Project only authorized, non-tombstoned, committed Knowledge Map metadata."""
    cfg = config or KMapPlannerConfig()
    hard_set = set(hard_document_ids)
    projected: list[KMapSourceProjection] = []
    for ptr in pointers:
        if not ptr.bm25_generation or not ptr.knowledge_map_digest:
            continue
        if hard_set and ptr.document_id not in hard_set:
            continue
        if boundary.has_tombstone(workspace_id, "source", ptr.document_id):
            continue
        doc = knowledge.get_snapshot_document(
            workspace_id,
            ptr.document_id,
            ptr.source_version,
            ptr.published_version,
            digest=ptr.knowledge_map_digest,
        )
        if doc is None:
            continue
        caps: list[str] = ["bm25"]
        if ptr.dense_generation:
            caps.append("dense")
        if ptr.kind == "dataset":
            caps.append("structured_dataset")
        elif any(ev.type == "table" for ev in doc.evidence):
            caps.append("pdf_table")
        cols = tuple(
            dict.fromkeys(c.name for s in doc.sheets for c in s.columns if c.name)
        )[: cfg.max_columns]
        projected.append(
            KMapSourceProjection(
                document_id=ptr.document_id,
                filename=doc.filename,
                kind=ptr.kind,
                source_version=ptr.source_version,
                published_version=ptr.published_version,
                section_titles=tuple(s.title for s in doc.sections if s.title)[: cfg.max_section_titles],
                sheet_names=tuple(s.name for s in doc.sheets if s.name),
                column_names=cols,
                capabilities=tuple(caps),
            )
        )
    return KMapProjection(workspace_id=workspace_id, sources=tuple(projected))


def validate_kmap_llm_plan(plan: KMapLLMPlan, projection: KMapProjection) -> KMapLLMPlan:
    """Strictly validate every source, capability, column, and dependency in an LLM plan."""
    by_id = {s.document_id: s for s in projection.sources}
    req_ids = {r.id for r in plan.requirements}
    if len(req_ids) != len(plan.requirements):
        raise ValueError("duplicate_requirement_id")

    seen: dict[str, int] = {}
    deps = {r.id: r.depends_on for r in plan.requirements}

    def _visit(node: str) -> None:
        state = seen.get(node, 0)
        if state == 1:
            raise ValueError("cyclic_requirement_dependency")
        if state == 2:
            return
        seen[node] = 1
        for dep in deps[node]:
            if dep not in req_ids:
                raise ValueError("unknown_requirement_dependency")
            _visit(dep)
        seen[node] = 2

    for req in plan.requirements:
        _visit(req.id)
        if req.route == "structured" and req.structured_op is None:
            raise ValueError("missing_structured_op")
        if req.route != "structured" and req.structured_op is not None:
            raise ValueError("unexpected_structured_op")
        for sid in req.source_ids:
            src = by_id.get(sid)
            if src is None:
                raise ValueError(f"unauthorized_or_unknown_source:{sid}")
            if req.route == "structured" and not (
                "structured_dataset" in src.capabilities or "pdf_table" in src.capabilities
            ):
                raise ValueError(f"source_lacks_structured_capability:{sid}")
        allowed_cols = {
            c.casefold()
            for sid in req.source_ids
            if (s := by_id.get(sid)) is not None
            for c in s.column_names
        }
        if req.source_ids and (req.columns or req.predicates):
            for col in req.columns:
                if col.casefold() not in allowed_cols:
                    raise ValueError(f"unknown_column:{col}")
            for pred in req.predicates:
                if pred.column.casefold() not in allowed_cols:
                    raise ValueError(f"unknown_predicate_column:{pred.column}")
    return plan


def plan_with_kmap_llm(
    query: str,
    projection: KMapProjection,
    *,
    config: KMapPlannerConfig | None = None,
    model: Model | None = None,
    ledger: UsageLedger | None = None,
    scope: Scope | None = None,
    pricing: Pricing | None = None,
    deadline: float | None = None,
) -> KMapPlanAttempt:
    """Run at most one bounded KMap-assisted planning call when explicitly enabled."""
    cfg = config or KMapPlannerConfig()
    if not cfg.enabled or model is None:
        return KMapPlanAttempt(plan=None, status="disabled", reason="feature_flag_disabled")
    if deadline is not None and time.monotonic() >= deadline:
        return KMapPlanAttempt(plan=None, status="deadline_exceeded", reason="deadline_exhausted")

    prompt = json.dumps(
        {"query": query, "knowledge_map": projection.model_dump(mode="json")},
        sort_keys=True,
    )
    try:
        if ledger is not None and scope is not None:
            reply = ledger.invoke(
                scope,
                model,
                prompt,
                max_output_tokens=256,
            )
            actual = model.pricing.usage(reply.input_tokens, reply.output_tokens)
        else:
            reply = model.generate(prompt, max_output_tokens=256)
            actual = (
                model.pricing.usage(reply.input_tokens, reply.output_tokens)
                if hasattr(model, "pricing") and hasattr(reply, "input_tokens")
                else Usage(calls=1)
            )
        if pricing is not None and actual.cost_usd == 0:
            actual = pricing.cost_of(actual)
        raw = json.loads(reply.text)
        parsed = KMapLLMPlan.model_validate(raw)
        validated = validate_kmap_llm_plan(parsed, projection)
        return KMapPlanAttempt(plan=validated, status="ok", confirmed_usage=actual)
    except BudgetExceeded:
        return KMapPlanAttempt(plan=None, status="budget_exceeded", reason="budget_exceeded")
    except Exception as exc:
        return KMapPlanAttempt(
            plan=None,
            status="rejected",
            reason=str(exc),
        )
