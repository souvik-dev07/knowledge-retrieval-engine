"""Targets and edits accumulated for a single PDF repair."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from phase1.repair.contracts import (
    FigureDescriptionRecord,
    RegionAttestation,
    RepairIssue,
    SourceFigureTarget,
    _DamagedRegion,
    _Heading,
    _ImageAsset,
)
from phase1.repair.structure.fragments import FragmentFigure
from phase1.repair.structure.layout import (
    SourceTable,
)
from phase1.repair.structure.region_segmenter import LayoutRegion


@dataclass(slots=True)
class RepairPlan:
    headings: list[_Heading] = field(default_factory=list)
    damaged_regions: list[_DamagedRegion] = field(default_factory=list)
    source_headings: dict[str, _Heading] = field(default_factory=dict)
    consumed_lines: set[int] = field(default_factory=set)
    formula_source: dict[str, tuple[tuple[str, str, str], ...]] = field(default_factory=dict)
    source_displays: dict[str, dict[str, Any]] = field(default_factory=dict)
    local_table_candidates: dict[str, SourceTable] = field(default_factory=dict)
    positioned_tables: dict[str, tuple[int, list[int]]] = field(default_factory=dict)
    unresolved_table_fragments: dict[int, str] = field(default_factory=dict)
    fragment_figures: dict[str, FragmentFigure] = field(default_factory=dict)
    attestations: dict[str, RegionAttestation] = field(default_factory=dict)
    verified_regions: set[str] = field(default_factory=set)
    verified_blank_pages: set[int] = field(default_factory=set)
    page_dispositions: dict[int, str] = field(default_factory=dict)
    layout_regions: dict[int, tuple[LayoutRegion, ...]] = field(default_factory=dict)


@dataclass(slots=True)
class FigureTargets:
    figure_references_seen: Counter[str] = field(default_factory=Counter)
    image_skips: dict[str, str] = field(default_factory=dict)
    image_eligible: set[str] = field(default_factory=set)
    images: dict[_ImageAsset, list[RepairIssue]] = field(default_factory=lambda: defaultdict(list))
    source_figures: dict[str, SourceFigureTarget] = field(default_factory=dict)
    axis_checks: dict[str, SourceFigureTarget] = field(default_factory=dict)
    source_figure_assets: dict[str, _ImageAsset] = field(default_factory=dict)
    table_image_lines: set[int] = field(default_factory=set)


@dataclass(slots=True)
class RepairChanges:
    edits: dict[int, str] = field(default_factory=dict)
    range_edits: list[tuple[int, int, str]] = field(default_factory=list)
    local_tables: dict[str, SourceTable] = field(default_factory=dict)
    figure_descriptions: dict[str, FigureDescriptionRecord] = field(default_factory=dict)
    issues: list[RepairIssue] = field(default_factory=list)
    verified_unchanged_headings: set[str] = field(default_factory=set)
