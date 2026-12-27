"""Verify proposed headings and structural patches before accepting edits."""

from collections.abc import Callable

from aws.bedrock import (
    BedrockModelName,
)
from phase1.audit.pages import (
    detect_short_line_runs,
)
from phase1.repair.contracts import (
    HeadingProposal,
    RepairIssue,
    RepairPatch,
    _DamagedRegion,
    _Heading,
)
from phase1.repair.dispatch import _LedgerAdapter
from phase1.repair.plan import RepairChanges, RepairPlan
from phase1.repair.source import RepairSource
from phase1.repair.structure.formulas import (
    display_equations,
    extracted_equations,
)
from phase1.repair.verification import verify_source_patch
from phase1.repair.vision.description import (
    DESCRIPTION_LABEL,
    _escape_description,
)
from phase1.repair.vision.eligibility import (
    unreadable,
)


def review_structure(
    source: RepairSource, plan: RepairPlan, headings: list[_Heading],
    changes: RepairChanges, adapter: _LedgerAdapter, renderable_regions: list[_DamagedRegion],
    proposals: dict[str, HeadingProposal | None], resolved_region_patches: dict[str, RepairPatch | None],
    workspace_id: str, active_version: str, verify_patch: Callable[[RepairPatch, str], bool] | None,
    published_regions: dict[str, str], *, fragment_page_hashes: dict[int, str],
) -> None:
    for heading in headings:
        replacement = heading.repair_with(proposals.get(str(heading.line)))
        if replacement is None:
            if str(heading.line) in proposals:
                adapter.mark_last_rejected(BedrockModelName.NOVA_MICRO.value, "heading", heading.target_id)
            reason = adapter.target_reasons.get(heading.target_id, "patch_rejected")
            changes.issues.append(RepairIssue("heading", heading.line, heading.page, target_id=heading.target_id, reason=reason))
        elif replacement != heading.markdown:
            changes.edits[heading.line - 1] = replacement
        else:
            changes.verified_unchanged_headings.add(heading.target_id)

    for reg in renderable_regions:
        patch = resolved_region_patches.get(reg.target_id)
        if patch is None:
            changes.issues.append(RepairIssue(
                reg.kind,
                line=reg.start_line + 1 if reg.start_line < len(source.lines) else None,
                page=reg.page,
                target_id=reg.target_id,
                reason=adapter.target_reasons.get(reg.target_id, "repair_unavailable"),
            ))
            continue
        if reg.target_id in plan.verified_regions:
            reference = plan.attestations[reg.target_id].transcription
            ok = (patch.target_id == reg.target_id and patch.workspace_id == workspace_id
                  and patch.source_version == active_version
                  and " ".join(patch.replacement.split()) == " ".join(reference.split())
                  and (verify_patch is None or verify_patch(patch, reg.suspect_text)))
            if reg.kind == "formula":
                text = patch.replacement.strip()
                ok = ok and text.startswith("$$") and text.endswith("$$") and text.count("$$") == 2
            reject_reason = None if ok else "independent_transcription_mismatch"
        else:
            ok, reject_reason = verify_source_patch(
                patch,
                reg.suspect_text,
                expected_target_id=reg.target_id,
                expected_workspace_id=workspace_id,
                expected_source_version=active_version,
                independent_source_text=source.independent_page_texts.get(reg.page or 0, ""),
                source_table_markdown=grid.markdown() if (grid := plan.local_table_candidates.get(reg.target_id)) else None,
                custom_verifier=verify_patch,
                is_figure_fragment=reg.target_id in plan.fragment_figures,
            )
        if patch.kind != reg.kind:
            ok, reject_reason = False, "patch_kind_mismatch"
        if ok and reg.target_id in plan.formula_source and (
            plan.formula_source[reg.target_id] != extracted_equations(reg.suspect_text)
        ):
            ok, reject_reason = False, "formula_source_layout_mismatch"
        is_fragment = reg.target_id.startswith("fragment-")
        figure = plan.fragment_figures.get(reg.target_id)
        if ok and is_fragment and detect_short_line_runs(
            list(enumerate(patch.replacement.splitlines())), {},
        ):
            ok, reject_reason = False, "fragmented_replacement"
        if ok and is_fragment and unreadable(patch.replacement):
            ok, reject_reason = False, "model_reported_unreadable"
        if ok and figure and " ".join(patch.replacement.split()) == " ".join(figure.caption.split()):
            ok, reject_reason = False, "figure_caption_echo"
        if ok:
            spans = (*figure.covered_ranges, (figure.caption_line, figure.caption_line + 1)) if figure else (
                (reg.start_line, reg.end_line),
            )
            # A single-line caption edit can receive a description in place.
            caption_span = (figure.caption_line, figure.caption_line + 1) if figure else None
            if any(
                any(
                    start < right and left < end and not (start, end) == (left, right) == caption_span
                    for left, right, _ in changes.range_edits
                )
                or ((start, end) != caption_span and any(start <= line < end for line in changes.edits))
                for start, end in spans if start < end
            ):
                ok, reject_reason = False, "edit_conflict"
        if not ok:
            adapter.mark_last_rejected(BedrockModelName.NOVA_LITE.value, reg.kind, reg.target_id)
            changes.issues.append(RepairIssue(
                reg.kind,
                line=reg.start_line + 1 if reg.start_line < len(source.lines) else None,
                page=reg.page,
                target_id=reg.target_id,
                reason=reject_reason or "patch_rejected",
            ))
        else:
            replacement = patch.replacement
            if figure:
                assert reg.page is not None
                description = _escape_description(" ".join(replacement.split()))
                replacement = f"{DESCRIPTION_LABEL} {description}"
                changes.figure_descriptions[reg.target_id] = {
                    "figure_id": reg.target_id, "page": reg.page, "caption": figure.caption,
                    "description": description, "source_version": active_version,
                    "generation_origin": "source_page", "image_sha256": fragment_page_hashes[reg.page],
                }
                for start, end in figure.covered_ranges:
                    changes.range_edits.append((start, end, ""))
                row = figure.caption_line
                caption_edit = next((i for i, (start, end, _) in enumerate(changes.range_edits)
                                     if start == row and end == row + 1), None)
                if caption_edit is None:
                    caption = changes.edits.get(row, source.lines[row].rstrip("\r\n"))
                    changes.edits[row] = f"{replacement}\n\n{caption}"
                else:
                    caption = changes.range_edits[caption_edit][2]
                    changes.range_edits[caption_edit] = (row, row + 1, f"{replacement}\n\n{caption}")
                published_regions[reg.target_id] = replacement
                continue
            if reg.kind == "table":
                grid = plan.local_table_candidates.get(reg.target_id)
                if grid is not None:
                    changes.local_tables[reg.target_id] = grid
                    replacement = grid.markdown() + "\n"
                elif reg.target_id in plan.verified_regions:
                    replacement = replacement.strip() + "\n"
                else:
                    raise AssertionError(f"Table repair {reg.target_id} accepted without source grid or attestation")
            if reg.target_id in plan.formula_source:
                replacement = display_equations(plan.formula_source[reg.target_id])
            if reg.kind == "ocr":
                replacement = _escape_description(" ".join(replacement.split()))
                if replacement.startswith(("#", "!", ">", "-", "+")):
                    replacement = "\\" + replacement
            if is_fragment or reg.kind == "formula" and reg.start_line < reg.end_line:
                original = source.lines[reg.end_line - 1]
                ending = original[len(original.rstrip("\r\n")):]
                replacement = (ending or "\n").join(replacement.strip().splitlines()) + ending
            changes.range_edits.append((reg.start_line, reg.end_line, replacement))
            published_regions[reg.target_id] = replacement.rstrip("\r\n")
