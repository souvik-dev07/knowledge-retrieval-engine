"""Bind completed figure descriptions to the source line or canonical figure."""


from concurrent.futures import Future
from hashlib import sha256

from phase1.repair.contracts import (
    RepairIssue,
    _ImageAsset,
)
from phase1.repair.dispatch import _LedgerAdapter
from phase1.repair.plan import FigureTargets, RepairChanges
from phase1.repair.reconcile import ResolvedTargets
from phase1.repair.source import RepairSource
from phase1.repair.vision.description import DESCRIPTION_LABEL, GeneratedDescription


def apply_descriptions(
    source: RepairSource, figures_to_repair: FigureTargets, changes: RepairChanges, resolved: ResolvedTargets,
    adapter: _LedgerAdapter, image_jobs: dict[_ImageAsset, Future[GeneratedDescription | None]],
    source_fig_jobs: dict[str, Future[GeneratedDescription | None]], active_version: str, repair_paths: dict[str, str], *, attestations=None,
) -> None:
    for asset, future in image_jobs.items():
        generated = future.result()
        for issue in figures_to_repair.images[asset]:
            if generated is None:
                changes.issues.append(RepairIssue("image", issue.line, issue.page, target_id=issue.target_id, reason=adapter.target_reasons.get(issue.target_id or "", "vision_failed")))
            elif issue.line is not None:
                if issue.target_id:
                    changes.figure_descriptions[issue.target_id] = {
                        "figure_id": issue.target_id,
                        "page": issue.page,
                        "description": generated.text,
                        "source_version": active_version,
                        "generation_origin": "source_asset",
                        "source_asset": asset.uri,
                        "image_sha256": generated.image_sha256,
                    }
                if issue.line in figures_to_repair.table_image_lines:
                    continue
                row = issue.line - 1
                source_line = source.lines[row].rstrip("\r\n")
                changes.edits[row] = f"{source_line}\n\n{DESCRIPTION_LABEL} {generated.text}"
                if issue.line < len(source.lines) and source.lines[issue.line].strip():
                    changes.edits[row] += "\n"

    for fig_id, future in source_fig_jobs.items():
        generated = future.result()
        figure = figures_to_repair.source_figures[fig_id]
        for issue in figure.issues:
            if generated is None:
                changes.issues.append(RepairIssue("image", issue.line, figure.page, target_id=fig_id, reason=adapter.target_reasons.get(issue.target_id or "", "vision_failed")))
            else:
                changes.figure_descriptions[fig_id] = {
                    "figure_id": fig_id,
                    "page": figure.page,
                    "description": generated.text,
                    "source_version": active_version,
                    "image_sha256": generated.image_sha256,
                }
                record = changes.figure_descriptions[fig_id]
                if repair_paths.get(fig_id) == "localized_crop":
                    assert figure.bbox is not None
                    record.update(generation_origin="source_crop", crop_sha256=generated.image_sha256,
                                  crop_bbox=list(figure.bbox))
                elif repair_paths.get(fig_id) == "full_page":
                    record["generation_origin"] = "source_page"
                elif fig_id in figures_to_repair.source_figure_assets:
                    record.update(generation_origin="source_asset",
                                  source_asset=figures_to_repair.source_figure_assets[fig_id].uri)
                if (attestation := (attestations or {}).get(fig_id)) is not None:
                    if (record.get("generation_origin") == "source_crop"
                            and attestation.pdf_sha256 == source.source_sha256
                            and attestation.page == figure.page
                            and list(attestation.bbox) == record.get("crop_bbox")
                            and attestation.crop_sha256 == generated.image_sha256
                            and attestation.transcription == generated.text):
                        record["verification"] = {
                            "kind": "source_transcription", "pdf_sha256": attestation.pdf_sha256,
                            "crop_sha256": generated.image_sha256, "page": figure.page,
                            "bbox": record["crop_bbox"], "figure_id": fig_id,
                            "description_sha256": sha256(generated.text.encode()).hexdigest(),
                        }
                if issue.line is None:
                    group = resolved.geometric_figures.get(fig_id)
                    if group is None:
                        continue
                    record.update(caption=group["caption"], caption_id=group["caption_id"])
                    for index, (start, end, replacement) in enumerate(changes.range_edits):
                        if start == group["_repair_origin"]:
                            changes.range_edits[index] = (
                                start, end, f"{replacement}\n{DESCRIPTION_LABEL} {generated.text}\n",
                            )
                            break
                    continue
                if issue.line in figures_to_repair.table_image_lines:
                    continue
                row = issue.line - 1
                source_line = source.lines[row].rstrip("\r\n")
                changes.edits[row] = f"{source_line}\n\n{DESCRIPTION_LABEL} {generated.text}"
                if issue.line < len(source.lines) and source.lines[issue.line].strip():
                    changes.edits[row] += "\n"
