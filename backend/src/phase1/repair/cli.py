"""Run source-backed PDF repair and publish its canonical artifacts."""

import argparse
import time
from collections.abc import Callable
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from aws.bedrock import (
    BedrockClient,
)
from aws.infra import AWSClient
from aws.payroll import Usage
from config import settings
from phase1.extraction.odl import PDFExtractor
from phase1.repair.contracts import RegionAttestation
from phase1.repair.service import PDFRepair


def main(argv: list[str] | None = None, *, bedrock_factory: Callable[[], BedrockClient] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract an S3 PDF and write repaired Markdown and canonical blocks.")
    parser.add_argument("--s3-key", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-pdf", type=Path, default=None)
    parser.add_argument("--source-version", default=None)
    parser.add_argument("--attestations", type=Path, help="Trusted source crop transcriptions keyed by repair target")
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction)
    parser.add_argument("--save-images", action=argparse.BooleanOptionalAction)
    parser.add_argument("--confidential", action="store_true")
    parser.add_argument("--deterministic-only", action="store_true", help="Publish verified repairs without Bedrock calls")
    parser.add_argument("--telemetry-json", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None, help="Write a complete report bundle under the run ID")
    parser.add_argument("--run-sha", default=None, help="Exact source commit when supplied by the runner")
    parser.add_argument("--workspace-id", default="cli")
    parser.add_argument("--budget-state", type=Path, help="Durable cumulative repair budget journal")
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--max-cost-usd", default=None)
    parser.add_argument("--max-image-requests", type=int, default=None)
    parser.add_argument("--image-allocation", type=int, default=None)
    args = parser.parse_args(argv)
    filename = Path(args.s3_key).name
    blocks_path = args.output.with_name(
        "blocks.json" if args.output.name == "repaired.md" else f"{args.output.stem}.blocks.json"
    )
    if args.telemetry_json is not None and args.telemetry_json.resolve() in {args.output.resolve(), blocks_path.resolve()}:
        parser.error("--telemetry-json must have a separate output path")
    budget = None
    if any(x is not None for x in (args.max_calls, args.max_input_tokens, args.max_output_tokens, args.max_cost_usd, args.max_image_requests)):
        budget = Usage(
            calls=args.max_calls if args.max_calls is not None else 1000,
            input_tokens=args.max_input_tokens if args.max_input_tokens is not None else 10_000_000,
            output_tokens=args.max_output_tokens if args.max_output_tokens is not None else 1_000_000,
            cost_usd=Decimal(args.max_cost_usd) if args.max_cost_usd is not None else Decimal("10.00"),
            image_requests=args.max_image_requests if args.max_image_requests is not None else 1000,
        )
    source_version = args.source_version
    if source_version is None and args.source_pdf is not None:
        source_version = sha256(args.source_pdf.read_bytes()).hexdigest()
    attestations = {
        key: RegionAttestation(**value)
        for key, value in json.loads(args.attestations.read_bytes()).items()
    } if args.attestations is not None else None
    aws = AWSClient()
    t0 = time.perf_counter()
    extraction = PDFExtractor(aws).extract_pdf(
        settings.S3_BUCKET_NAME, args.s3_key, Path(args.s3_key).stem,
        hybrid=args.hybrid, save_images=args.save_images, confidential=args.confidential, source_version=source_version,
    )
    odl_ms = (time.perf_counter() - t0) * 1000.0
    factory = bedrock_factory or (lambda: BedrockClient(aws.bedrock()))
    result = PDFRepair(factory).repair(
        extraction,
        source_pdf=args.source_pdf,
        workspace_id=args.workspace_id,
        budget=budget,
        budget_state_path=(args.budget_state or settings.PHASE1_REPAIR_BUDGET_STATE
                           or (args.run_root or args.output.parent) / "repair-usage.json")
        if budget is not None else None,
        odl_ms=odl_ms,
        deterministic_only=args.deterministic_only,
        attestations=attestations, image_allocation=args.image_allocation,
    )
    reported_pages = extraction.page_metadata.get("reported_page_count")
    result.write_markdown(args.output)
    result.write_blocks(blocks_path, filename=filename, reported_page_count=reported_pages)
    if args.run_root is not None:
        run_dir = result.write_run(args.run_root, extraction.markdown, run_sha=args.run_sha,
                                   filename=filename, reported_page_count=reported_pages)
        print(f"Run report saved to {run_dir / 'report.txt'}")
    if result.telemetry is not None:
        print(result.telemetry.format_summary())
        if args.telemetry_json is not None:
            args.telemetry_json.write_text(result.telemetry.to_json(), encoding="utf-8")
    if result.document_status != "COMPLETE":
        parser.exit(1, f"Wrote {args.output} and {blocks_path} with status {result.document_status}\n")


if __name__ == "__main__":
    main()
