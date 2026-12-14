"""Replay frozen Phase 1 targets with archived ODL and retained model effects.

Run from the repository root with backend/src on PYTHONPATH. The output
directory must be separate from the archive. Provider calls are stubbed.
"""

import argparse
import html
import json
import re
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path

from aws.bedrock import BedrockClient
from phase1.extraction.odl import ODLExtractionResult, _blocks, _collect_unresolved_images, _pages, iter_blocks
from phase1.publication.grounding import ground_publication
from phase1.repair.service import PDFRepair
from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.admission import admit_document_inputs, load_document_admission_inputs
from phase2.embedding.batch import embed_document
from phase2.embedding.cache import EmbeddingCache
from phase2.embedding.persistence import publish_document_artifacts
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--baseline", action="store_true", help="Use pre-fix table discovery and report logic from 0d59e90")
args = parser.parse_args()
archive, output = args.archive.resolve(), args.output.resolve()
if output == archive or archive in output.parents:
    parser.error("Use an output directory outside the archive")
output.mkdir(parents=True, exist_ok=True)
if args.baseline:
    from phase1.publication import repaired
    from phase1.repair import service
    for relative, module, target in (
        ("phase1/repair/structure/panel_tables.py", repaired, "recover_panel_tables"),
        ("phase1/repair/report.py", service, "publish_repair"),
    ):
        namespace = {}
        exec(subprocess.check_output(["git", "show", "0d59e90:backend/src/" + relative]), namespace)
        setattr(module, target, namespace[target])

manifest = json.loads(Path("docs/reviews/2026-12-12-phase1-generalization-holdout.json").read_bytes())
expected = {
    "finance": {"finance-chart-7": "figure-309"},
    "math": {"math-5": "display-3-5-10847", "math-7": "display-3-7-19830"},
    "scan-loc-draft": {"scan-opening": "ocr-1", "scan-close": "ocr-2"},
    "table": {"table-p3-last": "panel-table-3-3960-6216", "table-p4-first": "panel-table-4-420-7590",
              "table-sample": "panel-table-3-3924-7516"},
}
rows = {
    "table-p3-last": ["2,975", "3,000", "299", "299", "299", "299"],
    "table-p4-first": ["3,000", "3,050", "303", "303", "303", "303"],
    "table-sample": ["25,300", "25,350", "2,807", "2,575", "2,807", "2,708"],
}
cache = EmbeddingCache.load(archive / "titan_cache.sqlite")
results = {}
for doc in manifest["documents"]:
    name = doc["id"]
    historical = archive / name / f"requal-{name}"
    historic_payload = json.loads((historical / "blocks.json").read_bytes())
    saved_outcomes = {o["target_id"]: o for o in json.loads((historical / "outcomes.json").read_bytes())["targets"]}
    saved_by_digest = {record["image_sha256"]: record for record in historic_payload["figures"].values()}
    saved_calls = {tuple(x["target_ids"]): x for x in json.loads((historical / "telemetry.json").read_bytes())["call_records"]}
    pdf = archive / "sources" / f"{name}.pdf"
    assert sha256(pdf.read_bytes()).hexdigest() == doc["sha256"]
    odl_file = archive / name / "odl_raw.json"
    raw = json.loads(odl_file.read_bytes())
    item = raw["results"][0]
    markdown = item.get("markdown") or ""
    native = item.get("elements") or []
    reported = native.get("number of pages") if isinstance(native, dict) else None
    elements = _blocks(native)
    assets = item.get("image_s3_keys") or []
    ordered = tuple(block for block, _ in iter_blocks(elements))
    unresolved = _collect_unresolved_images(elements, assets, confidential=False)
    pages = sorted(_pages(elements))
    reasons = tuple(reason for applies, reason in (
        (not markdown.strip(), "empty_markdown"), (not elements, "missing_elements"),
        (type(reported) is int and len(pages) < reported, "incomplete_page_coverage"),
    ) if applies)
    extraction = ODLExtractionResult(name, markdown, elements, assets, raw, {
        "pages": pages, "reported_page_count": reported, "element_count": len(elements),
        "ordered_block_count": len(ordered), "image_count": len(assets), "unresolved_image_count": len(unresolved),
        "hybrid": True, "save_images": False, "confidential": False,
    }, source_version=doc["sha256"], ordered_blocks=ordered, unresolved_images=unresolved,
       incomplete=bool(reasons), incomplete_reasons=reasons, confidential=False)
    archived_published = (historical / "published.md").read_text().splitlines()
    replies = []

    class Runtime:
        def converse(self, **request):
            content = request["messages"][0]["content"]
            input_text = content[0]["text"]
            if input_text.startswith("["):
                batch = json.loads(input_text)
                patches = []
                key = tuple(h["target_id"] for h in batch)
                for h in batch:
                    outcome = saved_outcomes.get(h["target_id"], {})
                    if not outcome.get("accepted") or not outcome.get("sent"):
                        continue
                    for line in archived_published:
                        match = re.fullmatch(r"(#{1,6}) (.+)", line)
                        title = match[2] if match else line.strip()
                        if title and (title == h["text"] or (match and h["text"].startswith(title + " "))):
                            patches.append({"target_id": h["target_id"], "title": title,
                                            "level": len(match[1]) if match else 0})
                            break
                text = json.dumps({"patches": patches})
                disposition = "reconstructed_heading_response"
            elif input_text == "Describe the attached figure.":
                image = content[1]["image"]["source"]["bytes"]
                digest = sha256(image).hexdigest()
                saved = saved_by_digest.get(digest)
                key = (saved["figure_id"],) if saved else ()
                if saved:
                    # Archived records store the Markdown-escaped response. Reverse only that encoding.
                    text = html.unescape(re.sub(r"\\([\\`*_{\[\]}|])", r"\1", saved["description"]))
                    disposition = "hash_matched_saved_description"
                    if saved["figure_id"] == "figure-309":
                        (output / "figure-309.png").write_bytes(image)
                else:
                    text = "UNREADABLE"
                    disposition = "saved_response_unavailable"
            else:
                prompt = json.loads(input_text)
                key = (prompt["target_id"],) if isinstance(prompt, dict) and "target_id" in prompt else ()
                text = json.dumps({"status": "unreadable"})
                disposition = "saved_response_unavailable"
            usage = saved_calls.get(key, {})
            replies.append({"targets": key, "kind": disposition})
            return {"output": {"message": {"content": [{"text": text}]}}, "usage": {
                "inputTokens": usage.get("input_tokens") or 0, "outputTokens": usage.get("output_tokens") or 0,
            }}

    def no_network_assets(url):
        raise AssertionError(f"Unexpected remote image request: {url}")

    res = PDFRepair(lambda: BedrockClient(Runtime()), load_image=no_network_assets).repair(
        extraction, source_pdf=pdf, stubbed=True, workspace_id="unseen-qual-live",
        job_id=f"requal-{name}", image_allocation={"finance": 5, "table": 0, "math": 5, "scan-loc-draft": 2}[name],
    )
    out = res.write_run(output, markdown, filename=pdf.name, reported_page_count=reported)
    payload = ground_publication(res.markdown, res.blocks_payload(filename=pdf.name, reported_page_count=reported), pdf)
    chunks = ContextAwareChunker().chunk(res.markdown, payload)
    chunked = (json.dumps(chunks, ensure_ascii=False, indent=2) + "\n").encode()
    (out / "chunked.json").write_bytes(chunked)
    manifest_bytes = encode_manifest(build_embedding_inputs(
        chunks, artifact_sha256=sha256(chunked).hexdigest(), integrity="chunked.json",
    ))
    (out / "embedding_inputs.json").write_bytes(manifest_bytes)
    embedding = json.loads(manifest_bytes)
    (out / "grounded.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    manifest_hash, eligible, excluded, _ = load_document_admission_inputs(out)
    admission = admit_document_inputs(out.name, manifest_hash, eligible, excluded)
    readiness = embed_document(out, workspace_id="unseen-qual-live", execute=False, cache=cache)
    publish_document_artifacts(output / "dry-run", out.name, admission.admitted_pairs, readiness)
    admitted_ids = {record["id"] for record, _ in admission.admitted_pairs}
    targets = {row["target_id"]: row for row in res.target_outcomes}
    b = {str(row["id"]): row for row in payload["blocks"]}
    inputs = embedding["inputs"]
    target_results = {}
    for label, tid in expected[name].items():
        block = b.get(tid, {})
        target = targets.get(tid, {})
        records = [value for value in inputs if str(value["source"].get("anchor_id")) == tid]
        result = {"target_id": tid, "canonical_status": block.get("status"),
                  "canonical_reason": block.get("reason"), "report_reason": target.get("reason"),
                  "report_accepted": target.get("accepted"), "sent_to_offline_stub": target.get("sent"),
                  "typed": tid in chunks.get("typed_evidence_ids", []),
                  "embedding_input_statuses": sorted({value["status"] for value in records}),
                  "embedding_payloads": sum(value["id"] in admitted_ids for value in records)}
        if label in rows:
            grid_rows = [[c["text"] for c in row] for row in block.get("rows", [])]
            result.update(row_verified=rows[label] in grid_rows, row_count=len(grid_rows))
        target_results[label] = result
    grids = {str(x["id"]): sha256(json.dumps([x.get("headers"), x.get("rows")], sort_keys=True).encode()).hexdigest()
             for x in payload["blocks"] if x.get("grid_verified")}
    results[name] = {"source_sha256": doc["sha256"], "odl_raw_sha256": sha256(odl_file.read_bytes()).hexdigest(),
                     "status": res.document_status, "targets": target_results, "verified_grids": grids,
                     "counts": dict(Counter(x["status"] for x in payload["blocks"])),
                     "chunks": len(chunks.get("chunks", [])), "embedding_records": len(inputs),
                     "dry_run": {"admitted": readiness.approved_count, "cached": readiness.cached_count,
                                 "required_calls": readiness.required_calls, "status": readiness.readiness_status},
                     "calls": sorted(replies, key=lambda x: x["targets"]),
                     "pages_rendered": res.telemetry.pages_rendered,
                     "rendering_ms": round(res.telemetry.timings.rendering_ms, 1)}
    print(name, target_results, flush=True)
(output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
