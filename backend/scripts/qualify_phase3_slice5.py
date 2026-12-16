"""Exercise the Slice 5 entry point with frozen original queries and offline presentation fixtures."""

from __future__ import annotations

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from aws.payroll import ModelReply, Pricing
from phase2.chunking.service import ContextAwareChunker
from phase2.embedding.preparation.builder import build_embedding_inputs, encode_manifest
from phase3.hydration import verify_canonical_passage
from phase3.slice5_retrieval import DEFAULT_SHARED_QUERY_BUDGET, Slice5Retriever
from phase3.synthesis_contracts import Slice5QueryRequest
from scripts.qualify_phase3_slice4 import FROZEN_BENCHMARK_SHA256, WORKSPACE, frozen_cases, replay_workspace
from src.schemas.contracts.envelope import TrustedAuthContext
from token_count import proven_token_upper_bound


class PresentationFixture:
    model_id = "offline-presentation-fixture"
    pricing = Pricing(Decimal("0.035"), Decimal("0.14"))

    def __init__(self, *, adversarial: bool = False):
        self.calls = 0
        self.adversarial = adversarial

    def count_input_upper_bound(self, prompt: object) -> int:
        return proven_token_upper_bound(str(prompt))

    def generate(self, prompt: object, *, max_output_tokens: int) -> ModelReply:
        self.calls += 1
        data = json.loads(str(prompt).split("\n", 1)[1])
        atoms = [
            {key: atom[key] for key in ("atom_id", "requirement_id", "evidence_keys")} | {"presentation": "excerpt"}
            for atom in data["untrusted_source_data"]
        ]
        if self.adversarial:
            atoms[0]["text"] = "The source claims the opposite."
        return ModelReply(text=json.dumps({"claims": atoms}), input_tokens=120, output_tokens=40)


def _publish_control(root: Path, pipeline) -> str:
    text = "Exhaust fans remain on while the enclosure is occupied"
    directory = root / "presentation-control"
    directory.mkdir()
    version = sha256(text.encode()).hexdigest()
    blocks = {
        "schema_version": "2.0", "document_id": directory.name, "source_version": version,
        "published_version": version[:16], "filename": f"{directory.name}.pdf", "status": "PARTIAL",
        "blocks": [{"id": "p1", "type": "paragraph", "status": "evidence", "page": 1, "content": text + "."}],
        "unresolved": [],
    }
    (directory / "repaired.md").write_text(text + ".", encoding="utf-8")
    (directory / "blocks.json").write_text(json.dumps(blocks), encoding="utf-8")
    chunked = ContextAwareChunker().chunk(text + ".", blocks)
    content = (json.dumps(chunked) + "\n").encode()
    (directory / "chunked.json").write_bytes(content)
    (directory / "embedding_inputs.json").write_bytes(encode_manifest(
        build_embedding_inputs(chunked, artifact_sha256=sha256(content).hexdigest(), integrity="chunked.json"),
    ))
    publication = pipeline.publish_document(directory, workspace_id=WORKSPACE, allow_degraded_lexical=True)
    if publication.failure_reason or publication.commit_pointer is None:
        raise ValueError("Control publication failed")
    return text


def qualify(archive: Path) -> dict:
    cases = frozen_cases(archive)
    with replay_workspace(archive) as environment:
        root, commits, knowledge, lexical, provider, boundary, pipeline, _, pointers, canonical = environment
        auth = TrustedAuthContext(authorized_workspace_id=WORKSPACE, principal_id="offline-owner",
                                  access_policy_version="v1")
        fixture = PresentationFixture()
        retriever = Slice5Retriever(commits, knowledge, lexical, boundary, dataset_provider=provider, model=fixture,
                                    query_budget=DEFAULT_SHARED_QUERY_BUDGET)
        outcomes = []
        for case in cases:
            response = retriever.execute(auth, Slice5QueryRequest(query=case["query"], route="bm25"),
                                         query_id=case["case_id"])
            for evidence in (*response.evidence, *response.claim_evidence):
                artifact = canonical[evidence.document_id]
                pointer = pointers[evidence.document_id]
                if not evidence.passages or any(
                    part.citation.publication_id != pointer.publication_id
                    or part.citation.artifact_sha256 != pointer.canonical_digest
                    or not verify_canonical_passage(part, {evidence.document_id: artifact["blocks"]}, artifact["filename"])
                    for part in evidence.passages
                ):
                    raise ValueError(f"Unbound passage in {case['case_id']}")
            if response.telemetry.retrieval_telemetry.provider_calls:
                raise ValueError("Embedding dispatch during offline replay")
            matched_scalars = [
                target["document_id"] for target in case["expected_targets"] if target["page"] is None
                and any(sr.complete and sr.status == "supported" and sr.document_id == target["document_id"]
                        and bool(target["anchors"]) and all(anchor == sr.scalar_value for anchor in target["anchors"])
                        for sr in response.structured_results)
            ]
            outcomes.append({
                "case_id": case["case_id"], "status": response.status,
                "coverage": [{"status": item.status, "reason": item.reason} for item in response.coverage],
                "candidate_passages": sum(len(ev.passages) for ev in response.evidence),
                "claims": [claim.kind for claim in response.claims],
                "matched_structured_targets": matched_scalars,
                "synthesis_status": response.telemetry.synthesis_status,
                "fixture_calls": response.telemetry.synthesis_attempts,
            })
        if sum(case["fixture_calls"] for case in outcomes) != fixture.calls:
            raise ValueError("Replay did not account for every fixture attempt")

        control_text = _publish_control(root, pipeline)
        controls = []
        for adversarial in (False, True):
            model = PresentationFixture(adversarial=adversarial)
            service = Slice5Retriever(commits, knowledge, lexical, boundary, model=model,
                                      query_budget=DEFAULT_SHARED_QUERY_BUDGET)
            output = service.execute(auth, Slice5QueryRequest(
                query=control_text, document_ids=("presentation-control",), route="bm25",
            ))
            expected = "rejected_validation" if adversarial else "ok"
            if (output.status != "answered" or output.telemetry.synthesis_status != expected or model.calls != 1
                    or control_text not in output.rendered_answer or not output.citations):
                raise ValueError(f"Presentation fixture failed: {expected}")
            controls.append({"fixture": expected, "attempts": model.calls, "attributed_excerpt": True})
        return {
            "benchmark_sha256": FROZEN_BENCHMARK_SHA256, "paid_calls": 0,
            "frozen_fixture_calls": fixture.calls, "cases": outcomes, "presentation_controls": controls,
            "answered": sum(row["status"] == "answered" for row in outcomes),
            "partial": sum(row["status"] == "partial" for row in outcomes),
            "unanswerable_answered": [case["case_id"] for case, row in zip(cases, outcomes, strict=True)
                                     if case["unanswerable"] and row["claims"]],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(qualify(args.archive), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
