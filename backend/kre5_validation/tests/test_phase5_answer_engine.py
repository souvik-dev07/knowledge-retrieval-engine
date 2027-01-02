"""Offline unit and integration tests for Phase 5 grounded answer generation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (  # noqa: E402
    BudgetLedger,
    CanonicalDocument,
    CanonicalRegion,
    EvidenceKind,
    JsonVectorStore,
    Phase2Pipeline,
    RegionDisposition,
    SourceLocator,
    TrustLevel,
    ingest_csv_streaming,
)
from src.kre_core.phase3.router import load_registered_datasets_from_reader  # noqa: E402
from src.kre_core.phase5 import (  # noqa: E402
    AnswerGenerationRequest,
    AnswerGenerationResponse,
    AnswerRequest,
    AnswerStatus,
    BedrockAnswerGenerator,
    Phase5AnswerEngine,
)


def _reg(ws: str, sid: str, eid: str, order: int, text: str, chash: str) -> CanonicalRegion:
    return CanonicalRegion(
        evidence_id=eid, workspace_id=ws, source_id=sid, source_version="v1", content_hash=chash,
        kind=EvidenceKind.NARRATIVE, order_index=order, raw_text=text, repaired_text=text, heading_path=(sid,),
        locator=SourceLocator(kind="pdf_region", pdf_page_number=1, bbox=(10.0, 20.0, 200.0, 60.0), coord_convention="pdf_bottom_left_pt", region_ids=(eid,)),
        trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=True,
    )


class _StubGenerator:
    def __init__(self, resp: AnswerGenerationResponse) -> None:
        self.resp = resp
        self.calls = 0

    def generate(self, request: AnswerGenerationRequest) -> AnswerGenerationResponse:
        self.calls += 1
        return self.resp


class _StubConverseClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Phase5AnswerEngineTests(unittest.TestCase):
    def test_direct_structured_answer_bypasses_llm_completely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_p5_csv"
            csv_fp = Path(tmp) / "sales.csv"
            csv_fp.write_text("region,revenue\nNorth,120\nSouth,80\n", encoding="utf-8")
            cds = ingest_csv_streaming(csv_fp, workspace_id=ws, source_id="sales", source_version="v1")
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            pipe.ingest_document(CanonicalDocument(
                ws, "sales", "v1", cds.descriptor.content_hash, "csv", "sales.csv", 1, True, True, (),
                (CanonicalRegion(
                    evidence_id="ev_s1", workspace_id=ws, source_id="sales", source_version="v1",
                    content_hash=cds.descriptor.content_hash, kind=EvidenceKind.DATASET_SCHEMA, order_index=1,
                    raw_text="CSV sales rows=2 cols: region, revenue", repaired_text="CSV sales rows=2 cols: region, revenue",
                    heading_path=("sales.csv",), locator=SourceLocator(kind="csv_row", row_number=1, sheet_id=cds.descriptor.sheet_id, sheet_name=cds.descriptor.sheet_name),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED, embed_eligible=False,
                ),),
                {"local_csv": str(csv_fp)},
            ))
            gen = _StubGenerator(AnswerGenerationResponse(answer_text="should never run", attempts=1))
            reg_ds, vidx = load_registered_datasets_from_reader(pipe.reader(ws))
            eng = Phase5AnswerEngine(pipe.reader, registered_datasets=reg_ds, value_index=vidx, answer_generator=gen)
            resp = eng.answer(AnswerRequest(ws, "What is the total revenue in sales?", enable_answer_generation=True))
            self.assertEqual(resp.status, AnswerStatus.ANSWERED)
            self.assertEqual(resp.answer_mode, "deterministic_structured")
            self.assertIn("200", resp.answer_text)
            self.assertEqual(gen.calls, 0)
            self.assertEqual(resp.provider_calls, 0)
            self.assertEqual(len(resp.citations), 1)

    def test_narrative_answer_citation_validation_and_abstention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = "ws_p5_nar"
            pipe = Phase2Pipeline(Path(tmp) / "s", vector_store=JsonVectorStore(Path(tmp) / "s"), qdrant_status="local_json")
            pipe.ingest_document(CanonicalDocument(
                ws, "policy_doc", "v1", "1" * 64, "pdf", "Policy Doc", 1, True, True, (),
                (_reg(ws, "policy_doc", "ev_p5000000000001", 1, "Retention period for audit logs is 90 days across production clusters.", "1" * 64),),
                {},
            ))

            # 1. Valid grounded answer with exact citation & grounded number.
            gen_ok = _StubGenerator(AnswerGenerationResponse(
                answer_text="Audit logs are retained for 90 days [cite:ev_p5000000000001].",
                model_id="stub", input_tokens=100, output_tokens=20, attempts=1,
            ))
            r_ok = Phase5AnswerEngine(pipe.reader, answer_generator=gen_ok).answer(
                AnswerRequest(ws, "What is the audit log retention period?", enable_answer_generation=True)
            )
            self.assertEqual(r_ok.status, AnswerStatus.ANSWERED)
            self.assertEqual(r_ok.answer_mode, "grounded_narrative")
            self.assertEqual(len(r_ok.citations), 1)
            self.assertEqual(r_ok.invalid_citation_ids, ())
            self.assertEqual(r_ok.ungrounded_numbers, ())

            # 2. Hallucinated citation only -> fail closed ABSTAINED!
            gen_bad = _StubGenerator(AnswerGenerationResponse(
                answer_text="Audit logs are retained for 365 days [cite:ev_fake_999].",
                model_id="stub", input_tokens=100, output_tokens=20, attempts=1,
            ))
            r_bad = Phase5AnswerEngine(pipe.reader, answer_generator=gen_bad).answer(
                AnswerRequest(ws, "What is the audit log retention period?", enable_answer_generation=True)
            )
            self.assertEqual(r_bad.status, AnswerStatus.ABSTAINED)
            self.assertEqual(r_bad.delivery_mode, "abstain")
            self.assertEqual(r_bad.invalid_citation_ids, ("ev_fake_999",))
            self.assertIn("365", r_bad.ungrounded_numbers)

            # 3. Unanswerable query -> abstains with 0 generative calls!
            gen_un = _StubGenerator(AnswerGenerationResponse(answer_text="should not run", attempts=1))
            r_un = Phase5AnswerEngine(pipe.reader, answer_generator=gen_un).answer(
                AnswerRequest(ws, "What was the 2099 budget of MARS_COLONY?", enable_answer_generation=True)
            )
            self.assertEqual(r_un.status, AnswerStatus.ABSTAINED)
            self.assertEqual(gen_un.calls, 0)

    def test_bedrock_answer_generator_handles_max_tokens_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = BudgetLedger(Path(tmp), max_calls_per_workspace=5, max_tokens_per_workspace=20000)
            client = _StubConverseClient([
                {"stopReason": "max_tokens", "usage": {"inputTokens": 120, "outputTokens": 450}, "output": {"message": {"content": [{"text": "truncated"}]}}},
                {"stopReason": "end_turn", "ResponseMetadata": {"RetryAttempts": 1}, "usage": {"inputTokens": 120, "outputTokens": 30}, "output": {"message": {"content": [{"text": "90 days [cite:ev_1]."}]}}},
            ])
            gen = BedrockAnswerGenerator(client=client, budget_ledger=ledger, workspace_id="ws_g", max_calls=2)
            req = AnswerGenerationRequest("Retention?", ({"evidence_id": "ev_1", "source_id": "s1", "text": "90 days."},))
            r1 = gen.generate(req)
            self.assertEqual(r1.error, "output_truncated_max_tokens")
            r2 = gen.generate(req)
            self.assertEqual(r2.answer_text, "90 days [cite:ev_1].")
            self.assertEqual(r2.attempts, 2)
            self.assertEqual(r2.retries, 1)


if __name__ == "__main__":
    unittest.main()
