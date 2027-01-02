"""Offline unit tests for BedrockSemanticVerifierProvider (zero paid calls)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import BudgetLedger  # noqa: E402
from src.kre_core.phase4 import BedrockSemanticVerifierProvider, SemanticVerificationRequest  # noqa: E402


class _FakeConverseClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok_resp(payload: object, *, stop: str = "end_turn", in_tok: int = 200, out_tok: int = 80) -> dict:
    txt = payload if isinstance(payload, str) else json.dumps(payload)
    return {
        "stopReason": stop,
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok},
        "output": {"message": {"content": [{"text": txt}]}},
    }


def _req(snips: list[dict[str, str]] | None = None, *, max_in: int = 2000) -> SemanticVerificationRequest:
    return SemanticVerificationRequest(
        query="How often do backups run?",
        requirement_target="How often do backups run?",
        evidence_snippets=tuple(snips if snips is not None else [
            {"evidence_id": "ev_1", "source_id": "s1", "text": "Backups run every 6 hours."},
            {"evidence_id": "ev_2", "source_id": "s2", "text": "Backups run every 24 hours."},
        ]),
        max_input_tokens=max_in,
        max_output_tokens=400,
    )


class BedrockSemanticVerifierTests(unittest.TestCase):
    def test_valid_supported_and_contradictory_responses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = BudgetLedger(Path(tmp))
            client = _FakeConverseClient([
                _ok_resp({
                    "decision": "supported",
                    "supported": True,
                    "contradiction_confirmed": False,
                    "reason": "Direct match in s1.",
                    "checks": [{"claim_text": "Backup cadence", "verdict": "supported", "supporting_evidence_ids": ["ev_1"], "rationale": "6 hours stated."}],
                }),
                _ok_resp({
                    "decision": "contradictory",
                    "supported": False,
                    "contradiction_confirmed": True,
                    "reason": "6 hours vs 24 hours.",
                    "checks": [{"claim_text": "Backup cadence", "verdict": "contradicted", "supporting_evidence_ids": [], "contradicting_evidence_ids": ["ev_1", "ev_2"], "rationale": "Conflicting values."}],
                }),
            ])
            prov = BedrockSemanticVerifierProvider(client=client, budget_ledger=ledger, workspace_id="ws_t", max_calls=2)
            r1 = prov.verify(_req())
            self.assertEqual(r1.decision, "supported")
            self.assertTrue(r1.supported)
            self.assertEqual(r1.supporting_evidence_ids, ("ev_1",))
            self.assertEqual(r1.retries, 0)
            self.assertEqual(r1.usage_source, "provider_reported")
            self.assertEqual(client.calls[0]["inferenceConfig"]["temperature"], 0.0)

            r2 = prov.verify(_req())
            self.assertEqual(r2.decision, "contradictory")
            self.assertTrue(r2.contradiction_confirmed)
            self.assertEqual(r2.contradicting_evidence_ids, ("ev_1", "ev_2"))

            # Hard max_calls ceiling blocks call #3 without touching client!
            r3 = prov.verify(_req())
            self.assertIn("max_calls_ceiling_reached", r3.error)
            self.assertEqual(len(client.calls), 2)

    def test_fail_closed_on_hallucinated_ids_refusal_malformed_and_timeout(self) -> None:
        client = _FakeConverseClient([
            # Hallucinated evidence ID
            _ok_resp({"decision": "supported", "supported": True, "contradiction_confirmed": False, "reason": "ok", "checks": [{"claim_text": "c", "verdict": "supported", "supporting_evidence_ids": ["ev_fake"], "rationale": "r"}]}),
            # Duplicate JSON key
            _ok_resp('{"decision":"supported","decision":"insufficient","checks":[]}'),
            # Content filtered refusal
            _ok_resp("blocked", stop="content_filtered"),
            # Timeout / client exception (zero automatic retries!)
            TimeoutError("simulated bedrock timeout"),
            # Supported claim missing evidence_id
            _ok_resp({"decision": "supported", "supported": True, "contradiction_confirmed": False, "reason": "ok", "checks": [{"claim_text": "c", "verdict": "supported", "supporting_evidence_ids": [], "rationale": "r"}]}),
        ])
        prov = BedrockSemanticVerifierProvider(client=client, max_calls=10)
        self.assertIn("unknown_or_disallowed_evidence_id", prov.verify(_req()).error)
        self.assertIn("duplicate_json_key", prov.verify(_req()).error)
        self.assertIn("provider_refusal:content_filtered", prov.verify(_req()).error)
        r_to = prov.verify(_req())
        self.assertIn("TimeoutError", r_to.error)
        self.assertEqual(r_to.retries, 0)
        self.assertIn("supported_claim_missing_evidence_id", prov.verify(_req()).error)
        self.assertEqual(len(client.calls), 5)

    def test_preflight_token_limit_and_empty_snippets_block_call(self) -> None:
        client = _FakeConverseClient([])
        prov = BedrockSemanticVerifierProvider(client=client, max_calls=5)
        self.assertIn("no_evidence_snippets_supplied", prov.verify(_req([])).error)
        self.assertIn("estimated_input_tokens_exceeded", prov.verify(_req(max_in=50)).error)
        self.assertEqual(len(client.calls), 0)

    def test_budget_ledger_exhaustion_blocks_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = BudgetLedger(Path(tmp), max_calls_per_workspace=1, max_tokens_per_workspace=5000)
            client = _FakeConverseClient([
                _ok_resp({"decision": "insufficient", "supported": False, "contradiction_confirmed": False, "reason": "none", "checks": [{"claim_text": "c", "verdict": "unsupported", "rationale": "missing"}]}),
            ])
            prov = BedrockSemanticVerifierProvider(client=client, budget_ledger=ledger, workspace_id="ws_b", max_calls=5)
            r1 = prov.verify(_req())
            self.assertEqual(r1.decision, "insufficient")
            r2 = prov.verify(_req())
            self.assertIn("budget_exhausted", r2.error)
            self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()
