"""Offline unit tests for BedrockStructuredPlanProvider (compact JSON default + optional toolConfig)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase3.bedrock_planner import (  # noqa: E402
    CLARIFICATION_TOOL_NAME,
    PLAN_TOOL_NAME,
    BedrockStructuredPlanProvider,
    build_structured_plan_tool_config,
)


class _FakeConverseClient:
    def __init__(self, response: dict | None = None, *, exc: Exception | None = None) -> None:
        self._response = response or {}
        self._exc = exc
        self.calls = 0
        self.last_kwargs: dict = {}

    def converse(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        if self._exc is not None:
            raise self._exc
        return self._response


def _text_resp(text: str, *, in_tok: int = 400, out_tok: int = 90) -> dict:
    return {
        "stopReason": "end_turn",
        "output": {"message": {"content": [{"text": text}]}},
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok},
    }


def _tool_resp(tool_blocks: list[dict], *, stop_reason: str = "tool_use", in_tok: int = 500, out_tok: int = 120) -> dict:
    return {
        "stopReason": stop_reason,
        "output": {"message": {"content": tool_blocks}},
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok},
    }


def _assert_no_open_objects(node: object, path: str = "$") -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" and node.get("additionalProperties") is not False:
            raise AssertionError(f"Object schema missing additionalProperties: false at {path}")
        for k, v in node.items():
            _assert_no_open_objects(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, item in enumerate(node):
            _assert_no_open_objects(item, f"{path}[{i}]")


class TestBedrockStructuredPlanProvider(unittest.TestCase):
    def test_default_compact_json_mode_disables_tool_config(self) -> None:
        plan = {
            "workspace_id": "ws1",
            "dataset_id": "d1",
            "sheet_id": "s1",
            "source_version": "v1",
            "predicate": {"op": "eq", "column_id": "c001", "value": "A"},
            "aggregates": [],
        }
        client = _FakeConverseClient(_text_resp(json.dumps(plan)))
        provider = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=client)
        self.assertFalse(provider.use_tool_config)
        resp = provider.propose_structured_plan(
            query="Find A",
            schemas=[{"workspace_id": "ws1", "dataset_id": "d1", "sheet_id": "s1", "source_version": "v1", "columns": []}],
            explicit_source_ids=None,
            max_input_tokens=4000,
            max_output_tokens=600,
        )
        self.assertEqual(client.calls, 1)
        self.assertNotIn("toolConfig", client.last_kwargs)
        self.assertEqual(client.last_kwargs["inferenceConfig"]["temperature"], 0.0)
        self.assertEqual(resp.payload, plan)
        self.assertEqual(resp.failures, 0)
        self.assertEqual(resp.retries, 0)
        self.assertEqual(resp.input_tokens, 400)
        self.assertEqual(resp.output_tokens, 90)
        self.assertEqual(resp.usage_source, "provider_reported")

    def test_compact_json_rejects_duplicate_keys_and_non_json_text(self) -> None:
        c_dup = _FakeConverseClient(_text_resp('{"dataset_id": "a", "dataset_id": "b"}'))
        p_dup = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=c_dup)
        r_dup = p_dup.propose_structured_plan(query="?", schemas=[{"d": 1}], explicit_source_ids=None, max_input_tokens=4000, max_output_tokens=600)
        self.assertIsNone(r_dup.payload)
        self.assertIn("duplicate_json_key:dataset_id", r_dup.error)

        c_sql = _FakeConverseClient(_text_resp("SELECT * FROM table;"))
        p_sql = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=c_sql)
        r_sql = p_sql.propose_structured_plan(query="?", schemas=[{"d": 1}], explicit_source_ids=None, max_input_tokens=4000, max_output_tokens=600)
        self.assertIsNone(r_sql.payload)
        self.assertEqual(r_sql.error, "invalid_json_object_from_llm")

    def test_optional_tool_config_comparison_mode_preserved(self) -> None:
        cfg = build_structured_plan_tool_config()
        self.assertEqual(cfg["toolChoice"], {"any": {}})
        self.assertEqual([t["toolSpec"]["name"] for t in cfg["tools"]], [PLAN_TOOL_NAME, CLARIFICATION_TOOL_NAME])
        # Simple row lookups no longer force aggregates as required!
        self.assertNotIn("aggregates", cfg["tools"][0]["toolSpec"]["inputSchema"]["json"]["required"])
        _assert_no_open_objects(cfg)

        plan = {"workspace_id": "ws1", "dataset_id": "d1", "sheet_id": "s1", "source_version": "v1", "aggregates": []}
        client = _FakeConverseClient(_tool_resp([{"toolUse": {"toolUseId": "tu_1", "name": PLAN_TOOL_NAME, "input": plan}}]))
        provider = BedrockStructuredPlanProvider(
            model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=client, use_tool_config=True,
        )
        resp = provider.propose_structured_plan(query="?", schemas=[{"d": 1}], explicit_source_ids=None, max_input_tokens=4000, max_output_tokens=600)
        self.assertIn("toolConfig", client.last_kwargs)
        self.assertEqual(resp.payload, plan)
        self.assertEqual(resp.tool_name, PLAN_TOOL_NAME)

        # Reject duplicate/unexpected tool calls in comparison mode.
        c_dup = _FakeConverseClient(_tool_resp([
            {"toolUse": {"toolUseId": "t1", "name": PLAN_TOOL_NAME, "input": {}}},
            {"toolUse": {"toolUseId": "t2", "name": PLAN_TOOL_NAME, "input": {}}},
        ]))
        p_dup = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=c_dup, use_tool_config=True)
        self.assertEqual(
            p_dup.propose_structured_plan(query="?", schemas=[{"d": 1}], explicit_source_ids=None, max_input_tokens=4000, max_output_tokens=600).error,
            "multiple_or_ambiguous_tool_calls:2",
        )

    def test_no_retry_on_client_error_and_preflight_blocks_oversized(self) -> None:
        c_err = _FakeConverseClient(exc=RuntimeError("boom"))
        p_err = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=c_err)
        r_err = p_err.propose_structured_plan(query="Sum x?", schemas=[{"d": 1}], explicit_source_ids=None, max_input_tokens=4000, max_output_tokens=600)
        self.assertEqual(c_err.calls, 1)
        self.assertIn("bedrock_converse_error", r_err.error)

        c_big = _FakeConverseClient(_text_resp("{}"))
        p_big = BedrockStructuredPlanProvider(model_id="apac.amazon.nova-lite-v1:0", region_name="ap-south-1", client=c_big)
        r_big = p_big.propose_structured_plan(query="x" * 2000, schemas=[{"d": 1}], explicit_source_ids=None, max_input_tokens=200, max_output_tokens=600)
        self.assertEqual(c_big.calls, 0)
        self.assertIn("estimated_input_tokens_exceeded", r_big.error)


if __name__ == "__main__":
    unittest.main()
