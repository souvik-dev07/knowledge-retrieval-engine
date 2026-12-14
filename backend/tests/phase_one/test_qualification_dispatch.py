import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from aws.bedrock import BedrockModelName, BedrockResponse, BedrockThrottled, BedrockToolUseError
from aws.payroll import Usage
from phase1.repair.vision.qualification import (
    BoundedRegion,
    RepairKind,
    build_qualification_plan,
)
from phase1.repair.vision.qualification_dispatch import (
    VerifiedRepairCache,
    execute_qualification_batch,
    load_qualification_manifest,
    main as cli_main,
)
from phase1.repair.vision.rendering import inspect_pdf_pages

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "docs" / "reviews" / "2026-12-09-pdf-qualification-batch.json"
DATA_DIR = REPO_ROOT / "data"

_BATCH_BUDGET = Usage(calls=14, input_tokens=40_000, output_tokens=4_352, cost_usd=Decimal("0.01"))
_DOC_BUDGET = Usage(calls=4, input_tokens=15_000, output_tokens=1_024, cost_usd=Decimal("0.005"))


class _FakeBedrock:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def invoke(self, model, prompt, *, system=None, image=None, images=None, max_output_tokens=1024,
               temperature=0.0, tool_config=None, before_attempt=None):
        self.calls.append((model, prompt, image, images, max_output_tokens, tool_config))
        finish = before_attempt(0) if before_attempt is not None else None
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            if finish is not None:
                finish(None, True)
            raise nxt
        if finish is not None:
            raw = (
                {"usage": {"inputTokens": nxt.input_tokens, "outputTokens": nxt.output_tokens}}
                if nxt.input_tokens is not None and nxt.output_tokens is not None
                else {}
            )
            finish(raw, False)
        return nxt


def _reply(text="", *, tool_use=None, in_tok=320, out_tok=48, stop_reason="tool_use"):
    return BedrockResponse(
        text=text,
        input_tokens=in_tok,
        output_tokens=out_tok,
        max_output_tokens=256,
        model=BedrockModelName.NOVA_LITE,
        usage_status="reported" if (in_tok is not None and out_tok is not None) else "missing",
        stop_reason=stop_reason,
        tool_use=tool_use,
    )


def _pdf_map(names):
    return {name: next(DATA_DIR.rglob(f"{name}.pdf")) for name in names}


def test_pinned_manifest_dry_run_and_cli_exit_zero():
    plans = load_qualification_manifest(MANIFEST)
    pdfs = _pdf_map(plans.keys())
    assert len(pdfs) == 6
    result = execute_qualification_batch(plans, pdfs, execute=False)
    assert result.executed is False
    assert result.total_requests == 7
    assert result.total_attempts == 0
    assert result.actual_input_tokens is None
    assert result.estimated_input_tokens < 10_000
    # Conservative reservation keeps 3000/image until live calibration
    assert result.reserved_input_tokens >= 7 * 3000
    assert cli_main(["--manifest", str(MANIFEST), "--data-dir", str(DATA_DIR)]) == 0


def test_live_execution_requires_explicit_batch_and_doc_budgets():
    plans = load_qualification_manifest(MANIFEST)
    name = "2304.10557v6"
    pdfs = _pdf_map([name])
    with pytest.raises(ValueError, match="Explicit batch_budget"):
        execute_qualification_batch({name: plans[name]}, pdfs, execute=True, doc_budget=_DOC_BUDGET)
    with pytest.raises(ValueError, match="Explicit doc_budget"):
        execute_qualification_batch({name: plans[name]}, pdfs, execute=True, batch_budget=_BATCH_BUDGET)


def test_live_execution_requires_a_durable_budget_before_creating_the_client():
    with pytest.raises(ValueError, match="persistent budget state path"):
        execute_qualification_batch(
            {}, {}, execute=True, bedrock_factory=lambda: pytest.fail("provider was configured"),
            batch_budget=_BATCH_BUDGET, doc_budget=_DOC_BUDGET,
        )


def test_rejects_tampered_source_version_and_crop_hash():
    plans = load_qualification_manifest(MANIFEST)
    name = "2304.10557v6"
    pdfs = _pdf_map([name])
    with pytest.raises(ValueError, match="source_version_mismatch"):
        execute_qualification_batch({name: replace(plans[name], source_version="0" * 64)}, pdfs, execute=False)
    req = plans[name].requests[0]
    bad_crop = replace(req.regions[0], crop_sha256="f" * 64)
    with pytest.raises(ValueError, match="crop_hash_mismatch"):
        execute_qualification_batch({name: replace(plans[name], requests=(replace(req, regions=(bad_crop,)),))}, pdfs, execute=False)


def test_deduplication_preserves_targets_and_caches_only_accepted(tmp_path):
    pdf = _pdf_map(["2304.10557v6"])["2304.10557v6"]
    pages = inspect_pdf_pages(pdf)
    regions = [
        BoundedRegion("eq-a", 3, (166.51, 592.88, 275.41, 623.42), RepairKind.FORMULA),
        BoundedRegion("eq-b", 3, (166.51, 592.88, 275.41, 623.42), RepairKind.FORMULA),
    ]
    plan = build_qualification_plan(pdf, pages, regions, model="apac.amazon.nova-lite-v1:0", prompt_version="v1")
    assert plan.duplicates_avoided == 1
    assert plan.requests[0].regions[0].target_ids == ("eq-a", "eq-b")

    cache = VerifiedRepairCache()
    bad_client = _FakeBedrock([
        _reply(tool_use={"name": "submit_formula_repair", "input": {"status": "repaired", "latex": "$$x = 999999$$"}}),
    ])
    res1 = execute_qualification_batch(
        {"2304.10557v6": plan}, {"2304.10557v6": pdf},
        execute=True, cache=cache, bedrock_factory=lambda: bad_client,
        budget_state_path=tmp_path / "repair-usage.json",
        batch_budget=_BATCH_BUDGET, doc_budget=_DOC_BUDGET, original_texts={"eq-a": "$$x = 1$$"},
    )
    assert res1.accepted_count == 0
    assert not cache.keys()

    good_client = _FakeBedrock([
        _reply(tool_use={"name": "submit_formula_repair", "input": {"status": "repaired", "latex": "$$x = 1$$"}}),
    ])
    res2 = execute_qualification_batch(
        {"2304.10557v6": plan}, {"2304.10557v6": pdf},
        execute=True, cache=cache, bedrock_factory=lambda: good_client,
        budget_state_path=tmp_path / "repair-usage.json",
        batch_budget=_BATCH_BUDGET, doc_budget=_DOC_BUDGET, original_texts={"eq-a": "$$x = 1$$"},
    )
    assert res2.accepted_count == 2
    assert len(cache.keys()) == 1

    res3 = execute_qualification_batch(
        {"2304.10557v6": plan}, {"2304.10557v6": pdf},
        execute=True, cache=cache, bedrock_factory=lambda: _FakeBedrock([]),
        budget_state_path=tmp_path / "repair-usage.json",
        batch_budget=_BATCH_BUDGET, doc_budget=_DOC_BUDGET,
    )
    assert res3.documents["2304.10557v6"].cache_hits == 1
    assert res3.total_attempts == 0


def test_grouped_crops_dispatch_as_single_request_with_exact_output_budget(tmp_path):
    pdf = _pdf_map(["2304.10557v6"])["2304.10557v6"]
    pages = inspect_pdf_pages(pdf)
    regions = [
        BoundedRegion("eq-1", 3, (160, 475, 280, 509), RepairKind.FORMULA),
        BoundedRegion("eq-2", 3, (170, 333, 272, 350), RepairKind.FORMULA),
    ]
    plan = build_qualification_plan(pdf, pages, regions, model="apac.amazon.nova-lite-v1:0", prompt_version="v1")
    assert len(plan.requests) == 1
    client = _FakeBedrock([
        _reply(tool_use={
            "name": "submit_formula_repair_batch",
            "input": {"patches": [{"target_id": "eq-1", "status": "repaired", "latex": "$$a = b$$"}]},
        }),
    ])
    res = execute_qualification_batch(
        {"2304.10557v6": plan}, {"2304.10557v6": pdf},
        execute=True, bedrock_factory=lambda: client,
        budget_state_path=tmp_path / "repair-usage.json",
        batch_budget=_BATCH_BUDGET, doc_budget=_DOC_BUDGET,
        original_texts={"eq-1": "$$a = b$$"},
    )
    assert len(client.calls) == 1
    assert len(client.calls[0][3]) == 2  # images list has 2 crops
    assert client.calls[0][4] == plan.requests[0].max_output_tokens
    assert res.total_requests == 1
    assert res.documents["2304.10557v6"].items[0].status == "accepted"
    assert res.documents["2304.10557v6"].items[1].status == "rejected"
    assert res.documents["2304.10557v6"].items[1].reason == "target_patch_omitted"


def test_crop_level_verification_for_figure_table_and_ocr(tmp_path):
    plans = load_qualification_manifest(MANIFEST)
    pdfs = _pdf_map(["2212.14776v3", "1706.03762v7", "CR640_20026D3C6848957549C28BC67D580FE05683"])
    client = _FakeBedrock([
        _reply(tool_use={"name": "submit_figure_repair", "input": {"status": "repaired", "description": "Line chart comparing two training curves with 999999 points."}}),
        _reply(tool_use={"name": "submit_table_repair", "input": {"status": "repaired", "markdown": "| A | B |\n|---|---|\n| 1 | 2 |"}}),
        _reply(tool_use={"name": "submit_ocr_repair", "input": {"status": "repaired", "text": "Annual Financial Report 2024"}}),
    ])
    res = execute_qualification_batch(
        {k: plans[k] for k in ("2212.14776v3", "1706.03762v7", "CR640_20026D3C6848957549C28BC67D580FE05683")},
        pdfs, execute=True, bedrock_factory=lambda: client,
        budget_state_path=tmp_path / "repair-usage.json",
        batch_budget=_BATCH_BUDGET, doc_budget=_DOC_BUDGET,
    )
    assert res.documents["2212.14776v3"].items[0].reason == "ungrounded_numeric_value"
    assert res.documents["1706.03762v7"].items[0].reason == "insufficient_source_table_grid"
    assert res.documents["CR640_20026D3C6848957549C28BC67D580FE05683"].items[0].status == "accepted"


def test_retries_throttling_budgets_and_uncertain_usage_accounting(tmp_path):
    plans = load_qualification_manifest(MANIFEST)
    name = "2304.10557v6"
    sub_plan = {name: plans[name]}
    pdfs = _pdf_map([name])

    retry_client = _FakeBedrock([
        BedrockToolUseError("bad tool"),
        _reply(text=json.dumps({"status": "unreadable", "latex": ""}), in_tok=300, out_tok=20),
    ])
    res = execute_qualification_batch(
        sub_plan, pdfs, execute=True, bedrock_factory=lambda: retry_client,
        budget_state_path=tmp_path / "retry-usage.json",
        doc_budget=_DOC_BUDGET, batch_budget=_BATCH_BUDGET,
    )
    item = res.documents[name].items[0]
    assert item.status == "rejected"
    assert item.attempts == 2
    assert item.retries == 1

    # Uncertain provider usage must not understate cost
    uncertain_client = _FakeBedrock([
        _reply(tool_use={"name": "submit_formula_repair", "input": {"status": "repaired", "latex": "$$x=1$$"}}, in_tok=None, out_tok=None),
    ])
    res_unc = execute_qualification_batch(
        sub_plan, pdfs, execute=True, bedrock_factory=lambda: uncertain_client,
        budget_state_path=tmp_path / "uncertain-usage.json",
        doc_budget=_DOC_BUDGET, batch_budget=_BATCH_BUDGET,
    )
    assert res_unc.uncertain_calls == 1
    assert res_unc.total_cost_usd is None
    assert Decimal(res_unc.max_possible_cost_usd) > Decimal(0)

    # Throttling & tight budget
    res_thr = execute_qualification_batch(
        sub_plan, pdfs, execute=True, bedrock_factory=lambda: _FakeBedrock([BedrockThrottled("throttled")]),
        budget_state_path=tmp_path / "throttle-usage.json",
        doc_budget=_DOC_BUDGET, batch_budget=_BATCH_BUDGET,
    )
    assert res_thr.documents[name].items[0].reason == "bedrock_throttled"

    res_bgt = execute_qualification_batch(
        sub_plan, pdfs, execute=True, bedrock_factory=lambda: _FakeBedrock([]),
        budget_state_path=tmp_path / "tight-usage.json",
        doc_budget=_DOC_BUDGET,
        batch_budget=Usage(calls=1, input_tokens=10, output_tokens=10, cost_usd=Decimal("0.000001")),
    )
    assert res_bgt.documents[name].items[0].reason == "budget_exceeded"
