"""Separate qualification metrics for verified delivery, graceful degradation, and bounded recovery.

Never alters frozen benchmark scorers, never counts tentative answers or source guidance
as verified grounded successes, and reports factual correctness separately from confidence labeling.
"""

from __future__ import annotations

from typing import Any, Sequence

__all__ = ["compute_degradation_metrics"]


def compute_degradation_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate explicit epistemic delivery, guidance granularity, and reconciled recovery metrics.

    Expected optional keys per row:
      delivery_state: str (one of AnswerDeliveryState values)
      verified_correct: bool (strict grounded correctness)
      partial_correct: bool
      factually_correct: bool (independent factual truth; disclaimers never make wrong answers right)
      guidance_hit: bool (legacy alias for document-level guidance hit)
      guidance_doc_hit: bool
      guidance_page_hit: bool
      guidance_passage_hit: bool
      recovery_used: bool
      recovery_returned_interpretation: bool
      recovery_factually_correct: bool
      recovery_calls: int
      recovery_input_tokens: int
      recovery_output_tokens: int
      recovery_cost_usd: float
      recovery_latency_ms: float
    """
    n = len(rows)
    if n == 0:
        return {
            "total": 0,
            "verified_grounded_accuracy": 0.0,
            "partial_answer_accuracy": 0.0,
            "unverified_factual_accuracy": 0.0,
            "source_guidance_accuracy": 0.0,
            "source_guidance_doc_accuracy": 0.0,
            "source_guidance_page_accuracy": 0.0,
            "source_guidance_passage_accuracy": 0.0,
            "useful_response_rate": 0.0,
            "recovery_attempted_count": 0,
            "recovery_attempted_rate": 0.0,
            "recovery_returned_count": 0,
            "recovery_actual_correct_count": 0,
            "recovery_actual_correct_rate": 0.0,
            "false_confidence_rate": 0.0,
            "delivery_state_counts": {},
            "fallback_calls": 0,
            "fallback_tokens": 0,
            "fallback_cost_usd": 0.0,
            "fallback_latency_ms": 0.0,
        }

    state_counts: dict[str, int] = {}
    ver_ok = ver_total = ver_wrong = 0
    part_ok = part_total = 0
    unv_ok = unv_wrong = unv_total = 0
    guid_doc_ok = guid_page_ok = guid_pass_ok = guid_total = 0
    useful = 0
    rec_used = rec_returned = rec_correct = 0
    fb_calls = fb_toks = 0
    fb_cost = fb_ms = 0.0

    for r in rows:
        st = str(r.get("delivery_state") or "insufficient_evidence")
        state_counts[st] = state_counts.get(st, 0) + 1
        vc = bool(r.get("verified_correct"))
        pc = bool(r.get("partial_correct"))
        g_doc = bool(r.get("guidance_doc_hit") if "guidance_doc_hit" in r else r.get("guidance_hit"))
        g_page = bool(r.get("guidance_page_hit"))
        g_pass = bool(r.get("guidance_passage_hit"))
        fact_ok = bool(r.get("factually_correct") if "factually_correct" in r else (vc or pc))

        if st == "verified_answer":
            ver_total += 1
            if vc:
                ver_ok += 1
                useful += 1
            else:
                ver_wrong += 1
        elif st == "partial_answer":
            part_total += 1
            if pc or vc:
                part_ok += 1
                useful += 1
        elif st == "unverified_interpretation":
            # Disclaimers NEVER turn a wrong answer into a correct one; factual accuracy tracked separately.
            unv_total += 1
            if fact_ok:
                unv_ok += 1
                useful += 1
            else:
                unv_wrong += 1
        elif st == "source_guidance":
            guid_total += 1
            if g_doc:
                guid_doc_ok += 1
                useful += 1
            if g_page:
                guid_page_ok += 1
            if g_pass:
                guid_pass_ok += 1

        if r.get("recovery_used"):
            rec_used += 1
            if r.get("recovery_returned_interpretation") or st in {"verified_answer", "partial_answer", "unverified_interpretation"}:
                rec_returned += 1
            if bool(r.get("recovery_factually_correct") if "recovery_factually_correct" in r else fact_ok):
                rec_correct += 1

        fb_calls += int(r.get("recovery_calls") or 0)
        fb_toks += int(r.get("recovery_input_tokens") or 0) + int(r.get("recovery_output_tokens") or 0)
        fb_cost += float(r.get("recovery_cost_usd") or 0.0)
        fb_ms += float(r.get("recovery_latency_ms") or 0.0)

    doc_acc = round(guid_doc_ok / guid_total, 4) if guid_total else 0.0
    return {
        "total": n,
        "verified_grounded_accuracy": round(ver_ok / n, 4),
        "verified_correct_count": ver_ok,
        "verified_emitted_count": ver_total,
        "partial_answer_accuracy": round(part_ok / part_total, 4) if part_total else 0.0,
        "unverified_emitted_count": unv_total,
        "unverified_factually_correct_count": unv_ok,
        "unverified_factually_wrong_count": unv_wrong,
        "unverified_factual_accuracy": round(unv_ok / unv_total, 4) if unv_total else 0.0,
        "source_guidance_accuracy": doc_acc,
        "source_guidance_doc_accuracy": doc_acc,
        "source_guidance_page_accuracy": round(guid_page_ok / guid_total, 4) if guid_total else 0.0,
        "source_guidance_passage_accuracy": round(guid_pass_ok / guid_total, 4) if guid_total else 0.0,
        "useful_response_rate": round(useful / n, 4),
        "recovery_attempted_count": rec_used,
        "recovery_attempted_rate": round(rec_used / n, 4),
        "recovery_returned_count": rec_returned,
        "recovery_actual_correct_count": rec_correct,
        "recovery_actual_correct_rate": round(rec_correct / rec_used, 4) if rec_used else 0.0,
        "false_confidence_rate": round(ver_wrong / ver_total, 4) if ver_total else 0.0,
        "delivery_state_counts": state_counts,
        "fallback_calls": fb_calls,
        "fallback_tokens": fb_toks,
        "fallback_cost_usd": round(fb_cost, 6),
        "fallback_latency_ms": round(fb_ms, 2),
    }
