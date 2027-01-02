"""Configurable HTTP adapter for an external LAYA decision server (proposed laya-decision-v1)."""

from __future__ import annotations

import json
import math
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from src.kre_core.phase3.bedrock_planner import redact_sensitive_text

from .config import DECISION_PROTOCOL_VERSION, LayaConfig
from .contracts import (
    DecisionActionKind,
    DecisionErrorKind,
    DecisionRequest,
    DecisionResponse,
    ProposedAction,
)

__all__ = [
    "LayaDecisionProvider",
    "build_systemone_request",
    "estimate_systemone_question_tokens",
    "parse_decision_payload",
    "parse_systemone_response",
]

_SYSTEMONE_OVERHEAD_TOKENS = 16
_CHARS_PER_TOKEN_CONSERVATIVE = 3.0
_ALLOWED_ACTIONS = {a.value for a in DecisionActionKind}
_ACTION_CRITERIA: dict[str, str] = {
    "retrieve_narrative": "Retrieve relevant prose passages from authorized documents.",
    "retrieve_exact": "Look up an exact reference, identifier, or heading.",
    "execute_structured": "Execute a deterministic query on an authorized CSV or XLSX dataset.",
    "expand_missing_evidence": "Expand surrounding context for missing definitions or scope.",
    "stop_insufficient": "Stop because no authorized source appears likely to resolve the gap.",
    "request_clarification": "Ask the user to disambiguate the request.",
    "use_baseline": "Keep the current retrieved baseline without extra steps.",
}


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return math.ceil(len(text) / _CHARS_PER_TOKEN_CONSERVATIVE)


def estimate_systemone_question_tokens(payload: dict[str, Any]) -> int:
    """Return conservative worst-case per-question input token estimate for /v1/systemone.

    System-1 evaluates each question independently against state, so the binding cap
    applies to state tokens + longest question definition + framing overhead.
    """
    state_obj = payload.get("state")
    state_str = state_obj if isinstance(state_obj, str) else json.dumps(state_obj, ensure_ascii=False)
    state_toks = _est_tokens(state_str)
    questions = payload.get("questions") or {}
    max_q_toks = 0
    if isinstance(questions, dict):
        for q_def in questions.values():
            q_str = json.dumps(q_def, ensure_ascii=False) if not isinstance(q_def, str) else q_def
            max_q_toks = max(max_q_toks, _est_tokens(q_str))
    return state_toks + max_q_toks + _SYSTEMONE_OVERHEAD_TOKENS


def _build_systemone_payload(request: DecisionRequest, *, title_hint_limit: int | None) -> dict[str, Any]:
    """Construct /v1/systemone payload preserving ALL mandatory constraints (query, refs, caps, reqs)."""
    def _fmt_src(s: Any) -> str:
        hint = (s.title_hint or "").strip()
        if title_hint_limit is not None:
            hint = hint[:title_hint_limit].strip()
        caps = "/".join(s.capabilities) if s.capabilities else "none"
        label = f"{hint}, " if hint else ""
        return f"{s.ref} ({label}{s.source_format}, caps={caps})"

    src_summary = "; ".join(_fmt_src(s) for s in request.authorized_sources)
    state_parts = [f"Query: {request.query.strip()}"]
    if src_summary:
        state_parts.append(f"Authorized sources: {src_summary}.")
    if request.current_status:
        status_txt = request.current_status.strip()
        if title_hint_limit is not None and title_hint_limit == 0:
            status_txt = status_txt[:24]
        state_parts.append(f"Current status: {status_txt}.")
    if request.missing_requirements:
        state_parts.append(f"Missing requirements: {'; '.join(request.missing_requirements)}.")
    criteria = {
        k: v for k, v in _ACTION_CRITERIA.items()
        if k in request.available_capabilities
    } or dict(_ACTION_CRITERIA)
    questions: dict[str, Any] = {
        "should_continue": {
            "type": "noul",
            "instructions": "Should KRE perform additional authorized retrieval or execution before answering?",
        },
        "action": {
            "type": "choice",
            "instructions": "Select the single best next KRE routing action.",
            "criteria": criteria,
        },
    }
    for s in request.authorized_sources:
        hint = (s.title_hint or "").strip()
        if title_hint_limit is not None:
            hint = hint[:title_hint_limit].strip()
        label = f"{hint}, " if hint else ""
        questions[f"source_{s.ref}"] = {
            "type": "noul",
            "instructions": f"Is authorized source {s.ref} ({label}{s.source_format}) relevant?",
        }
    return {"state": " ".join(state_parts), "questions": questions}


def build_systemone_request(
    request: DecisionRequest,
    *,
    max_input_tokens: int | None = None,
) -> dict[str, Any]:
    """Translate a typed DecisionRequest into /v1/systemone, reducing only decorative hints if needed.

    Never silently drops query text, authorized source refs/capabilities, missing requirements,
    or candidate action definitions.
    """
    payload = _build_systemone_payload(request, title_hint_limit=None)
    if max_input_tokens is None or estimate_systemone_question_tokens(payload) <= max_input_tokens:
        return payload
    for hint_lim in (32, 16, 0):
        reduced = _build_systemone_payload(request, title_hint_limit=hint_lim)
        if estimate_systemone_question_tokens(reduced) <= max_input_tokens:
            return reduced
    return reduced


def parse_systemone_response(
    raw_text: str,
    request: DecisionRequest,
    *,
    provider_name: str,
    latency_ms: float,
    status_code: int | None = None,
) -> DecisionResponse:
    """Parse a live Laya System-1 (/v1/systemone) response into the shared DecisionResponse contract."""
    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return DecisionResponse(
            provider_name=provider_name, provider_kind="local_laya",
            latency_ms=latency_ms, attempts=1, error_kind=DecisionErrorKind.INVALID_JSON,
            error_detail="malformed_systemone_json", raw_status_code=status_code,
        )
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answers"), dict):
        return DecisionResponse(
            provider_name=provider_name, provider_kind="local_laya",
            latency_ms=latency_ms, attempts=1, error_kind=DecisionErrorKind.INVALID_SCHEMA,
            error_detail="missing_systemone_answers_dict", raw_status_code=status_code,
        )
    answers = parsed["answers"]
    act_obj = answers.get("action")
    if not isinstance(act_obj, dict) or not isinstance(act_obj.get("choice"), str):
        return DecisionResponse(
            provider_name=provider_name, provider_kind="local_laya",
            latency_ms=latency_ms, attempts=1, error_kind=DecisionErrorKind.INVALID_SCHEMA,
            error_detail="missing_systemone_action_choice", raw_status_code=status_code,
        )
    raw_choice = act_obj["choice"].strip()
    if raw_choice not in _ALLOWED_ACTIONS:
        return DecisionResponse(
            provider_name=provider_name, provider_kind="local_laya",
            latency_ms=latency_ms, attempts=1, error_kind=DecisionErrorKind.INVALID_ACTION,
            error_detail=f"unknown_systemone_action:{raw_choice}", raw_status_code=status_code,
        )
    sc_obj = answers.get("should_continue") or {}
    sc_val = sc_obj.get("noul")
    should_continue = bool(sc_val) if isinstance(sc_val, bool) else (float(sc_val) >= 0.5 if isinstance(sc_val, (int, float)) else True)
    scored_refs: list[tuple[float, str]] = []
    for s in request.authorized_sources:
        so = answers.get(f"source_{s.ref}")
        if isinstance(so, dict) and isinstance(so.get("noul"), (int, float)):
            prob = float(so["noul"])
            if prob >= 0.5:
                scored_refs.append((prob, s.ref))
    scored_refs.sort(key=lambda t: t[0], reverse=True)
    selected_refs = tuple(ref for _, ref in scored_refs[:4])
    conf = float(act_obj.get("answer_confidence") or act_obj.get("confidence") or 0.0)
    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    dropped_tok = int(usage.get("state_tokens_dropped", 0) or 0)
    truncated = bool(usage.get("truncated", False))
    if truncated or dropped_tok > 0:
        return DecisionResponse(
            provider_name=provider_name,
            provider_kind="local_laya",
            protocol_version=request.protocol_version or DECISION_PROTOCOL_VERSION,
            model_id=str(parsed.get("model") or "convaiinnovations/laya"),
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=0.0,
            attempts=1,
            retries=0,
            usage_source="provider_reported",
            error_kind=DecisionErrorKind.OVERSIZED_PAYLOAD,
            error_detail=f"systemone_server_truncated:dropped={dropped_tok}",
            raw_status_code=status_code,
        )
    server_ms = float(parsed.get("server_latency_ms") or latency_ms)
    action_kind = DecisionActionKind(raw_choice)
    actions = (
        ProposedAction(
            action=action_kind,
            source_refs=selected_refs,
            requirement_ids=tuple(request.unresolved_requirements[:4]),
            capability=raw_choice,
            justification=f"systemone_choice={raw_choice},conf={conf:.3f},server_ms={server_ms:.1f}",
        ),
    )
    stop_reason = "" if should_continue else f"systemone_stop_noul={sc_val}"
    return DecisionResponse(
        provider_name=provider_name,
        provider_kind="local_laya",
        protocol_version=request.protocol_version or DECISION_PROTOCOL_VERSION,
        should_continue=should_continue,
        proposed_actions=actions,
        stop_reason=stop_reason,
        model_id=str(parsed.get("model") or "convaiinnovations/laya"),
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_ms=latency_ms,
        cost_usd=0.0,
        attempts=1,
        retries=0,
        usage_source="provider_reported" if usage else "none",
        raw_status_code=status_code,
    )


def parse_decision_payload(
    raw_text: str,
    *,
    expected_protocol: str,
    provider_name: str,
    provider_kind: str,
    model_id: str,
    in_tok: int,
    out_tok: int,
    latency_ms: float,
    cost_usd: float,
    attempts: int,
    retries: int,
    usage_source: str,
    status_code: int | None = None,
) -> DecisionResponse:
    """Parse and validate a raw JSON decision payload into a typed DecisionResponse."""
    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return DecisionResponse(
            provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
            model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
            latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
            usage_source=usage_source,  # type: ignore[arg-type]
            error_kind=DecisionErrorKind.INVALID_JSON, error_detail="malformed_json_response",
            raw_status_code=status_code,
        )
    if not isinstance(parsed, dict):
        return DecisionResponse(
            provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
            model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
            latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
            usage_source=usage_source,  # type: ignore[arg-type]
            error_kind=DecisionErrorKind.INVALID_SCHEMA, error_detail="response_must_be_json_object",
            raw_status_code=status_code,
        )
    proto = str(parsed.get("protocol_version") or "").strip()
    if proto != expected_protocol:
        return DecisionResponse(
            provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
            protocol_version=proto, model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
            latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
            usage_source=usage_source,  # type: ignore[arg-type]
            error_kind=DecisionErrorKind.UNSUPPORTED_PROTOCOL,
            error_detail=f"unsupported_protocol:{proto or 'missing'}",
            raw_status_code=status_code,
        )
    if "should_continue" not in parsed or not isinstance(parsed["should_continue"], bool):
        return DecisionResponse(
            provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
            protocol_version=proto, model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
            latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
            usage_source=usage_source,  # type: ignore[arg-type]
            error_kind=DecisionErrorKind.INVALID_SCHEMA, error_detail="missing_or_invalid_should_continue",
            raw_status_code=status_code,
        )
    raw_actions = parsed.get("proposed_actions")
    if not isinstance(raw_actions, list):
        return DecisionResponse(
            provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
            protocol_version=proto, model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
            latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
            usage_source=usage_source,  # type: ignore[arg-type]
            error_kind=DecisionErrorKind.INVALID_SCHEMA, error_detail="missing_or_invalid_proposed_actions",
            raw_status_code=status_code,
        )
    actions: list[ProposedAction] = []
    for item in raw_actions:
        if not isinstance(item, dict):
            return DecisionResponse(
                provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
                protocol_version=proto, model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
                usage_source=usage_source,  # type: ignore[arg-type]
                error_kind=DecisionErrorKind.INVALID_SCHEMA, error_detail="action_entry_must_be_object",
                raw_status_code=status_code,
            )
        raw_kind = str(item.get("action") or "").strip()
        if raw_kind not in _ALLOWED_ACTIONS:
            return DecisionResponse(
                provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
                protocol_version=proto, model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
                usage_source=usage_source,  # type: ignore[arg-type]
                error_kind=DecisionErrorKind.INVALID_ACTION, error_detail=f"unknown_action:{raw_kind or 'empty'}",
                raw_status_code=status_code,
            )
        src_refs = item.get("source_refs") or []
        req_ids = item.get("requirement_ids") or []
        if not isinstance(src_refs, list) or not isinstance(req_ids, list):
            return DecisionResponse(
                provider_name=provider_name, provider_kind=provider_kind,  # type: ignore[arg-type]
                protocol_version=proto, model_id=model_id, input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency_ms, cost_usd=cost_usd, attempts=attempts, retries=retries,
                usage_source=usage_source,  # type: ignore[arg-type]
                error_kind=DecisionErrorKind.INVALID_SCHEMA, error_detail="source_refs_and_requirement_ids_must_be_lists",
                raw_status_code=status_code,
            )
        actions.append(
            ProposedAction(
                action=DecisionActionKind(raw_kind),
                source_refs=tuple(str(x).strip() for x in src_refs if str(x).strip()),
                requirement_ids=tuple(str(x).strip() for x in req_ids if str(x).strip()),
                capability=str(item.get("capability") or "").strip(),
                query_reformulation=str(item.get("query_reformulation") or "").strip(),
                justification=str(item.get("justification") or "").strip()[:300],
            )
        )
    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    if usage_source == "provider_reported":
        # Never let untrusted model JSON override provider-reported billed token usage.
        r_in, r_out, r_usage_src = in_tok, out_tok, usage_source
    else:
        r_in = int(usage.get("input_tokens", in_tok) or in_tok)
        r_out = int(usage.get("output_tokens", out_tok) or out_tok)
        r_usage_src = "provider_reported" if (usage and ("input_tokens" in usage or "output_tokens" in usage)) else usage_source
    return DecisionResponse(
        provider_name=provider_name,
        provider_kind=provider_kind,  # type: ignore[arg-type]
        protocol_version=proto,
        should_continue=bool(parsed["should_continue"]),
        proposed_actions=tuple(actions),
        stop_reason=str(parsed.get("stop_reason") or "").strip()[:200],
        model_id=str(parsed.get("model_id") or model_id),
        input_tokens=r_in,
        output_tokens=r_out,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        attempts=attempts,
        retries=retries,
        usage_source=r_usage_src,  # type: ignore[arg-type]
        raw_status_code=status_code,
    )


class LayaDecisionProvider:
    """Single-attempt HTTP client for a separately started LAYA server (no hidden retries)."""

    name = "laya"

    def __init__(self, config: LayaConfig) -> None:
        self._cfg = config

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Protocol-Version": self._cfg.laya_protocol_version,
        }
        if "ngrok" in self._cfg.laya_server_url.lower():
            hdrs["ngrok-skip-browser-warning"] = "true"
        if self._cfg.laya_auth_token:
            hdrs["Authorization"] = f"Bearer {self._cfg.laya_auth_token}"
        return hdrs

    def _is_systemone(self) -> bool:
        return self._cfg.laya_server_url.strip().rstrip("/").endswith("/v1/systemone")

    def _origin_url(self) -> str:
        raw = self._cfg.laya_server_url.strip().rstrip("/")
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme and parsed.netloc:
            return f"{parsed.scheme}://{parsed.netloc}"
        return raw

    def _decision_url(self) -> str:
        raw = self._cfg.laya_server_url.strip().rstrip("/")
        if raw.endswith("/v1/systemone") or raw.endswith("/v1/decision"):
            return raw
        return f"{raw}/v1/decision"

    def health_check(self) -> tuple[bool, str]:
        base = self._origin_url()
        if not base:
            return False, "laya_server_url_not_configured"
        req = urllib.request.Request(f"{base}/health", headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=max(0.2, self._cfg.laya_connect_timeout_s)) as resp:
                code = int(getattr(resp, "status", 200))
                if 200 <= code < 300:
                    return True, f"http_{code}"
                return False, f"http_{code}"
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            if code in {401, 403}:
                return False, f"auth_failed_http_{code}"
            return False, f"http_{code}"
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            return False, redact_sensitive_text(f"unavailable:{type(exc).__name__}", max_len=120)

    def decide(self, request: DecisionRequest) -> DecisionResponse:
        if not self._cfg.laya_server_url.strip():
            return DecisionResponse(
                provider_name=self.name, provider_kind="local_laya",
                protocol_version=self._cfg.laya_protocol_version,
                error_kind=DecisionErrorKind.SERVER_UNAVAILABLE, error_detail="laya_server_url_not_configured",
            )
        is_sys1 = self._is_systemone()
        wire_obj = (
            build_systemone_request(request, max_input_tokens=self._cfg.laya_max_input_tokens)
            if is_sys1
            else request.to_wire_dict()
        )
        if is_sys1:
            est_tok = estimate_systemone_question_tokens(wire_obj)
            if est_tok > self._cfg.laya_max_input_tokens:
                return DecisionResponse(
                    provider_name=self.name, provider_kind="local_laya",
                    protocol_version=self._cfg.laya_protocol_version,
                    error_kind=DecisionErrorKind.OVERSIZED_PAYLOAD,
                    error_detail=f"systemone_input_tokens_exceeded:{est_tok}>{self._cfg.laya_max_input_tokens}",
                )
        payload_bytes = json.dumps(wire_obj, ensure_ascii=False).encode("utf-8")
        if len(payload_bytes) > self._cfg.laya_max_request_bytes:
            return DecisionResponse(
                provider_name=self.name, provider_kind="local_laya",
                protocol_version=self._cfg.laya_protocol_version,
                error_kind=DecisionErrorKind.OVERSIZED_PAYLOAD,
                error_detail=f"request_bytes_exceeded:{len(payload_bytes)}>{self._cfg.laya_max_request_bytes}",
            )
        req = urllib.request.Request(
            self._decision_url(),
            data=payload_bytes,
            headers=self._headers(),
            method="POST",
        )
        timeout = max(0.2, min(self._cfg.laya_response_timeout_s, max(0.2, request.remaining_deadline_ms / 1000.0)))
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = int(getattr(resp, "status", 200))
                body_bytes = resp.read(self._cfg.laya_max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            code = exc.code
            exc.close()
            if code in {401, 403}:
                return DecisionResponse(
                    provider_name=self.name, provider_kind="local_laya",
                    protocol_version=self._cfg.laya_protocol_version,
                    latency_ms=ms, attempts=1, error_kind=DecisionErrorKind.AUTH_FAILED,
                    error_detail=f"http_{code}", raw_status_code=code,
                )
            return DecisionResponse(
                provider_name=self.name, provider_kind="local_laya",
                protocol_version=self._cfg.laya_protocol_version,
                latency_ms=ms, attempts=1, error_kind=DecisionErrorKind.SERVER_UNAVAILABLE,
                error_detail=f"http_{code}", raw_status_code=code,
            )
        except (socket.timeout, TimeoutError) as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return DecisionResponse(
                provider_name=self.name, provider_kind="local_laya",
                protocol_version=self._cfg.laya_protocol_version,
                latency_ms=ms, attempts=1, error_kind=DecisionErrorKind.TIMEOUT,
                error_detail=type(exc).__name__,
            )
        except (urllib.error.URLError, OSError) as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if isinstance(getattr(exc, "reason", None), (socket.timeout, TimeoutError)):
                return DecisionResponse(
                    provider_name=self.name, provider_kind="local_laya",
                    protocol_version=self._cfg.laya_protocol_version,
                    latency_ms=ms, attempts=1, error_kind=DecisionErrorKind.TIMEOUT,
                    error_detail="url_timeout",
                )
            return DecisionResponse(
                provider_name=self.name, provider_kind="local_laya",
                protocol_version=self._cfg.laya_protocol_version,
                latency_ms=ms, attempts=1, error_kind=DecisionErrorKind.SERVER_UNAVAILABLE,
                error_detail=redact_sensitive_text(f"connection_failed:{type(exc).__name__}", max_len=160),
            )

        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if len(body_bytes) > self._cfg.laya_max_response_bytes:
            return DecisionResponse(
                provider_name=self.name, provider_kind="local_laya",
                protocol_version=self._cfg.laya_protocol_version,
                latency_ms=ms, attempts=1, error_kind=DecisionErrorKind.OVERSIZED_PAYLOAD,
                error_detail=f"response_bytes_exceeded:>{self._cfg.laya_max_response_bytes}",
                raw_status_code=status_code,
            )
        raw_text = body_bytes.decode("utf-8", errors="replace")
        if is_sys1:
            return parse_systemone_response(
                raw_text, request, provider_name=self.name,
                latency_ms=ms, status_code=status_code,
            )
        return parse_decision_payload(
            raw_text,
            expected_protocol=self._cfg.laya_protocol_version or DECISION_PROTOCOL_VERSION,
            provider_name=self.name,
            provider_kind="local_laya",
            model_id="laya-local",
            in_tok=0,
            out_tok=0,
            latency_ms=ms,
            cost_usd=0.0,
            attempts=1,
            retries=0,
            usage_source="none",
            status_code=status_code,
        )
