"""Bounded, fail-closed semantic verification over canonical evidence only."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from typing import Any, Literal, Protocol

from aws.payroll import BudgetExceeded, Pricing, Scope, Usage, UsageLedger
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

_FENCED_JSON_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_THROTTLE_CODES = frozenset({"ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException", "429"})
_UNCERTAINTY_SYMBOL_RE = re.compile(r"(?:±|\+/-)")
_UNCERTAINTY_WORDS = frozenset({"uncertainty", "margin", "std", "stddev"})
_TABLE_GENERIC_VALUE_WORDS = frozenset({"score", "value", "rating", "figure", "number"})
_CLAUSE_NEG_WORDS = frozenset({"not", "never", "without", "cannot", "can't", "don't", "doesn't", "isn't", "neither", "nor"})


class SemanticVerificationError(RuntimeError):
    """Structured non-content error metadata for semantic verifier failures."""

    def __init__(
        self,
        error_kind: Literal["provider_error", "throttled", "timeout", "parse_error", "truncated_response", "schema_error"],
        *,
        stop_reason: str | None = None,
        provider_code: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        super().__init__(error_kind)
        self.error_kind = error_kind
        self.stop_reason = stop_reason
        self.provider_code = provider_code
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


def _table_header_text(table_text: str) -> str:
    """Extract only the table header line (canonical 'Headers: ...' or markdown '| ... |').

    Never returns data rows so wrong-row or wrong-column values cannot borrow another row's label.
    """
    for line in table_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Headers:"):
            return stripped
        if stripped.startswith("|") and not re.fullmatch(r"[\|\s:-]+", stripped):
            return stripped
        if stripped.startswith("Row "):
            return ""
    return ""


def _select_primary_passage(
    req: Requirement,
    candidate: HydratedEvidence,
) -> tuple[EvidencePassage | None, str]:
    """Select the single most relevant primary passage without merging unrelated rows/passages."""
    primaries = [p for p in candidate.passages if p.role == "primary" and p.text.strip()]
    if not primaries:
        return None, ""
    table_header = ""
    for p in primaries:
        hdr = _table_header_text(p.text)
        if hdr:
            table_header = hdr
            break
    if len(primaries) == 1:
        return primaries[0], table_header
    req_nums = set(re.findall(r"(?<![A-Za-z0-9])[+−-]?\d+(?:\.\d+)?%?", req.text))
    substantive = [t for t in req.terms if len(t) >= 2 and t not in _NL_STOP]
    req_entities = tuple(e.casefold() for e in req.entity_constraints)

    best_idx = 0
    best_score: tuple[int, int, int, int, int] = (-1, -1, -1, -1, 0)
    for idx, p in enumerate(primaries):
        # Strip shared 'Headers:' prefix AND serialization 'Row N:' metadata so Row 1
        # never wins via headers and 'Row 2:' never inflates numeric match scores.
        body_lines = [
            re.sub(r"^Row\s+\d+:\s*", "", ln)
            for ln in p.text.splitlines()
            if not ln.strip().startswith("Headers:")
        ]
        body_text = "\n".join(body_lines).strip() or p.text
        p_low = normalized(body_text)
        p_nums = set(re.findall(r"(?<![A-Za-z0-9])[+−-]?\d+(?:\.\d+)?%?", body_text))
        ent_hits = sum(1 for e in req_entities if _entity_present(e, p_low))
        qual_hits = sum(1 for q in req.qualifiers if _qualifier_present(q, p_low))
        num_hits = sum(1 for n in req_nums if n in p_nums)
        term_hits = sum(1 for t in substantive if _stem_match(t, p_low))
        # Explicit entity and qualifier constraints strictly outrank numeric matches.
        score = (ent_hits, qual_hits, num_hits, term_hits, -idx)
        if score > best_score:
            best_score = score
            best_idx = idx
    return primaries[best_idx], table_header


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, safely stripping a single surrounding markdown code fence."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty_response")
    if fenced := _FENCED_JSON_RE.match(raw):
        raw = fenced.group(1).strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("non_object_json")
    return data

from .contracts import CitationRef, EvidencePassage, HydratedEvidence
from .planner import Requirement
from .support import (
    _CROSS_REF_RE,
    _META_DISCUSSION_RE,
    _NEG_WORDS,
    _NL_STOP,
    _STRICT_CODE_RE,
    _entity_present,
    _non_circular_causal_explanation,
    _qualifier_present,
    _requested_metric,
    _stem_match,
    normalized,
)

SemanticVerdict = Literal["supported", "contradicted", "insufficient", "ambiguous"]
SemanticPolarity = Literal["affirmative", "negative", "neutral"]
_NUMERIC_WORDS_RE = re.compile(r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)
_QUANTITY_FILLER = frozenset({"how", "many", "much", "what", "the", "are", "is", "default", "permitted", "allowed", "maximum", "minimum"})


def _valid_token_count(value: Any) -> int | None:
    """Accept only strict non-negative integers; reject bool, float, str, None, and negatives."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


@dataclass(frozen=True)
class SemanticProviderResult:
    """Trusted provider envelope separating usage metadata from untrusted model JSON."""

    payload: dict[str, Any]
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None


class SemanticVerdictResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    verdict: SemanticVerdict
    supporting_span: str = ""
    claimed_entity: str = ""
    claimed_predicate: str = ""
    polarity: SemanticPolarity = "affirmative"
    causal_relation_present: bool = False


class SemanticVerifierClient(Protocol):
    def verify(self, *, question: str, evidence_text: str) -> SemanticProviderResult | dict[str, Any]: ...


DEFAULT_MAX_OUTPUT_TOKENS = 512


def build_semantic_prompt(question: str, evidence_text: str) -> str:
    """Single prompt builder shared by dispatch and conservative input-token reservation."""
    return (
        "Verify strictly whether the canonical evidence entails the question. "
        "Reply ONLY with JSON matching: "
        "{\"verdict\": \"supported|contradicted|insufficient|ambiguous\", "
        "\"supporting_span\": \"short exact verbatim quote (one sentence or table row)\", "
        "\"claimed_entity\": \"...\", \"claimed_predicate\": \"...\", "
        "\"polarity\": \"affirmative|negative|neutral\", \"causal_relation_present\": true|false}. "
        "Use polarity \"neutral\" when verdict is \"insufficient\" or \"ambiguous\".\n\n"
        f"Question: {question}\nCanonical Evidence: {evidence_text}"
    )


class BedrockSemanticVerifierClient:
    """Feature-flagged Bedrock Converse adapter for bounded semantic verification."""

    def __init__(
        self,
        bedrock_client: Any,
        model_id: str = "apac.amazon.nova-lite-v1:0",
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> None:
        self._bedrock = bedrock_client
        self._model_id = model_id
        self._max_output_tokens = int(max_output_tokens)

    def verify(self, *, question: str, evidence_text: str) -> SemanticProviderResult:
        prompt = build_semantic_prompt(question, evidence_text)
        try:
            resp = self._bedrock.converse(
                modelId=self._model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": self._max_output_tokens, "temperature": 0.0},
            )
        except TimeoutError as exc:
            raise SemanticVerificationError("timeout", provider_code=type(exc).__name__) from exc
        except Exception as exc:
            err_resp = getattr(exc, "response", None) or {}
            err_meta = err_resp.get("Error") if isinstance(err_resp, dict) else None
            code = (
                str(err_meta.get("Code"))
                if isinstance(err_meta, dict) and err_meta.get("Code")
                else type(exc).__name__
            )
            kind: Literal["timeout", "throttled", "provider_error"]
            if code in _THROTTLE_CODES or "throttl" in code.lower() or "toomanyrequests" in code.lower():
                kind = "throttled"
            elif "timeout" in code.lower() or "timedout" in type(exc).__name__.lower():
                kind = "timeout"
            else:
                kind = "provider_error"
            raise SemanticVerificationError(kind, provider_code=code) from exc

        # Capture trusted provider usage and stop reason exclusively from provider metadata BEFORE parsing.
        usage = resp.get("usage") if isinstance(resp, dict) else None
        in_tok = _valid_token_count(usage.get("inputTokens")) if isinstance(usage, dict) else None
        out_tok = _valid_token_count(usage.get("outputTokens")) if isinstance(usage, dict) else None
        stop_raw = resp.get("stopReason") if isinstance(resp, dict) else None
        stop_reason = stop_raw if isinstance(stop_raw, str) else None

        if stop_reason == "max_tokens":
            raise SemanticVerificationError(
                "truncated_response",
                stop_reason=stop_reason,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

        try:
            text = resp["output"]["message"]["content"][0]["text"]
            data = _parse_json_object(text)
        except Exception as exc:
            raise SemanticVerificationError(
                "parse_error",
                stop_reason=stop_reason,
                provider_code=type(exc).__name__,
                input_tokens=in_tok,
                output_tokens=out_tok,
            ) from exc

        return SemanticProviderResult(
            payload=data,
            input_tokens=in_tok,
            output_tokens=out_tok,
            stop_reason=stop_reason,
        )


class BoundedSemanticVerifier:
    """Optional lightweight semantic verifier that never accepts an LLM verdict without canonical validation."""

    def __init__(
        self,
        client: SemanticVerifierClient,
        *,
        ledger: UsageLedger,
        scope_id: str = "semantic_verifier",
        budget: Usage | None = None,
        pricing: Pricing | None = None,
        min_interval_s: float = 0.0,
        max_throttle_retries: int = 0,
        backoff_base_s: float = 0.5,
    ) -> None:
        self._client = client
        self._ledger = ledger
        self._scope_id = scope_id
        self._budget = budget or Usage(calls=50, input_tokens=100_000, output_tokens=10_000, cost_usd=Decimal("0.05"))
        self._pricing = pricing or Pricing(Decimal("0.06"), Decimal("0.24"))
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._max_throttle_retries = max(0, int(max_throttle_retries))
        self._backoff_base_s = max(0.0, float(backoff_base_s))
        self._last_dispatch_monotonic: float | None = None
        self.last_error: dict[str, Any] | None = None

    def _record_error(
        self,
        *,
        error_kind: str,
        stop_reason: str | None = None,
        provider_code: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        validation_errors: list[dict[str, Any]] | None = None,
    ) -> None:
        meta: dict[str, Any] = {
            "error_kind": error_kind,
            "stop_reason": stop_reason,
            "provider_code": provider_code,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if validation_errors:
            meta["validation_errors"] = validation_errors
        self.last_error = meta
        logger.warning(
            "semantic_verifier.error error_kind=%s provider_code=%s stop_reason=%s input_tokens=%s output_tokens=%s validation_errors=%s",
            error_kind, provider_code, stop_reason, input_tokens, output_tokens, validation_errors,
        )

    def _classify_budget_exceeded(
        self,
        scope: Scope,
        parent_scope: Scope | None,
        reservation: Usage,
    ) -> str:
        def _fits(snap: Any) -> bool:
            committed = snap.confirmed + snap.uncertain + snap.reserved + reservation
            return committed.fits(snap.limit)

        gs = self._ledger.global_snapshot()
        if gs is not None and gs.blocked:
            return "ledger_blocked_global"
        if parent_scope is not None:
            try:
                ps = self._ledger.snapshot(parent_scope)
                if ps.blocked:
                    return "ledger_blocked_parent"
                if not _fits(ps):
                    return "budget_exceeded_query"
            except KeyError:
                pass
        if gs is not None and not _fits(gs):
            return "budget_exceeded_global"
        try:
            cs = self._ledger.snapshot(scope)
            if cs.blocked:
                return "ledger_blocked_verifier"
        except KeyError:
            pass
        return "budget_exceeded"

    def verify_with_telemetry(
        self,
        req: Requirement,
        candidate: HydratedEvidence,
        workspace_id: str | None,
        *,
        deadline: float | None = None,
        parent_scope: Scope | None = None,
    ) -> tuple[HydratedEvidence | None, SemanticVerdict, Usage, Usage, float]:
        t0 = time.monotonic()
        self.last_error = None
        if deadline is not None and t0 >= deadline:
            return None, "insufficient", Usage(), Usage(), 0.0
        primary, table_header = _select_primary_passage(req, candidate)
        if primary is None or not primary.text.strip():
            return None, "insufficient", Usage(), Usage(), 0.0

        is_table_candidate = str(getattr(candidate.evidence_type, "value", candidate.evidence_type)) == "table"
        verifier_evidence_text = (
            f"{table_header}\n{primary.text}"
            if (is_table_candidate and table_header and table_header not in primary.text)
            else primary.text
        )

        if parent_scope is not None:
            scope = Scope(parent_scope.workspace_id, f"{parent_scope.job_id}:{self._scope_id}")
        else:
            scope = Scope(workspace_id or "default", self._scope_id)
        try:
            self._ledger.snapshot(scope)
        except KeyError:
            self._ledger.configure(scope, self._budget, parent=parent_scope)

        # Conservative UTF-8 byte-based upper bound over the exact prompt (+ framing slack)
        # so dense tokenization never exceeds reservation and blocks the shared ledger.
        prompt_bytes = len(build_semantic_prompt(req.text, verifier_evidence_text).encode("utf-8"))
        est_in = max(64, prompt_bytes + 64)
        client_max_out = int(getattr(self._client, "_max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS))
        reservation = self._pricing.usage(est_in, client_max_out)
        confirmed_usage = Usage()
        uncertain_usage = Usage()
        provider_in: int | None = None
        provider_out: int | None = None
        stop_reason: str | None = None
        payload: dict[str, Any] = {}
        attempt = 0
        while True:
            if self._min_interval_s > 0.0 and self._last_dispatch_monotonic is not None:
                wait_s = self._min_interval_s - (time.monotonic() - self._last_dispatch_monotonic)
                if wait_s > 0.0:
                    if deadline is not None and time.monotonic() + wait_s >= deadline:
                        self._record_error(error_kind="deadline_exceeded")
                        return None, "insufficient", confirmed_usage, uncertain_usage, (time.monotonic() - t0) * 1000.0
                    time.sleep(wait_s)
            ticket = None
            actual = None
            try:
                ticket = self._ledger._reserve(scope, reservation)
                self._last_dispatch_monotonic = time.monotonic()
                raw = self._client.verify(question=req.text, evidence_text=verifier_evidence_text)
                if isinstance(raw, SemanticProviderResult):
                    payload = raw.payload
                    provider_in = _valid_token_count(raw.input_tokens)
                    provider_out = _valid_token_count(raw.output_tokens)
                    stop_reason = raw.stop_reason if isinstance(raw.stop_reason, str) else None
                elif isinstance(raw, dict):
                    # Untrusted dict never supplies trusted provider usage or stop_reason.
                    payload = raw
                    provider_in = None
                    provider_out = None
                    stop_reason = None
                else:
                    raise SemanticVerificationError("parse_error", provider_code=type(raw).__name__)

                if provider_in is not None and provider_out is not None:
                    actual = self._pricing.usage(provider_in, provider_out)
                    confirmed_usage = confirmed_usage + actual
                else:
                    # Missing or invalid provider usage MUST settle as uncertain, never estimated confirmed.
                    actual = None
                    uncertain_usage = uncertain_usage + reservation
                    self._record_error(
                        error_kind="missing_provider_usage",
                        stop_reason=stop_reason,
                        input_tokens=provider_in,
                        output_tokens=provider_out,
                    )
                break
            except BudgetExceeded:
                self._record_error(
                    error_kind=self._classify_budget_exceeded(scope, parent_scope, reservation),
                )
                return None, "insufficient", confirmed_usage, uncertain_usage, (time.monotonic() - t0) * 1000.0
            except SemanticVerificationError as exc:
                e_in = _valid_token_count(exc.input_tokens)
                e_out = _valid_token_count(exc.output_tokens)
                self._record_error(
                    error_kind=exc.error_kind,
                    stop_reason=exc.stop_reason,
                    provider_code=exc.provider_code,
                    input_tokens=e_in,
                    output_tokens=e_out,
                )
                if e_in is not None and e_out is not None:
                    actual = self._pricing.usage(e_in, e_out)
                    confirmed_usage = confirmed_usage + actual
                    return None, "insufficient", confirmed_usage, uncertain_usage, (time.monotonic() - t0) * 1000.0
                uncertain_usage = uncertain_usage + reservation
                if exc.error_kind == "throttled" and attempt < self._max_throttle_retries:
                    delay_s = self._backoff_base_s * (2 ** attempt)
                    if deadline is None or time.monotonic() + delay_s < deadline:
                        if delay_s > 0.0:
                            time.sleep(delay_s)
                        attempt += 1
                        continue
                return None, "insufficient", confirmed_usage, uncertain_usage, (time.monotonic() - t0) * 1000.0
            except Exception as exc:
                self._record_error(error_kind="provider_error", provider_code=type(exc).__name__)
                uncertain_usage = uncertain_usage + reservation
                return None, "insufficient", confirmed_usage, uncertain_usage, (time.monotonic() - t0) * 1000.0
            finally:
                if ticket is not None:
                    self._ledger._settle(scope, ticket, actual)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if deadline is not None and time.monotonic() >= deadline:
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
        try:
            parsed = SemanticVerdictResponse.model_validate(payload)
        except Exception as exc:
            sanitized: list[dict[str, Any]] | None = None
            errs_fn = getattr(exc, "errors", None)
            if callable(errs_fn):
                sanitized = [
                    {"loc": list(err.get("loc", ())), "type": str(err.get("type", "unknown"))}
                    for err in errs_fn()
                ]
            self._record_error(
                error_kind="schema_error",
                provider_code=type(exc).__name__,
                stop_reason=stop_reason,
                input_tokens=provider_in,
                output_tokens=provider_out,
                validation_errors=sanitized,
            )
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        if parsed.verdict != "supported":
            return None, parsed.verdict, confirmed_usage, uncertain_usage, elapsed_ms

        span = parsed.supporting_span.strip()
        if not span:
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        idx = primary.text.find(span)
        if idx < 0:
            norm_primary = normalized(primary.text)
            norm_span = normalized(span)
            if not norm_span or norm_span not in norm_primary:
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
            idx = 0
            span_end = len(primary.text)
            span_text = primary.text
        else:
            span_end = idx + len(span)
            span_text = primary.text[idx:span_end]

        span_low = normalized(span_text)

        if _CROSS_REF_RE.search(span_text) or _META_DISCUSSION_RE.search(span_text):
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        asks_causal = req.intent == "cause" or bool(re.search(r"\b(?:why|causes?|caused|reason\s+for)\b", req.text, re.I))
        if asks_causal:
            if not parsed.causal_relation_present:
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
            if not _non_circular_causal_explanation(span_text, req.terms):
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
            # Reject mismatched effect predicates (e.g. "starts" when query asks why something fails)
            pred_low = parsed.claimed_predicate.casefold().strip()
            if pred_low and any(w in pred_low.split() for w in ("start", "starts", "started", "boot", "boots", "schedule")):
                if not any(_stem_match(t, span_low) for t in ("fail", "crash", "error", "stop")):
                    return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        req_entities = tuple(e.casefold() for e in req.entity_constraints)
        if req_entities and not all(_entity_present(e, span_low) for e in req_entities):
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
        if parsed.claimed_entity and req_entities:
            ce_low = parsed.claimed_entity.casefold()
            if not any(_entity_present(e, ce_low) or _entity_present(ce_low, e) for e in req_entities):
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
        req_codes = {m.group(1).casefold() for e in req.entity_constraints for m in _STRICT_CODE_RE.finditer(e)}
        if req_codes:
            span_codes = {m.group(1).casefold() for m in _STRICT_CODE_RE.finditer(span_text)}
            if span_codes and not span_codes <= req_codes:
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        heading_ctx = " ".join(p.text for p in candidate.passages if p.role == "parent_section").casefold()
        if not all(_qualifier_present(q, span_low) or (heading_ctx and _qualifier_present(q, heading_ctx)) for q in req.qualifiers):
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        # Numeric/quantity queries MUST bind a number/count word AND the requested metric/target noun (e.g. timeout != interval, retries != tasks)
        is_quantity = req.intent == "numeric" or bool(re.match(r"^(?:how many|how much)\b", req.text.strip(), re.I))
        if is_quantity:
            if not _NUMERIC_WORDS_RE.search(span_text):
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
            metric = _requested_metric(req)
            if metric and not _stem_match(metric, span_low):
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
            is_table_ev = str(getattr(candidate.evidence_type, "value", candidate.evidence_type)) == "table"
            has_unc_sym = bool(_UNCERTAINTY_SYMBOL_RE.search(span_text))
            req_nouns = [
                t for t in req.terms
                if len(t) >= 3
                and t not in _NL_STOP
                and t not in _QUANTITY_FILLER
                and not (has_unc_sym and t in _UNCERTAINTY_WORDS)
                and not (is_table_ev and t in _TABLE_GENERIC_VALUE_WORDS)
            ]
            # Use only the candidate span plus the table header line (NEVER other data rows)
            # so a wrong-row or wrong-column value can never borrow another row's label.
            match_ctx = f"{span_low} {normalized(table_header or _table_header_text(primary.text))}" if is_table_ev else span_low
            if req_nouns and not all(_stem_match(n, match_ctx) for n in req_nouns):
                return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        # Distinguish clause-level negation ("not", "never", "without") from noun-label qualifiers ("no system prompt").
        is_table_ev = str(getattr(candidate.evidence_type, "value", candidate.evidence_type)) == "table"
        if is_table_ev:
            for no_label in re.finditer(r"\bno\s+([a-z0-9]+(?:\s+[a-z0-9]+)?)\b", req.text.casefold()):
                phrase = f"no {no_label.group(1)}"
                if phrase not in span_low:
                    return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
        req_neg = any(t in _CLAUSE_NEG_WORDS for t in req.terms) or (
            not is_table_ev and any(t in _NEG_WORDS for t in req.terms)
        )
        expected_pol: SemanticPolarity = "negative" if req_neg else "affirmative"
        if parsed.polarity != expected_pol:
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms
        if not req_neg and re.search(r"\b(?:no\s+evidence|cannot\s+determine|not\s+applicable|unverified|cannot|can't|does\s+not|doesn't|do\s+not|don't|is\s+not|are\s+not|never)\b", span_low):
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        substantive = [t for t in req.terms if len(t) >= 3 and t not in _NL_STOP]
        if substantive and not any(_stem_match(t, span_low) or (heading_ctx and _stem_match(t, heading_ctx)) for t in substantive):
            return None, "insufficient", confirmed_usage, uncertain_usage, elapsed_ms

        c = primary.citation
        if workspace_id is not None and c.start is not None and c.end is not None:
            loc = {
                "document_id": c.document_id, "publication_id": c.publication_id,
                "source_version": c.source_version, "published_version": c.published_version,
                "artifact_sha256": c.artifact_sha256, "page": c.page, "block_id": c.block_id,
                "start": c.start + idx, "end": c.start + span_end,
                "line_start": c.line_start, "line_end": c.line_end,
                "offset_start": c.offset_start, "offset_end": c.offset_end,
                "row_index": c.row_index, "col_index": c.col_index,
                "cell_coordinates": c.cell_coordinates,
                "passage_sha256": sha256(span_text.encode()).hexdigest(),
            }
            cit_id = sha256(json.dumps([workspace_id, loc], sort_keys=True).encode()).hexdigest()
            part = EvidencePassage(
                text=span_text, role="primary", grid_verified=primary.grid_verified,
                citation=CitationRef(citation_id=cit_id, **loc),
            )
        else:
            part = primary

        verified_ev = candidate.model_copy(
            update={
                "text": part.text,
                "citations": (part.citation,),
                "passages": (part,),
            }
        )
        return verified_ev, "supported", confirmed_usage, uncertain_usage, elapsed_ms

    def verify(
        self,
        req: Requirement,
        candidate: HydratedEvidence,
        workspace_id: str | None,
    ) -> tuple[HydratedEvidence | None, SemanticVerdict]:
        ev, verdict, _, _, _ = self.verify_with_telemetry(req, candidate, workspace_id)
        return ev, verdict
