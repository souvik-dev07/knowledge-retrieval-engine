"""Semantic failure presentation must preserve telemetry, claims and scope."""
from decimal import Decimal

import pytest
from aws.payroll import Usage, UsageLedger
from phase3.slice5_retrieval import Slice5Retriever, _reported_semantic_gap
from phase3.semantic_verifier import BoundedSemanticVerifier
from phase3.synthesis_contracts import Slice5QueryRequest
from test_separate_semantic_budget import environment, FakeSemantic, PER_QUERY, REQUEST
from test_literal_fragment_scope import native_child
from test_slice2_retrieval import _auth, _setup_env, _publish_pdf


def verify(env, fake, limit=PER_QUERY, request=REQUEST):
    ledger = UsageLedger()
    engine = Slice5Retriever(*env, ledger=ledger, query_budget=limit,
                             semantic_verifier=BoundedSemanticVerifier(fake, ledger=ledger))
    return engine.execute(_auth('ws_1'), request)


@pytest.mark.parametrize('mode,reason,diagnostic,calls', [
    ('reject', 'proof_rejected', 'provider_verdict', 1),
    ('failure', 'semantic_provider_failure', 'provider_error_uncertain', 1),
    ('budget', 'semantic_budget', 'budget_denied', 0),
])
def test_real_query_preserves_failure_reason(tmp_path, mode, reason, diagnostic, calls):
    fake = FakeSemantic()
    fake.raise_first = mode == 'failure'
    result = verify(environment(tmp_path), fake,
                    Usage(calls=0,input_tokens=0,output_tokens=0,cost_usd=Decimal(0))
                    if mode == 'budget' else PER_QUERY)
    assert result.status == 'insufficient_evidence'
    assert not result.claims and not result.citations
    assert result.coverage[0].status == 'missing'
    assert result.coverage[0].reason == reason
    assert reason in result.rendered_answer
    assert result.telemetry.semantic_decisions['req-1']['reason'] == diagnostic
    assert fake.calls == calls


def test_missing_query_budget_is_not_a_proof_rejection(tmp_path):
    fake = FakeSemantic()
    result = verify(environment(tmp_path), fake, None)
    assert result.coverage[0].reason == 'semantic_budget'
    assert fake.calls == 0


def test_real_no_hits_distinct_from_proof_rejection(tmp_path):
    fake = FakeSemantic()
    result = verify(environment(tmp_path), fake, request=Slice5QueryRequest(
        query='Why did zebras disappear?', route='bm25', allow_synthesis=False))
    assert not result.candidate_hits and not result.evidence
    assert result.coverage[0].reason == 'not_found'
    assert not result.claims and fake.calls == 0


def test_ranked_literal_is_not_admitted_as_proof(tmp_path):
    pipeline, commits, kmap, lexical, boundary, _ = _setup_env(tmp_path)
    text = 'The industrial kiln begins operation when'
    _, _, blocks = native_child(text)
    assert len(blocks) == 1 and blocks[0]['proof_scope'] == 'literal_only'
    _publish_pdf(pipeline, tmp_path / 'docs', workspace_id='ws_1', doc_id='kiln', filename='kiln.pdf',
                 md=text, blocks=[{**blocks[0], 'status': 'evidence'}])
    fake = FakeSemantic()
    result = verify((commits,kmap,lexical,boundary), fake)
    assert result.candidate_hits
    assert result.coverage[0].reason == 'retrieved_not_admitted'
    assert not result.claims and fake.calls == 0


@pytest.mark.parametrize('detail', ['deadline_before_dispatch','deadline_after_response','provider_deadline_uncertain'])
def test_timeout_distinguished(detail):
    assert _reported_semantic_gap(detail) == 'semantic_timeout'
