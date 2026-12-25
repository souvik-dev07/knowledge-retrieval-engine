"""Synthetic Dense crowd-out and authorized Knowledge Map widening controls."""
import pytest

from phase3.contracts import Slice3QueryRequest
from phase3.embedding_seam import SavedVectorQueryEmbedder
from phase3.semantic_candidates import semantic_candidate_packet
from phase3.slice3_retrieval import Slice3Retriever
from test_slice3_retrieval import _auth, _build_env, _publish_pdf_with_dense, _unit_vec


@pytest.mark.parametrize("disable_soft_discovery", [True, False])
def test_dense_decoys_do_not_crowd_out_lexical_rank_one_or_widened_source(tmp_path, disable_soft_discovery):
    commits, knowledge, lexical, dense, cache, pipeline, boundary = _build_env(tmp_path)
    query = "When did the regional observatory open?"
    try:
        for i in range(12):
            doc = f"decoy-{i:02d}"
            body = f"Archive catalog {i} stores weather plates and historical measurement logs."
            _publish_pdf_with_dense(
                pipeline, tmp_path / "docs", cache, workspace_id="ws_1", doc_id=doc,
                filename=f"{doc}.pdf", md=f"# Observatory\n\n{body}",
                blocks=[{"id": "h", "type": "heading", "level": 1, "page": 1, "content": "Observatory",
                         "status": "evidence"},
                        {"id": "p", "type": "paragraph", "page": 1, "content": body, "status": "evidence"}],
                vectors_by_substring={}, default_vec=_unit_vec(40),
            )
        answer = "The regional observatory opened in 1999."
        for workspace, doc, vector in (("ws_1", "z-answer", _unit_vec(10)),
                                       ("ws_foreign", "foreign", _unit_vec(40))):
            _publish_pdf_with_dense(
                pipeline, tmp_path / workspace, cache, workspace_id=workspace, doc_id=doc,
                filename=f"{doc}.pdf", md=answer,
                blocks=[{"id": "p", "type": "paragraph", "page": 2, "content": answer, "status": "evidence"}],
                vectors_by_substring={}, default_vec=vector,
            )
        from phase2.indexing.lexical_contracts import LexicalIndexConfig
        generations = {p.document_id: p.bm25_generation for p in commits.list_active_pointers("ws_1")}
        raw_lexical = lexical.search(LexicalIndexConfig(), "ws_1", query, limit=12,
                                     generation_by_document=generations)
        assert raw_lexical[0].document == "z-answer"
        retriever = Slice3Retriever(
            commits, knowledge, lexical, boundary, dense=dense,
            embedder=SavedVectorQueryEmbedder({query: _unit_vec(40)}),
            disable_soft_discovery=disable_soft_discovery,
        )
        result = retriever.execute(_auth("ws_1"), Slice3QueryRequest(query=query, route="dense"))
        decision = result.route_decisions[0]
        ranked = [h.document_id for h in result.candidate_hits]
        assert "foreign" not in ranked and all(e.document_id != "foreign" for e in result.evidence)
        assert "z-answer" in ranked[:10]
        assert ranked.index("z-answer") <= 1, "Lexical rank one must compete with Dense rank one, not rank thirteen"
        assert any(e.document_id == "z-answer" for e in result.evidence)
        packet = semantic_candidate_packet(result.plan.requirements[0], result.evidence)
        assert any(e.document_id == "z-answer" for e, _ in packet)
        assert decision.dense_searched and decision.bm25_searched
        assert decision.effective_route == "dense_with_bm25_fallback"
        assert "dense_claim_support_missing" in decision.fallback_reasons
        assert result.telemetry.hydrated_anchors <= 24
        assert result.telemetry.embedding_attempts == 0
        if disable_soft_discovery:
            assert decision.wider_pass_document_ids == ()
        else:
            assert "z-answer" not in decision.first_pass_document_ids
            assert "z-answer" in decision.wider_pass_document_ids
            assert result.telemetry.fallback_used

        # The same fallback cannot widen past an explicit user scope.
        scoped = retriever.execute(
            _auth("ws_1"), Slice3QueryRequest(query=query, route="dense", document_ids=("decoy-00",)))
        assert {h.document_id for h in scoped.candidate_hits} <= {"decoy-00"}
        assert {e.document_id for e in scoped.evidence} <= {"decoy-00"}
        assert scoped.route_decisions[0].wider_pass_document_ids == ()
    finally:
        dense.close()
        commits.close()
        knowledge.close()
