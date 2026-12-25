"""50+ source controlled ablation, with actual publication, BM25 and hydration."""
from statistics import mean

from phase3.contracts import Slice2QueryRequest, Slice3QueryRequest
from phase3.slice3_retrieval import Slice3Retriever
from test_slice2_retrieval import _publish_pdf, _setup_env, _auth

# These independent synthetic source topics are not production or benchmark data.
TOPICS = ("acoustic", "thermal", "hydraulic", "optic", "pneumatic", "ultrasonic",
          "magnetic", "vibration", "pressure", "humidity", "salinity", "conductivity",
          "voltage", "current", "frequency", "torque", "vacuum", "flow", "level",
          "density", "oxygen", "ozone", "carbon", "particle", "moisture",
          "luminosity", "radiation", "strain", "turbidity", "spectral")


def test_map_on_off_full_scope_60_overlapping_documents(tmp_path, monkeypatch):
    pipeline, commits, knowledge, lexical, boundary, s2 = _setup_env(tmp_path)
    gold = {}
    scope = set()

    def publish(ws, doc, heading, body):
        _publish_pdf(pipeline, tmp_path / "docs", workspace_id=ws,
                     doc_id=doc, filename=f"{doc}.pdf",
                     md=f"# {heading}\n\n{body}",
                     blocks=[
                         {"id": "h", "type": "heading", "level": 1, "content": heading, "page": 1, "status": "evidence"},
                         {"id": "b", "type": "paragraph", "content": body, "page": 1, "status": "evidence"},
                     ])

    try:
        for i, subject in enumerate(TOPICS):
            truth, decoy = f"record-{i:02d}", f"outline-{i:02d}"
            # Golden content is carried by the body, not dependent on title
            # matching. Several topical headings intentionally mislead.
            heading = f"Workshop record {i}"
            sentence = f"The {subject} monitor must undergo calibration every {10+i} days."
            query = f"How often does the {subject} monitor need calibration?"
            publish("ws_1", truth, heading, sentence)
            publish("ws_1", decoy, f"{subject} monitor calibration",
                    f"Historical {subject} monitor calibration logs were archived; the manual index records serial numbers.")
            scope.update((truth, decoy))
            gold[query] = (truth, sentence)
        # The most compelling matching body appears in another workspace;
        # another is tombstoned. Neither is in the authorized search universe.
        query = next(iter(gold))
        body = gold[query][1]
        publish("ws_2", "foreign-strong", "Acoustic monitor calibration", body)
        publish("ws_1", "revoked-strong", "Acoustic monitor calibration", body)
        boundary.record_source_tombstone("ws_1", "revoked-strong", "user-1")

        searches = []
        original = lexical.search
        def spy(*args, **kwargs):
            searches.append(set(kwargs["generation_by_document"]))
            return original(*args, **kwargs)
        monkeypatch.setattr(lexical, "search", spy)

        scores = {}
        for mode in (False, True):
            engine = Slice3Retriever(commits, knowledge, lexical, boundary, enable_map_ranking=mode)
            ranks, hydrated = [], []
            for question, (target, sentence) in gold.items():
                searches.clear()
                result = engine.execute(_auth("ws_1"), Slice3QueryRequest(query=question, route="bm25"))
                assert result.route_decisions
                assert all(set(d.first_pass_document_ids) == scope for d in result.route_decisions)
                assert all(not d.wider_pass_document_ids for d in result.route_decisions)
                assert searches and searches[0] == scope
                assert all(searched <= scope for searched in searches)
                if not mode:
                    assert all(searched == scope for searched in searches)
                assert all(hit.document_id in scope for hit in result.candidate_hits)
                assert all(ev.document_id in scope for ev in result.evidence)
                rank = next((r for r, hit in enumerate(result.candidate_hits, 1)
                             if hit.document_id == target), None)
                ranks.append(rank)
                hydrated.append(any(ev.document_id == target and sentence in ev.text for ev in result.evidence))
            scores[mode] = (sum(r is not None and r <= 10 for r in ranks),
                            mean((1/r if r else 0) for r in ranks), sum(hydrated))
            scoped = engine.execute(_auth("ws_1"), Slice3QueryRequest(query=query, route="bm25",
                                                                      document_ids=("outline-00",)))
            assert set(scoped.route_decisions[0].first_pass_document_ids) == {"outline-00"}
            assert all(h.document_id=="outline-00" for h in scoped.candidate_hits)
        searches.clear()
        s2.execute(_auth("ws_1"), Slice2QueryRequest(query=query))
        assert searches and all(searched == scope for searched in searches)
        print(f"Authorized documents: {len(scope)}; unseen synthetic queries: {len(gold)}; "
              f"map-off Recall@10 count, MRR, hydrated count = {scores[False]}; "
              f"map-on = {scores[True]}")
        assert scores[False][0] > 0
        assert scores[True][0] >= scores[False][0]
        assert scores[True][2] >= scores[False][2]
    finally:
        commits.close()
        knowledge.close()
