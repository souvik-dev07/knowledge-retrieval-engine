# Phase 3 Slice 5 correctness and security

Baseline `bb869ced55315fbd193a8fbb47d107bdeb544d2a`. Spec 0009 remains Proposed.

## Verification and delivery

The baseline accepted “Air ingress prevents coolant pressure” from “Coolant pressure prevents air ingress.” Its overlap and number checks lost the subject, object and direction of the relation. Slice 5 now mints atoms only for verified coverage. Each atom binds an exact requirement to a complete group of source excerpts, a structured execution digest, or a deterministic comparison using verified operands. The model can order the offered excerpt atoms by ID. The server validates requirement and evidence bindings and requires every offered atom exactly once. Free-form factual text, duplicate IDs, changed entities, negation, units, causal changes and fabricated relationships fail validation. The deterministic fallback renders attributed source excerpts, actual structured values, the page limit and every unsupported requirement. The context packet omits an oversized complete group without sending a subset. [Claim minting](../../backend/src/phase3/synthesis.py#L111), [presentation validation](../../backend/src/phase3/synthesis.py#L206), [context packing](../../backend/src/phase3/context_packet.py#L20)

Slice 4 hands off the original contributing commit pointers while Slice 5 retains the original workspace pin. Final delivery checks the original authorization revision before and after reading live publication and tombstone state. Missing dependencies, replacement, deletion and revocation suppress claims, citations, and evidence. Settled usage survives a withheld answer. An unrelated publication can coexist with the pinned result when authorization and all contributing identities are unchanged. [Delivery fence](../../backend/src/phase3/slice5_retrieval.py#L130)

## Budget and timing

Retrieval and Titan receive the query deadline with the 2.5 second finishing reservation when synthesis is eligible. Synthesis starts only while that reservation is available and keeps the final 100 ms for validation and delivery. Each provider stage has one attempt in its own scope and also charges the shared query scope. Missing pricing or budget disables paid dispatch and a conflicting ledger configuration fails closed. Synthesis reserves up to 8,000 prompt tokens using the complete serialized request envelope and a conservative framing allowance, plus 600 output tokens. Known provider usage settles separately from uncertain reservations. Uncertain work counts against the same budget and is never added to confirmed totals. The bounded transport stops waiting at the deadline, discards late replies, and retains worker capacity for any still running call. Real SDK adapters require retries disabled. [Coordinator](../../backend/src/phase3/slice5_retrieval.py#L169), [ledger](../../backend/src/aws/payroll.py#L132), [transport deadline](../../backend/src/aws/provider_deadline.py), [synthesis reservation](../../backend/src/phase3/synthesis.py#L246)

The late provider may continue until its transport returns. A caller timeout cannot cancel that remote work, so an unconfirmed attempt remains conservatively charged. Local synchronous store operations are checked at stage and delivery boundaries.

## Offline qualification

```bash
cd backend
AWS_EC2_METADATA_DISABLED=true LAYA_ENABLED=false PYTHONPATH=.:src \
  .venv/bin/python -m scripts.qualify_phase3_slice5 \
  --archive ~/kre-pre-phase3-qual-ccea806 --out /tmp/slice5-qualification.json
```

The actual Slice 5 entry point replayed 64 original questions verbatim. Both runs produced byte-identical results. The replay verified 15,972 hydrated passages against archived canonical sources. Q44 remained the only answered case. Sixty-two cases returned insufficient evidence and one requested clarification. No frozen unanswerable case produced a claim. The frozen questions supplied no eligible narrative atoms for model presentation. Two independent source controls exercised the fixture adapter once each. A valid ID response preserved the attributed excerpt and a response with fabricated text fell back to the same verified excerpt. This measures the presentation and delivery contracts offline. Live-model accuracy was outside the run. [Per-case results](2026-12-16-phase3-slice5-verified-replay.json)

The frozen benchmark hash is `cd8c953df996669bf1b0b8b6d57ce319eb94b3543cebd4f2a87f86e5e6a16156`. The existing Slice 4 replay also reproduced its historical verified report byte for byte. LAYA stayed off, there were zero paid calls, and publication reused local artifacts without embedding requests.

The focused Phase 3 suite passed 89 tests. The full offline backend suite passed 508 tests and skipped `tests/phase_one/test_upload_and_extractor.py::test_e2e_upload_once_and_extract_from_s3`, which requires live AWS S3 and ODL Lambda.
