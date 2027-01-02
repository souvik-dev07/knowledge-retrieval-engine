import logging
import os
from src.api.kre5_mode import kre5_enabled
from pathlib import Path
from typing import Any

from src.schemas.contracts.boundary import QueryExecutionOutcome, CachedQueryResult
from src.schemas.models import QueryRequest

logger = logging.getLogger(__name__)


def build_phase3_retriever(
    store_root: Path | str,
    *,
    boundary_repo: Any = None,
    embedder: Any = None,
    enable_live_titan: bool | None = None,
    titan_client: Any = None,
    enable_semantic_verifier: bool | None = None,
    semantic_verifier_client: Any = None,
) -> Any:
    """Construct a real Slice5Retriever wired to persisted Phase 2/3 stores."""
    from aws.payroll import UsageLedger
    from phase2.datasets import DatasetRegistry, JsonlDatasetProvider
    from phase2.embedding.titan import TitanEmbeddingClient, TitanEmbeddingConfig
    from phase2.indexing import BM25LexicalIndexStore, QdrantDenseIndexStore
    from phase2.knowledge_map import KnowledgeMapStore
    from phase2.pipeline import PublicationCommitStore
    from phase3.embedding_seam import SavedVectorQueryEmbedder, TitanQueryEmbedder
    from phase3.slice5_retrieval import DEFAULT_SHARED_QUERY_BUDGET, Slice5Retriever
    from src.db.workspace_boundary_repo import get_workspace_boundary_repo

    root = Path(store_root)
    root.mkdir(parents=True, exist_ok=True)
    commits_path = root / "commits.db" if (root / "commits.db").exists() and not (root / "commits.sqlite").exists() else root / "commits.sqlite"
    kmap_path = root / "knowledge_map.sqlite" if (root / "knowledge_map.sqlite").exists() and not (root / "kmap.sqlite").exists() else root / "kmap.sqlite"
    commits = PublicationCommitStore(commits_path)
    knowledge = KnowledgeMapStore(kmap_path)
    lexical = BM25LexicalIndexStore(path=root / "bm25")
    datasets = DatasetRegistry(root / "datasets.sqlite")
    provider = JsonlDatasetProvider(datasets)
    qdrant_dir = root / "qdrant"
    dense = QdrantDenseIndexStore(path=qdrant_dir) if qdrant_dir.exists() else None
    live_titan = (
        enable_live_titan
        if enable_live_titan is not None
        else os.getenv("PHASE3_ENABLE_LIVE_TITAN", "").lower() == "true"
    )
    from phase3.provider_budget import shared_provider_ledger

    shared_ledger = shared_provider_ledger(root)
    if embedder is None:
        if titan_client is not None or live_titan:
            titan = TitanEmbeddingClient(
                bedrock_client=titan_client,
                config=TitanEmbeddingConfig(max_attempts=1),
            )
            embedder = TitanQueryEmbedder(
                titan,
                ledger=shared_ledger,
                query_budget=DEFAULT_SHARED_QUERY_BUDGET,
            )
        else:
            cache_json = root / "titan_query_cache.json"
            if cache_json.is_file():
                import json
                raw_cache = json.loads(cache_json.read_text(encoding="utf-8"))
                if isinstance(raw_cache, dict):
                    embedder = SavedVectorQueryEmbedder.from_verified_cache(raw_cache)
    sem_enabled = (
        enable_semantic_verifier
        if enable_semantic_verifier is not None
        else os.getenv("PHASE3_ENABLE_SEMANTIC_VERIFIER", "").lower() == "true"
    )
    sem_verifier = None
    if sem_enabled:
        from phase3.semantic_verifier import BedrockSemanticVerifierClient, BoundedSemanticVerifier

        client_obj = semantic_verifier_client
        is_live_client = client_obj is None
        if client_obj is None:
            from aws.infra import AWSClient
            from botocore.config import Config
            from config import settings
            client_obj = BedrockSemanticVerifierClient(
                AWSClient(config=Config(read_timeout=10, connect_timeout=5, retries={"max_attempts": 1})).bedrock(),
                model_id=getattr(settings, "PROD_LLM_MODEL", "apac.amazon.nova-lite-v1:0"),
            )
        min_interval_s = float(os.getenv("PHASE3_SEMANTIC_MIN_INTERVAL_S", "1.5" if is_live_client else "0.0"))
        max_throttle_retries = int(os.getenv("PHASE3_SEMANTIC_MAX_THROTTLE_RETRIES", "1" if is_live_client else "0"))
        sem_verifier = BoundedSemanticVerifier(
            client_obj,
            ledger=shared_ledger,
            min_interval_s=min_interval_s,
            max_throttle_retries=max_throttle_retries,
        )
    boundary = boundary_repo or get_workspace_boundary_repo()
    return Slice5Retriever(
        commits,
        knowledge,
        lexical,
        boundary,
        dense=dense,
        embedder=embedder,
        dataset_provider=provider,
        ledger=shared_ledger,
        query_budget=DEFAULT_SHARED_QUERY_BUDGET,
        semantic_verifier=sem_verifier,
    )


def build_production_execution_engine(
    *,
    store_root: Path | str | None = None,
    boundary_repo: Any = None,
    query_service: Any = None,
) -> Any:
    """Build ProductionExecutionEngine with Phase 3 Slice5Retriever when configured."""
    if kre5_enabled():
        from src.api.kre5_adapter import Kre5BoundaryExecutionEngine, build_kre5_service
        return Kre5BoundaryExecutionEngine(build_kre5_service(boundary_repo))
    configured = store_root or os.getenv("PHASE3_STORE_DIR") or os.getenv("KRE_PHASE3_STORE_DIR")
    if configured:
        retriever = build_phase3_retriever(configured, boundary_repo=boundary_repo)
        return ProductionExecutionEngine(query_service=query_service, slice5_retriever=retriever)
    return ProductionExecutionEngine(query_service=query_service)

class ProductionExecutionEngine:
    """Production execution engine adapter for the boundary delivery gate."""

    def __init__(self, query_service: Any = None, slice5_retriever: Any = None):
        self.query_service = query_service
        self.slice5_retriever = slice5_retriever

    def validate_cached_result(
        self,
        cached: CachedQueryResult,
        auth_context: Any,
        table_store: Any = None,
    ) -> bool:
        """Ensure cached hits cannot bypass Phase 3 authorization or committed publication state."""
        if self.slice5_retriever is None:
            return True
        if auth_context is None:
            return False
        try:
            self.slice5_retriever._slice4._access_revision(auth_context)
            with self.slice5_retriever.commits.pinned_workspace_pointers(
                auth_context.authorized_workspace_id
            ) as pointers:
                if not self.slice5_retriever.commits.publications_are_current(
                    auth_context.authorized_workspace_id, pointers
                ):
                    return False
                by_doc = {p.document_id: p for p in pointers}
                for s_id, _ in cached.dependent_source_versions:
                    ptr = by_doc.get(s_id)
                    if ptr is None:
                        return False
                    if self.slice5_retriever.boundary.has_tombstone(
                        auth_context.authorized_workspace_id, "source", s_id
                    ):
                        return False
                for cit in cached.citations:
                    ptr = by_doc.get(cit.source_id)
                    if ptr is None:
                        return False
                    if cit.source_version_digest and ptr.source_version != cit.source_version_digest:
                        return False
                    if cit.published_version and ptr.published_version != cit.published_version:
                        return False
            return True
        except Exception:
            return False

    def _execute_phase3(
        self,
        workspace_id: str,
        query_text: str,
        *,
        auth_context: Any,
        route: str = "adaptive",
        surviving: list[str],
        tombstoned: list[str],
    ) -> QueryExecutionOutcome:
        from phase3.synthesis_contracts import Slice5QueryRequest
        from src.schemas.contracts.boundary import (
            CitationItem,
            StorageUnavailableError,
            WorkspaceAccessDeniedError,
        )
        from src.schemas.contracts.envelope import TrustedAuthContext
        from src.schemas.contracts.location import DocumentLocation, TableLocation, TextLineLocation

        if not isinstance(auth_context, TrustedAuthContext) or auth_context.authorized_workspace_id != workspace_id:
            raise WorkspaceAccessDeniedError("Authenticated TrustedAuthContext required for Phase 3 execution")

        try:
            res = self.slice5_retriever.execute(
                auth_context,
                Slice5QueryRequest(query=query_text, route=route),
            )
        except FileNotFoundError:
            raise
        if res.status == "unavailable":
            raise StorageUnavailableError("Phase 3 retrieval stores unavailable")

        status = "SUCCESS" if res.status in {"answered", "supported", "partial"} else "INSUFFICIENT_COVERAGE"
        ans = res.rendered_answer or "I couldn't find any relevant passages in the workspace documents matching your query."
        citations: list[CitationItem] = []
        seen_docs = list(surviving)
        tomb_set = set(tombstoned)
        for idx, ev in enumerate(res.claim_evidence or res.evidence):
            if ev.document_id in tomb_set:
                continue
            if ev.document_id not in seen_docs:
                seen_docs.append(ev.document_id)
            cit = ev.citations[0] if getattr(ev, "citations", ()) else None
            block_id = cit.block_id if cit is not None else getattr(ev, "block_id", None)
            if getattr(ev, "evidence_type", None) == "table":
                loc = TableLocation(table_id=ev.document_id, row_id=str(cit.row_index or block_id or "1") if cit else (block_id or "1"))
            elif cit is not None and cit.page is None and cit.line_start is not None:
                loc = TextLineLocation(
                    line_start=cit.line_start,
                    line_end=cit.line_end or cit.line_start,
                    offset_start=cit.offset_start,
                    offset_end=cit.offset_end,
                    block_id=block_id,
                )
            else:
                page_num = cit.page if (cit is not None and cit.page is not None) else (ev.pages[0] if getattr(ev, "pages", ()) else 1)
                loc = DocumentLocation(page=max(1, int(page_num)), element_id=block_id or ev.evidence_id)
            citations.append(
                CitationItem(
                    evidence_id=ev.evidence_id or f"ev_{idx + 1}",
                    source_id=ev.document_id,
                    source_version=1,
                    publication_id=cit.publication_id if cit is not None else None,
                    source_version_digest=cit.source_version if cit is not None else None,
                    published_version=cit.published_version if cit is not None else None,
                    canonical_digest=cit.artifact_sha256 if cit is not None else None,
                    snippet=(ev.text or "")[:2048] or f"Data from {ev.document_id}",
                    location=loc,
                )
            )
        structured_payload = None
        outcome_res_val = None
        outcome_op = None
        for sr in res.structured_results:
            if sr.document_id not in tomb_set and sr.document_id not in seen_docs:
                seen_docs.append(sr.document_id)
            if sr.status == "supported":
                outcome_op = sr.operation
                outcome_res_val = sr.scalar_value
                structured_payload = sr.model_dump(mode="json")
                if not any(c.source_id == sr.document_id for c in citations):
                    citations.append(
                        CitationItem(
                            evidence_id=f"{sr.document_id}:{sr.result_digest[:16]}",
                            source_id=sr.document_id,
                            source_version=1,
                            publication_id=sr.lineage[0].publication_id if sr.lineage else None,
                            source_version_digest=sr.source_version,
                            published_version=sr.published_version,
                            canonical_digest=sr.artifact_id,
                            snippet=f"{sr.operation} on {sr.document_id}"[:2048],
                            location=TableLocation(table_id=sr.document_id, row_id=sr.sheet_id or sr.block_id or "schema"),
                            structured_payload=structured_payload,
                            result_value=sr.scalar_value,
                            operator=sr.operation,
                        )
                    )
        is_det = bool(res.structured_results) and not res.claims
        tel = res.telemetry
        return QueryExecutionOutcome(
            execution_id=res.execution_id,
            status=status,
            answer=ans,
            citations=tuple(citations),
            surviving_source_ids=tuple(seen_docs),
            tombstoned_source_ids=tuple(tombstoned),
            token_usage={
                "input_tokens": tel.total_confirmed_input_tokens,
                "output_tokens": tel.total_confirmed_output_tokens,
            },
            execution_type="deterministic" if is_det else "grounded",
            generation_calls=tel.total_provider_calls,
            result_value=str(outcome_res_val) if outcome_res_val is not None else None,
            operator=str(outcome_op) if outcome_op is not None else None,
            structured_payload=structured_payload,
        )

    def execute_query(
        self,
        workspace_id: str,
        query_text: str,
        is_aggregate: bool = False,
        descriptor: Any = None,
        table_store: Any = None,
        auth_context: Any = None,
        route: str = "adaptive",
    ) -> QueryExecutionOutcome:
        return self.recompute_query(
            workspace_id=workspace_id,
            query=query_text,
            descriptor=descriptor,
            table_store=table_store,
            auth_context=auth_context,
            route=route,
        )

    def recompute_query(
        self,
        workspace_id: str,
        query: Any,
        descriptor: Any = None,
        table_store: Any = None,
        auth_context: Any = None,
        route: str = "adaptive",
    ) -> QueryExecutionOutcome:
        from src.schemas.contracts.boundary import (
            CitationItem,
            QueryExecutionOutcome,
            StorageUnavailableError,
        )
        from src.schemas.contracts.location import DocumentLocation, TableLocation

        import re

        query_text = str(query)
        q_lower = query_text.lower()
        is_aggregate = bool(re.search(r"\b(sum|total|aggregate|count|average|earliest|latest|min|max)\b", q_lower))

        surviving: list[str] = []
        tombstoned: list[str] = []
        tables: list[str] = []

        # 1. Recheck pinned snapshot sources for tombstones
        if table_store and hasattr(table_store, "get_snapshot"):
            try:
                snap_id = getattr(descriptor, "snapshot_id", "snap_default")
                snapshot = table_store.get_snapshot(workspace_id, snap_id)
                active_sources = snapshot.source_versions if snapshot else ()
                for s_id, _ in active_sources:
                    if table_store.has_tombstone(workspace_id, "source", s_id):
                        tombstoned.append(s_id)
                    else:
                        surviving.append(s_id)
            except Exception as e:
                logger.warning("Tombstone check on snapshot failed: %s", e)

        # 2. Recheck active table sources in workspace for tombstones
        try:
            from db.table_store import get_shared_table_store
            store = get_shared_table_store()
            tables = store.list_tables(workspace_id)
            for tid in tables:
                ver = store.get_active_version(tid, workspace_id)
                t_meta = store.get_table(tid, workspace_id, version=ver)
                doc_id = t_meta.document_id if (t_meta and t_meta.document_id) else tid
                is_tomb = False
                if table_store and hasattr(table_store, "has_tombstone"):
                    if table_store.has_tombstone(workspace_id, "source", doc_id) or table_store.has_tombstone(workspace_id, "source", tid):
                        is_tomb = True
                if is_tomb:
                    if doc_id not in tombstoned:
                        tombstoned.append(doc_id)
                    if tid not in tombstoned:
                        tombstoned.append(tid)
                else:
                    if doc_id not in surviving:
                        surviving.append(doc_id)
                    if tid not in surviving:
                        surviving.append(tid)
        except Exception as e:
            logger.warning("Tombstone check on table store failed: %s", e)

        # 3. Recheck boundary sources in workspace for tombstones
        if table_store and hasattr(table_store, "list_sources"):
            try:
                for src in table_store.list_sources(workspace_id):
                    if table_store.has_tombstone(workspace_id, "source", src.source_id):
                        if src.source_id not in tombstoned:
                            tombstoned.append(src.source_id)
                    else:
                        if src.source_id not in surviving:
                            surviving.append(src.source_id)
            except Exception as e:
                logger.warning("Tombstone check on boundary sources failed: %s", e)

        # Collect all identifiable names for tombstoned items (ids, filenames, titles)
        tombstoned_names = set(tombstoned)
        if table_store and hasattr(table_store, "get_document_snapshot"):
            for t_id in list(tombstoned):
                try:
                    snap = table_store.get_document_snapshot(workspace_id, t_id)
                    if snap and snap.source:
                        tombstoned_names.add(snap.source)
                        tombstoned_names.add(Path(snap.source).stem)
                except Exception:
                    pass

        # If supporting source for an aggregate query was tombstoned, block complete aggregate
        target_tombstoned = False
        if is_aggregate and tombstoned:
            for t_name in tombstoned_names:
                t_low = t_name.lower()
                if t_low in q_lower or (t_low + ".csv") in q_lower or (t_low + ".pdf") in q_lower:
                    target_tombstoned = True
                    break
            if not target_tombstoned and tables:
                for tid in tables:
                    if tid.lower() in q_lower or (tid + ".csv").lower() in q_lower:
                        if tid in tombstoned_names:
                            target_tombstoned = True
                            break
                if not target_tombstoned and len(tables) == 1 and (tables[0] in tombstoned_names or any(t in tombstoned_names for t in tables)):
                    target_tombstoned = True
            elif not target_tombstoned and not surviving and tombstoned:
                target_tombstoned = True

        if is_aggregate and target_tombstoned:
            return QueryExecutionOutcome(
                execution_id=f"exec_{workspace_id}_incomplete",
                status="INSUFFICIENT_COVERAGE",
                answer="Aggregate calculation aborted: supporting source was tombstoned",
                citations=(),
                surviving_source_ids=tuple(surviving),
                tombstoned_source_ids=tuple(tombstoned),
                token_usage={"input_tokens": 0, "output_tokens": 0},
            )

        if self.slice5_retriever is not None:
            return self._execute_phase3(
                workspace_id,
                query_text,
                auth_context=auth_context,
                route=route,
                surviving=surviving,
                tombstoned=tombstoned,
            )

        query_svc = self.query_service
        if query_svc is None:
            from src.modules.query.query_service import query_service
            query_svc = query_service

        # Cache is disabled here to bypass legacy query cache in query_service.
        # Query caching is unified under the boundary delivery gate using CacheKeyDescriptor
        # which enforces tenant identity, snapshot generation binding, and tombstone checks.
        req = QueryRequest(
            query=query_text,
            workspace_id=workspace_id,
            cache=False,
        )

        res = query_svc.execute_query(req)

        # Distinguish infrastructure failure from insufficient evidence
        if res.get("status") == "error" and res.get("error_code") == "storage_failure":
            raise StorageUnavailableError(res.get("error", "Storage failure during execution"))

        status = "SUCCESS"
        ans = res.get("answer", "")
        if res.get("error_code") in ("incomplete_data", "unresolved_filter") or (is_aggregate and ans == "NOT_FOUND"):
            status = "INSUFFICIENT_COVERAGE"
        elif ans == "NOT_FOUND":
            ans = "I couldn't find any relevant passages in the workspace documents matching your query."

        citation_items: list[CitationItem] = []
        for idx, c in enumerate(res.get("citations", [])):
            try:
                s_id = str(c.get("document_id") or c.get("table_id") or "src_1")
                if table_store and hasattr(table_store, "has_tombstone"):
                    if table_store.has_tombstone(workspace_id, "source", s_id):
                        if s_id not in tombstoned:
                            tombstoned.append(s_id)
                        continue
                ev_id = str(c.get("evidence_id") or f"ev_{idx+1}")
                raw_v = c.get("document_version") or c.get("source_version") or 1
                try:
                    s_ver = max(1, int(raw_v))
                except (ValueError, TypeError):
                    s_ver = 1
                snippet = str(c.get("text") or c.get("text_snippet") or c.get("snippet") or "")[:2048]
                if not snippet:
                    snippet = f"Data from {s_id}"

                if "table_id" in c or c.get("source_format") in ("csv", "xlsx", "table") or c.get("evidence_type") == "structured_aggregate":
                    loc = TableLocation(
                        table_id=str(c.get("table_id") or s_id),
                        row_id=str(c.get("row_id") or c.get("location_reference") or "1"),
                    )
                else:
                    page_n = c.get("page_number", 1)
                    try:
                        page_i = max(1, int(page_n))
                    except (ValueError, TypeError):
                        page_i = 1
                    loc = DocumentLocation(
                        page=page_i,
                        element_id=c.get("chunk_id"),
                    )

                sp = c.get("structured_payload") or c.get("structured_execution_result")
                res_val = c.get("result_value") or (sp.get("result_value") if isinstance(sp, dict) else None)
                sec_val = c.get("secondary_value") or (sp.get("secondary_value") if isinstance(sp, dict) else None)
                op_val = c.get("operator") or (sp.get("operator") if isinstance(sp, dict) else None)

                citation_items.append(
                    CitationItem(
                        evidence_id=ev_id,
                        source_id=s_id,
                        source_version=s_ver,
                        snippet=snippet,
                        location=loc,
                        structured_payload=sp if isinstance(sp, dict) else None,
                        result_value=str(res_val) if res_val is not None else None,
                        secondary_value=str(sec_val) if sec_val is not None else None,
                        operator=str(op_val) if op_val is not None else None,
                    )
                )
            except Exception as cit_err:
                logger.warning("Failed to parse CitationItem %d: %s", idx, cit_err)

        if not citation_items and not is_aggregate and tombstoned:
            ans = "I couldn't find any relevant passages in the workspace documents matching your query."

        for c_item in citation_items:
            if c_item.source_id not in surviving:
                surviving.append(c_item.source_id)
        for doc_id in res.get("document_ids", []):
            if str(doc_id) not in surviving:
                surviving.append(str(doc_id))


        raw_usage = res.get("token_usage")
        telemetry = res.get("telemetry") if isinstance(res.get("telemetry"), dict) else {}
        generation_calls = res.get("generation_calls") if "generation_calls" in res else telemetry.get("generation_calls")
        has_gen_telemetry = generation_calls is not None

        is_deterministic_exec = (
            res.get("structured_aggregate") is True
            or res.get("is_deterministic") is True
            or res.get("execution_type") == "deterministic"
        )

        usage_dict = None
        if raw_usage is not None:
            usage_dict = {
                "input_tokens": int(raw_usage.get("input_tokens") or raw_usage.get("prompt_tokens") or 0),
                "output_tokens": int(raw_usage.get("output_tokens") or raw_usage.get("completion_tokens") or 0),
            }
        elif is_deterministic_exec and has_gen_telemetry and generation_calls == 0:
            usage_dict = {"input_tokens": 0, "output_tokens": 0}
        else:
            usage_dict = None

        outcome_sp = res.get("structured_payload") or res.get("structured_execution_result")
        outcome_res_val = res.get("result_value") or (outcome_sp.get("result_value") if isinstance(outcome_sp, dict) else None)
        outcome_sec_val = res.get("secondary_value") or (outcome_sp.get("secondary_value") if isinstance(outcome_sp, dict) else None)
        outcome_op = res.get("operator") or (outcome_sp.get("operator") if isinstance(outcome_sp, dict) else None)

        return QueryExecutionOutcome(
            execution_id="exec_" + workspace_id,
            status=status,
            answer=ans,
            citations=tuple(citation_items),
            surviving_source_ids=tuple(surviving),
            tombstoned_source_ids=tuple(tombstoned),
            token_usage=usage_dict,
            execution_type="deterministic" if is_deterministic_exec else res.get("execution_type"),
            generation_calls=generation_calls,
            result_value=str(outcome_res_val) if outcome_res_val is not None else None,
            secondary_value=str(outcome_sec_val) if outcome_sec_val is not None else None,
            operator=str(outcome_op) if outcome_op is not None else None,
            structured_payload=outcome_sp if isinstance(outcome_sp, dict) else None,
        )

class RedisCacheAdapter:
    """Adapter bridging the boundary cache interface to RedisCache."""
    def get_cached_query_by_key(self, cache_key: str) -> CachedQueryResult | None:
        from src.db.redis_cache import cache
        
        data = cache.get_cache(cache_key)
        if data:
            try:
                return CachedQueryResult(**data)
            except Exception as e:
                logger.warning(f"Failed to parse CachedQueryResult: {e}")
        return None

    def set_cached_query(self, cache_key: str, result: CachedQueryResult) -> None:
        from src.db.redis_cache import cache
        cache.set_cache(cache_key, result.model_dump(mode="json"), 3600)

