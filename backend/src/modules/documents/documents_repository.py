import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from config import settings
from schemas.models import Chunk, Document

logger = logging.getLogger(__name__)


def _is_test_env() -> bool:
    return os.environ.get("ENVIRONMENT") == "test" or settings.ENVIRONMENT == "test"


class DataIntegrityError(ValueError):
    """Raised when data fails schema or integrity constraints."""


_IN_MEMORY_DOCS: dict[str, Document] = {}
_IN_MEMORY_CHUNKS: dict[str, Chunk] = {}
_DOCUMENT_FILES: dict[str, tuple[bytes, str, str]] = {}
_WORKSPACE_DOCS: dict[str, list[dict]] = {}
_WORKSPACES: dict[str, dict] = {}


class DocumentsRepository:
    """Domain repository for document storage, chunk persistence, placeholder tracking, and binary caching."""

    def __init__(self):
        self.table_name = settings.DYNAMODB_TABLE_NAME
        from aws.infra import get_resource

        self.dynamodb = get_resource("dynamodb")
        self.table = self.dynamodb.Table(self.table_name)
        qdrant_url = getattr(settings, "QDRANT_URL", None) or os.getenv("QDRANT_URL")
        qdrant_api_key = getattr(settings, "QDRANT_API_KEY", None) or os.getenv("QDRANT_API_KEY")
        self.qclient = (
            QdrantClient(
                url=qdrant_url,
                api_key=qdrant_api_key,
                timeout=60.0,
                check_compatibility=False,
            )
            if qdrant_url
            else None
        )
        self.collection_name = "kre_chunks"

    def add_document_to_workspace(
        self,
        workspace_id: str,
        document: Document,
        raw_bytes: bytes | None = None,
        size_str: str | None = None,
    ) -> None:
        from modules.workspaces.workspaces_repository import WorkspacesRepository

        ws_repo = WorkspacesRepository()
        ws_repo.add_document_to_workspace(
            workspace_id=workspace_id,
            document=document,
            raw_bytes=raw_bytes,
            size_str=size_str,
        )

    def _parse_chunk(self, row: dict) -> Chunk:
        sw = float(row.get("structural_weight", 1.0))
        img_keys_raw = row.get("image_s3_keys")
        img_keys = tuple(json.loads(img_keys_raw)) if img_keys_raw else ()

        return Chunk(
            id=row["id"],
            document_id=row["document_id"],
            source_format=row["source_format"],
            text=row["text"],
            element_type=row.get("element_type", "text"),
            page_number=int(row["page_number"]) if row.get("page_number") is not None else None,
            section_path=tuple(json.loads(row["section_path"])) if row.get("section_path") else (),
            bounding_box=json.loads(row["bounding_box"]) if row.get("bounding_box") else None,
            location_reference=row.get("location_reference", ""),
            metadata=json.loads(row["metadata"]) if row.get("metadata") else None,
            structural_weight=sw,
            provider=row.get("provider", ""),
            embedding_fast=None,
            embedding_full=None,
            image_s3_keys=img_keys,
            workspace_id=row.get("workspace_id", ""),
        )

    def save(self, document: Document) -> None:
        if not document.chunks:
            return

        if not getattr(document, "workspace_id", None):
            raise DataIntegrityError(f"DataIntegrityError: Document {document.id} is missing workspace_id")

        for chunk in document.chunks:
            if not getattr(chunk, "workspace_id", None):
                raise DataIntegrityError(f"DataIntegrityError: Chunk {chunk.id} is missing workspace_id")
            if chunk.embedding_fast is None or chunk.embedding_full is None:
                raise DataIntegrityError(f"DataIntegrityError: Chunk {chunk.id} has null embeddings")
            if len(chunk.embedding_fast) != 384 or len(chunk.embedding_full) != 1024:
                raise DataIntegrityError(f"DataIntegrityError: Chunk {chunk.id} has invalid embedding dimensions")
            if all(x == 0.0 for x in chunk.embedding_full[384:]):
                raise DataIntegrityError(f"DataIntegrityError: Chunk {chunk.id} has zero-padded embedding_full")

        from services.retrieval.bm25_retriever import invalidate_chunk_cache
        if getattr(document, "workspace_id", None):
            invalidate_chunk_cache(document.workspace_id)

        if _is_test_env():
            _IN_MEMORY_DOCS[str(document.id)] = document
            for chunk in document.chunks:
                _IN_MEMORY_CHUNKS[str(chunk.id)] = chunk
            return

        try:
            with self.table.batch_writer() as batch:
                batch.put_item(
                    Item={
                        "PK": f"DOC#{document.id}",
                        "SK": f"DOC#{document.id}",
                        "id": str(document.id),
                        "workspace_id": document.workspace_id,
                        "filename": document.filename,
                        "source_format": document.source_format,
                    }
                )
                for chunk in document.chunks:
                    item = {
                        "PK": f"DOC#{chunk.document_id}",
                        "SK": f"CHUNK#{chunk.id}",
                        "GSI1PK": f"WORKSPACE#{chunk.workspace_id}",
                        "GSI1SK": f"CHUNK#{chunk.id}",
                        "id": str(chunk.id),
                        "document_id": str(chunk.document_id),
                        "workspace_id": chunk.workspace_id,
                        "source_format": chunk.source_format,
                        "text": chunk.text,
                        "element_type": chunk.element_type,
                        "page_number": chunk.page_number,
                        "section_path": json.dumps(list(chunk.section_path)),
                        "bounding_box": (
                            json.dumps(chunk.bounding_box)
                            if chunk.bounding_box
                            else None
                        ),
                        "location_reference": chunk.location_reference,
                        "metadata": (
                            json.dumps(chunk.metadata) if chunk.metadata else None
                        ),
                        "structural_weight": str(chunk.structural_weight),
                        "provider": chunk.provider,
                        "image_s3_keys": json.dumps(list(chunk.image_s3_keys)),
                    }
                    item = {k: v for k, v in item.items() if v is not None}
                    batch.put_item(Item=item)

            points = []
            for chunk in document.chunks:
                vectors = {
                    "embedding_fast": chunk.embedding_fast,
                    "embedding_full": chunk.embedding_full,
                }
                qdrant_uuid = str(uuid.uuid5(uuid.NAMESPACE_OID, str(chunk.id)))
                payload = {
                    "original_id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "workspace_id": str(chunk.workspace_id),
                    "page_number": chunk.page_number,
                }
                points.append(
                    qmodels.PointStruct(id=qdrant_uuid, vector=vectors, payload=payload)
                )

            if points:
                batch_size = 50
                for i in range(0, len(points), batch_size):
                    batch = points[i : i + batch_size]
                    for attempt in range(3):
                        try:
                            self.qclient.upsert(
                                collection_name=self.collection_name,
                                points=batch,
                                wait=True,
                            )
                            time.sleep(0.2)
                            break
                        except Exception as qe:
                            if "429" in str(qe) or "Too Many Requests" in str(qe) or "timed out" in str(qe).lower():
                                logger.warning("Qdrant rate limit (attempt %d/3). Sleeping 5s...", attempt + 1)
                                if attempt == 2:
                                    raise
                                time.sleep(5)
                            else:
                                logger.warning("Qdrant upsert unavailable (%s), chunks preserved in DynamoDB and cache", qe)
                                break
        except Exception as e:
            logger.error("Failed to save to cloud database: %s", e)
            raise RuntimeError(f"Failed to save document to cloud database: {e}") from e


    def get(self, document_id: str) -> Document | None:
        if _is_test_env():
            return _IN_MEMORY_DOCS.get(document_id)

        from boto3.dynamodb.conditions import Key

        def _fetch(did: str) -> Document | None:
            try:
                response = self.table.query(
                    KeyConditionExpression=Key("PK").eq(f"DOC#{did}")
                )
                items = response.get("Items", [])
                if not items:
                    return None

                doc_item = next(
                    (item for item in items if item["SK"].startswith("DOC#")), None
                )
                if not doc_item:
                    return None

                chunk_items = [item for item in items if item["SK"].startswith("CHUNK#")]
                chunks = [self._parse_chunk(row) for row in chunk_items]
                return Document(
                    id=str(doc_item["id"]),
                    filename=doc_item["filename"],
                    source_format=doc_item["source_format"],
                    chunks=tuple(chunks),
                    workspace_id=doc_item.get("workspace_id", ""),
                )
            except Exception:
                return None

        # Primary: try exactly the supplied ID (workspace-scoped uuid5 for new docs).
        doc = _fetch(document_id)
        if doc is not None:
            return doc

        # Transition-window fallback: if the supplied ID was produced by the old
        # bare-filename seed (pre-fix legacy record), it will already be found above.
        # If the caller passes a workspace-scoped ID that doesn't exist yet (because
        # the doc was ingested before the fix), we cannot reverse-engineer the filename,
        # so we can't automatically try the legacy ID here.
        # This fallback is intentionally a no-op placeholder; remove once corpus is
        # fully re-ingested under the new scheme.
        return None

    @staticmethod
    def _is_missing_gsi1_error(exc: Exception) -> bool:
        resp = getattr(exc, "response", None) or {}
        err_info = resp.get("Error", {}) if isinstance(resp, dict) else {}
        code = str(err_info.get("Code", "") or "")
        msg = str(err_info.get("Message", "") or str(exc))
        if code in ("ValidationException", "ResourceNotFoundException") and (
            "GSI1" in msg or "specified index" in msg.lower()
        ):
            return True
        return "specified index: gsi1" in msg.lower()

    def get_all_chunks(
        self,
        document_ids: list[str] | None = None,
        workspace_id: str | None = None,
        page_numbers: list[int] | tuple[int, ...] | None = None,
    ) -> list[Chunk]:
        if _is_test_env():
            mem_chunks = list(_IN_MEMORY_CHUNKS.values())
            if workspace_id:
                mem_chunks = [c for c in mem_chunks if c.workspace_id == workspace_id]
            if document_ids is not None:
                doc_id_set = set(document_ids)
                mem_chunks = [c for c in mem_chunks if str(c.document_id) in doc_id_set]
            if page_numbers is not None:
                page_set = set(page_numbers)
                mem_chunks = [c for c in mem_chunks if c.page_number in page_set]
            return mem_chunks

        from boto3.dynamodb.conditions import Key

        if workspace_id:
            from services.retrieval.bm25_retriever import _CHUNK_CACHE, get_cached_chunks

            def _fetch_workspace_chunks(target_doc_ids: list[str] | None = None) -> list[Chunk]:
                tel: dict[str, object] = {
                    "dynamodb_query_pages": 0,
                    "dynamodb_scan_pages": 0,
                    "dynamodb_request_ms": 0.0,
                    "dynamodb_retry_count": 0,
                    "dynamodb_fallback_reason": None,
                }
                self.last_query_telemetry = tel

                def _timed_call(op_type: str, fn, **kwargs):
                    t0 = time.perf_counter()
                    try:
                        resp = fn(**kwargs)
                    finally:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        tel["dynamodb_request_ms"] = round(float(tel["dynamodb_request_ms"]) + elapsed_ms, 3)
                        key = "dynamodb_scan_pages" if op_type == "scan" else "dynamodb_query_pages"
                        tel[key] = int(tel[key]) + 1
                    meta = resp.get("ResponseMetadata") if isinstance(resp, dict) else None
                    if isinstance(meta, dict):
                        tel["dynamodb_retry_count"] = int(tel["dynamodb_retry_count"]) + int(meta.get("RetryAttempts", 0) or 0)
                    return resp

                if target_doc_ids is None:
                    try:
                        response = _timed_call(
                            "query",
                            self.table.query,
                            IndexName="GSI1",
                            KeyConditionExpression=Key("GSI1PK").eq(f"WORKSPACE#{workspace_id}")
                            & Key("GSI1SK").begins_with("CHUNK#"),
                        )
                        items = response.get("Items", [])
                        while "LastEvaluatedKey" in response:
                            response = _timed_call(
                                "query",
                                self.table.query,
                                IndexName="GSI1",
                                KeyConditionExpression=Key("GSI1PK").eq(f"WORKSPACE#{workspace_id}")
                                & Key("GSI1SK").begins_with("CHUNK#"),
                                ExclusiveStartKey=response["LastEvaluatedKey"],
                            )
                            items.extend(response.get("Items", []))
                        return [self._parse_chunk(row) for row in items]
                    except Exception as e:
                        if not self._is_missing_gsi1_error(e):
                            raise
                        tel["dynamodb_query_pages"] = 0
                        tel["dynamodb_fallback_reason"] = str(e)
                        logger.warning("DynamoDB GSI1 missing for workspace %s; using scoped DOC# queries: %s", workspace_id, e)

                # Scoped DOC# partition fallback (zero table scans)
                doc_resp = _timed_call(
                    "query",
                    self.table.query,
                    KeyConditionExpression=Key("PK").eq(f"WORKSPACE#{workspace_id}")
                    & Key("SK").begins_with("DOC#"),
                )
                doc_items = list(doc_resp.get("Items", []))
                while "LastEvaluatedKey" in doc_resp:
                    doc_resp = _timed_call(
                        "query",
                        self.table.query,
                        KeyConditionExpression=Key("PK").eq(f"WORKSPACE#{workspace_id}")
                        & Key("SK").begins_with("DOC#"),
                        ExclusiveStartKey=doc_resp["LastEvaluatedKey"],
                    )
                    doc_items.extend(doc_resp.get("Items", []))

                auth_doc_ids: list[str] = []
                seen_docs: set[str] = set()
                for it in doc_items:
                    did = str(it.get("id") or (it.get("SK", "").removeprefix("DOC#")) or "")
                    if did and did not in seen_docs:
                        seen_docs.add(did)
                        auth_doc_ids.append(did)

                b_repo = None
                active_versions: dict[str, str] = {}
                try:
                    from src.db.workspace_boundary_repo import get_workspace_boundary_repo
                    b_repo = get_workspace_boundary_repo()
                except Exception:
                    b_repo = None

                if b_repo is not None:
                    if b_repo.has_tombstone(workspace_id, "workspace", workspace_id):
                        return []
                    for src in b_repo.list_sources(workspace_id):
                        sid = str(getattr(src, "source_id", "") or "")
                        if sid and sid not in seen_docs:
                            seen_docs.add(sid)
                            auth_doc_ids.append(sid)
                    for snap in b_repo.list_document_snapshots(workspace_id):
                        did = str(getattr(snap, "document_id", "") or "")
                        if did and did not in seen_docs:
                            seen_docs.add(did)
                            auth_doc_ids.append(did)
                        if did and getattr(snap, "version", None):
                            active_versions[did] = str(snap.version)
                    auth_doc_ids = [
                        did for did in auth_doc_ids
                        if not b_repo.has_tombstone(workspace_id, "source", did)
                    ]

                if target_doc_ids is not None:
                    scope_set = {str(d) for d in target_doc_ids}
                    auth_doc_ids = [did for did in auth_doc_ids if did in scope_set]

                parsed_chunks: list[Chunk] = []
                for did in auth_doc_ids:
                    c_resp = _timed_call(
                        "query",
                        self.table.query,
                        KeyConditionExpression=Key("PK").eq(f"DOC#{did}")
                        & Key("SK").begins_with("CHUNK#"),
                    )
                    c_items = list(c_resp.get("Items", []))
                    while "LastEvaluatedKey" in c_resp:
                        c_resp = _timed_call(
                            "query",
                            self.table.query,
                            KeyConditionExpression=Key("PK").eq(f"DOC#{did}")
                            & Key("SK").begins_with("CHUNK#"),
                            ExclusiveStartKey=c_resp["LastEvaluatedKey"],
                        )
                        c_items.extend(c_resp.get("Items", []))
                    exp_ver = active_versions.get(did)
                    for row in c_items:
                        ch = self._parse_chunk(row)
                        if str(ch.document_id) != did:
                            continue
                        if ch.workspace_id and str(ch.workspace_id) != str(workspace_id):
                            continue
                        c_meta = ch.metadata or {}
                        c_ver = getattr(ch, "document_version", None) or getattr(ch, "version", None) or c_meta.get("document_version") or c_meta.get("version")
                        if exp_ver and c_ver and str(c_ver) != exp_ver:
                            continue
                        parsed_chunks.append(ch)
                return parsed_chunks

            if document_ids is not None and workspace_id not in _CHUNK_CACHE:
                chunks = _fetch_workspace_chunks(target_doc_ids=list(document_ids))
            else:
                chunks = get_cached_chunks(workspace_id, lambda: _fetch_workspace_chunks(target_doc_ids=None))
                if document_ids is not None:
                    doc_id_set = set(document_ids)
                    chunks = [c for c in chunks if str(c.document_id) in doc_id_set]
            if page_numbers is not None:
                page_set = set(page_numbers)
                chunks = [c for c in chunks if c.page_number in page_set]
            return chunks
        elif document_ids is not None:
            chunks = []
            for d in document_ids:
                doc = self.get(d)
                if doc:
                    chunks.extend(doc.chunks)
            if page_numbers is not None:
                page_set = set(page_numbers)
                chunks = [c for c in chunks if c.page_number in page_set]
            return chunks
        else:
            raise ValueError("workspace_id or document_ids is required to retrieve chunks")

    def get_chunks_by_ids(
        self,
        workspace_id: str,
        chunk_keys: list[Any],
    ) -> list[Chunk]:
        """Targeted chunk identifier and version binding for batch hydration.
        
        Takes a deduplicated list of ChunkLookupKey capped at at most 15 items.
        Executes targeted lookup without whole-workspace scans. Missing keys in storage
        are dropped gracefully without failing the batch. Completely eliminates calling
        get_all_chunks for hydration.
        """
        if not chunk_keys:
            return []

        # Deduplicate keys while preserving order, capped at at most 15 items
        seen_keys = set()
        deduped = []
        for k in chunk_keys:
            cid = getattr(k, "chunk_id", None) or (k.get("chunk_id") if isinstance(k, dict) else None)
            did = getattr(k, "document_id", None) or (k.get("document_id") if isinstance(k, dict) else None)
            dver = getattr(k, "document_version", None) or (k.get("document_version") if isinstance(k, dict) else None)
            # Missing or unverifiable version bindings must fail closed
            if not cid or not did or not dver or not str(dver).strip() or str(dver).strip() == "unknown":
                continue
            key_tuple = (str(cid), str(did), str(dver))
            if key_tuple not in seen_keys:
                seen_keys.add(key_tuple)
                deduped.append(k)
            if len(deduped) >= 15:
                break

        def _verify_chunk_version(chunk_obj: Any, chunk_meta: dict, ws_id: str, doc_id: str, req_ver: str) -> bool:
            # Require a durable binding between the exact chunk and requested version.
            # An unversioned chunk cannot be certified by document snapshot or manifest alone.
            chunk_ver = (
                chunk_meta.get("version")
                or chunk_meta.get("document_version")
                or getattr(chunk_obj, "version", None)
                or getattr(chunk_obj, "document_version", None)
            )
            if chunk_ver is not None and str(chunk_ver).strip() != "" and str(chunk_ver).strip().lower() != "unknown":
                return str(chunk_ver) == str(req_ver)

            return False

        if _is_test_env():
            matched: list[Chunk] = []
            for k in deduped:
                cid = str(getattr(k, "chunk_id", None) or k.get("chunk_id"))
                did = str(getattr(k, "document_id", None) or k.get("document_id"))
                dver = str(getattr(k, "document_version", None) or k.get("document_version"))
                chunk = _IN_MEMORY_CHUNKS.get(cid)
                if chunk is not None:
                    if getattr(chunk, "workspace_id", None) == workspace_id and str(chunk.document_id) == did:
                        meta = chunk.metadata or {}
                        if _verify_chunk_version(chunk, meta, workspace_id, did, dver):
                            matched.append(chunk)
            return matched

        try:
            req_items = []
            key_map = {}
            for k in deduped:
                cid = str(getattr(k, "chunk_id", None) or k.get("chunk_id"))
                did = str(getattr(k, "document_id", None) or k.get("document_id"))
                item_key = {"PK": f"DOC#{did}", "SK": f"CHUNK#{cid}"}
                req_items.append(item_key)
                key_map[(f"DOC#{did}", f"CHUNK#{cid}")] = k

            batch_request = {
                self.table_name: {
                    "Keys": req_items,
                    "ConsistentRead": True,
                }
            }

            response = self.dynamodb.batch_get_item(RequestItems=batch_request)
            items = response.get("Responses", {}).get(self.table_name, [])
            unprocessed = response.get("UnprocessedKeys", {}).get(self.table_name, {})

            if unprocessed and unprocessed.get("Keys"):
                time.sleep(0.02)
                retry_resp = self.dynamodb.batch_get_item(
                    RequestItems={self.table_name: unprocessed}
                )
                items.extend(retry_resp.get("Responses", {}).get(self.table_name, []))

            results: list[Chunk] = []
            for row in items:
                pk = row.get("PK")
                sk = row.get("SK")
                lookup_k = key_map.get((pk, sk))
                if not lookup_k:
                    continue
                row_ws = row.get("workspace_id")
                row_doc = row.get("document_id")
                did = str(getattr(lookup_k, "document_id", None) or lookup_k.get("document_id"))
                dver = str(getattr(lookup_k, "document_version", None) or lookup_k.get("document_version"))
                if row_ws != workspace_id or str(row_doc) != did:
                    continue
                meta_raw = row.get("metadata")
                meta = json.loads(meta_raw) if meta_raw and isinstance(meta_raw, str) else (meta_raw or {})
                parsed_c = self._parse_chunk(row)
                if _verify_chunk_version(parsed_c, meta, workspace_id, did, dver):
                    results.append(parsed_c)

            return results
        except Exception as e:
            logger.warning("Targeted chunk batch get failed: %s", e)
            return []

    def add_placeholder_document(
        self,
        workspace_id: str,
        doc_id: str,
        filename: str,
        format_str: str,
        size_str: str,
        raw_bytes: bytes | None = None,
    ) -> dict:
        doc_entry = {
            "id": str(doc_id),
            "filename": filename,
            "format": format_str.lower(),
            "upload_date": "Just now",
            "chunk_count": 0,
            "status": "Processing",
            "size": size_str,
        }
        if workspace_id not in _WORKSPACE_DOCS:
            _WORKSPACE_DOCS[workspace_id] = []
        _WORKSPACE_DOCS[workspace_id].insert(0, doc_entry)

        # Immediately update the in-memory workspace doc_count so the
        # workspace card reflects the upload before background ingestion completes.
        if workspace_id in _WORKSPACES:
            _WORKSPACES[workspace_id]["document_count"] = len(_WORKSPACE_DOCS[workspace_id])
            _WORKSPACES[workspace_id]["last_active"] = "Active just now"

        if not _is_test_env():
            try:
                item = {
                    "PK": f"WORKSPACE#{workspace_id}",
                    "SK": f"DOC#{doc_id}",
                    "workspace_id": workspace_id,
                    **doc_entry,
                }
                self.table.put_item(Item=item)
            except Exception as e:
                logger.warning("DynamoDB add_placeholder_document failed for %s: %s", doc_id, e)

        if raw_bytes:
            mime = "application/pdf" if format_str.lower() == "pdf" else "application/octet-stream"
            _DOCUMENT_FILES[str(doc_id)] = (raw_bytes, filename, mime)

        return doc_entry

    def update_document_status(
        self,
        workspace_id: str,
        doc_id: str,
        status: str,
        chunk_count: int | None = None,
        error: str | None = None,
    ) -> None:
        docs = _WORKSPACE_DOCS.get(workspace_id, [])
        for d in docs:
            if d.get("id") == str(doc_id):
                d["status"] = status
                if chunk_count is not None:
                    d["chunk_count"] = chunk_count
                if error:
                    d["error"] = error
                break

        if not _is_test_env():
            try:
                update_expr = "SET #st = :st"
                expr_names = {"#st": "status"}
                expr_vals = {":st": status}
                if chunk_count is not None:
                    update_expr += ", #cc = :cc"
                    expr_names["#cc"] = "chunk_count"
                    expr_vals[":cc"] = chunk_count
                if error:
                    update_expr += ", #err = :err"
                    expr_names["#err"] = "error"
                    expr_vals[":err"] = error
                self.table.update_item(
                    Key={"PK": f"WORKSPACE#{workspace_id}", "SK": f"DOC#{doc_id}"},
                    UpdateExpression=update_expr,
                    ExpressionAttributeNames=expr_names,
                    ExpressionAttributeValues=expr_vals,
                )
            except Exception as e:
                logger.warning("DynamoDB update_document_status failed for %s: %s", doc_id, e)

    def get_document_file(self, document_id: str) -> tuple[bytes, str, str] | None:
        if document_id in _DOCUMENT_FILES:
            return _DOCUMENT_FILES[document_id]

        target_filename = ""
        doc = self.get(document_id)
        if doc:
            target_filename = doc.filename
        else:
            for ws_docs in _WORKSPACE_DOCS.values():
                for d in ws_docs:
                    if str(d.get("id")) == str(document_id):
                        target_filename = d.get("filename", "")
                        break
                if target_filename:
                    break

        for base_dir in [Path("data"), Path("tests/data"), Path("backend/tests/data")]:
            if base_dir.exists():
                for p in base_dir.rglob("*"):
                    if p.is_file():
                        if target_filename and (p.name.lower() == target_filename.lower() or Path(target_filename).stem.lower() in p.name.lower()):
                            mime = "application/pdf" if p.suffix.lower() == ".pdf" else "application/octet-stream"
                            return (p.read_bytes(), p.name, mime)
                        if document_id and document_id in p.name:
                            mime = "application/pdf" if p.suffix.lower() == ".pdf" else "application/octet-stream"
                            return (p.read_bytes(), p.name, mime)
        return None
