import json
import os
from src.api.kre5_mode import kre5_enabled
from fastapi import APIRouter, Header
from fastapi.responses import StreamingResponse
from schemas.models import QueryRequest
from modules.query.query_service import query_service

router = APIRouter(tags=["query"])


@router.post("/query")
def query_endpoint(req: QueryRequest, authorization: str | None = Header(None)):
    if kre5_enabled():
        from src.api.kre5_adapter import execute_legacy_query
        return execute_legacy_query(req, authorization)
    return query_service.execute_query(req)


@router.post("/query/stream")
async def query_stream_endpoint(req: QueryRequest, authorization: str | None = Header(None)):
    if kre5_enabled():
        from starlette.concurrency import run_in_threadpool
        from src.api.kre5_adapter import execute_legacy_query
        result = await run_in_threadpool(execute_legacy_query, req, authorization)
        async def migrated_result():
            yield f"data: {json.dumps({'type': 'result', 'data': result})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(migrated_result(), media_type="text/event-stream", headers={"Cache-Control":"no-cache"})
    async def event_generator():
        async for event in query_service.execute_query_stream(req):
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
