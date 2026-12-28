"""Authenticated workspace persistence and immutable Vault upload endpoints."""

import json
from typing import Any
from uuid import UUID

from app.api.v1.vault_questions import question_routes, writer
from app.persistence.jobs import JobError
from app.vault.cloud import Cloud
from app.vault.ingestion import ingest, purge, read_upload
from app.vault.query import SearchRequest
from app.vault.retrieval import EvidenceHit, SearchResult, reopen, retrieve
from fastapi import APIRouter, Header, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class VaultBodyLimit:
    """Bound JSON before the framework parses it, including requests without a length."""

    maximum = 32 * 1024
    paths = {"/api/v1/vault/questions", "/api/v1/vault/search"}

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in self.paths:
            return await self.app(scope, receive, send)
        buffer = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            piece = message.get("body", b"")
            if len(buffer) + len(piece) > self.maximum:
                response = JSONResponse(
                    {
                        "error": {
                            "code": "question_too_large",
                            "message": "Reduce the question size and try again.",
                            "retryable": False,
                            "correlation_id": scope["state"]["correlation_id"],
                        }
                    },
                    status_code=413,
                )
                return await response(scope, receive, send)
            buffer.extend(piece)
            if not message.get("more_body", False):
                break

        async def replay():
            nonlocal buffer
            if buffer is None:
                return await receive()
            body, buffer = bytes(buffer), None
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=r"^(report:[a-zA-Z0-9._:-]+|finpilot_[a-zA-Z0-9._:-]+)$", max_length=180)
    value: Any
    version: int = Field(ge=0)
    legacy: bool = False


def workspace_routes(cloud: Cloud):
    router = APIRouter(prefix="/api/v1")

    @router.get("/workspace")
    def workspace(request: Request):
        return cloud.rpc(request.state.actor, "workspace")

    @router.put("/workspace")
    def save(request: Request, item: Entry):
        if item.legacy and not request.state.owner:
            raise JobError(403, "owner_only", "Only the designated owner may import browser data.")
        value = item.value
        if len(json.dumps(value, ensure_ascii=False).encode()) > 16 * 1024 * 1024:
            raise JobError(413, "too_large", "The workspace entry exceeds the size limit.")
        if item.name.startswith("report:") and value is not None:
            key = item.name[7:]
            if (
                not isinstance(value, dict)
                or value.get("id") != key
                or (
                    "report" in value
                    and (
                        not isinstance(value["report"], dict)
                        or value["report"].get("research_id") != key
                    )
                )
            ):
                raise JobError(
                    422, "mismatched_report", "The report identifier differs from its saved data."
                )
        return cloud.rpc(request.state.actor, "write", **item.model_dump())

    return router


def document_routes(cloud: Cloud):
    router = APIRouter(prefix="/api/v1/vault")

    router.include_router(question_routes(cloud))

    async def upload(request, response, key, document=None):
        name, data = await read_upload(request, cloud.config.vault_max_upload_bytes)
        result = await run_in_threadpool(ingest, cloud, request.state.actor, key, document, name, data)
        response.status_code = 200 if result["duplicate"] else 202
        return result

    @router.post("/documents", status_code=202)
    async def create(
        request: Request, response: Response, idempotency_key: str = Header(max_length=128)
    ):
        return await upload(request, response, idempotency_key)

    @router.post("/documents/{document}/revisions", status_code=202)
    async def revise(
        document: UUID,
        request: Request,
        response: Response,
        idempotency_key: str = Header(max_length=128),
    ):
        return await upload(request, response, idempotency_key, str(document))

    @router.get("/documents")
    def listing(request: Request, after: UUID | None = None):
        rows = cloud.rpc(request.state.actor, "list", after=str(after) if after else None)["documents"]
        return {"documents": rows[:50], "next": rows[49]["id"] if len(rows) > 50 else None}

    @router.get("/documents/{document}")
    def detail(document: UUID, request: Request):
        return cloud.rpc(request.state.actor, "detail", document=str(document))

    @router.delete("/documents/{document}")
    def delete(document: UUID, request: Request, response: Response):
        result = purge(cloud, request.state.actor, str(document))
        if result["stage"] == "deleting":
            response.status_code = 202
        return result

    @router.get("/jobs/{job}")
    def progress(job: UUID, request: Request):
        return cloud.rpc(request.state.actor, "job", job=str(job))

    @router.post("/jobs/{job}/retry")
    def retry(job: UUID, request: Request):
        return cloud.rpc(request.state.actor, "retry", job=str(job))

    @router.post("/jobs/{job}/cancel")
    def cancel(job: UUID, request: Request):
        return cloud.rpc(request.state.actor, "cancel", job=str(job))

    @router.post("/jobs/{job}/reindex")
    def reindex(job: UUID, request: Request):
        return cloud.rpc(request.state.actor, "index_rebuild", job=str(job))

    @router.get("/revisions/{revision}/evidence/{ref}", response_model=EvidenceHit)
    def source(revision: UUID, ref: str, generation: UUID, request: Request):
        if len(ref) != 32 or any(c not in "0123456789abcdef" for c in ref):
            raise JobError(404, "missing", "This source is unavailable.")
        return reopen(cloud, request.state.actor, str(revision), str(generation), ref)

    @router.post("/search", response_model=SearchResult)
    def search(body: SearchRequest, request: Request):
        return retrieve(cloud, request.state.actor, body, request.app.state.vault_encoder)

    @router.get("/capabilities")
    def capabilities(request: Request):
        provider, _, reason = writer(cloud, request)
        return {
            "retrieval": "hybrid" if request.app.state.vault_encoder else "lexical",
            "selection_limit": cloud.config.vault_max_selected_docs,
            "upload_bytes": cloud.config.vault_max_upload_bytes,
            "writing": bool(provider),
            "model": provider.sarvam_model if provider else None,
            "writer_reason": reason,
        }

    return router
