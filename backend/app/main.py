"""FinPilot API."""

from contextlib import asynccontextmanager
from uuid import uuid4

from app.api.v1.analysis import health, router
from app.api.v1.market import router as market_router
from app.api.v1.vault import VaultBodyLimit, document_routes, workspace_routes
from app.persistence.jobs import JobError, JobStore
from app.vault.accounts import Accounts, auth_routes
from app.vault.cloud import Cloud
from app.vault.config import VaultSettings
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


def create_app(
    jobs: JobStore | None = None,
    *,
    vault: VaultSettings | None = None,
    private_store: Cloud | None = None,
    run_worker: bool = True,
) -> FastAPI:
    policy = vault if vault is not None else VaultSettings()
    cloud = (private_store or Cloud(policy)) if policy.finpilot_auth_enabled else None
    accounts = Accounts(cloud) if cloud else None
    protections = [Depends(accounts.protect)] if accounts else []

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.jobs = jobs or JobStore()
        worker = None
        app.state.vault_encoder = None
        try:
            if cloud and policy.vault_enabled and run_worker:
                from app.vault.indexing import Worker

                worker = Worker(cloud)
                app.state.vault_encoder = worker.indexer.encoder
                worker.start()
            yield
        finally:
            if worker:
                worker.close()
            app.state.jobs.close()
            if cloud and private_store is None:
                cloud.close()

    app = FastAPI(title="FinPilot", lifespan=lifespan)
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/api/v1/health", health, methods=["GET"])
    app.include_router(auth_routes(accounts))
    app.include_router(router, dependencies=protections)
    app.include_router(market_router, dependencies=protections)
    if cloud:
        app.include_router(workspace_routes(cloud), dependencies=protections)
        if policy.vault_enabled:
            app.add_middleware(VaultBodyLimit)
            app.include_router(document_routes(cloud), dependencies=protections)

        @app.middleware("http")
        async def private_response(request, call_next):
            request.state.correlation_id = uuid4().hex
            response = await call_next(request)
            response.headers["X-Request-ID"] = request.state.correlation_id
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
            return response

    def error_response(request: Request, status: int, **error):
        if request.url.path.startswith("/api/v1/vault/"):
            error.update(
                correlation_id=getattr(request.state, "correlation_id", None),
                retryable=status in {429, 503, 504} or error["code"] == "not_ready",
            )
        return JSONResponse(status_code=status, content={"error": error})

    @app.exception_handler(JobError)
    async def job_error(request: Request, exc: JobError):
        return error_response(request, exc.status, code=exc.code, message=exc.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return error_response(
            request,
            422,
            code="invalid_request",
            message="Check the submitted fields.",
            fields=[
                {"field": ".".join(map(str, item["loc"])), "message": item["msg"]}
                for item in exc.errors()
            ],
        )

    return app


app = create_app()
