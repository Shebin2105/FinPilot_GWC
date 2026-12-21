"""FinPilot API."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.v1.analysis import health, router
from app.api.v1.market import router as market_router
from app.persistence.jobs import JobError, JobStore


def create_app(jobs: JobStore | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.jobs = jobs or JobStore()
        try:
            yield
        finally:
            app.state.jobs.close()

    app = FastAPI(title="FinPilot", lifespan=lifespan)
    app.add_api_route("/health", health, methods=["GET"])
    app.include_router(router)
    app.include_router(market_router)

    @app.exception_handler(JobError)
    async def job_error(_: Request, exc: JobError):
        return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": "Check the submitted fields.",
            "fields": [{"field": ".".join(map(str, item["loc"])), "message": item["msg"]}
                       for item in exc.errors()],
        }})

    return app


app = create_app()
