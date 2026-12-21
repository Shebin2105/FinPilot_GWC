"""Phase 7 research job API."""
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Header, Request
from pydantic import BaseModel, Field, StringConstraints

from app.agents.report_generator import _discount_sensitivity
from app.api.v1.market import PriceHistory, chart_history
from app.models.orchestration import ResearchEvent
from app.models.schemas import FinalReport, ResearchRequest
from app.persistence.jobs import JobStore, JobView

router = APIRouter(prefix="/api/v1")
Answer = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class ClarificationAnswers(BaseModel):
    answers: dict[str, Answer] = Field(min_length=1)


class ScenarioSensitivity(BaseModel):
    metric_id: str
    low: Decimal
    high: Decimal
    unit: str
    rate_shift_percentage_points: int = 1


class ReportResource(FinalReport):
    scenario_sensitivity: list[ScenarioSensitivity] = Field(default_factory=list)
    price_history: PriceHistory | None = None


def store(request: Request) -> JobStore:
    return request.app.state.jobs


@router.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/analysis/jobs", status_code=202, tags=["analysis"])
def create(body: ResearchRequest, request: Request,
           idempotency_key: Annotated[str | None, Header(max_length=128)] = None) -> JobView:
    return store(request).create(body, idempotency_key)


@router.get("/analysis/jobs/{job_id}", tags=["analysis"])
def view(job_id: str, request: Request) -> JobView:
    return store(request).view(job_id)


@router.post("/analysis/jobs/{job_id}/clarification", status_code=202, tags=["analysis"])
def clarify(job_id: str, body: ClarificationAnswers, request: Request) -> JobView:
    return store(request).clarify(job_id, body.answers)


@router.get("/analysis/jobs/{job_id}/report", tags=["analysis"])
def report(job_id: str, request: Request) -> ReportResource:
    report = store(request).report(job_id)
    sensitivity = []
    for point in report.metrics:
        if point.kind == "scenario" and (result := _discount_sensitivity(point)):
            low, high = result
            sensitivity.append(ScenarioSensitivity(metric_id=point.metric_id, low=low, high=high, unit=point.unit))
    candidates = [
        (item, point.unit) for item in report.evidence
        if item.price_bars and item.price_bars[-1].date <= report.brief.as_of
        for point in item.observations if point.metric == "Unadjusted closing price"
    ]
    history = None
    if candidates:
        item, currency = max(candidates, key=lambda pair: (pair[0].price_bars[-1].date, len(pair[0].price_bars)))
        history = chart_history(report.brief.ticker, currency, item.source, item.price_bars, item.evidence_id)
    return ReportResource(**report.model_dump(), scenario_sensitivity=sensitivity, price_history=history)


@router.get("/analysis/jobs/{job_id}/events", tags=["analysis"])
def events(job_id: str, request: Request) -> list[ResearchEvent]:
    return store(request).view(job_id).events
