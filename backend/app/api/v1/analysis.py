"""Phase 7 research job API."""
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Header, Request
from pydantic import BaseModel, Field, StringConstraints, computed_field

from app.agents.report_generator import _discount_sensitivity
from app.agents.answering import attach_answer
from app.api.v1.market import PriceHistory, chart_history
from app.models.orchestration import ResearchEvent
from app.models.assessment import InvestmentAssessment
from app.models.relative_valuation import ValuationV2, ValuationView, evaluate, valuation_view
from app.models.schemas import FinalReport, ResearchRequest
from app.persistence.jobs import JobError, JobStore, JobView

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

    @computed_field
    @property
    def valuation_view(self) -> ValuationView | None:
        # Never trust a price view supplied by a saved client. Rebuild from validated evidence.
        return valuation_view(self)


@router.post("/answer/review", tags=["analysis"])
def review_answer(snapshot: ReportResource) -> InvestmentAssessment | None:
    """Rebind the saved question to its validated evidence without running research."""
    answer = snapshot.investment_assessment
    if not answer or answer.version >= 2:
        return answer
    return attach_answer(snapshot, answer.plan).investment_assessment


@router.post("/valuation/replay", tags=["analysis"])
def replay_valuation(snapshot: ReportResource) -> ValuationV2:
    """Reprice an already validated snapshot without modifying it or contacting providers."""
    return evaluate(
        snapshot.brief, snapshot.evidence, snapshot.conflicts, snapshot.metrics, snapshot.limitations,
        version=3,
    )


@router.post("/valuation/review", tags=["analysis"])
def review_valuation(snapshot: ReportResource) -> ReportResource:
    """Replay against saved provider records, then eligible local disclosures. No live calls."""
    from app.agents.publication import publish
    from app.models.relative_valuation import assess_price
    from app.models.schemas import ReportMetric, ReportLimitation
    from app.tools.valuation_benchmarks import reviewed_filings

    if not snapshot.valuation_v2 or snapshot.valuation_v2.version == 4:
        return snapshot
    report = snapshot.model_copy(deep=True)
    fallback = reviewed_filings(report.brief, report.evidence)
    report.limitations.extend(ReportLimitation(item=gap.item, reason=gap.reason, specialist="valuation")
                              for gap in fallback.unavailable_data)
    section = next((item for item in report.sections if item.specialist == "valuation"), None)
    for record in fallback.evidence:
        report.evidence.append(record)
        for i, obs in enumerate(record.observations):
            metric = ReportMetric(metric_id=f"metric:{record.evidence_id}:{i}", evidence_id=record.evidence_id,
                                  kind="derived" if obs.method else "observed", **obs.model_dump())
            report.metrics.append(metric)
            if section:
                section.references.append(metric.metric_id)
    report.valuation_v2 = evaluate(report.brief, report.evidence, report.conflicts,
                                   report.metrics, report.limitations, version=4)
    report.valuation_assessment = assess_price(report)
    if report.publication:
        report.publication = publish(report, version=report.publication.version)
    return ReportResource.model_validate(report.model_dump())


def store(request: Request) -> JobStore:
    return request.app.state.jobs


def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/analysis/jobs", status_code=202, tags=["analysis"])
def create(body: ResearchRequest, request: Request,
           idempotency_key: Annotated[str | None, Header(max_length=128)] = None) -> JobView:
    if not getattr(request.state, "owner", True):
        raise JobError(403, "owner_only", "Only the owner can start paid research.")
    return store(request).create(body, idempotency_key, owner=getattr(request.state, "actor", ""))


@router.get("/analysis/jobs/{job_id}", tags=["analysis"])
def view(job_id: str, request: Request) -> JobView:
    return store(request).view(job_id, owner=getattr(request.state, "actor", ""))


@router.post("/analysis/jobs/{job_id}/cancel", tags=["analysis"])
def cancel(job_id: str, request: Request) -> JobView:
    return store(request).cancel(job_id, owner=getattr(request.state, "actor", ""))


@router.post("/analysis/jobs/{job_id}/clarification", status_code=202, tags=["analysis"])
def clarify(job_id: str, body: ClarificationAnswers, request: Request) -> JobView:
    return store(request).clarify(job_id, body.answers, owner=getattr(request.state, "actor", ""))


@router.get("/analysis/jobs/{job_id}/report", tags=["analysis"])
def report(job_id: str, request: Request) -> ReportResource:
    report = store(request).report(job_id, owner=getattr(request.state, "actor", ""))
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
    return store(request).view(job_id, owner=getattr(request.state, "actor", "")).events
