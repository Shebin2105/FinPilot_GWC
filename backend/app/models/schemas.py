"""Typed contracts for research workflow data."""
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from app.models.assessment import InvestmentAssessment
from app.models.relative_valuation import ValuationAssessment, ValuationV2, assess_price, evaluate
from app.tools.price_models import EquityRange, EarningsVariation, earnings_variation, ranges
from app.models.evidence import Evidence, FinancialObservation, FinancialPeriod, Text

Specialist = Literal["fundamental", "technical", "news", "valuation", "risk"]
RiskCategory = Literal["financial", "business", "market", "operational", "regulatory"]


class ResearchRequest(BaseModel):
    query: Text
    company: Text | None = None
    ticker: Text | None = None
    as_of: date | None = None


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)


class AgentUsageRecord(BaseModel):
    agent: Text
    models_used: list[Text] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    tool_calls: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0, ge=0)
    status: Literal[
        "complete", "needs_clarification", "unsupported", "partial", "failed"
    ] = "complete"


class CompanyCandidate(BaseModel):
    ticker: Text
    company: Text | None = None
    exchange: Text | None = None
    currency: Text | None = None
    quote_type: Text | None = None
    source: Text = "Yahoo Finance"


class SpecialistTask(BaseModel):
    specialist: Specialist
    objective: Text
    required_evidence: list[Text] = Field(default_factory=list)
    key_questions: list[Text] = Field(default_factory=list)
    priority: Literal["high", "medium", "low"] = "medium"


class Clarification(BaseModel):
    normalized_query: Text
    questions: dict[Text, Text] = Field(default_factory=dict)
    answers: dict[Text, Text] = Field(default_factory=dict)
    status: Literal["complete", "needs_clarification", "unsupported", "failed"] = (
        "complete"
    )
    round: int = Field(default=1, ge=1)
    intent: Text | None = None
    objectives: list[Text] = Field(default_factory=list)
    companies: list[Text] = Field(default_factory=list)
    investment_horizon: Text | None = None
    constraints: list[Text] = Field(default_factory=list)
    missing_essential: list[Text] = Field(default_factory=list)
    missing_optional: list[Text] = Field(default_factory=list)
    conflicts: list[Text] = Field(default_factory=list)
    asked_questions: dict[Text, Text] = Field(default_factory=dict)
    is_sufficient: bool = True
    rationale: Text | None = None
    errors: list["ResearchError"] = Field(default_factory=list)


class EvidenceRequirement(BaseModel):
    owner: Specialist
    objective: Text
    ticker: Text
    cutoff: date
    frequency: Literal["annual", "quarterly", "daily", "event", "snapshot", "scenario"]
    metrics: list[Text] = Field(default_factory=list)
    essential: bool = True
    minimum_periods: int = Field(default=1, ge=1)
    comparison: Literal["prior_year", "prior_quarter"] | None = None

    @property
    def comparison_days(self) -> tuple[int, int]:
        return (80, 105) if self.comparison == "prior_quarter" else (350, 380)

    basis: Text
    source_types: list[Text]


class ObjectiveResult(BaseModel):
    requirement: EvidenceRequirement
    status: Literal["supported", "partial", "unavailable", "disputed", "inapplicable"]
    reason: Text
    evidence_ids: list[Text] = Field(default_factory=list)


class ResearchBrief(BaseModel):
    sector: str | None = None
    industry: str | None = None
    issuer_sites: list[str] = Field(default_factory=list, max_length=3)
    supervisor_brief: str | None = None
    checklist: list[EvidenceRequirement] = Field(default_factory=list)
    company: Text
    ticker: Text
    objectives: list[Text] = Field(min_length=1)
    as_of: date
    context: Text | None = None
    assumptions: list[Text] = Field(default_factory=list)
    status: Literal["complete", "needs_clarification", "failed"] = "complete"
    exchange: Text | None = None
    currency: Text | None = None
    investment_horizon: Text | None = None
    requirements: list[Text] = Field(default_factory=list)
    constraints: list[Text] = Field(default_factory=list)
    specialist_tasks: list[SpecialistTask] = Field(default_factory=list)
    required_evidence: list[Text] = Field(default_factory=list)
    unresolved: list[Text] = Field(default_factory=list)
    candidate_matches: list[CompanyCandidate] = Field(default_factory=list)
    clarification_questions: dict[Text, Text] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    evidence_ids: list[Text] = Field(default_factory=list)
    errors: list["ResearchError"] = Field(default_factory=list)


class Claim(BaseModel):
    claim_id: Text
    statement: Text
    evidence_ids: list[Text] = Field(min_length=1)
    assumptions: list[Text] = Field(default_factory=list)
    implication: Text | None = None
    uncertainty: Text | None = None
    severity: Literal["low", "moderate", "high"] | None = None
    risk_category: RiskCategory | None = None
    likelihood: Literal["low", "moderate", "high", "unknown"] | None = None
    mitigation: str | None = Field(default=None, max_length=180)
    monitoring_indicator: str | None = Field(default=None, max_length=180)
    kind: Literal["interpretation", "source_observation"] = "interpretation"


class ResearchError(BaseModel):
    stage: Text
    code: Text
    message: Text
    occurred_at: AwareDatetime
    retryable: bool = False


class UnavailableData(BaseModel):
    item: Text
    reason: Text


def validate_references(claims: list[Claim], evidence: list[Evidence]) -> set[str]:
    ids = {item.evidence_id for item in evidence}
    if len(ids) != len(evidence):
        raise ValueError("Evidence IDs must be unique")
    if len({claim.claim_id for claim in claims}) != len(claims):
        raise ValueError("Claim IDs must be unique")
    for claim in claims:
        if not ids.issuperset(claim.evidence_ids):
            raise ValueError("Claim references unknown evidence")
    return ids


class SpecialistOutput(BaseModel):
    specialist: Specialist
    task_id: Text | None = None
    attempt: int = Field(default=1, ge=1)
    status: Literal["complete", "partial", "failed"]
    completed_at: AwareDatetime
    claims: list[Claim] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    assumptions: list[Text] = Field(default_factory=list)
    unavailable_data: list[UnavailableData] = Field(default_factory=list)
    errors: list[ResearchError] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_output(self):
        validate_references(self.claims, self.evidence)
        if self.status == "failed" and not self.errors:
            raise ValueError("Failed output requires an error")
        if self.status == "partial" and not (self.errors or self.unavailable_data):
            raise ValueError("Partial output requires an error or unavailable data")
        return self


class EvidenceConflict(BaseModel):
    description: Text
    evidence_ids: list[Text] = Field(min_length=2)

    @model_validator(mode="after")
    def check_distinct(self):
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("Conflict evidence IDs must be distinct")
        return self


class ReportMetric(FinancialObservation):
    metric_id: Text
    evidence_id: Text
    kind: Literal["observed", "derived", "calculated", "scenario"] = "observed"
    input_evidence_ids: list[Text] = Field(default_factory=list)
    assumptions: list[Text] = Field(default_factory=list)

    @property
    def value_basis(self) -> str:
        match = next((value.partition("=")[2] for value in self.assumptions if value.startswith("cash_flow_basis=")), "")
        return {"fcff": "enterprise value", "fcfe": "equity value"}.get(match, "unclassified cash flow value")


def comparable_periods(first: FinancialPeriod, last: FinancialPeriod) -> bool:
    if not first.label or first.label != last.label or first.end >= last.end:
        return False
    days = (last.end - first.end).days
    if first.label == "annual" and not 350 <= days <= 380:
        return False
    if first.label == "quarterly" and not (
        80 <= days <= 105 or 350 <= days <= 380
    ):
        return False
    if bool(first.start) != bool(last.start):
        return False
    return not first.start or abs((first.end - first.start).days - (last.end - last.start).days) <= 8


class ReportComparison(BaseModel):
    references: tuple[Text, Text]
    difference: Decimal = Field(allow_inf_nan=False)
    percent_change: Decimal | None = Field(default=None, allow_inf_nan=False)

    @classmethod
    def between(cls, first: ReportMetric, last: ReportMetric):
        if (
            first.kind not in {"observed", "derived"} or first.kind != last.kind or first.method != last.method
            or (first.metric, first.unit) != (last.metric, last.unit)
            or first.period is None or last.period is None
            or not comparable_periods(first.period, last.period)
        ):
            return None
        difference = last.value - first.value
        return cls(
            references=(first.metric_id, last.metric_id), difference=difference,
            percent_change=difference / first.value * 100 if first.value > 0 else None,
        )


class ReportAnalysis(BaseModel):
    """Attributed interpretation anchored to existing report findings."""

    model_config = ConfigDict(extra="forbid")

    scope: Literal["fundamental", "technical", "news", "valuation", "risk", "synthesis", "outlook"]
    references: list[Text] = Field(min_length=1, max_length=4)
    interpretation: Text = Field(max_length=410)
    uncertainty: Text = Field(max_length=220)


class ReportSection(BaseModel):
    specialist: Specialist
    objective: Text
    status: Literal["complete", "partial", "failed"]
    references: list[Text] = Field(default_factory=list)


class ReportInsight(BaseModel):
    kind: Literal[
        "context", "valuation_context", "risk_context", "different_periods", "reviewed_conflict", "observed_change",
    ]
    references: list[Text] = Field(min_length=2, max_length=3)

    def supports_observed_change(self, metrics: dict[str, ReportMetric]) -> bool:
        points = [metrics.get(ref) for ref in self.references]
        if len(points) != 2 or any(p is None or p.period is None or p.kind not in {"observed", "derived"} for p in points):
            return False
        first, last = sorted(points, key=lambda point: point.period.end)
        return ReportComparison.between(first, last) is not None


class ReportLimitation(UnavailableData):
    specialist: Specialist | None = None
    evidence_ids: list[Text] = Field(default_factory=list)
    rejected_claim: bool = False


class ReportCoverage(BaseModel):
    objectives: list[ObjectiveResult] = Field(default_factory=list)
    requested_objectives: list[Text]
    requested_areas: list[Specialist]
    covered_areas: list[Specialist]
    incomplete_areas: list[Specialist]
    failed_areas: list[Specialist]
    missing_metrics: list[Text]
    rejected_claims: list[Text]
    unresolved_conflicts: int = Field(ge=0)
    validation: Literal["validated", "validated_fallback"]
    risk_categories: dict[RiskCategory, Literal["evidence_available", "unassessed"]] = Field(default_factory=dict)


class ExecutiveFinding(BaseModel):
    topic: Text
    text: Text
    references: list[Text] = Field(default_factory=list)


class DerivedInsight(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Text
    topic: Literal["fundamental", "technical", "risk", "valuation", "news", "synthesis"]
    title: Text
    text: Text
    references: list[Text] = Field(min_length=1)
    priority: int = Field(ge=0)
    value: Decimal | None = Field(default=None, allow_inf_nan=False)
    unit: Text | None = None
    caveats: list[Text] = Field(default_factory=list)
    basis: Literal["calculated", "observed"] = "calculated"


class CoverageRow(BaseModel):
    label: Text
    status: Literal["supported", "partial", "unavailable"]
    reason: Text
    area: Text


class Publication(BaseModel):
    version: Literal[1, 2, 3, 4] = 1  # Existing exports predate versioned deterministic calculations.
    thesisReferences: list[Text]
    thesis: Text
    findings: list[DerivedInsight]
    risks: list[DerivedInsight]
    monitors: list[Text]
    conditions: list[Text]
    limitations: list[Text]
    assumptions: list[Text]
    coverage: list[CoverageRow]
    caveat: Text
    sections: list[DerivedInsight]


class FinalReport(BaseModel):
    investment_assessment: InvestmentAssessment | None = None
    publication: Publication | None = None
    valuation_v2: ValuationV2 | None = None
    valuation_assessment: ValuationAssessment | None = None
    equity_ranges: list[EquityRange] = Field(default_factory=list)
    earnings_variation: EarningsVariation | None = None
    report_id: Text
    research_id: Text
    brief: ResearchBrief
    generated_at: AwareDatetime
    summary: Text
    claims: list[Claim] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    assumptions: list[Text] = Field(default_factory=list)
    unavailable_data: list[UnavailableData] = Field(default_factory=list)
    errors: list[ResearchError] = Field(default_factory=list)
    status: Literal["complete", "partial", "failed"] = "complete"
    executive_highlights: list[Text] = Field(default_factory=list)
    executive_summary: list[ExecutiveFinding] = Field(default_factory=list)
    execution_status: Literal["completed"] = "completed"
    sections: list[ReportSection] = Field(default_factory=list)
    insights: list[ReportInsight] = Field(default_factory=list)
    metrics: list[ReportMetric] = Field(default_factory=list)
    limitations: list[ReportLimitation] = Field(default_factory=list)
    evidence_aliases: dict[Text, Text] = Field(default_factory=dict)
    chart_series: list[list[Text]] = Field(default_factory=list)
    comparisons: list[ReportComparison] = Field(default_factory=list)
    analysis: list[ReportAnalysis] = Field(default_factory=list)
    coverage: ReportCoverage | None = None
    outlook: Text | None = None
    generation_mode: Literal["model_assisted", "deterministic"] = "deterministic"
    usage: AgentUsageRecord | None = None

    @model_validator(mode="after")
    def check_report(self):
        ids = validate_references(self.claims, self.evidence)
        if self.equity_ranges and self.equity_ranges != ranges(self.brief, self.evidence, self.conflicts, self.metrics):
            raise ValueError("Per-share scenarios do not reconcile to annual statements")
        if self.earnings_variation and self.earnings_variation != earnings_variation(
            self.brief, self.evidence, self.conflicts, self.metrics
        ):
            raise ValueError("Earnings variability disagrees with the statements")
        items = {item.evidence_id: item for item in self.evidence}
        if any(alias in ids or target not in ids for alias, target in self.evidence_aliases.items()):
            raise ValueError("Report contains an invalid evidence alias")
        for conflict in self.conflicts:
            if not ids.issuperset(conflict.evidence_ids):
                raise ValueError("Conflict references unknown evidence")
        if self.coverage and any(not ids.issuperset(o.evidence_ids) for o in self.coverage.objectives):
            raise ValueError("Objective references unknown evidence")
        if any(not ids.issuperset(item.evidence_ids) for item in self.limitations):
            raise ValueError("Report limitation references unknown evidence")
        metrics = {point.metric_id: point for point in self.metrics}
        claims = {claim.claim_id for claim in self.claims}
        if len(metrics) != len(self.metrics) or not claims.isdisjoint(metrics):
            raise ValueError("Report item references must be unique")
        for point in self.metrics:
            item = items.get(point.evidence_id)
            if item is None or not item.available_by(self.brief.as_of) or (point.period and point.period.end > self.brief.as_of):
                raise ValueError("Report metric has missing or out-of-scope evidence")
            if point.kind in {"observed", "derived"}:
                value = FinancialObservation.model_validate(
                    point.model_dump(include=set(FinancialObservation.model_fields))
                )
                valid = (value in item.observations and (point.kind == "derived") == bool(value.method)) or (
                    point.kind == "observed" and not (value.method or value.price_basis or value.as_of)
                    and
                    item.source.name != "FinPilot calculator"
                    and (value.metric, value.value, value.unit, value.period)
                    == (item.observation, item.value, item.unit, item.period)
                )
            else:
                valid = (
                    point.metric == item.observation
                    and (point.value, point.unit, point.period) == (item.value, item.unit, item.period)
                    and item.source.name == "FinPilot calculator"
                    and (point.kind == "scenario") == (item.observation.casefold() == "dcf")
                )
            if not valid:
                raise ValueError("Report metric does not match its source value, unit and period")
            if not ids.issuperset(point.input_evidence_ids):
                raise ValueError("Report metric lacks its input evidence")
            if any(not items[eid].available_by(self.brief.as_of) for eid in point.input_evidence_ids):
                raise ValueError("Report calculation uses out-of-scope evidence")
            if point.kind in {"calculated", "scenario"} and point.assumptions != item.assumptions:
                raise ValueError("Report calculation assumptions must match their evidence")
            if point.kind == "calculated":
                inputs = [
                    assumption.split(": ", 1)[1] for assumption in item.assumptions
                    if assumption.startswith("Observed operand evidence: ")
                ]
                expected = {self.evidence_aliases.get(eid, eid) for eid in inputs}
                if not expected or set(point.input_evidence_ids) != expected:
                    raise ValueError("Calculated metrics require their actual operand evidence")
            if point.kind == "scenario" and not {"cash_flows", "discount_rate", "terminal_growth"} <= {
                assumption.partition("=")[0] for assumption in point.assumptions
            }:
                raise ValueError("Scenario metrics require explicit assumptions")
        if self.valuation_v2:
            expected = evaluate(
                self.brief, self.evidence, self.conflicts, self.metrics, self.limitations,
                version=self.valuation_v2.version,
            )
            # Early V4 bank snapshots serialized an unordered collection of input IDs.
            # Preserve their citation order only when every ID and multiplicity matches.
            if (expected.version == 4 and expected.primary_method == "Residual income"
                    and sorted(expected.references) == sorted(self.valuation_v2.references)):
                expected = expected.model_copy(update={"references": self.valuation_v2.references})
            if self.equity_ranges or self.valuation_v2 != expected:
                raise ValueError("Valuation V2 does not reconcile with snapshot inputs")
        if self.valuation_assessment and self.valuation_assessment != assess_price(self):
            raise ValueError("Valuation assessment disagrees with its evidence")
        references = claims | set(metrics)
        if self.publication:
            from app.agents.publication import publish
            if self.publication != publish(self, version=self.publication.version):
                raise ValueError("Publication differs from the underlying report")
            for insight in [*self.publication.findings, *self.publication.risks, *self.publication.sections]:
                if not references.issuperset(insight.references):
                    raise ValueError("Unresolved publication reference")
            if not references.issuperset(self.publication.thesisReferences):
                raise ValueError("Unresolved thesis reference")
        if any(not items[eid].available_by(self.brief.as_of) for claim in self.claims for eid in claim.evidence_ids):
            raise ValueError("Report claim uses out-of-scope evidence")
        for claim in self.claims:
            if claim.kind == "source_observation" and (
                len(claim.evidence_ids) != 1
                or not (items[claim.evidence_ids[0]].source.published_at or items[claim.evidence_ids[0]].source.published_on)
                or items[claim.evidence_ids[0]].observation != claim.statement
            ):
                raise ValueError("Attributed source text must match a dated evidence record")
        if len({s.specialist for s in self.sections}) != len(self.sections):
            raise ValueError("Report sections must be unique")
        if len({s.scope for s in self.analysis}) != len(self.analysis):
            raise ValueError("Report analysis scopes must be unique")
        for sequence in [
            self.executive_highlights,
            *(s.references for s in [*self.sections, *self.insights, *self.analysis, *self.executive_summary]),
        ]:
            if len(set(sequence)) != len(sequence) or not references.issuperset(sequence):
                raise ValueError("Report contains an invalid findings reference")
        if any(insight.kind == "observed_change" and not insight.supports_observed_change(metrics) for insight in self.insights):
            raise ValueError("Reported change does not compare compatible observations")
        for change in self.comparisons:
            first, last = (metrics.get(ref) for ref in change.references)
            if first is None or last is None or ReportComparison.between(first, last) != change:
                raise ValueError("Report comparison does not match its source observations")
        for series in self.chart_series:
            if len(series) < 2 or any(mid not in metrics or metrics[mid].period is None for mid in series):
                raise ValueError("Chart series requires at least two dated metrics")
            points = [metrics[mid] for mid in series]
            if len({(p.metric, p.unit, p.period.label) for p in points}) != 1:
                raise ValueError("Chart series mixes metrics, units or periods")
            dates = [point.period.end for point in points]
            if dates != sorted(set(dates)):
                raise ValueError("Chart series dates must be strictly increasing")
        if self.investment_assessment:
            from app.agents.answering import verify_answer
            verify_answer(self)
        return self
