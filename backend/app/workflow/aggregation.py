"""Deterministic handoff from reviewed research to report generation."""

from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.models.evidence import Evidence, FinancialObservation, Text
from app.models.orchestration import ResearchGap, ReviewedResearch
from app.models.schemas import (
    Claim, EvidenceConflict, ResearchBrief, ResearchError, Specialist, SpecialistTask,
    UnavailableData, comparable_periods, validate_references,
)
from app.tools.contracts import financial_metric


class FindingGroup(BaseModel):
    specialist: Specialist
    objective: Text
    status: Literal["complete", "partial", "failed"]
    task_id: Text | None = None
    attempt: int = Field(default=1, ge=1)
    claims: list[Claim] = Field(default_factory=list)
    evidence_ids: list[Text] = Field(default_factory=list)
    assumptions: list[Text] = Field(default_factory=list)
    unavailable_data: list[UnavailableData] = Field(default_factory=list)


class AggregatedResearch(BaseModel):
    research_id: Text
    brief: ResearchBrief
    status: Literal["complete", "partial", "failed"]
    groups: list[FindingGroup] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    evidence_aliases: dict[Text, Text] = Field(default_factory=dict)
    gaps: list[ResearchGap] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    errors: list[ResearchError] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_registry(self):
        ids = validate_references([claim for group in self.groups for claim in group.claims], self.evidence)
        if len({group.specialist for group in self.groups}) != len(self.groups):
            raise ValueError("An aggregation must contain at most one reviewed group per specialist")
        for item in [*self.groups, *self.gaps, *self.conflicts, self.brief]:
            if not ids.issuperset(item.evidence_ids):
                raise ValueError("Aggregation references evidence outside its registry")
        for alias, target in self.evidence_aliases.items():
            if alias in ids or target not in ids:
                raise ValueError("Invalid evidence alias")
        return self


def _annual_earnings_multiple(records: dict[str, Evidence], brief: ResearchBrief,
                              conflicts: list[EvidenceConflict]) -> Evidence | None:
    """Preserve a quote-based annual P/E even when valuation synthesis fails."""
    disputed = {eid for conflict in conflicts for eid in conflict.evidence_ids}
    observations = [(eid, obs) for eid, item in records.items()
                    if eid not in disputed and item.available_by(brief.as_of)
                    and item.source.listing in (None, brief.ticker)
                    for obs in item.observations if obs.period and obs.period.end <= brief.as_of]

    def latest(rows):
        if not rows:
            return None
        end = max(point.period.end for _, point in rows)
        comparable = [(eid, point) for eid, point in rows if point.period.end == end]
        return comparable[0] if len({(point.value, point.unit) for _, point in comparable}) == 1 else None

    quote = latest([(eid, point) for eid, point in observations if point.metric == "Quote price"])
    if not quote:
        return None
    price_id, price = quote
    if brief.currency and price.unit != brief.currency:
        return None
    if price.value <= 0 or (brief.as_of - price.period.end).days > 7:
        return None
    if any(point.metric == "Unadjusted closing price" and point.unit == price.unit and
           (point.period.end > price.period.end or
            (price.price_basis == point.price_basis == "session_close" and point.period.end == price.period.end
             and point.value > 0 and abs(point.value - price.value) / point.value >= Decimal(".01")))
           for _, point in observations):
        return None
    earnings = latest([(eid, point) for eid, point in observations
                       if point.metric == "Diluted EPS" and point.period.label == "annual"
                       and point.unit == f"{price.unit}/share" and point.period.end <= price.period.end])
    if not earnings:
        return None
    eps_id, eps = earnings
    if eps.value <= 0 or (price.period.end - eps.period.end).days > 550:
        return None
    try:
        result = financial_metric("pe", float(price.value), float(eps.value)).evidence[0]
    except (ArithmeticError, ValueError):
        return None
    return result.model_copy(update={
        "evidence_id": f"annual-pe:{price_id}:{eps_id}",
        "period": price.period,
        "assumptions": [*result.assumptions, f"Observed operand evidence: {price_id}",
                        f"Observed operand evidence: {eps_id}", f"Numerator source: {price_id} · Quote price",
                        f"Denominator source: {eps_id} · Diluted EPS for fiscal year ended {eps.period.end}"],
    })


def annual_returns(records: dict[str, Evidence], brief: ResearchBrief,
                   conflicts: list[EvidenceConflict]) -> list[Evidence]:
    """Latest annual income over the mean of two consecutive year-end balances."""
    disputed = {eid for conflict in conflicts for eid in conflict.evidence_ids}
    statements = []
    for item in records.values():
        source = item.source
        if not item.period or item.period.label != "annual" or not item.available_by(brief.as_of):
            continue
        # Legacy Yahoo snapshots identify the listing in the security URL.
        if source.listing != brief.ticker and not (
            not source.listing and source.name == "Yahoo Finance"
            and str(source.url) == f"https://finance.yahoo.com/quote/{brief.ticker}/financials/"
        ):
            continue
        if source.name == "FinPilot calculator" or not item.observations:
            continue
        statements.append(item)
    if not statements:
        return []
    latest = max(item.period.end for item in statements)

    def point(item: Evidence, name: str) -> FinancialObservation | None:
        matching = [obs for obs in item.observations if obs.metric == name and obs.period
                    and obs.period.label == "annual" and obs.period.end == item.period.end
                    and not obs.method and len(obs.unit) == 3 and obs.unit.isalpha()
                    and obs.unit.isascii() and obs.unit.isupper()]
        return matching[0] if len(matching) == 1 else None

    candidates = defaultdict(list)
    for current in statements:
        if current.period.end != latest or current.evidence_id in disputed:
            continue
        income = point(current, "Net income")
        if not income:
            continue
        for prior in statements:
            if prior.evidence_id in disputed or not comparable_periods(prior.period, current.period):
                continue
            if any(getattr(current.source, field) != getattr(prior.source, field)
                   for field in ("name", "issuer_id", "reporting_basis")):
                continue
            if income.period.start and (income.period.start - prior.period.end).days != 1:
                continue
            for name, metric in (("Total assets", "roa"), ("Stockholders equity", "roe")):
                opening, closing = point(prior, name), point(current, name)
                if not opening or not closing or not opening.unit == closing.unit == income.unit:
                    continue
                if min(opening.value, closing.value) <= 0:
                    continue
                average = (opening.value + closing.value) / 2
                try:
                    result = financial_metric(metric, float(income.value), float(average)).evidence[0]
                except (ArithmeticError, ValueError):
                    continue
                candidates[metric].append(result.model_copy(update={
                    "evidence_id": f"annual-{metric}:{current.evidence_id}:{prior.evidence_id}",
                    "period": income.period,
                    "assumptions": [
                        *result.assumptions,
                        f"Observed operand evidence: {current.evidence_id}",
                        f"Observed operand evidence: {prior.evidence_id}",
                        f"Numerator source: {current.evidence_id} · Net income for year ended {latest}",
                        f"Denominator source: {prior.evidence_id} · {name} at {prior.period.end}",
                        f"Denominator source: {current.evidence_id} · {name} at {latest}",
                        f"Average {name.lower()} = ({opening.value} + {closing.value}) / 2 in {income.unit}",
                    ],
                }))
    # Do not silently choose among competing versions of the same two periods.
    return [items[0] for items in candidates.values() if len(items) == 1]


def aggregate_research(
    research: ReviewedResearch, tasks: Sequence[SpecialistTask] | None = None,
) -> AggregatedResearch:
    """Normalize identical records, retaining separate evidence when a conflict needs both IDs."""
    research = ReviewedResearch.model_validate(research.model_dump(mode="python"))
    findings = {output.specialist: output for output in research.findings}
    requested = {
        task.specialist: task.objective
        for task in (research.brief.specialist_tasks if tasks is None else tasks)
    }
    if tasks is None and findings:
        requested = {role: requested.get(role, research.brief.objectives[0]) for role in findings}
    for role in [*findings, *(gap.specialist for gap in research.gaps)]:
        requested.setdefault(role, research.brief.objectives[0])

    conflict_peers: dict[str, set[str]] = defaultdict(set)
    for conflict in research.conflicts:
        for eid in conflict.evidence_ids:
            conflict_peers[eid].update(set(conflict.evidence_ids) - {eid})
    evidence: dict[str, Evidence] = {}
    remap: dict[str, str] = {}
    identical: dict[str, list[set[str]]] = defaultdict(list)
    records = [
        *research.evidence, *research.brief.evidence,
        *(item for output in research.findings for item in output.evidence),
    ]
    for item in records:
        eid = item.evidence_id
        if eid in remap:
            if item != evidence[remap[eid]].model_copy(update={"evidence_id": eid}):
                raise ValueError("The same evidence ID identifies conflicting records")
            continue
        fingerprint = json.dumps(item.model_dump(mode="json", exclude={"evidence_id"}), sort_keys=True)
        group = next((group for group in identical[fingerprint] if group.isdisjoint(conflict_peers[eid])), None)
        if group is None:
            evidence[eid] = item
            remap[eid] = eid
            identical[fingerprint].append({eid})
        else:
            remap[eid] = remap[next(iter(group))]
            group.add(eid)

    def references(ids: list[str]) -> list[str]:
        return list(dict.fromkeys(remap[eid] for eid in ids if eid in remap))

    def distinct_claims(claims: list[Claim]) -> list[Claim]:
        unique = {}
        for claim in claims:
            normalized = claim.model_copy(update={"evidence_ids": references(claim.evidence_ids)})
            fingerprint = json.dumps(normalized.model_dump(exclude={"claim_id"}), sort_keys=True)
            unique.setdefault(fingerprint, normalized)
        return list(unique.values())

    gaps = [gap.model_copy(update={"evidence_ids": references(gap.evidence_ids)}) for gap in research.gaps]
    groups = []
    for role, objective in requested.items():
        output = findings.get(role)
        if output is None:
            groups.append(FindingGroup(specialist=role, objective=objective, status="failed"))
            if not any(gap.specialist == role for gap in gaps):
                gaps.append(ResearchGap(
                    specialist=role, code="missing_output", detail="No reviewed findings were returned",
                    actionable=False,
                ))
            continue
        groups.append(FindingGroup(
            specialist=role, objective=objective, status=output.status, task_id=output.task_id,
            attempt=output.attempt, assumptions=output.assumptions, unavailable_data=output.unavailable_data,
            evidence_ids=references([item.evidence_id for item in output.evidence]),
            claims=distinct_claims(output.claims),
        ))

    conflicts = [conflict.model_copy(update={"evidence_ids": references(conflict.evidence_ids)})
                 for conflict in research.conflicts]
    fundamental = next((group for group in groups if group.specialist == "fundamental"), None)
    if fundamental:
        for derived in annual_returns(evidence, research.brief, conflicts):
            if derived.evidence_id not in evidence:
                evidence[derived.evidence_id] = derived
                fundamental.evidence_ids.append(derived.evidence_id)

    valuation = next((group for group in groups if group.specialist == "valuation"), None)
    if valuation and not any(evidence[eid].observation == "pe" for eid in valuation.evidence_ids):
        multiple = _annual_earnings_multiple(evidence, research.brief, conflicts)
        if multiple:
            evidence[multiple.evidence_id] = multiple
            valuation.evidence_ids.append(multiple.evidence_id)

    brief_ids = references([*research.brief.evidence_ids, *(item.evidence_id for item in research.brief.evidence)])
    brief = research.brief.model_copy(update={"evidence": [evidence[eid] for eid in brief_ids], "evidence_ids": brief_ids})
    status = research.status
    if status == "complete" and (gaps or research.conflicts or any(group.status != "complete" for group in groups)):
        status = "partial"
    return AggregatedResearch(
        research_id=research.research_id, brief=brief, status=status, groups=groups,
        evidence=list(evidence.values()), evidence_aliases={eid: canonical for eid, canonical in remap.items() if eid != canonical},
        conflicts=conflicts,
        gaps=gaps, errors=list({
            error.model_dump_json(): error
            for error in [*research.errors, *(e for output in research.findings for e in output.errors)]
        }.values()),
    )
