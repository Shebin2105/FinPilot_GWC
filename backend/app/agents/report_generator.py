"""Select a grounded report narrative and render it using validated findings."""

from ast import literal_eval
from collections import defaultdict
from collections.abc import Callable
from decimal import Decimal
from html import escape
import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from app.agents.prompts import build_prompt
from app.agents.guardrails import (
    AgentBudget, detect_prompt_injection, invoke_structured_with_fallback, make_error,
    model_prompt_cost, role_capacity, utc_now, wrap_untrusted,
)
from app.agents.report_summary import executive_summary, format_value, metric_label
from app.agents.observed_findings import STRUCTURED_SUMMARY_GAP, mentions_company
from app.agents.research_tools import unrequested_fiscal_year
from app.core.config import Settings
from app.models.relative_valuation import METRICS as RELATIVE_METRICS, ANNUAL, assess_price, evaluate
from app.tools.news_events import distinct
from app.tools.price_models import earnings_variation
from app.models.evidence import Evidence, FinancialObservation, Text
from app.models.schemas import (
    AgentUsageRecord, Claim, FinalReport, ReportAnalysis, ReportComparison, ReportCoverage,
    ReportInsight, ReportLimitation, ReportMetric, ReportSection, ResearchError, Specialist,
)
from app.tools.contracts import dcf, financial_metric
from app.tools.sessions import session_for
from app.workflow.aggregation import AggregatedResearch
from app.workflow.requirements import assess
from app.agents.publication import publish, readable
from app.agents.reader import editorial_text, price_constraint, uncertainties
from app.models.publication_format import day, money, multiple, pct
from app.tools.news_events import relevant_headline

_UNSUPPORTED_PROSE = re.compile(
    r"\d|\b(?:percent|hundred|thousand|million|billion|trillion|double[ds]?|triple[ds]?|"
    r"guaranteed|price target|should buy|should sell|upside potential)\b", re.IGNORECASE,
)
_MARKET_METRICS = {"Quote price", "Market capitalization"}
_VALUATION_METRICS = _MARKET_METRICS | RELATIVE_METRICS | ANNUAL | {
    "Published fair value",
    "Provider beta", "Beta",
    "Diluted EPS", "Free cash flow", "EBITDA", "pe", "ev_multiple", "DCF",
    "Enterprise value", "Trailing P/E", "Trailing P/S", "Price / book", "EV/EBITDA",
}
_MARKET_RISK = {"Annualized volatility", "Maximum drawdown", "Beta", "Annualized downside deviation",
                "Historical VaR (1 day, 95%)", "Expected shortfall (1 day, 95%)"}
_RISK_METRICS = _MARKET_RISK | {
    "Current debt", "Cash / current debt", "Net income", "Total debt", "Cash and equivalents", "Current ratio", "Debt-to-equity",
    "debt_to_equity", "current_ratio",
    "interest_coverage", "net_debt_to_ebitda",
    "Net debt", "Net debt / EBITDA", "Quick ratio", "Interest coverage",
}
_TECHNICAL_METRICS = {
    "Relative price return", "Relative annualized volatility", "Relative maximum drawdown",
    "Cash dividend per share", "Stock split ratio", "Recorded distributions and splits",
    "Quote price", "Unadjusted closing price", "Daily trading volume", "20-session SMA", "20-session EMA",
    "14-session RSI", "MACD histogram", "Recent versus prior 20-session average volume",
    "Annualized volatility", "Maximum drawdown",
    "20-session low", "20-session high", "growth", "return", "cagr",
    "MACD line", "MACD signal", "14-session ATR", "Annualized downside deviation", "Beta",
}
_SECTION_TITLES = {
    "fundamental": "Fundamental analysis",
    "technical": "Technical analysis",
    "news": "News, sentiment and catalysts",
    "valuation": "Valuation and scenarios",
    "risk": "Risk assessment",
}
REPORT_ATTEMPTS = 2
_MAX_CONTEXT_CHARS = 6500


class ReportDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    highlights: list[Text] = Field(min_length=1, max_length=5)
    insights: list[ReportInsight] = Field(default_factory=list, max_length=3)
    analysis: list[ReportAnalysis] = Field(default_factory=list, max_length=7)


class ReportMaterial(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    metrics: list[ReportMetric] = Field(default_factory=list)
    sections: list[ReportSection] = Field(default_factory=list)
    limitations: list[ReportLimitation] = Field(default_factory=list)


def _safe_interpretation(value: str) -> bool:
    return (
        readable(value) and not _UNSUPPORTED_PROSE.search(value)
        and not detect_prompt_injection(value)
        and not re.search(r"https?://|www\.|\b(?:buy now|sell now|risk.free|will certainly)\b", value, re.I)
    )


def _belongs(point: ReportMetric, record: Evidence, role: Specialist) -> bool:
    metric = point.metric
    if role == "fundamental":
        return (point.period is not None and point.period.label in {"annual", "quarterly"}) or (
            record.source.name == "FinPilot calculator" and metric not in _VALUATION_METRICS
        )
    if role == "valuation":
        return (metric in _VALUATION_METRICS or metric.startswith("Peer annualized ROE · ")
                or bool(point.period and point.period.label == "interim"))
    if role == "risk":
        return metric in _RISK_METRICS or bool(record.price_bars and metric in {
            "Unadjusted closing price", "Cash dividend per share", "Stock split ratio", "Recorded distributions and splits",
        })
    if role == "technical":
        return metric in _TECHNICAL_METRICS
    return False


def _calculation_metric(item: Evidence, aggregated: AggregatedResearch, records: dict[str, Evidence]) -> dict[str, Any] | None:
    """Recalculate a tool result and retain the inputs that support its value."""
    args = {}
    inputs = []
    for assumption in item.assumptions:
        if assumption.startswith("Observed operand evidence: "):
            eid = assumption.split(": ", 1)[1]
            inputs.append(aggregated.evidence_aliases.get(eid, eid))
        elif "=" in assumption and len(assumption) < 1500:
            key, value = assumption.split("=", 1)
            if key == "cash_flow_basis":
                args[key] = value
            if key in {"cash_flows", "discount_rate", "terminal_growth", "numerator", "denominator", "years"}:
                try:
                    args[key] = literal_eval(value)
                except (ValueError, SyntaxError):
                    return None
    scenario = item.observation.casefold() == "dcf"
    try:
        if scenario and {"cash_flows", "discount_rate", "terminal_growth"} <= args.keys() and item.unit:
            verified = dcf(unit=item.unit, **args).evidence[0]
        elif item.observation in {"roa", "roe"}:
            from app.workflow.aggregation import annual_returns
            verified = next((v for v in annual_returns(records, aggregated.brief, aggregated.conflicts)
                             if v.evidence_id == item.evidence_id and v.period == item.period
                             and v.assumptions == item.assumptions), None)
            if verified is None:
                return None
        elif not scenario and inputs and all(eid in records for eid in inputs):
            values = {
                value for eid in inputs
                for value in [records[eid].value, *(obs.value for obs in records[eid].observations)]
                if value is not None
            }
            if not {"numerator", "denominator"} <= args.keys():
                return None
            if any(
                type(args[key]) not in (int, float) or not any(float(value) == args[key] for value in values)
                for key in ("numerator", "denominator")
            ):
                return None
            verified = financial_metric(metric=item.observation, **args).evidence[0]
        else:
            return None
    except (ArithmeticError, TypeError, ValueError):
        return None
    if (verified.value, verified.unit) != (item.value, item.unit):
        return None
    return {
        "metric": item.observation, "value": item.value, "unit": item.unit, "period": item.period,
        "kind": "scenario" if scenario else "calculated", "assumptions": item.assumptions,
        "input_evidence_ids": list(dict.fromkeys(inputs)),
    }


def _price_checks(points: list[ReportMetric]) -> list[ReportLimitation]:
    closes = [p for p in points if p.metric == "Unadjusted closing price" and p.period and p.value > 0]
    quotes = [p for p in points if p.metric == "Quote price" and p.period and p.value > 0]
    issues = []
    for quote in quotes:
        matching = [p for p in closes if quote.unit == p.unit and p.price_basis != "snapshot"]
        if not matching:
            continue
        latest = max(matching, key=lambda p: p.period.end)
        if quote.period.end < latest.period.end:
            issues.append(ReportLimitation(
                item="Stale quote", reason=f"Quote on {quote.period.end} precedes the available close on {latest.period.end}.",
                specialist="technical", evidence_ids=list(dict.fromkeys([quote.evidence_id, latest.evidence_id])),
            ))
        if quote.price_basis != "session_close":
            continue
        for close in matching:
            if close.price_basis != "session_close" or quote.period.end != close.period.end:
                continue
            gap = abs(quote.value - close.value) / close.value
            if gap >= Decimal(".01"):
                issues.append(ReportLimitation(
                    item="Price discrepancy", specialist="technical",
                    reason=f"Same-session close on {close.period.end} differs by {gap * 100:.2f}% "
                           f"between the quote ({format_value(quote.value, quote.unit)}) and history "
                           f"({format_value(close.value, close.unit)}). Both readings are retained for reconciliation.",
                    evidence_ids=list(dict.fromkeys([quote.evidence_id, close.evidence_id])),
                ))
    return issues


def prepare_report(aggregated: AggregatedResearch) -> ReportMaterial:
    """Admit source-backed figures and explicitly label qualitative interpretation."""
    cutoff = aggregated.brief.as_of
    requested = " ".join([*aggregated.brief.objectives, *aggregated.brief.requirements,
                          aggregated.brief.investment_horizon or ""])
    records = {item.evidence_id: item for item in aggregated.evidence if item.available_by(cutoff)}
    material = ReportMaterial(limitations=[
        ReportLimitation(item=gap.code, reason=gap.detail, specialist=gap.specialist, evidence_ids=gap.evidence_ids)
        for gap in aggregated.gaps
    ])
    material.limitations.extend(ReportLimitation(item="brief", reason=note) for note in aggregated.brief.unresolved)
    reserved = {c.claim_id for group in aggregated.groups for c in group.claims}
    emitted: dict[str, list[ReportMetric]] = {}
    seen_news: set[str] = set()

    for group in aggregated.groups:
        policy_gaps = len(material.limitations)
        material.limitations.extend(
            ReportLimitation(item=item.item, reason=item.reason, specialist=group.specialist)
            for item in group.unavailable_data
            if group.status != "complete" and not unrequested_fiscal_year(item.item, requested, cutoff.year)
            and (item.item != STRUCTURED_SUMMARY_GAP or not any(
                gap.specialist == group.specialist and gap.code == "missing_evidence" for gap in aggregated.gaps
            ))
        )
        refs = []
        group_claims = group.claims
        if group.specialist == "news":
            # The source headline and publication date survive independently of model prose.
            cited = {eid for claim in group.claims for eid in claim.evidence_ids}
            eligible = sorted(
                (records[eid] for eid in group.evidence_ids if eid in records
                 and (records[eid].source.published_at or records[eid].source.published_on and records[eid].event) and records[eid].source.url
                 and (mentions_company(records[eid].observation, aggregated.brief.company, aggregated.brief.ticker)
                      or (records[eid].event and records[eid].source.listing == aggregated.brief.ticker
                          and mentions_company(records[eid].event.excerpt or "", aggregated.brief.company,
                                               aggregated.brief.ticker)))),
                key=lambda item: (item.evidence_id in cited, str(item.source.published_at or item.source.published_on)), reverse=True,
            )
            ranked = distinct([dict(headline=e.observation, url=e.source.url, evidence_id=e.evidence_id,
                                    published_at=e.source.published_at or e.source.published_on,
                                    event=e.event.model_dump() if e.event else {}, filing_form=e.source.form)
                               for e in eligible if relevant_headline(e.observation, e.event)])
            for row in ranked:
                item = records[row["evidence_id"]]
                key = " ".join(re.findall(r"\w+", item.observation.casefold()))
                if not key or key in seen_news or not relevant_headline(item.observation, item.event):
                    continue
                seen_news.add(key)
                claim_id = f"headline:{item.evidence_id}"
                while claim_id in reserved:
                    claim_id += ":"
                reserved.add(claim_id)
                group_claims = [*group_claims, Claim(
                    claim_id=claim_id, statement=item.observation, evidence_ids=[item.evidence_id],
                    kind="source_observation",
                )]
                if len(seen_news) == 4:
                    break
        for claim in group_claims:
            if re.fullmatch(rf"{group.specialist}-observed-\d+", claim.claim_id.split(":")[-1]) and (
                group.specialist == "news" or any(records[eid].observations for eid in claim.evidence_ids if eid in records)
            ):
                continue
            if not records.keys() >= set(claim.evidence_ids):
                reason = "Claim omitted because cited evidence is outside the report cutoff"
            elif group.specialist == "news" and not any(
                records[eid].source.published_at or records[eid].source.published_on for eid in claim.evidence_ids
            ):
                reason = "News interpretation did not cite a dated development"
            elif group.specialist == "news" and not any(
                relevant_headline(records[eid].observation, records[eid].event) for eid in claim.evidence_ids
            ):
                continue
            elif claim.kind != "source_observation" and not _safe_interpretation(claim.statement):
                if claim.implication and _safe_interpretation(claim.implication) and not detect_prompt_injection(claim.statement):
                    material.claims.append(claim.model_copy(update={
                        "statement": claim.implication, "implication": None,
                        "uncertainty": claim.uncertainty if claim.uncertainty and _safe_interpretation(claim.uncertainty) else None,
                        "severity": None, "likelihood": None, "monitoring_indicator": None, "mitigation": None,
                    }))
                    refs.append(claim.claim_id)
                reason = "Unverified numerical statement omitted. Independently supported figures are shown separately"
            else:
                fields = {
                    name: value if value and _safe_interpretation(value) else None
                    for name, value in (("implication", claim.implication), ("uncertainty", claim.uncertainty),
                                        ("mitigation", claim.mitigation), ("monitoring_indicator", claim.monitoring_indicator))
                }
                if any(getattr(claim, key) and value is None for key, value in fields.items()):
                    material.limitations.append(ReportLimitation(
                        item=claim.claim_id, reason="Unverified commentary was omitted",
                        specialist=group.specialist, evidence_ids=claim.evidence_ids, rejected_claim=True,
                    ))
                # Only deterministic, measured thresholds may supply a severity label.
                fields["severity"] = None
                material.claims.append(claim.model_copy(update=fields))
                refs.append(claim.claim_id)
                continue
            material.limitations.append(ReportLimitation(
                item=claim.claim_id, reason=reason, specialist=group.specialist, evidence_ids=claim.evidence_ids,
                rejected_claim=True,
            ))
        for eid in group.evidence_ids:
            item = records.get(eid)
            if item is None:
                continue
            if eid in emitted:
                refs.extend(point.metric_id for point in emitted[eid] if _belongs(point, item, group.specialist))
                continue
            values = []
            for obs in item.observations:
                if obs.period and (
                    obs.period.end > cutoff
                    or (obs.period.label in {"daily", "quote date"}
                        and session_for(aggregated.brief.exchange, obs.period.end).status == "closed")
                ):
                    material.limitations.append(ReportLimitation(
                        item=obs.metric, reason="Excluded an observation with an invalid or out-of-scope trading or reporting date",
                        specialist=group.specialist, evidence_ids=[eid],
                    ))
                    continue
                values.append({**obs.model_dump(), "kind": "derived" if obs.method else "observed"})
            if item.value is not None:
                if item.source.name == "FinPilot calculator":
                    calculated = _calculation_metric(item, aggregated, records)
                    if calculated:
                        values.append(calculated)
                    else:
                        material.limitations.append(ReportLimitation(
                            item=item.observation, reason="Calculation inputs, units or assumptions could not be verified",
                            specialist=group.specialist, evidence_ids=[eid],
                        ))
                else:
                    values.append({"metric": item.observation, "value": item.value, "unit": item.unit, "period": item.period})
            points = []
            for index, value in enumerate(values, 1):
                metric_id = f"metric:{eid}:{index}"
                while metric_id in reserved:
                    metric_id += ":"
                reserved.add(metric_id)
                points.append(ReportMetric(evidence_id=eid, metric_id=metric_id, **value))
            emitted[eid] = points
            refs.extend(point.metric_id for point in points if _belongs(point, item, group.specialist))
        status = group.status
        if status == "complete" and (
            not refs or len(material.limitations) > policy_gaps
            or any(gap.specialist == group.specialist for gap in aggregated.gaps)
        ):
            status = "partial"
        if not refs and not any(gap.specialist == group.specialist for gap in material.limitations):
            material.limitations.append(ReportLimitation(
                item="findings", reason="No eligible findings were available", specialist=group.specialist,
            ))
        material.sections.append(ReportSection(
            specialist=group.specialist, objective=group.objective, status=status,
            references=list(dict.fromkeys(refs)),
        ))
    linked = {ref for section in material.sections for ref in section.references}
    material.metrics = [point for points in emitted.values() for point in points if point.metric_id in linked]
    risk = next((section for section in material.sections if section.specialist == "risk"), None)
    if risk:
        # A specialist failure does not erase financial facts verified through other roles.
        risk.references = list(dict.fromkeys([
            *risk.references, *(point.metric_id for point in material.metrics if point.metric in _RISK_METRICS),
        ]))
    _check_claim_context(material)
    checks = _price_checks(material.metrics)
    material.limitations.extend(checks)
    if checks:
        for section in material.sections:
            if section.specialist in {"technical", "valuation"} and section.status == "complete":
                section.status = "partial"
    return material


def _item_index(material: ReportMaterial) -> dict[str, Claim | ReportMetric]:
    return {**{c.claim_id: c for c in material.claims}, **{m.metric_id: m for m in material.metrics}}


def _evidence_ids(item: Claim | ReportMetric) -> list[str]:
    return item.evidence_ids if isinstance(item, Claim) else [item.evidence_id, *item.input_evidence_ids]


def _cross_specialist(refs: set[str], groups: dict, items: dict) -> bool:
    for left, left_refs in groups.items():
        for right, right_refs in groups.items():
            if left == right:
                continue
            for a in refs & left_refs:
                for b in refs & right_refs:
                    if a == b or (a in right_refs and b in left_refs):
                        continue
                    first, second = items[a], items[b]
                    if set(_evidence_ids(first)).isdisjoint(_evidence_ids(second)) or (
                        isinstance(first, ReportMetric) and isinstance(second, ReportMetric)
                        and first.metric != second.metric
                    ):
                        return True
    return False


def _invalid_macd(text: str, metrics: list[ReportMetric]) -> bool:
    """Compare a present-tense signal claim only with a single aligned snapshot."""
    assertion = re.search(
        r"\bmacd(?: line)? (?:is|remains|sits|stands|lies) (above|below) (?:its |the )?signal\b",
        text, re.I,
    )
    if not assertion:
        return False
    direction = 1 if assertion[1].lower() == "above" else -1
    opposite = "negative" if direction > 0 else "positive"
    if re.search(rf"\bhistogram (?:is|remains|turned) {opposite}\b", text, re.I):
        return True
    relevant = [p for p in metrics if p.metric in {"MACD line", "MACD signal", "MACD histogram"}
                and p.period and p.period.label == "daily"]
    if not relevant:
        return True
    end = max(p.period.end for p in relevant)
    current = [p for p in relevant if p.period.end == end]
    if len({p.unit for p in current}) > 1:
        return True
    values = defaultdict(set)
    for point in current:
        values[point.metric].add(point.value)
    if any(len(group) > 1 for group in values.values()):
        return True
    spreads = list(values["MACD histogram"])
    if values["MACD line"] and values["MACD signal"]:
        spreads.append(next(iter(values["MACD line"])) - next(iter(values["MACD signal"])))
    return not spreads or any(direction * spread <= 0 for spread in spreads)


def _unsupported_context(text: str, metrics: list[ReportMetric]) -> bool:
    """Check specific verifiable availability and time-window claims, including caveats."""
    if _invalid_macd(text, metrics):
        return True
    names = {m.metric for m in metrics}
    missing = r"(?:missing|unavailable|absent|not (?:provided|available))"
    for sentence in re.split(r"[.;]", text.lower()):
        if re.search(r"\b(?:obv|on.balance volume)\b", sentence) and not any(
            "obv" in n.lower() or "on-balance volume" in n.lower() for n in names
        ):
            return True
        if re.search(r"\b(?:prior|previous) (?:daily )?close\b", sentence):
            closes = [m for m in metrics if m.metric == "Unadjusted closing price" and m.period]
            dates = sorted({m.period.end for m in closes})
            if len(dates) < 2 or (dates[-1] - dates[-2]).days > 7:
                return True
        if not re.search(missing, sentence):
            continue
        if "Operating cash flow" in names and re.search(r"\bcash[ -]flow\b", sentence):
            if not re.search(r"(?:quarterly|forward|projected|future|segment|monthly|free) (?:operating )?cash[ -]flow|cash[ -]flow (?:projections?|forecasts?|estimates?)", sentence):
                return True
        if "pe" in names and re.search(r"(?:deterministic|calculated|derived) multiples?\b", sentence):
            return True
    return False


def _check_claim_context(material: ReportMaterial) -> None:
    """Omit unsupported commentary without dropping the underlying verified metrics."""
    invalid = {
        claim.claim_id for claim in material.claims if claim.kind != "source_observation"
        and _unsupported_context(". ".join(filter(None, (claim.statement, claim.implication, claim.uncertainty))),
                                 material.metrics)
    }
    # Aggregation can supply annual earnings multiples after specialist review.
    # Reconcile earlier missing-data notes without hiding gaps in forward estimates.
    if any(p.metric == "pe" and p.evidence_id.startswith("annual-pe:") for p in material.metrics):
        for gap in material.limitations:
            if gap.specialist != "valuation":
                continue
            if gap.item.casefold() == "p/e multiple":
                gap.item = "Annual P/E basis"
                gap.reason = "Annual P/E was calculated after specialist review. It does not establish a forward multiple."
            elif gap.item == "missing_evidence":
                gap.reason = gap.reason.replace("P/E multiple, ", "")
    if not invalid:
        return
    for section in material.sections:
        for ref in section.references:
            if ref in invalid:
                material.limitations.append(ReportLimitation(
                    item=ref, specialist=section.specialist, rejected_claim=True,
                    reason="Commentary about data availability or a trading indicator lacked matching evidence.",
                ))
                if section.status == "complete":
                    section.status = "partial"
        section.references = [ref for ref in section.references if ref not in invalid]
    material.claims = [claim for claim in material.claims if claim.claim_id not in invalid]


_PROCESS_COMMENT = re.compile(
    r"\b(?:workflow|agent|specialist|provider returned|tool call|token budget|research coverage|news review failed|"
    r"(?:technical|news|risk|valuation|fundamental) coverage|structured summary|"
    r"(?:data|evidence|figures|estimates?|information|comparative|results?|periods?|detail|safety|value)"
    r" (?:was |were |is |are )?(?:not |never )?(?:supplied|provided|returned)|"
    r"only one annual period is available)\b", re.I
)
_ABSENCE = re.compile(
    r"\b(?:no|missing|absent|unavailable|without|not (?:stated|provided|supplied|available))\b", re.I
)
_MODEL_NAME = re.compile(r"\b(?:DCF|FCFE|fair value|margin of safety|discounted cash flow)\b", re.I)


def _process_sentence(text: str) -> bool:
    # A draft cannot certify the absence of prices computed later in publication.
    return bool(_PROCESS_COMMENT.search(text) or (_MODEL_NAME.search(text) and _ABSENCE.search(text)
                                                  and re.search(r"missing|absent|unavailable|not |supplied|provided|no (?:DCF|FCFE|fair value)", text, re.I)))


def _direction_errors(item: ReportAnalysis, metrics: dict[str, ReportMetric]) -> list[str]:
    points = [metrics[ref] for ref in item.references if ref in metrics]
    by_name = defaultdict(list)
    for change in _comparisons(points)[0]:
        by_name[metrics[change.references[0]].metric].append(change.difference)
    errors = []
    for sentence in re.split(r"(?<=[.!?])\s+", item.interpretation + ". " + item.uncertainty):
        for name in {p.metric for p in points}:
            direction = _stated_direction(name, sentence)
            if not direction:
                continue
            if not by_name[name]:
                errors.append("A directional interpretation requires two compatible cited periods.")
            elif any(direction * change <= 0 for change in by_name[name]):
                errors.append("An interpretation reverses the direction of its cited data.")
    return errors


def validate_draft(
    draft: ReportDraft, aggregated: AggregatedResearch, material: ReportMaterial, exposed: list[str],
) -> list[str]:
    items = _item_index(material)
    groups = {s.specialist: set(s.references) for s in material.sections}
    registry = {e.evidence_id: e for e in aggregated.evidence}
    metrics = {point.metric_id: point for point in material.metrics}
    errors = []
    for refs in [draft.highlights, *(item.references for item in [*draft.insights, *draft.analysis])]:
        if len(set(refs)) != len(refs) or not set(exposed).issuperset(refs) or not items.keys() >= set(refs):
            return ["Use distinct finding IDs from the supplied context."]
    for item in [*draft.analysis, *draft.insights]:
        points = [metrics[ref] for ref in item.references if ref in metrics]
        if any(point.kind == "scenario" for point in points) and any(
            point.metric in {*_MARKET_METRICS, "Unadjusted closing price", "Diluted EPS", "pe", "ev_multiple"}
            for point in points
        ):
            errors.append("Discuss DCF separately from quoted equity or per-share figures without a verified reconciliation.")
    if len({item.scope for item in draft.analysis}) != len(draft.analysis):
        errors.append("Write at most one paragraph per analysis scope.")
    for item in draft.analysis:
        refs = set(item.references)
        if any(_process_sentence(value) for value in (item.interpretation, item.uncertainty)):
            errors.append("Discuss business implications instead of research operations or missing calculations.")
        if _unsupported_context(item.interpretation + ". " + item.uncertainty, material.metrics):
            errors.append("Use the supplied metrics when describing availability, indicators and trading windows.")
        if not all(_safe_interpretation(text) for text in (item.interpretation, item.uncertainty)):
            errors.append("Use qualitative analysis only. The renderer supplies verified figures and citations.")
        if item.scope not in {"synthesis", "outlook"} and not refs <= groups.get(item.scope, set()):
            errors.append("Section analysis must cite findings from its own section.")
        if item.scope == "synthesis" and not _cross_specialist(refs, groups, items):
            errors.append("Synthesis must connect distinct findings across specialists.")
        errors.extend(_direction_errors(item, metrics))
    for insight in draft.insights:
        refs = set(insight.references)
        linked = {role for role, ids in groups.items() if refs & ids}
        if insight.kind in {"context", "valuation_context", "risk_context"}:
            required = {"valuation_context": "valuation", "risk_context": "risk"}.get(insight.kind)
            groups_represented = {frozenset(refs & ids) for ids in groups.values() if refs & ids}
            if len(groups_represented) < 2 or (required and required not in linked):
                errors.append("Cross-specialist insights need distinct findings from the relevant roles.")
        elif insight.kind == "reviewed_conflict":
            evidence = {eid for ref in refs for eid in _evidence_ids(items[ref])}
            if not any(set(conflict.evidence_ids) <= evidence for conflict in aggregated.conflicts):
                errors.append("Link a conflict only when all its reviewed evidence is represented.")
        elif insight.kind == "different_periods":
            windows = set()
            for ref in refs:
                item = items[ref]
                periods = (
                    [item.period] if isinstance(item, ReportMetric) and item.period
                    else [registry[eid].period for eid in _evidence_ids(item)]
                )
                if any(periods):
                    windows.add(frozenset((p.start, p.end, p.label) for p in periods if p))
            if len(windows) < 2:
                errors.append("A period comparison needs distinct dated periods.")
        elif insight.kind == "observed_change" and not insight.supports_observed_change(metrics):
            errors.append("An observed change needs two dated observations of the same measure and unit.")
    return list(dict.fromkeys(errors))


def _stated_direction(metric: str, statement: str) -> int:
    direction = re.search(
        rf"\b{re.escape(metric)}\s+(?P<up>rose|increased|grew|expanded)\b|"
        rf"\b{re.escape(metric)}\s+(?P<down>fell|declined|decreased|contracted)\b",
        statement, re.IGNORECASE,
    )
    return (1 if direction.group("up") else -1) if direction else 0


def _repair_analysis(
    item: ReportAnalysis, material: ReportMaterial, exposed: list[str],
) -> ReportAnalysis | None:
    """Keep only independently readable sentences. Never guess or widen the evidence scope."""
    if any(detect_prompt_injection(t) for t in (item.interpretation, item.uncertainty)):
        return None
    refs = list(dict.fromkeys(item.references))
    if not set(refs) <= set(exposed):
        return None
    if item.scope not in {"synthesis", "outlook"}:
        own = next((s.references for s in material.sections if s.specialist == item.scope), [])
        if not set(refs) <= set(own):
            return None

    def clean(value: str) -> str:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", value.strip())
        valid = []
        for sentence in sentences:
            if _process_sentence(sentence):
                continue
            if not _safe_interpretation(sentence) or _unsupported_context(sentence, material.metrics):
                return ""
            if not valid and re.match(r"^(This|These|That|It|They|However|Therefore)\b", sentence) and sentence != sentences[0]:
                return ""
            valid.append(sentence)
        return " ".join(valid)

    body = clean(item.interpretation)
    if not body:
        return None
    caveat = clean(item.uncertainty)
    if not caveat:
        if not _process_sentence(item.uncertainty) or not _safe_interpretation(item.uncertainty):
            return None
        caveat = {
            "technical": "A change in price direction or volume could alter this reading.",
            "fundamental": "The next comparable results will show whether these operating trends persist.",
            "risk": "Exposure can change as financing needs and liquidity change.",
            "valuation": "The interpretation depends on the durability of earnings and the choice of comparison.",
            "news": "The financial effect depends on implementation and timing.",
            "outlook": "The outlook depends on whether the business can sustain its recent performance.",
            "synthesis": "The relationship may change as operating conditions and market expectations evolve.",
        }[item.scope]
    return item.model_copy(update={"references": refs, "interpretation": body, "uncertainty": caveat})


def retain_valid_analysis(
    draft: ReportDraft, aggregated: AggregatedResearch, material: ReportMaterial, exposed: list[str],
) -> tuple[ReportDraft, list[str]]:
    """Keep valid paragraphs when a separate paragraph fails local evidence checks."""
    retained = []
    rejected = []
    seen = set()
    for item in draft.analysis:
        single = ReportDraft(highlights=item.references[:1], analysis=[item])
        if item.scope in seen:
            rejected.append(item.scope)
            continue
        if validate_draft(single, aggregated, material, exposed):
            repaired = _repair_analysis(item, material, exposed)
            if repaired:
                candidate = ReportDraft(highlights=repaired.references[:1], analysis=[repaired])
                if not validate_draft(candidate, aggregated, material, exposed):
                    retained.append(repaired)
                    seen.add(item.scope)
                    continue
            rejected.append(item.scope)
            continue
        seen.add(item.scope)
        retained.append(item)
    if not retained and rejected:
        return draft.model_copy(update={"analysis": []}), list(dict.fromkeys(rejected))
    if retained:
        # A bad optional link need not trigger another full narrative generation.
        insights = []
        for insight in draft.insights:
            single = ReportDraft(highlights=draft.highlights, insights=[insight])
            if validate_draft(single, aggregated, material, exposed):
                rejected.append(insight.kind)
            else:
                insights.append(insight)
        if rejected or retained != draft.analysis:
            return draft.model_copy(update={"analysis": retained, "insights": insights}), list(dict.fromkeys(rejected))
    return draft, []


_REPORT_PRIORITIES = {
    "fundamental": ("Revenue", "Net margin", "Operating cash flow", "Net income", "Free cash flow"),
    "technical": ("Unadjusted closing price", "MACD histogram", "14-session RSI",
                  "Recent versus prior 20-session average volume", "20-session SMA"),
    "valuation": ("DCF", "Trailing P/E", "Forward P/E", "PEG", "Price / book", "pe", "ev_multiple", "Diluted EPS", "Quote price"),
    "risk": ("Total debt", "Current ratio", "Maximum drawdown", "Annualized volatility", "Net debt"),
}


def _prioritized_refs(section: ReportSection, items: dict, comparisons: list[ReportComparison],
                      quarterly: bool) -> list[str]:
    """Show one role interpretation and recent like-for-like pairs before older observations."""
    refs = set(section.references)
    claims = [ref for ref in section.references if isinstance(items[ref], Claim)]
    ordered = claims[:1]
    for metric in _REPORT_PRIORITIES.get(section.specialist, ()):
        rows = [items[ref] for ref in section.references
                if isinstance(items[ref], ReportMetric) and items[ref].metric == metric]
        if not rows:
            continue
        rows.sort(key=lambda p: (
            bool(quarterly and p.period and p.period.label == "quarterly"),
            p.period.end.isoformat() if p.period else "",
        ), reverse=True)
        latest = rows[0].metric_id
        ordered.append(latest)
        previous = next((a for a, b in (change.references for change in comparisons)
                         if b == latest and a in refs), None)
        if previous:
            ordered.append(previous)
    return list(dict.fromkeys([*ordered, *section.references]))


def _model_context(
    request: str, aggregated: AggregatedResearch, material: ReportMaterial, *, limit: int,
) -> tuple[str, dict[str, str]]:
    items = _item_index(material)
    roles = defaultdict(list)
    for section in material.sections:
        for ref in section.references:
            roles[ref].append(section.specialist)
    content: dict[str, Any] = {
        "query": request[:650], "ticker": aggregated.brief.ticker, "as_of": aggregated.brief.as_of.isoformat(),
        "investment_horizon": aggregated.brief.investment_horizon,
        "coverage": {s.specialist: s.status for s in material.sections},
        "objectives": [item[:180] for item in aggregated.brief.objectives[:5]],
        "open_gaps": [f"{gap.specialist or 'research'}: {gap.item[:70]} — {gap.reason[:110]}"
                      for gap in material.limitations if not gap.rejected_claim][:6],
        "conflicts": [{"description": c.description[:160]} for c in aggregated.conflicts[:4]],
        "available_metrics": sorted({p.metric for p in material.metrics}),
        "findings": [], "comparisons": [],
    }
    registry = {item.evidence_id: item for item in aggregated.evidence}
    shown: set[str] = set()
    aliases: dict[str, str] = {}
    comparisons = _comparisons(material.metrics)[0]
    quarterly = bool(re.search(r"\b(?:quarters?|quarterly|qoq|q[1-4])\b", request, re.I))
    role_refs = [_prioritized_refs(section, items, comparisons, quarterly) for section in material.sections]
    for index in range(max(map(len, role_refs), default=0)):
        for references in role_refs:
            if index >= len(references):
                continue
            ref = references[index]
            if ref in shown:
                continue
            item = items[ref]
            alias = f"f{len(aliases) + 1}"
            record = {
                "id": alias, "roles": roles[ref],
                "description": item.statement[:240] if isinstance(item, Claim) else f"{item.metric} {item.value} {item.unit}",
            }
            if isinstance(item, ReportMetric) and item.period:
                record["period"] = item.period.model_dump(mode="json")
            elif isinstance(item, Claim):
                if item.implication:
                    record["implication"] = item.implication
                if item.uncertainty:
                    record["uncertainty"] = item.uncertainty
                if item.kind == "source_observation":
                    news = registry[item.evidence_ids[0]]
                    published = news.source.published_at.date() if news.source.published_at else news.source.published_on
                    if published:
                        record["published"] = published.isoformat()
                    if news.event:
                        record["event"] = [news.event.category, news.event.authority]
            if isinstance(item, ReportMetric) and item.kind == "scenario":
                record["basis"] = "scenario"
                record["value_basis"] = item.value_basis
                record["assumptions"] = [a[:120] for a in item.assumptions[:4]]
            content["findings"].append(record)
            if len(json.dumps(content, ensure_ascii=False)) > limit:
                content["findings"].pop()
            else:
                shown.add(ref)
                aliases[alias] = ref
    for entry, conflict in zip(content["conflicts"], aggregated.conflicts):
        entry["finding_ids"] = [
            alias for alias, ref in aliases.items() if set(conflict.evidence_ids).intersection(_evidence_ids(items[ref]))
        ][:6]
    reverse = {ref: alias for alias, ref in aliases.items()}
    for change in comparisons:
        if all(ref in reverse for ref in change.references):
            content["comparisons"].append({
                "refs": [reverse[ref] for ref in change.references],
                "direction": "up" if change.difference > 0 else "down" if change.difference < 0 else "unchanged",
            })
            if len(json.dumps(content, ensure_ascii=False)) > limit:
                content["comparisons"].pop()
                break
    return json.dumps(content, ensure_ascii=False, separators=(",", ":")), aliases


def _selection_schema(aliases: dict[str, str]) -> dict[str, Any]:
    """Constrain the provider to selectable references; retain local semantic validation."""
    schema = ReportDraft.model_json_schema()
    refs = {"type": "string", "enum": list(aliases)}
    fields = schema["properties"]
    schema["required"] = list(fields)
    fields["highlights"]["items"] = refs
    fields["insights"].pop("default", None)
    insight = schema["$defs"]["ReportInsight"]
    insight["additionalProperties"] = False
    insight["properties"]["references"]["items"] = refs
    fields["analysis"].pop("default", None)
    analysis_fields = schema["$defs"]["ReportAnalysis"]["properties"]
    analysis_fields["references"]["items"] = refs
    # Enforce prose lengths with Pydantic. Keep provider decoding focused on the object and reference IDs.
    for field in ("interpretation", "uncertainty"):
        analysis_fields[field].pop("minLength", None)
        analysis_fields[field].pop("maxLength", None)
    return schema


def draft_report(
    request: str, aggregated: AggregatedResearch, material: ReportMaterial, config: Settings,
    budget: AgentBudget, factory: Callable[[str], Any] | None = None, *, feedback: list[str] | None = None,
) -> tuple[ReportDraft | None, list[str], list[ResearchError]]:
    if len(material.claims) + len(material.metrics) < 2:
        return None, [], []
    role = "report_generator"
    config = config.for_stage("repair" if feedback else role)
    available = role_capacity(budget)
    for limit in (_MAX_CONTEXT_CHARS, 3900, 2200):
        context, aliases = _model_context(request, aggregated, material, limit=limit)
        schema = _selection_schema(aliases)
        messages = [
            SystemMessage(content=build_prompt("report_generator", tool_contracts={}, output_schema=schema, native=True)),
            HumanMessage(content=wrap_untrusted("report_input", context, max_chars=len(context))),
        ]
        if feedback:
            messages.append(HumanMessage(content="Correction required. " + " ".join(feedback)))
        estimated = model_prompt_cost(messages, schema)
        output_tokens = min(config.report_output_tokens, available - estimated)
        if len(aliases) >= 2 and output_tokens >= 256:
            break
    else:
        return None, [], [make_error(role, "budget_exhausted", "Report context does not fit its token budget", config=config)]
    local = config.model_copy(update={
        "agent_output_tokens": output_tokens,
        "agent_llm_limit": min(config.agent_llm_limit, REPORT_ATTEMPTS),
        "agent_fallback_model": "",
    })
    draft, errors = invoke_structured_with_fallback(
        role, ReportDraft, messages, local, budget, llm_factory=factory,
        json_repair=True, structured_method="json_schema", provider_schema=schema,
    )
    if draft:
        draft = draft.model_copy(update={
            "highlights": [aliases.get(ref, ref) for ref in draft.highlights],
            "insights": [
                item.model_copy(update={"references": [aliases.get(ref, ref) for ref in item.references]})
                for item in draft.insights
            ],
            "analysis": [
                item.model_copy(update={"references": [aliases.get(ref, ref) for ref in item.references]})
                for item in draft.analysis
            ],
        })
    return draft, list(aliases.values()), errors


def _comparisons(metrics: list[ReportMetric]) -> tuple[list[ReportComparison], list[list[str]], list[ReportLimitation]]:
    charts: dict[tuple[str, str, str | None], dict] = defaultdict(dict)
    ambiguous = set()
    limitations = []
    for point in metrics:
        if point.period is None or point.kind not in {"observed", "derived"}:
            continue
        key = (point.metric, point.unit, point.period.label, point.method)
        existing = charts[key].setdefault(point.period.end, point)
        if existing.value != point.value or existing.period != point.period:
            if key not in ambiguous:
                limitations.append(ReportLimitation(
                    item=point.metric, reason="Conflicting values or period definitions prevent a single chart series",
                    evidence_ids=list(dict.fromkeys((existing.evidence_id, point.evidence_id))),
                ))
            ambiguous.add(key)
    series, comparisons = [], []
    for key, points in charts.items():
        if len(points) < 2 or key in ambiguous:
            continue
        ordered = [points[day] for day in sorted(points)]
        series.append([point.metric_id for point in ordered])
        pairs = list(zip(ordered, ordered[1:]))
        if ordered[0].period.label == "quarterly":
            # A full year of quarterly statements needs both adjacent and prior-year comparisons.
            pairs.extend((prior, current) for i, current in enumerate(ordered)
                         for prior in ordered[:max(0, i - 1)]
                         if 350 <= (current.period.end - prior.period.end).days <= 380)
        for first, last in pairs:
            change = ReportComparison.between(first, last)
            if change is not None:
                comparisons.append(change)
    return comparisons, series, limitations


def _add_evidence_analysis(
    material: ReportMaterial, comparisons: list[ReportComparison], analysis: list[ReportAnalysis],
) -> list[ReportAnalysis]:
    """Explain specific measured relationships when no model paragraph survived."""
    result = list(analysis)
    covered = {item.scope for item in analysis}
    sections = {section.specialist: set(section.references) for section in material.sections}
    if "technical" not in covered:
        histogram = max((
            point for point in material.metrics if point.metric == "MACD histogram" and point.period
            and point.metric_id in sections.get("technical", set())
        ), key=lambda point: point.period.end, default=None)
        if histogram and histogram.value:
            direction = "below" if histogram.value < 0 else "above"
            result.append(ReportAnalysis(
                scope="technical", references=[histogram.metric_id],
                interpretation=f"The MACD line was {direction} its signal line at the end of the measured window. "
                               "This describes recent momentum and should be read alongside the longer price trend",
                uncertainty="Moving averages lag prices, and the momentum reading can change as new sessions enter the window",
            ))
    if "news" not in covered:
        news = next((
            claim for claim in material.claims if claim.claim_id in sections.get("news", set())
            and claim.kind == "source_observation"
        ), None)
        if news:
            result.append(ReportAnalysis(
                scope="news", references=[news.claim_id],
                interpretation="The company feed establishes that this story was published",
                uncertainty="A published headline alone cannot establish a realized effect on revenue, earnings or the share price",
            ))
    observed = {point.metric_id: point for point in material.metrics}
    if "synthesis" not in covered and {"fundamental", "risk"} <= sections.keys():
        changes = {}
        for change in comparisons:
            first, last = (observed[ref] for ref in change.references)
            if first.period.label == last.period.label == "annual":
                changes[(first.metric, first.unit, first.period.end, last.period.end)] = change
        # Use only the latest annual pair for each measure. Never search backwards
        # until a prewritten interpretation happens to fit an older comparison.
        latest = {}
        for (metric, unit, start, end), change in changes.items():
            if metric not in latest or (end, start) > latest[metric][:2]:
                latest[metric] = (end, start, unit, change)
        cash_pair, debt_pair = latest.get("Operating cash flow"), latest.get("Total debt")
        if cash_pair and debt_pair and cash_pair[:3] == debt_pair[:3]:
            cash, debt = cash_pair[-1], debt_pair[-1]
            if (cash.difference > 0 and debt.difference != 0
                    and set(cash.references) <= sections["fundamental"]
                    and set(debt.references) <= sections["risk"]):
                if debt.difference < 0:
                    interpretation = ("Operating cash flow rose while total debt fell over the same fiscal comparison. "
                                      "Together these changes could improve the capacity to fund operations internally")
                else:
                    interpretation = ("Operating cash flow and total debt both rose in the latest annual comparison. "
                                      "Stronger cash generation did not coincide with a reduction in outstanding debt")
                result.append(ReportAnalysis(
                    scope="synthesis", references=[*cash.references, *debt.references],
                    interpretation=interpretation,
                    uncertainty="The figures do not establish why debt changed or how much cash remains after obligations",
                ))
    return result


def build_report(
    aggregated: AggregatedResearch, material: ReportMaterial, draft: ReportDraft | None,
    *, usage: AgentUsageRecord, report_errors: list[ResearchError],
) -> FinalReport:
    items = _item_index(material)
    if draft and validate_draft(draft, aggregated, material, list(items)):
        raise ValueError("The report draft did not pass evidence validation")
    highlights = draft.highlights if draft else list(dict.fromkeys(
        section.references[0] for section in material.sections if section.references
    ))[:5]
    # A risk-only price window is available for path calculations, not a new technical chart.
    scoped = {ref for s in material.sections if s.specialist == "technical" for ref in s.references}
    comparisons, series, comparison_gaps = _comparisons([
        p for p in material.metrics if p.metric != "Unadjusted closing price" or p.metric_id in scoped
    ])
    risk = next((section for section in material.sections if section.specialist == "risk"), None)
    risk_categories = {}
    if risk:
        risk_categories = dict.fromkeys(("financial", "business", "market", "operational", "regulatory"), "unassessed")
        risk_items = [items[ref] for ref in risk.references]
        for item in risk_items:
            if isinstance(item, Claim) and item.risk_category and (
                item.risk_category in {"financial", "market"}
                or any((record.source.published_at or record.source.published_on) and record.source.url
                       and (not record.event or record.event.authority not in {"speculation", "commentary"})
                       for record in aggregated.evidence
                       if record.evidence_id in item.evidence_ids)
            ):
                risk_categories[item.risk_category] = "evidence_available"
        if any(isinstance(point, ReportMetric) and point.metric in _RISK_METRICS - _MARKET_RISK
               for point in risk_items):
            risk_categories["financial"] = "evidence_available"
        if any(point.metric in _MARKET_RISK for point in material.metrics):
            risk_categories["market"] = "evidence_available"
        missing = [category for category, status in risk_categories.items() if status == "unassessed"]
        risk_objectives = " ".join([*aggregated.brief.objectives, *aggregated.brief.requirements]).casefold()
        requested_missing = [category for category in missing if re.search(rf"\b{category} (?:risks?|exposure)\b", risk_objectives)]
        if requested_missing:
            risk = risk.model_copy(update={"status": "partial" if risk.references else risk.status})
            comparison_gaps.append(ReportLimitation(
                item="Risk coverage", reason=f"Evidence insufficient for requested {', '.join(requested_missing)} risks.",
                specialist="risk",
            ))
    sections = [risk if section.specialist == "risk" else section for section in material.sections]
    valuation = None
    published_models = {}
    if any(s.specialist == "valuation" for s in sections):
        valuation = evaluate(aggregated.brief, aggregated.evidence, aggregated.conflicts,
                             material.metrics, [*material.limitations, *comparison_gaps])
        for model in (valuation.primary, valuation.check):
            if model and model.method in {"FCFE DCF", "Dividend discount"}:
                key = "DCF" if model.method == "FCFE DCF" else "DDM"
                published_models[key] = {p.evidence_id for p in material.metrics
                                         if p.metric_id in valuation.references}
    objectives = assess(aggregated.brief, aggregated.evidence, aggregated.conflicts, material.metrics,
                        published_models=published_models)
    for result in objectives:
        if not result.requirement.essential or result.status in {"supported", "inapplicable"}:
            continue
        owner = result.requirement.owner
        sections = [s.model_copy(update={"status": "partial"})
                    if s.specialist == owner and s.status == "complete" else s for s in sections]
        comparison_gaps.append(ReportLimitation(
            specialist=owner, item=result.requirement.objective, reason=result.reason, evidence_ids=result.evidence_ids,
        ))
    limitations = list({
        (item.specialist, item.item.casefold(), item.reason.casefold(), frozenset(item.evidence_ids)): item
        for item in [*material.limitations, *comparison_gaps]
    }.values())
    insights = draft.insights if draft else []
    if not insights and comparisons:
        insights = [ReportInsight(kind="observed_change", references=list(comparisons[0].references))]
    status = "failed" if not items else "complete"
    if items and (aggregated.status != "complete" or limitations or aggregated.conflicts
                  or any(section.status != "complete" for section in sections)):
        status = "partial"
    count = sum(bool(section.references) for section in material.sections)
    summary = (
        f"Research on {aggregated.brief.company} as of {aggregated.brief.as_of} contains usable findings in "
        f"{count} of {len(material.sections)} requested areas."
    )
    summary += " Open gaps and conflicts limit the conclusions." if status != "complete" else " The findings cover the requested areas."
    evidence_ids = {
        *aggregated.brief.evidence_ids,
        *(item.evidence_id for item in aggregated.evidence if item.event and item.available_by(aggregated.brief.as_of)
          and not detect_prompt_injection(item.observation)),
        *(eid for objective in objectives for eid in objective.evidence_ids),
        *(eid for item in items.values() for eid in _evidence_ids(item)),
        *(eid for item in [*limitations, *aggregated.conflicts] for eid in item.evidence_ids),
    }
    scenario_ids = {point.evidence_id for point in material.metrics if point.kind == "scenario"}
    assumptions = list(dict.fromkeys([
        *aggregated.brief.assumptions,
        *(value for group in aggregated.groups for value in group.assumptions
          if not (scenario_ids and group.specialist == "valuation" and
                  re.search(r"DCF|terminal|discount|WACC|cash.flow|forecast", value, re.I))),
        *(value for item in material.claims if scenario_ids.isdisjoint(item.evidence_ids) for value in item.assumptions),
    ]))
    assumptions = [a for a in assumptions if not a.startswith(("Numerator source:", "Denominator source:", "Observed operand evidence:"))]
    report = FinalReport(
        report_id=f"{aggregated.research_id}:report", research_id=aggregated.research_id,
        brief=aggregated.brief, generated_at=utc_now(), summary=summary, status=status,
        claims=material.claims, metrics=material.metrics, sections=sections,
        executive_highlights=highlights, insights=insights,
        outlook=(
            "The available findings support only a qualified research outlook. Unresolved items may change the assessment."
            if status != "complete" else "Evaluate the findings in the context of the stated objectives and assumptions."
        ),
        chart_series=series, conflicts=aggregated.conflicts, assumptions=assumptions,
        comparisons=comparisons, analysis=_add_evidence_analysis(material, comparisons, draft.analysis if draft else []),
        coverage=ReportCoverage(objectives=objectives,
            requested_objectives=aggregated.brief.objectives,
            requested_areas=[section.specialist for section in material.sections],
            covered_areas=[section.specialist for section in sections if section.status == "complete"],
            incomplete_areas=[section.specialist for section in sections if section.status == "partial"],
            failed_areas=[section.specialist for section in sections if section.status == "failed"],
            missing_metrics=list(dict.fromkeys(
                gap.detail for gap in aggregated.gaps if gap.code.startswith("missing_metric_")
            )),
            rejected_claims=list(dict.fromkeys(item.item for item in limitations if item.rejected_claim)),
            unresolved_conflicts=len(aggregated.conflicts),
            validation="validated" if draft and draft.analysis else "validated_fallback",
            risk_categories=risk_categories,
        ),
        evidence=[item for item in aggregated.evidence if item.evidence_id in evidence_ids],
        evidence_aliases={
            alias: eid for alias, eid in aggregated.evidence_aliases.items() if eid in evidence_ids
        },
        limitations=limitations, unavailable_data=[
            {"item": item.item, "reason": item.reason} for item in limitations
        ],
        errors=[*aggregated.errors, *report_errors], usage=usage,
        generation_mode="model_assisted" if draft else "deterministic",
    )
    if any(s.specialist == "valuation" for s in sections):
        report.valuation_v2 = valuation
        report.valuation_assessment = assess_price(report)
    if any(s.specialist == "risk" for s in sections):
        report.earnings_variation = earnings_variation(report.brief, report.evidence, report.conflicts, report.metrics)
    report.executive_summary = executive_summary(report)
    report.publication = publish(report)
    # The same reference and provenance checks apply to the generated summary.
    FinalReport.check_report(report)
    return report


def render_markdown(report: FinalReport) -> str:
    """Render the validated contract for a human reader."""
    def safe(value: str) -> str:
        return re.sub(r"([\\`*_\[\]|])", r"\\\1", escape(" ".join(value.split()), quote=False))

    evidence = {item.evidence_id: index for index, item in enumerate(report.evidence, 1)}
    claims = {item.claim_id: item for item in report.claims}
    metrics = {item.metric_id: item for item in report.metrics}
    sources = {item.evidence_id: item for item in report.evidence}
    paragraphs = {item.scope: item for item in report.analysis
                  if editorial_text(item.interpretation, report) == item.interpretation.strip()
                  and editorial_text(item.uncertainty, report) == item.uncertainty.strip()}

    def citations(ids: list[str]) -> str:
        return " ".join(f"[[{evidence[eid]}]](#evidence-{evidence[eid]})" for eid in list(dict.fromkeys(ids))[:3])

    def item_text(ref: str) -> str:
        if ref in claims:
            claim = claims[ref]
            if claim.kind == "source_observation":
                day = sources[claim.evidence_ids[0]].source.published_at
                label = f"Reported on {day.date()}" if day else "Source observation"
            else:
                label = f"Analyst interpretation ({claim.severity} risk)" if claim.severity else "Analyst interpretation"
            parts = [f"{label} — {safe(claim.statement).rstrip('.')}."]
            if claim.implication:
                parts.append(safe(claim.implication).rstrip(".") + ".")
            if claim.risk_category:
                parts.extend([f"Likelihood · {claim.likelihood or 'unknown'}.",
                              f"Mitigation · {safe(claim.mitigation or 'Unverified')}.",
                              f"Monitor · {safe(claim.monitoring_indicator or 'Unspecified')}."])
            if claim.uncertainty:
                parts.append(safe(claim.uncertainty).rstrip(".") + ".")
            return f"{' '.join(parts)} {citations(claim.evidence_ids)}"
        point = metrics[ref]
        day = f" for the period ending {point.period.end}" if point.period else ""
        return (
            f"{safe(metric_label(point))} **{safe(format_value(point.value, point.unit))}**{day}"
            f" ({point.kind}) {citations(_evidence_ids(point))}"
        )

    def change_text(change: ReportComparison) -> str:
        first, last = (metrics[ref] for ref in change.references)
        direction = "rose" if change.difference > 0 else "fell" if change.difference < 0 else "was unchanged"
        unit = first.unit
        if first.metric == "Capital expenditure":
            return (
                f"Capital spending (absolute outflow) went from {safe(format_value(abs(first.value), unit))} "
                f"to {safe(format_value(abs(last.value), unit))} between {first.period.end} and {last.period.end}. "
                f"{citations([*_evidence_ids(first), *_evidence_ids(last)])}"
            )
        if unit == "fraction":
            delta = f"{abs(change.difference) * 100:,.2f} percentage points"
        else:
            delta = f"{abs(change.percent_change):,.2f}%" if change.percent_change is not None else ""
        verb = f"{direction} {delta}" if delta and change.difference else direction
        value_text = (
            f"from {safe(format_value(first.value, unit))} to {safe(format_value(last.value, unit))}"
            if change.difference else f"at {safe(format_value(first.value, unit))}"
        )
        return (
            f"{safe(first.metric)} {verb} {value_text} between {first.period.end} and {last.period.end}. "
            f"{citations([*_evidence_ids(first), *_evidence_ids(last)])}"
        )

    def paragraph(item: ReportAnalysis) -> str:
        source_ids = [
            eid for ref in item.references for eid in _evidence_ids(claims[ref] if ref in claims else metrics[ref])
        ]
        return (
            f"{safe(item.interpretation).rstrip('.')}. {citations(source_ids)} "
            f"{safe(item.uncertainty).rstrip('.')}."
        )

    brief = report.brief
    edition = report.publication
    modern = edition is not None and edition.version >= 4

    def sourced(text, references):
        ids = [eid for ref in references for eid in _evidence_ids(
            claims[ref] if ref in claims else metrics[ref]
        )]
        return f"{safe(text)} {citations(list(dict.fromkeys(ids)))}".strip()

    def answer_section():
        answer = report.investment_assessment
        if not answer:
            return []
        context = answer.plan.context
        title = "Your investment assessment" if context.investment else "Answer to your question"
        result = [
            "## " + title, "", safe(context.question), "",
        ]
        if answer.opening_sources:
            for i, (paragraph, source) in enumerate(zip(
                    answer.direct_answer.split("\n\n"), answer.opening_sources, strict=True)):
                if i:
                    result.extend(["### " + safe(source.title), ""])
                result.extend([sourced(paragraph, source.references), ""])
        else:
            result.extend([sourced(answer.direct_answer, answer.direct_references if answer.version >= 2 else
                                   answer.lead.references if answer.lead else []), ""])
        if context.investment:
            for name, value in context.profile.model_dump(exclude_none=True).items():
                result.append(f"- **{name.title()}** · {safe(value)}")
            result.append("")
            if answer.lead and answer.version == 1:
                result.append(sourced(answer.lead.fact + " " + answer.lead.meaning, answer.lead.references))
        previous = None
        for section in answer.sections:
            if previous != section.title:
                result.extend(["", "### " + safe(section.title)])
            result.extend(["", sourced(section.text, section.references)])
            previous = section.title
            for series in section.series:
                first, last = metrics[series.comparison], metrics[series.references[-1]]
                line = (f"{last.metric} · {format_value(first.value, first.unit)} → "
                        f"{format_value(last.value, last.unit)} ({series.change})")
                result.append("- " + sourced(line, [first.metric_id, last.metric_id]))
        for heading, items in () if answer.version >= 2 else (
            ("Supporting evidence", answer.supporting),
            ("Counterpoints", answer.counterpoints),
            ("Additional context", answer.context),
        ):
            if items:
                result.extend(["", "### " + heading, ""])
                for item in items:
                    label = f"{item.label} · {item.period}" if item.period else item.label
                    result.append(f"- **{safe(label)}** · " + sourced(item.fact + " " + item.meaning, item.references))
        if answer.fit:
            result.extend(["", "### How it fits your priorities", ""])
            for item in answer.fit:
                result.append(f"- **{item.dimension}** · " + sourced(item.detail, item.references))
        if answer.monitoring and not any(s.title.startswith("What ") and s.title != "What the price assumes"
                                         for s in answer.sections):
            result.extend(["", "### What could change the answer", ""])
            result.extend("- " + sourced(item.watch, item.references) for item in answer.monitoring)
        if answer.uncertainties:
            result.extend(["", "### Uncertainties", ""])
            result.extend("- " + safe(note) for note in answer.uncertainties)
        return [*result, ""]

    overview = []
    connections = []
    if modern and len(edition.thesisReferences) and len(edition.findings) >= 2:
        overview.append(sourced(edition.thesis, edition.thesisReferences))
        for item in [*edition.findings, *edition.risks]:
            overview.append(f"- **{safe(item.title)}.** " + sourced(" ".join([item.text, *item.caveats]), item.references))
    if modern:
        for item in edition.sections:
            if item.topic == "synthesis":
                connections.append(f"**{safe(item.title)}.** " + sourced(" ".join([item.text, *item.caveats]), item.references))
    lines = [
        f"# {safe(brief.company)} ({safe(brief.ticker)}) research report", "",
        f"Research cutoff {day(brief.as_of)}", "",
        "## Executive summary", "",
        *(overview or ([
            f"- **{safe(item.topic)}.** {safe(content)} " + citations([
                eid for ref in item.references for eid in _evidence_ids(claims[ref] if ref in claims else metrics[ref])
            ])
            for item in report.executive_summary if (content := editorial_text(item.text, report))
        ] if report.executive_summary else [f"- {item_text(ref)}" for ref in report.executive_highlights])), "",

        *answer_section(),
        "## Company and research objectives", "",
        f"**{safe(brief.company)}** ({safe(brief.ticker)})" + (f" · {safe(brief.exchange)}" if brief.exchange else ""), "",
        *[f"- {safe(objective)}" for objective in brief.objectives],
    ]
    owners = {}
    for ref, item in metrics.items():
        roles = [section.specialist for section in report.sections if ref in section.references]
        preferred = (
            "risk" if item.metric in _RISK_METRICS else "technical" if item.metric in _TECHNICAL_METRICS
            else "valuation" if item.metric in _VALUATION_METRICS and item.metric != "Free cash flow" else "fundamental"
        )
        if roles:
            owners[ref] = preferred if preferred in roles else roles[0]
    detail_topics = {
        "Business performance": "fundamental",
        "Price and trading": "technical",
        "Main risks": "risk",
        "Valuation": "valuation",
    }
    details = {
        detail_topics[item.topic]: item for item in report.executive_summary
        if overview and item.topic in detail_topics and item.references and editorial_text(item.text, report)
    }
    summarized = {
        ref for item in (details.values() if overview else report.executive_summary)
        if editorial_text(item.text, report) for ref in item.references
    }
    for section in report.sections:
        if not section.references and not (section.specialist == "valuation" and report.valuation_v2):
            continue
        lines.extend(["", f"## {_SECTION_TITLES[section.specialist]}", ""])
        if detail := details.get(section.specialist):
            lines.extend([sourced(editorial_text(detail.text, report), detail.references), ""])
        if section.specialist == "valuation":
            if v := report.valuation_v2:
                links = citations(list(dict.fromkeys(metrics[r].evidence_id for r in v.references)))
                lines.extend([f"**{safe(v.category)}** · {safe(v.reason)} {links}", ""])
                if v.primary:
                    unit = v.currency + "/share"
                    lines.extend([f"**{v.primary.method}** · Fair value {format_value(v.fair, unit)}",
                                  f"Attractive at 20% margin of safety · {format_value(v.attractive, unit)}",
                                  f"Expensive above {format_value(v.expensive, unit)}" if v.expensive else
                                  "The optimistic assumptions do not support a separate upper threshold.", v.primary.formula])
                else:
                    lines.append(price_constraint(report))
                    if v.published_ref:
                        point = metrics[v.published_ref]
                        publisher = next(e.source for e in report.evidence if e.evidence_id == point.evidence_id)
                        lines.append(
                            f"**Published fair value** · {format_value(point.value, point.unit)} · "
                            f"{safe(publisher.name)}, {point.period.end} {citations([point.evidence_id])}. "
                            "External opinion only. No model-based price thresholds."
                        )
                    if v.version >= 3:
                        lines.extend(safe(reason) for reason in v.exclusions)
                if v.check:
                    lines.append(f"Independent check · {v.check.method} {format_value(v.check.base.price, v.currency+'/share')}")
                if v.disagreement:
                    lines.append("Inconclusive · Models disagree by more than 25%. Prices are indicative."
                                 if v.version == 4 else "Models disagree by more than 25%.")
                if v.version == 4:
                    if v.implied is not None:
                        implied = "long-run ROE" if v.initial_roe is not None else "starting growth"
                        lines.append(f"Market-implied {implied} {v.implied:.2%}")
                    lines.extend(f"Low confidence · {safe(note)}" for note in v.confidence_notes)
                    for row in v.cash_bridge:
                        lines.append(f"{row.end} · {'Interim' if row.interim else 'Annual'} · "
                                     f"Operating cash {row.operating} · Capex {row.capex} · Borrowing {row.borrowing} · "
                                     f"FCFE/share {row.per_share:.3f} {v.currency} " + " ".join(row.flags))
                    if v.primary:
                        for key in ("bear","base","bull"):
                            case = getattr(v.primary,key)
                            if not case or not case.years:
                                continue
                            lines.extend(["", f"**{key.title()} · {v.currency}/share**", "",
                                          "| Year | Opening | Growth | ROE | Closing | Flow | PV |",
                                          "|---|---:|---:|---:|---:|---:|---:|"])
                            for year in case.years:
                                roe = f"{year.roe:.2%}" if year.roe is not None else "—"
                                lines.append(f"| {year.year} | {year.opening:.3f} | {year.growth:.2%} | {roe} | "
                                             f"{year.closing:.3f} | {year.flow:.3f} | {year.present:.3f} |")
                            lines.extend(["", f"Terminal value {case.terminal_value:.3f} · "
                                          f"Discounted terminal value {case.discounted_terminal:.3f}", ""])
                if v.policy and (v.primary or v.check):
                    lines.append(f"Policy {v.policy.effective} · Rf {v.policy.rf:.2%} · ERP {v.policy.erp:.2%} · "
                                 f"{v.policy.explanation} {v.policy.source}")
                lines.extend(safe(note) for note in v.assumptions if "unavailable" not in note.casefold())
                lines.append("")
            if (assessment := report.valuation_assessment) and not (v and v.version == 4 and v.disagreement):
                verdict = "Relative pricing" if assessment.verdict == "Insufficient comparisons" else assessment.verdict
                lines.extend([f"**{verdict}** · {assessment.explanation} "
                              f"{citations([metrics[r].evidence_id for r in assessment.references])}", ""])
                for comparison in assessment.comparisons:
                    current, target = metrics[comparison.current], metrics[comparison.benchmark]
                    price = (f" · Implied price {format_value(comparison.implied_price, report.brief.currency)}"
                             if comparison.implied_price is not None else "")
                    lines.append(f"- {target.metric} {target.value:.2f}× vs current {current.value:.2f}× "
                                 f"({comparison.premium:+.1%}){price}")
                lines.extend(["", *assessment.notes, ""])
                if assessment.lynch_price:
                    lines.append(f"Lynch growth check · {format_value(assessment.lynch_price, report.brief.currency)}")
            for band in report.equity_ranges:
                low, fair, high = [format_value(v, band.currency + "/share") for v in (band.low, band.fair, band.high)]
                lines.extend([f"**{band.method} sensitivity** · Higher discount rate {low} · "
                              f"Base rate {fair} · Lower discount rate {high} {citations(band.evidence_ids)}",
                              f"Starting amount {format_value(band.starting_cash_per_share, band.currency + '/share')} · "
                              f"Growth {band.growth:.2%} · Terminal {band.terminal_growth:.2%}",
                              *band.assumptions, ""])
        if section.specialist == "risk" and report.earnings_variation:
            v = report.earnings_variation
            lines.extend([f"Annual net income variability (three-year sample standard deviation) "
                          f"{format_value(v.standard_deviation, v.currency)} "
                          f"{citations([metrics[r].evidence_id for r in v.references])}", ""])
        changes = [c for c in report.comparisons if all(owners.get(ref) == section.specialist for ref in c.references)]
        recent = {}
        for change in changes:
            point = metrics[change.references[-1]]
            recent[(point.metric, point.unit, point.period.label)] = change
        for change in recent.values():
            if not set(change.references) <= summarized:
                lines.extend([change_text(change), ""])
        if section.specialist in paragraphs and not (
            report.generation_mode == "deterministic" and section.specialist in {"technical", "news"}
        ):
            lines.extend([paragraph(paragraphs[section.specialist]), ""])
        rows = [metrics[ref] for ref in section.references if owners.get(ref) == section.specialist]
        if rows:
            lines.extend(["| Metric | Value | Period end | Evidence |", "|---|---:|---|---|"])
            for item in rows:
                lines.append(
                    f"| {safe(metric_label(item))} | {safe(format_value(item.value, item.unit))} | "
                    f"{item.period.end if item.period else '—'} | {citations(_evidence_ids(item))} |"
                )
            lines.append("")
            for item in rows:
                if item.kind == "scenario":
                    lines.extend([f"Scenario assumptions {citations([item.evidence_id])}", ""])
                    inputs = dict(assumption.split("=", 1) for assumption in item.assumptions if "=" in assumption)
                    flows = literal_eval(inputs["cash_flows"])
                    rate = "WACC" if item.value_basis == "enterprise value" else (
                        "Cost of equity" if item.value_basis == "equity value" else "Discount rate"
                    )
                    lines.extend([
                        f"- Projected annual cash flows in order: {', '.join(format_value(Decimal(str(flow)), item.unit) for flow in flows)}.",
                        f"- {rate} {format_value(Decimal(inputs['discount_rate']), 'fraction')}. "
                        f"Terminal growth {format_value(Decimal(inputs['terminal_growth']), 'fraction')}.",
                    ])
                    if item.value_basis == "enterprise value":
                        lines.append("- Enterprise value covers debt and equity capital. An equity comparison requires a separately supported bridge.")
                    elif item.value_basis == "unclassified cash flow value":
                        lines.append("- Cash-flow basis was unspecified. The amount cannot be classified as enterprise or equity value.")
                    sensitivity = _discount_sensitivity(item)
                    if sensitivity:
                        low, high = sensitivity
                        lines.extend([
                            "",
                            f"With the same projected cash flows and terminal growth, varying the discount "
                            f"rate by one percentage point in either direction gives a modeled range of "
                            f"{safe(format_value(low, item.unit))} to {safe(format_value(high, item.unit))}. {citations([item.evidence_id])}",
                        ])
                    lines.append("")
                elif item.kind == "calculated":
                    terms = [text for text in item.assumptions if text.startswith(("Numerator source:", "Denominator source:"))]
                    if terms:
                        fields = [safe(term.rpartition(" · ")[2]) for term in terms]
                        lines.extend([f"{safe(metric_label(item))} inputs: {' and '.join(fields)} "
                                      f"{citations(item.input_evidence_ids)}.", ""])
        narrated = set(paragraphs[section.specialist].references) if section.specialist in paragraphs else set()
        lines.extend(
            item_text(ref) + "\n" for ref in section.references if ref in claims
            and (ref not in narrated or claims[ref].kind == "source_observation" or claims[ref].severity)
        )

    extra = [item for item in report.insights if item.kind != "observed_change"]
    if connections or extra or report.conflicts or "synthesis" in paragraphs:
        labels = {
            "context": "Read these findings together.",
            "valuation_context": "Read the valuation evidence alongside its business or market context.",
            "risk_context": "Read the risk observations alongside the other findings.",
            "different_periods": "Compare the observation windows before drawing conclusions about direction.",
            "reviewed_conflict": "These findings cite evidence involved in an unresolved review flag.",
        }
        lines.extend(["", "## Cross-specialist insights and conflicts", ""])
        for connection in connections:
            lines.extend([connection, ""])
        if "synthesis" in paragraphs:
            lines.extend([paragraph(paragraphs["synthesis"]), ""])
        for insight in [] if connections or "synthesis" in paragraphs else extra:
            if insight.kind == "observed_change":
                first, last = sorted((metrics[ref] for ref in insight.references), key=lambda point: point.period.end)
                direction = "increased" if last.value > first.value else "decreased" if last.value < first.value else "held steady"
                lead = f"{safe(first.metric)} {direction} between {first.period.end} and {last.period.end}."
            else:
                lead = labels[insight.kind]
            ids = [eid for ref in insight.references for eid in _evidence_ids(claims[ref] if ref in claims else metrics[ref])]
            lines.extend([f"{lead} {citations(ids)}", ""])
        lines.extend(
            f"- Unresolved review flag — {safe(item.description)} {citations(item.evidence_ids)}"
            for item in report.conflicts
        )
    if "outlook" in paragraphs:
        lines.extend(["", "## Investment outlook", "", paragraph(paragraphs["outlook"])])
    scenario_inputs = {value for item in report.metrics if item.kind == "scenario" for value in item.assumptions}
    general_assumptions = [value for value in report.assumptions if value not in scenario_inputs
                           and not value.startswith("DCF scenario assumption ")]
    if report.publication and report.publication.monitors:
        lines.extend(["", "## What to monitor", "", *[f"- {safe(x)}" for x in report.publication.monitors]])
    assumptions = report.publication.assumptions if report.publication else general_assumptions
    notes = list(dict.fromkeys([*uncertainties(report), *(
        text for value in assumptions if readable(value) and (text := editorial_text(value, report))
    )]))
    if notes:
        lines.extend(["", "## Assumptions and uncertainties", "", *[f"- {safe(x)}" for x in notes]])
    lines.extend(["", "## Evidence and sources", ""])
    for item in report.evidence:
        number = evidence[item.evidence_id]
        locator = f"[{safe(item.source.name)}](<{item.source.url}>)" if item.source.url else safe(item.source.name)
        published = f" · Published {item.source.published_at.isoformat()}" if item.source.published_at else ""
        period = (
            f" · {safe(item.period.label or 'Period')} {item.period.start or 'ending'}"
            f"{' to' if item.period.start else ''} {item.period.end}" if item.period else ""
        )
        details = f" · {safe(item.source.reference)}" if item.source.reference else ""
        details += "".join(f" · [{safe(label)}](<{url}>)" for label, url in item.source.related_urls.items())
        lines.append(
            f'- <a id="evidence-{number}"></a>[{number}] {locator} · {safe(item.observation)}'
            f" · Retrieved {item.source.retrieved_at.isoformat()}{published}{period}{details}"
        )
    return "\n".join(lines) + "\n"


def _discount_sensitivity(item: ReportMetric) -> tuple[Decimal, Decimal] | None:
    try:
        args = dict(assumption.split("=", 1) for assumption in item.assumptions if "=" in assumption)
        rate = Decimal(args["discount_rate"])
        growth = float(args["terminal_growth"])
        cash_flows = literal_eval(args["cash_flows"])
        if min(cash_flows) < 0:
            return None
        values = [
            dcf(cash_flows, float(rate + shift), growth, item.unit).evidence[0].value
            for shift in (Decimal("-.01"), Decimal(".01"))
        ]
        return min(values), max(values)
    except (ArithmeticError, TypeError, ValueError, KeyError, SyntaxError):
        return None
