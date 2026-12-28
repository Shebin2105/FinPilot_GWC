"""Bounded valuation-only recovery. External opinions never become model inputs."""
from datetime import timedelta
from decimal import Decimal
import re

import httpx

from app.agents.guardrails import detect_prompt_injection
from app.core.config import Settings
from app.models.evidence import Evidence, FinancialObservation, FinancialPeriod, Source
from app.models.relative_valuation import (
    ANNUAL, FAIR_VALUE_PUBLISHERS, PUBLISHED_VALUE, ValuationV2, evaluate, publication_provider,
)
from app.models.schemas import ReportMetric, ResearchBrief
from app.tools.contracts import as_tool
from app.tools.financial_data import statement_snapshot
from app.tools.market_data import Result, market_data, now
from app.tools.tavily_search import _publication, discover


def preview(brief: ResearchBrief, records: list[Evidence]) -> ValuationV2:
    """Use the production model for the preflight. Aggregation still adjudicates conflicts."""
    metrics = [
        ReportMetric(metric_id=f"{record.evidence_id}-{index}", evidence_id=record.evidence_id,
                     kind="derived" if obs.method else "observed", **obs.model_dump())
        for record in records
        for index, obs in enumerate(record.observations)
    ]
    return evaluate(brief, records, [], metrics, [])


def missing_inputs(value: ValuationV2) -> bool:
    if value.fair is not None or value.published_ref or value.currency not in {"INR", "USD"}:
        return False
    if value.category in {"Specialized", "Nonpositive earnings"}:
        return False
    if any("conflict" in reason.casefold() for reason in value.exclusions):
        return False
    if value.primary_method:
        problem = next((x for x in value.exclusions if x.startswith(value.primary_method + " unavailable.")), "")
        return bool(re.search(r"\b(need|missing|no|requires?|unavailable inputs)\b", problem.split(". ", 1)[-1], re.I))
    return value.category in {"Short history", "Comparisons only"} or "earnings unavailable" in value.reason


def needs_recovery(brief: ResearchBrief, records: list[Evidence]) -> bool:
    value = preview(brief, records)
    if missing_inputs(value):
        return True
    if value.primary_method not in {"FCFE DCF", "Residual income"}:
        return False
    from app.tools.valuation_benchmarks import reviewed_filings
    local = reviewed_filings(brief, records)
    return bool(local.evidence or local.unavailable_data)


def _append_statements(brief: ResearchBrief, records: list[Evidence], result: Result, raw: Result) -> None:
    """Only supplement absent fields from the same source, basis, unit and annual period."""
    prior = {
        (e.source.name, e.source.reporting_basis, o.period.end, o.metric, o.unit): o.value
        for e in records if e.source.listing == brief.ticker and e.available_by(brief.as_of)
        for o in e.observations if o.period and o.period.label == "annual"
    }
    result.errors.extend(raw.errors)
    for e in raw.evidence:
        src = e.source
        if src.listing != brief.ticker or not e.available_by(brief.as_of):
            continue
        additions = []
        for point in e.observations:
            period = point.period
            if (point.metric not in ANNUAL or not period or period.label != "annual"
                    or not e.period or period.end != e.period.end or point.unit not in {brief.currency, f"{brief.currency}/share", "shares", "x"}):
                continue
            key = src.name, src.reporting_basis, period.end, point.metric, point.unit
            if key in prior and prior[key] == point.value:
                continue
            # Preserve revisions. The model tests discrepancies before selecting any input.
            additions.append(point)
        if additions:
            result.record(
                {"ticker": brief.ticker, "end": e.period.end.isoformat(), "frequency": "annual",
                 "inputs": {p.metric: f"{p.value} {p.unit}" for p in additions}},
                src, f"{brief.ticker} annual valuation inputs from raw statement fields",
                e.period, observations=additions,
            )


_AMOUNT = r"(?P<amount>(?:[1-9]\d{0,2}(?:,\d{3})+|\d+)(?:\.\d{1,4})?)(?!\d|[.,]\d)"
_AMBIGUOUS = re.compile(
    r"\b(?:target|rumou?r|community|street consensus|hypothetical|former|previous|prior|old|"
    r"would|could|if|may be|not|no longer|million|billion|trillion|crore|lakh|range)\b|%|\d\s*[-–]\s*\d", re.I,
)


def _issuer_pattern(brief: ResearchBrief) -> re.Pattern:
    ticker = brief.ticker.split(".")[0]
    names = re.findall(r"[a-z0-9]+", brief.company.casefold())
    while names and names[-1] in {"inc", "plc", "limited", "ltd", "corp", "corporation", "company", "co"}:
        names.pop()
    anchor = r"\W+".join(re.escape(x) for x in names[:3]) if names else re.escape(ticker)
    return re.compile(rf"\b{anchor}\b", re.I)


def _extract(brief: ResearchBrief, text: str) -> tuple[Decimal, str] | None:
    """Require an explicit single per-share estimate in the issuer's sentence."""
    currency = r"(?:USD|US\$|(?<![A-Za-z])\$)" if brief.currency == "USD" else r"(?:INR|₹|Rs\.?)"
    amount = re.compile(currency + r"\s*" + _AMOUNT, re.I)
    issuer = _issuer_pattern(brief)
    estimates: dict[Decimal, str] = {}
    for line in re.split(r"(?<=[.!?])\s+(?=[A-Z])|[\r\n]+", text):
        if not 12 <= len(line) <= 440 or not issuer.search(line):
            continue
        if _AMBIGUOUS.search(line) or not re.search(r"\bfair value\b", line, re.I):
            continue
        if not re.search(r"(?:per|a|each)[ -]share\b|/share\b", line, re.I):
            continue
        matches = list(amount.finditer(line))
        if len(matches) != 1 or re.search(r"(?:USD|INR|₹|\$|€|£)\s*\d.*(?:USD|INR|₹|\$|€|£)\s*\d", line, re.I):
            continue
        match = matches[0]
        if re.search(r"\b(?:from|was|previously)\s*$", line[:match.start()], re.I):
            continue
        value = Decimal(match["amount"].replace(",", ""))
        if 0 < value < Decimal("1e10"):
            estimates[value] = line
    return next(iter(estimates.items())) if len(estimates) == 1 else None


def article(brief: ResearchBrief, row: dict) -> tuple[Source, FinancialObservation, str] | None:
    url = row.get("url")
    raw = row.get("raw_content")
    stamp = row.get("published_date")
    if not all(isinstance(x, str) and x for x in (url, raw, stamp)):
        return None
    name = publication_provider(url)
    if not name or brief.currency not in {"USD", "INR"} or len(url) > 1500:
        return None
    published = _publication(stamp)
    retrieved = now()
    if published > retrieved or not 0 <= (brief.as_of-published.date()).days <= 90:
        return None
    text = raw[:32000]
    if detect_prompt_injection(text):
        return None
    symbol = re.escape(brief.ticker.split(".")[0])
    if brief.currency == "INR":
        exchange = "NSE" if brief.ticker.endswith(".NS") else "BSE"
    else:
        exchange = "(?:NASDAQ|NYSE|XNAS|XNYS)"
    if not re.search(rf"\b{exchange}\s*:\s*{symbol}(?![\w.-])", text, re.I):
        return None
    listings = re.findall(r"\b(?:NASDAQ|NYSE|XNAS|XNYS|NSE|BSE)\s*:\s*([\w.-]+)", text, re.I)
    if any(other.upper() != brief.ticker.split(".")[0].upper() for other in listings):
        return None
    parsed = _extract(brief, text)
    if not parsed:
        return None
    value, excerpt = parsed
    source = Source(name=name, url=url, listing=brief.ticker, retrieved_at=retrieved, published_at=published)
    observation = FinancialObservation(
        metric=PUBLISHED_VALUE, unit=f"{brief.currency}/share", value=value,
        period=FinancialPeriod(end=published.date(), label="publication"),
        original_label="Publisher's per-share fair value estimate",
    )
    return source, observation, excerpt


def _search(brief: ResearchBrief, config: Settings, result: Result) -> None:
    if not config.tavily_credit_limit or not config.tavily_api_key.get_secret_value():
        result.missing(PUBLISHED_VALUE, "Publisher lookup is disabled")
        return
    query = f'"{brief.company}" {brief.ticker} "fair value estimate" "per share" {brief.currency}'
    rows = discover(config, query, brief.as_of-timedelta(days=90), brief.as_of,
                    tuple(FAIR_VALUE_PUBLISHERS), article_text=True)
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            item = article(brief, row)
        except (ValueError, TypeError, OverflowError):
            continue
        if item:
            candidates.append(item)
    if not candidates:
        result.missing(PUBLISHED_VALUE, "No recent attributable per-share estimate matched this listing")
        return
    latest = max(point.period.end for _, point, _ in candidates)
    recent = [c for c in candidates if c[1].period.end == latest]
    if len({p.value for _, p, _ in recent}) != 1:
        result.missing(PUBLISHED_VALUE, "Published estimates disagree on the latest date")
        return
    source, point, excerpt = max(recent, key=lambda c: c[0].published_at)
    result.record(
        {"ticker": brief.ticker, "publisher": source.name, "published_at": source.published_at.isoformat(),
         "published_fair_value": str(point.value), "unit": point.unit, "basis": "External opinion only"},
        source, excerpt, point.period, observations=[point],
    )


def _filings(brief: ResearchBrief, config: Settings) -> Result | None:
    """Use only configured filing adapters and their original issuer checks."""
    from app.tools.source_selection import _filing_metrics
    exchange = brief.exchange or ""
    if brief.ticker.endswith((".NS", ".BO")) and config.india_results_dir:
        from app.tools.india_results import indian_financials
        raw = indian_financials(
            brief.ticker, "annual", brief.as_of, exchange=exchange, directory=config.india_results_dir,
        )
    elif brief.currency == "USD" and config.sec_user_agent:
        from app.tools.sec import sec_financials
        raw = sec_financials(
            brief.ticker, "annual", brief.as_of, exchange=exchange, user_agent=config.sec_user_agent,
        )
    else:
        return None
    _filing_metrics(raw)
    return raw


def _recover_beta(brief: ResearchBrief, result: Result) -> None:
    snapshot = market_data(brief.ticker)
    result.errors.extend(snapshot.errors)
    for item in snapshot.evidence:
        if item.source.listing != brief.ticker or not item.available_by(brief.as_of):
            continue
        for point in item.observations:
            if (point.metric == "Provider beta" and point.unit == "x" and 0 < point.value <= 5
                    and point.period and 0 <= (brief.as_of-point.period.end).days <= 30):
                result.record(
                    {"ticker": brief.ticker, "beta": str(point.value), "end": point.period.end},
                    item.source, f"{brief.ticker} market beta", point.period, observations=[point],
                )
                return


def _restore_inputs(brief: ResearchBrief, config: Settings, records: list[Evidence], result: Result) -> None:
    current = preview(brief, records)
    if not missing_inputs(current):
        return
    primary_error = next((reason for reason in current.exclusions
                          if reason.startswith(f"{current.primary_method} unavailable.")), "")
    if "median trailing P/E" in primary_error or "No dated cost-of-equity" in primary_error:
        return
    live = brief.as_of == now().date()
    if live and "beta" not in primary_error:
        raw = statement_snapshot(brief.ticker, "annual", pretty=False)
        _append_statements(brief, records, result, raw)
        current = preview(brief, records + result.evidence)
    if not missing_inputs(current):
        return
    has_filing = any(e.period and e.period.label == "annual" and (
        e.source.accession or e.source.form or e.source.name in {"NSE", "BSE"}
    ) for e in records)
    if not has_filing and not any("beta" in s for s in current.exclusions):
        filings = _filings(brief, config)
        if filings:
            _append_statements(brief, records + result.evidence, result, filings)
            current = preview(brief, records + result.evidence)
    if live and missing_inputs(current) and any("Missing recent positive beta" in s for s in current.exclusions):
        _recover_beta(brief, result)


def bind_recovery(brief: ResearchBrief, config: Settings, evidence: dict[str, Evidence]):
    def valuation_recovery(ticker: str) -> Result:
        """Recover missing annual inputs once. Only then look for a dated published estimate."""
        result = Result()
        records = list(evidence.values())
        if ticker != brief.ticker or not needs_recovery(brief, records):
            return result
        try:
            _restore_inputs(brief, config, records, result)
        except (ValueError, RuntimeError, TimeoutError, httpx.HTTPError):
            result.missing("Annual inputs", "Alternate statement fields could not be verified")
        from app.tools.valuation_benchmarks import reviewed_filings
        supplement = reviewed_filings(brief, records + result.evidence)
        result.data.extend(supplement.data)
        result.evidence.extend(supplement.evidence)
        result.unavailable_data.extend(supplement.unavailable_data)
        if missing_inputs(preview(brief, records + result.evidence)):
            try:
                _search(brief, config, result)
            except (ValueError, RuntimeError, KeyError, TypeError, TimeoutError, httpx.HTTPError):
                result.missing(PUBLISHED_VALUE, "Publisher lookup did not return verifiable evidence")
        return result

    return as_tool(valuation_recovery)
