"""Bind verified identity, scope and server-selected providers to specialist tools."""
from datetime import date
from functools import wraps
import re
from typing import Any

from app.agents.observed_findings import mentions_company
from app.core.config import Settings
from app.models.evidence import FinancialObservation
from app.models.schemas import ResearchBrief, ResearchError
from app.tools.market_data import now
from app.tools.contracts import as_tool
from app.tools.financial_data import financial_data
from app.tools.market_data import Result, historical_prices
from app.tools.technical_indicators import indicators_from_history, technical_indicators
from app.tools.news_search import news_search


def _filing_metrics(result: Result) -> None:
    """Combine only like-period inputs within the same filing and currency."""
    rows = {row["evidence_id"]: row for row in result.data}
    for item in result.evidence:
        row = rows.get(item.evidence_id)
        if row is None:
            continue
        source = item.source
        row.update(provider=source.name, reporting_basis=source.reporting_basis, form=source.form,
                   published_at=source.published_at, published_on=source.published_on)
        by_name = {point.metric: point for point in item.observations}
        operating, spending = by_name.get("Operating cash flow"), by_name.get("Capital expenditure")
        if (operating and spending and operating.period and operating.period == spending.period
                and operating.unit == spending.unit and "Free cash flow" not in by_name):
            outflow = abs(spending.value)
            fcf = FinancialObservation(
                metric="Free cash flow", value=operating.value - outflow,
                unit=operating.unit, period=operating.period,
                method="Operating cash flow minus absolute capital expenditure",
                operands={"operating cash flow": operating.value, "capital expenditure": outflow},
            )
            item.observations.append(fcf)
            by_name[fcf.metric] = fcf
            row["metrics"]["free_cash_flow"] = fcf.value
            row["statements"]["cash_flow"]["Free Cash Flow"] = fcf.value

        for numerator, denominator, name, unit in (
            ("Net income", "Revenue", "Net margin", "fraction"),
            ("Gross profit", "Revenue", "Gross margin", "fraction"),
            ("Operating income", "Revenue", "Operating margin", "fraction"),
            ("Free cash flow", "Revenue", "Free cash flow margin", "fraction"),
            ("Current assets", "Current liabilities", "Current ratio", "x"),
            ("Operating cash flow", "Net income", "Cash conversion", "x"),
        ):
            top, bottom = by_name.get(numerator), by_name.get(denominator)
            if (not top or not bottom or not top.period or top.period != bottom.period
                    or top.unit != bottom.unit or bottom.value <= 0 or name in by_name
                    or (name == "Current ratio" and top.value < 0)):
                continue
            point = FinancialObservation(
                metric=name, value=top.value / bottom.value, unit=unit, period=top.period,
                method=f"{numerator} divided by {denominator.lower()}",
                operands={numerator.lower(): top.value, denominator.lower(): bottom.value},
            )
            item.observations.append(point)
            field = name.lower().replace(" ", "_")
            row["metrics"][field] = point.value
            row["units"][field] = unit


def _combine(primary: Result, other: Result) -> Result:
    """Retain independent records, even for overlapping periods."""
    return Result(data=primary.data + other.data, evidence=primary.evidence + other.evidence,
                  errors=primary.errors + other.errors,
                  unavailable_data=primary.unavailable_data + other.unavailable_data)


def _retrieve(operation, stage: str) -> Result:
    # A malformed field or provider timeout must not discard a different provider's valid records.
    try:
        return operation()
    except (ArithmeticError, ValueError, TypeError, KeyError, AttributeError, TimeoutError, OSError) as exc:
        return Result(errors=[ResearchError(
            stage=stage, code="timeout" if isinstance(exc, TimeoutError) else "invalid_source_response",
            message="The source did not return usable records", occurred_at=now(),
        )])


def bind_sources(tools: dict[str, Any], brief: ResearchBrief, config: Settings, cache=None) -> dict[str, Any]:
    from app.tools.company_inv_rel import _seeds, bind_documents

    exchange = brief.exchange or ""
    indian = brief.ticker.endswith((".NS", ".BO"))
    enabled = bool(config.india_results_dir if indian else config.sec_user_agent)
    documents = config.investor_relations_enabled and bool(_seeds(brief, config))
    need_issuer = any(re.search(r"\b(?:segments?|issuer|investor relations|disclosures?)\b", objective, re.I)
                      for objective in brief.objectives)

    @wraps(financial_data)
    def statements(ticker, frequency):
        if ticker != brief.ticker:
            raise ValueError("Unexpected listing")
        historical = brief.as_of < date.today()
        base = Result() if historical else _retrieve(lambda: financial_data(ticker, frequency), "Yahoo statements")
        if config.investor_relations_enabled and not documents and need_issuer:
            base.missing("Issuer disclosures", "No verified investor relations website was available for the listing")
        if not enabled:
            if historical:
                base.missing(f"{frequency} statements", "Historical results need a dated filing source")
            return base
        def usable_fields(item):
            return {p.metric for p in item.observations
                    if p.period and p.period.label == frequency and p.period.end == item.period.end
                    and (not brief.currency or p.unit in {brief.currency, f"{brief.currency}/share", "x", "fraction", "shares"})}

        eligible = [e for e in base.evidence if e.period and e.period.label == frequency
                    and e.source.listing in (None, ticker) and e.available_by(brief.as_of) and e.observations]
        newest = max(eligible, key=lambda e: e.period.end, default=None)
        fields = usable_fields(newest) if newest else set()
        requested = [r for r in brief.checklist if r.frequency == frequency and r.essential]
        required = {key for r in requested for key in r.metrics} or {"Revenue", "Net income", "Operating cash flow", "Total assets"}
        needs_prior = any(r.minimum_periods > 1 for r in requested)
        low, high = next((r.comparison_days for r in requested if r.comparison), (350, 380))
        comparable = bool(newest and newest.period and any(
            low <= (newest.period.end - e.period.end).days <= high
            and e.source.reporting_basis == newest.source.reporting_basis and usable_fields(e) >= required
            for e in eligible
        ))
        filing_requested = any("filing" in text.casefold() for text in brief.objectives)
        if (newest and newest.period and not filing_requested and required <= fields and (not needs_prior or comparable)
                and 0 <= (brief.as_of - newest.period.end).days <= (155 if frequency == "quarterly" else 475)):
            return base
        if indian:
            from app.tools.india_results import indian_financials
            other = _retrieve(lambda: indian_financials(
                ticker, frequency, brief.as_of, exchange=exchange, directory=config.india_results_dir
            ), "Indian results")
        else:
            from app.tools.sec import sec_financials
            other = _retrieve(lambda: sec_financials(
                ticker, frequency, brief.as_of, exchange=exchange, user_agent=config.sec_user_agent
            ), "SEC EDGAR")
        _filing_metrics(other)
        return _combine(other, base)

    @wraps(news_search)
    def developments(ticker, start, end):
        if ticker != brief.ticker or end > brief.as_of:
            raise ValueError("Unexpected listing or cutoff")
        base = _retrieve(lambda: news_search(ticker, start, end), "News")
        if not config.sec_user_agent or indian:
            return base
        if any(mentions_company(row["headline"], brief.company, ticker) and
               any(k in row["headline"].casefold() for k in ("earnings", "guidance", "results", "8-k"))
               for row in base.data):
            return base
        from app.tools.sec import sec_developments
        filings = _retrieve(lambda: sec_developments(
            ticker, start, end, exchange=exchange, user_agent=config.sec_user_agent
        ), "SEC development")
        for row in filings.data:
            row["filing_form"] = "8-K"
        return _combine(filings, base)

    @wraps(technical_indicators)
    def indicators(ticker, start, end):
        from app.agents.guardrails import canonical_call_key
        from app.core.execution import execution_context

        if ticker != brief.ticker or end.toordinal() > brief.as_of.toordinal() + 1:
            raise ValueError("Unexpected listing or cutoff")
        key = canonical_call_key("historical_prices", dict(ticker=ticker, start=start.isoformat(), end=end.isoformat()))
        cached = cache.get(key) if cache is not None else None
        if cached is not None:
            prices = Result.model_validate(cached)
            if execution := execution_context.get():
                execution.record_cache_hit("technical_indicators", "historical_prices")
        else:
            prices = historical_prices(ticker, start, end)
        benchmark = None
        compare = any(r.owner == "technical" or "Beta" in r.metrics for r in brief.checklist)
        if prices.data and compare:
            index = {"USD": "^GSPC", "INR": "^NSEI"}.get(brief.currency)
            if index and index != ticker:
                benchmark = _retrieve(lambda: historical_prices(index, start, end), "Benchmark history")
        return indicators_from_history(prices, ticker, start, end, benchmark=benchmark, compare=compare)

    from app.tools.tavily_search import bind_tavily

    from app.tools.valuation_benchmarks import bind_benchmarks
    extensions = {"valuation_benchmarks": bind_benchmarks(brief, config)}
    if config.tavily_credit_limit and config.tavily_api_key.get_secret_value():
        extensions["tavily_search"] = bind_tavily(brief, config)
    if documents:
        extensions["company_inv_rel"] = bind_documents(brief, config)
    return {**tools, **extensions, "financial_data": as_tool(statements), "news_search": as_tool(developments),
            "technical_indicators": as_tool(indicators)}
