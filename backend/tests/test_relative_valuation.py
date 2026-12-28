"""Fictional issuer multiples. All provider calls are mocked."""
from datetime import date, datetime, timezone
from decimal import Decimal as D
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import ValidationError

from app.agents.report_generator import render_markdown
from app.agents.research_tools import scope_tool_payload
from app.agents.supervisor import _request_scope
from app.models.evidence import Evidence, FinancialObservation, FinancialPeriod, Source
from app.models.schemas import FinalReport
from app.tools.market_data import Result, market_data
from app.tools.valuation_benchmarks import _history, _peers, _point, _screen, _growth
from app.workflow.aggregation import aggregate_research
from app.workflow.requirements import checklist
from test_phase6 import _report
from test_research_intelligence import sample

DAY = date(2025, 12, 31)
STAMP = datetime(2025, 12, 31, 21, tzinfo=timezone.utc)


def example(price=25, peers=18, decline=False, book=None, stale=False, growth=.12):
    job = sample()
    job.brief.industry = "Software - Infrastructure"
    job.brief.exchange = "NASDAQ"
    job.brief.objectives = ["Is EXAMPLE cheap?"]
    job.brief.checklist = checklist(job.brief.objectives[0], job.brief, {"valuation"})
    for i, e in enumerate(job.evidence):
        for metric, value, unit in [
            ("Diluted EPS", 5 - i if decline else 3 + i, "USD/share"),
            ("Net debt / EBITDA", 1, "x"), ("Stockholders equity", 50000000, "USD")
        ]:
            e.observations.append(FinancialObservation(metric=metric, value=value, unit=unit, period=e.period))
    quote = "EXAMPLE"
    period = FinancialPeriod(end=DAY if not stale else date(2025, 11, 20), label="quote date")
    result = Result()
    result.record({}, Source(name="Example", listing=quote, reference="synthetic", retrieved_at=STAMP),
                  "Synthetic quote", observations=[
        FinancialObservation(metric=m, value=v, unit=u, period=period, price_basis="snapshot" if m=="Quote price" else None)
        for m,v,u in [("Quote price",price,"USD"), ("Trailing P/E",D(price)/5,"x"),
                      ("Forward P/E",D(price)/6,"x"), ("Price / book",2,"x"),
                      ("PEG",1.1,"x"), ("Trailing EPS",5,"USD/share")]])
    points = []
    for name, multiple in [("Trailing P/E", peers), ("Price / book",book)]:
        if multiple:
            points.append(_point("Peer median · "+name, {n:D(multiple) for n in "ABC"}, DAY, "Test median"))
    if points:
        result.record({}, Source(name="Peers", listing=quote, reference="synthetic", retrieved_at=STAMP),
                      "Synthetic peers", observations=points)
    with patch("app.tools.valuation_benchmarks.fetch",return_value=pd.DataFrame({"stockTrend":[growth]},index=["+5y"])):
        _growth(result, job.brief)
    job.evidence.extend(result.evidence)
    job.findings[0].evidence = list(job.evidence)
    return _report(aggregate_research(job))


def test_discount_quality_and_growth_checks():
    from pathlib import Path
    import json
    report = FinalReport.model_validate(json.loads(Path(__file__).with_name("legacy_valuation.json").read_text("utf8"))[1])
    view = report.valuation_assessment
    assert view.verdict == "Potentially undervalued"
    assert view.growth_peg == D(5)/12 and view.lynch_price == 60
    assert view.comparisons[0].implied_price == 90
    assert view.verdict in render_markdown(report)
    assert view.verdict in report.executive_summary[0].text
    assert FinalReport.model_validate_json(report.model_dump_json()).valuation_assessment == view
    bad = report.model_dump()
    bad["valuation_assessment"]["verdict"] = "Cheap"
    with pytest.raises(ValidationError,match="disagrees"):
        FinalReport.model_validate(bad)


def test_missing_disputed_and_weak_inputs():
    assert example(decline=True).valuation_assessment.verdict == "Discount needs review"
    assert example(price=150).valuation_assessment.verdict == "Relatively expensive"
    assert example(peers=None).valuation_assessment.verdict == "Insufficient comparisons"
    assert example(book=1).valuation_assessment.verdict == "Mixed signals"
    assert example(stale=True).valuation_assessment is None
    assert example(growth=.02).valuation_assessment.verdict == "Relatively cheap"
    assert example(price=150,growth=.40).valuation_assessment.verdict == "Relatively expensive"
    for price in (76, 90):
        report = example(price=price)
        assert report.valuation_v2.primary is None
        assert "range" not in report.valuation_assessment.explanation
        assert report.valuation_assessment.lynch_price is None
        assert report.valuation_assessment.growth_peg is not None


def test_quote_to_peer_screen_eligibility():
    b = sample().brief
    b.industry = "Software - Infrastructure"
    base = dict(symbol=b.ticker,quoteType="EQUITY",currency="USD",marketCap=100,regularMarketPrice=25,
                regularMarketTime=int(STAMP.timestamp()),exchange="NMS",exchangeTimezoneName="America/New_York",
                trailingPE=13,forwardPE=10,priceToBook=4,trailingPegRatio=1.3,financialCurrency="USD",trailingEps=2)
    rows=[base,dict(base,symbol="AAA",trailingPE=16),dict(base,symbol="BBB",trailingPE=18),
          dict(base,symbol="CCC",trailingPE=22),dict(base,symbol="DDD",currency="INR"),
          dict(base,symbol="EEE",marketCap=1),dict(base,symbol="FFF",industry="Banks")]
    result = Result()
    with patch("app.tools.valuation_benchmarks.yf.screen",return_value={"quotes":rows}), patch(
            "app.tools.valuation_benchmarks.now",return_value=STAMP):
        _peers(result,_screen(b),b)
    point = result.evidence[0].observations[0]
    assert point.value==18 and set(point.operands)=={"AAA","BBB","CCC"}
    with patch("app.tools.market_data.fetch",return_value=base),patch("app.tools.market_data.now",return_value=STAMP):
        data=market_data(b.ticker)
    assert {"Forward P/E","PEG","Trailing EPS"} <= {p.metric for p in data.evidence[0].observations}
    scoped=scope_tool_payload("market_data",data.model_dump(mode="json"),b.ticker,date(2024,1,1))
    assert all("multiples" not in row for row in scoped["data"])


def test_quarterly_history_and_scope():
    brief=sample().brief
    rows=[dict(period=f"{year}-{md}",v=year-2000) for year in range(2021,2026)
          for md in ("03-31","06-30","09-30","12-31")]
    def get(series):
        result=Result()
        _history(result,dict(symbol=brief.ticker,series={"quarterly":{"peTTM":series}}),brief)
        return result.evidence
    assert get(rows)[0].observations[0].value == 23
    assert not get(rows[:-1]) and not get([*rows,dict(rows[-1],v=40)])
    assert _request_scope("Is EXAMPLE cheap based on forward PE and PEG?") == ["valuation"]
