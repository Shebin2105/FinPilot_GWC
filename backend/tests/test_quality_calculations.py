"""Independent financial vectors with synthetic statements and daily bars."""

from datetime import date
from decimal import Decimal
from math import log, sqrt
from unittest.mock import patch

import pandas as pd
import pytest

from app.agents.guardrails import AgentBudget
from app.agents.report_generator import build_report, prepare_report
from app.models.evidence import Evidence, FinancialObservation
from app.models.orchestration import ReviewedResearch
from app.models.schemas import EvidenceConflict, FinalReport, ReportComparison, ReportMetric
from app.tools.calculator import calculate, discounted_cash_flow
from app.tools.contracts import TOOLS, dcf
from app.tools.financial_data import financial_data
from app.tools.market_data import Result
from app.tools.technical_indicators import (
    atr, downside_deviation, indicators_from_history, macd, max_drawdown, rsi, volatility,
)
from app.workflow.aggregation import aggregate_research, annual_returns


def _statement(*, capex=-12, reported=None, profit=20, equity=35, currency="USD", ticker="TEST"):
    def frame(items):
        return pd.DataFrame({pd.Timestamp("2025-09-30"): items})

    with patch("app.tools.financial_data.yf.Ticker") as ticker_factory:
        company = ticker_factory.return_value
        company.info = {"symbol": ticker, "financialCurrency": currency}
        company.get_income_stmt.return_value = frame({
            "Total Revenue": 100, "Net Income": profit, "EBIT": 36, "Interest Expense": 9,
        })
        company.get_balance_sheet.return_value = frame({
            "Current Liabilities": 25, "Stockholders Equity": equity, "Total Debt": 10,
            "Cash And Cash Equivalents": 10, "Other Short Term Investments": 5, "Receivables": 15,
        })
        company.get_cash_flow.return_value = frame({
            "Operating Cash Flow": 30, "Capital Expenditure": capex, "Free Cash Flow": reported,
        })
        return financial_data("TEST", "quarterly")


@pytest.mark.parametrize("capex", [-12, 12])
def test_statement_spend_is_normalized_once_and_inputs_are_reproducible(capex):
    statement, = _statement(capex=capex).evidence
    points = {obs.metric: obs for obs in statement.observations}
    assert statement.period.label == "quarterly"
    assert points["Capital expenditure"].value == capex
    fcf = points["Free cash flow"]
    assert fcf.value == 18 and fcf.method and fcf.unit == "USD"
    assert fcf.operands == {"operating cash flow": 30, "capital expenditure": 12}
    assert points["Free cash flow margin"].value == Decimal("0.18")
    assert points["Cash conversion"].value == Decimal("1.5")
    assert points["Interest coverage"].value == 4
    assert points["Quick ratio"].value == Decimal("1.2")
    assert points["Quick ratio"].operands["quick assets"] == 30
    with pytest.raises(ValueError, match="disagrees"):
        FinancialObservation.model_validate({**fcf.model_dump(), "value": 42})


def test_reported_cash_flow_and_loss_remain_observations():
    statement, = _statement(reported=17, profit=-8, equity=-20).evidence
    points = {obs.metric: obs for obs in statement.observations}
    assert points["Free cash flow"].value == 17 and not points["Free cash flow"].method
    assert points["Net margin"].value == Decimal("-0.08")
    assert points["Stockholders equity"].value == -20
    assert "Debt-to-equity" not in points and "Cash conversion" not in points
    assert not _statement(ticker="OTHER").evidence
    assert all(p.unit in {"fraction", "x"} for p in _statement(currency="GBp").evidence[0].observations)


@pytest.mark.parametrize("name,a,b", [
    ("debt_to_equity", 10, -20), ("current_ratio", -4, 10), ("roe", 10, -1),
    ("roa", 10, 0), ("pe", 100, -2), ("ev_multiple", 10, -2), ("profit_margin", 10, -5),
    ("cagr", -1, 3), ("growth", 4, -2), ("return", -1, 2),
])
def test_invalid_denominators_and_domains(name, a, b):
    with pytest.raises(ValueError):
        calculate(name, a, b, 2)


def test_absolute_percent_and_points_have_separate_bases():
    early = ReportMetric(metric_id="m1", evidence_id="e1", metric="Net margin", value="0.10",
                         period={"end": "2024-12-31", "label": "annual"}, unit="fraction")
    late = ReportMetric(metric_id="m2", evidence_id="e2", metric="Net margin", value="0.12",
                        period={"end": "2025-12-31", "label": "annual"}, unit="fraction")
    result = ReportComparison.between(early, late)
    assert result.difference * 100 == 2 and result.percent_change == 20
    assert ReportComparison.between(early, late.model_copy(update={"unit": "%"})) is None
    assert calculate("growth", -10, 100) == pytest.approx(-110)
    assert calculate("cagr", 144, 100, 2) == pytest.approx(20)


@pytest.mark.parametrize("basis", ["fcff", "fcfe"])
def test_terminal_value_is_discounted_to_today_once(basis):
    # Year one 11 / 1.10 = 10, year two (12.1 + 121) / 1.21 = 110.
    result = dcf([11, 12.1], .10, 0, "USD", cash_flow_basis=basis)
    scenario, = result.evidence
    assert scenario.value == 120 and scenario.unit == "USD"
    assert f"cash_flow_basis={basis}" in scenario.assumptions
    assert discounted_cash_flow([10], .12, .02) == pytest.approx(100)


@pytest.mark.parametrize("rate,growth", [(0, -.01), (-.01, -.02), (.09, .1), (10, 2), (.6, .55)])
def test_discounting_rejects_nonpositive_rates_or_impossible_spreads(rate, growth):
    with pytest.raises(ValueError):
        discounted_cash_flow([10], rate, growth)


def test_downside_risk_and_smoothing_vectors():
    assert downside_deviation([100, 50, 100], 2) == pytest.approx(log(2) * sqrt(126))
    assert volatility([100, 50, 100], 2) == pytest.approx(log(2) * sqrt(504))
    assert downside_deviation([1, 2, 3], 2) == 0
    assert downside_deviation([10, None, 20], 2) is None
    assert max_drawdown([100, 110, 55, 120, 90]) == -.5
    assert rsi([3] * 15) == 50
    assert macd(list(range(1, 34))) == (7, None, None)
    # Daily true ranges 4, 5, 2. Initial average is 4.5 then Wilder updates to 3.25.
    assert atr([11, 14, 10, 11], [9, 12, 8, 9], [10, 13, 9, 10], 2) == 3.25


def test_indicator_evidence_cites_actual_input_windows():
    sessions = pd.bdate_range("2025-02-21", periods=40)
    closes = list(range(100, 140))
    with patch("app.tools.market_data.yf.Ticker") as ticker:
        ticker.return_value.history_metadata = {"currency": "USD", "exchangeName": "NASDAQ",
                                                "exchangeTimezoneName": "America/New_York"}
        ticker.return_value.history.return_value = pd.DataFrame({
            "Open": closes, "Close": closes, "High": [c+1 for c in closes],
            "Low": [c-1 for c in closes], "Volume": [2] * 20 + [3] * 20,
        }, index=sessions)
        tool = next(t for t in TOOLS if t.name == "technical_indicators")
        output = tool.invoke({"ticker": "TEST", "start": date(2025, 2, 21), "end": date(2025, 5, 1)})
    record, = output["evidence"]
    assert len(record["price_bars"]) == 40
    points = {p["metric"]: p for p in record["observations"]}
    assert points["Annualized volatility"]["period"]["start"] == sessions[-21].date().isoformat()
    assert points["20-session SMA"]["period"]["start"] == sessions[-20].date().isoformat()
    assert points["Maximum drawdown"]["period"]["start"] == sessions[0].date().isoformat()
    assert Decimal(points["Annualized downside deviation"]["value"]) == 0
    assert Decimal(points["MACD line"]["value"]) == Decimal(points["MACD signal"]["value"]) == 7
    assert Decimal(points["14-session ATR"]["value"]) == 2


def _price_history(ticker, *, count=21, constant=False, skip=None):
    dates = [day.date() for day in pd.bdate_range("2025-03-03", periods=count)]
    bars = []
    for i, day in enumerate(dates):
        if i == skip:
            continue
        # Squaring each benchmark price doubles every log return exactly.
        level = 10 if constant or i % 2 == 0 else 11
        price = level if ticker == "^GSPC" else level**2
        bars.append(dict(date=day, open=price, close=price, high=price+1, low=price-1, volume=100))
    record = Evidence(
        evidence_id=ticker, observation=f"{ticker} daily prices",
        source={"name": "Synthetic", "listing": ticker, "url": f"https://example.org/{ticker}",
                "retrieved_at": "2025-04-05T00:00:00Z"},
        period={"start": bars[0]["date"], "end": bars[-1]["date"]}, price_bars=bars,
    )
    return Result(data=[dict(ticker=ticker, bars=bars, evidence_id=ticker, adjustment="unadjusted",
                             session_status="confirmed", currency="USD")], evidence=[record])


def _indicators(stock, benchmark):
    return indicators_from_history(stock, "TEST", date(2025, 3, 1), date(2025, 4, 5), benchmark=benchmark)


def test_aligned_beta_from_cached_history_has_distinct_lineage_and_exact_sample():
    stock = _price_history("TEST")
    market = _price_history("^GSPC")
    # Simulate a round-trip through the JSON tool cache, including ISO date strings.
    stock = Result.model_validate_json(stock.model_dump_json())
    saved = stock.model_dump_json(), market.model_dump_json()
    with patch("app.tools.technical_indicators.historical_prices", side_effect=AssertionError("refetched")):
        result = _indicators(stock, market)
        single = _indicators(stock, None)
    assert (stock.model_dump_json(), market.model_dump_json()) == saved
    assert len(single.evidence) == 1 and all(note.item != "Beta" for note in single.unavailable_data)
    indicator, beta = result.evidence
    assert indicator.evidence_id != stock.evidence[0].evidence_id
    assert beta.evidence_id == result.data[1]["evidence_id"]
    assert result.data[1]["paired_returns"] == 20
    assert result.data[1]["metrics"]["beta"] == pytest.approx(2)
    point, = beta.observations
    assert point.metric == "Beta" and float(point.value) == pytest.approx(2)
    assert point.period.start == date(2025, 3, 3) and point.period.end == date(2025, 3, 31)
    assert len(point.operands) == 42
    assert point.operands["TEST close 2025-03-04"] == 121
    assert point.operands["^GSPC close 2025-03-04"] == 11
    assert market.evidence[0].source.url in beta.source.related_urls.values()
    assert not beta.price_bars
    assert Result.model_validate_json(result.model_dump_json()).evidence == result.evidence


@pytest.mark.parametrize("defect,reason", [
    ("constant", "variance"), ("currency", "currency"), ("adjustment", "unadjusted"),
    ("unconfirmed", "confirmed"), ("too_short", "21 closing prices"), ("missing", "required"),
    ("nonpositive", "nonpositive"), ("mismatch", "align"), ("gap", "consecutive"),
    ("duplicate", "distinct"), ("changed", "saved evidence"),
])
def test_beta_rejection_does_not_drop_independent_stock_indicators(defect, reason):
    stock = _price_history("TEST", count=22, skip=3 if defect == "gap" else None)
    benchmark = _price_history("^GSPC", count=20 if defect == "too_short" else 22,
                               constant=defect == "constant", skip=3 if defect in {"gap", "mismatch"} else None)
    row = benchmark.data[0]
    if defect == "missing":
        benchmark = Result()
    elif defect == "currency":
        row["currency"] = "INR"
    elif defect == "adjustment":
        row["adjustment"] = "split-adjusted"
    elif defect == "unconfirmed":
        row["session_status"] = "unconfirmed"
    elif defect == "nonpositive":
        row["bars"][4]["close"] = 0
    elif defect == "duplicate":
        row["bars"][4]["date"] = row["bars"][3]["date"]
    elif defect == "changed":
        row["bars"][4]["close"] = 11
    result = _indicators(stock, benchmark)
    assert len(result.evidence) == 1
    metrics = result.data[0]["metrics"]
    if defect == "gap":
        assert metrics["annual_downside"] is None and metrics["annual_volatility"] is None
        assert metrics["max_drawdown"] < 0
    else:
        assert metrics["annual_downside"] > 0
    assert any(gap.item == "Beta" and reason in gap.reason for gap in result.unavailable_data)
    assert all(point.metric != "Beta" for point in result.evidence[0].observations)


def _annual_review():
    records = []
    for year, assets, equity in [(2023, 80, 40), (2024, 120, 60)]:
        period = {"end": f"{year}-12-31", "label": "annual"}
        records.append(Evidence(
            evidence_id=str(year), observation="Annual statements", period=period,
            source={"name": "Synthetic", "listing": "TEST", "issuer_id": "issuer",
                    "reporting_basis": "consolidated", "reference": f"annual-{year}",
                    "published_on": f"{year+1}-02-01", "retrieved_at": "2025-03-02T00:00:00Z"},
            observations=[
                FinancialObservation(metric="Net income", value=10, unit="USD",
                                     period={**period, "start": f"{year}-01-01"}),
                FinancialObservation(metric="Total assets", value=assets, unit="USD", period=period),
                FinancialObservation(metric="Stockholders equity", value=equity, unit="USD", period=period),
            ],
        ))
    return ReviewedResearch(
        research_id="annual", status="complete", evidence=records,
        brief={"company": "Synthetic", "ticker": "TEST", "as_of": "2025-03-01",
               "objectives": ["Assess return on assets and equity"]},
        findings=[{"specialist": "fundamental", "status": "complete", "evidence": records,
                   "completed_at": "2025-03-02T00:00:00Z"}],
    )


def test_annual_returns_reach_validated_report_with_two_statement_lineage():
    aggregated = aggregate_research(_annual_review())
    material = prepare_report(aggregated)
    report = build_report(
        aggregated, material, None, usage=AgentBudget("report_generator", 1000, 0, 10).to_usage_record("complete"),
        report_errors=[],
    )
    validated = FinalReport.model_validate_json(report.model_dump_json())
    points = {p.metric: p for p in validated.metrics if p.kind == "calculated"}
    assert points["roa"].value == 10 and points["roe"].value == 20
    for point in points.values():
        assert point.unit == "%" and point.input_evidence_ids == ["2024", "2023"]
        assert point.period.start == date(2024, 1, 1)
        assert point.metric_id in validated.sections[0].references
    # Editing a published calculator result cannot bypass input verification.
    next(e for e in aggregated.evidence if e.observation == "roe").value = Decimal(99)
    assert "roe" not in {p.metric for p in prepare_report(aggregated).metrics}


@pytest.mark.parametrize("defect", [
    "missing", "quarterly", "currency", "listing", "issuer", "basis", "disputed", "late", "negative", "gap",
])
def test_ineligible_opening_balances_never_generate_ratios(defect):
    review = _annual_review()
    prior, current = review.evidence
    if defect == "missing":
        prior.observations = []
    elif defect == "quarterly":
        prior.period.label = "quarterly"
    elif defect == "currency":
        for obs in prior.observations:
            obs.unit = "INR"
    elif defect == "listing":
        prior.source.listing = "OTHER"
    elif defect == "issuer":
        prior.source.issuer_id = "unrelated"
    elif defect == "basis":
        prior.source.reporting_basis = "standalone"
    elif defect == "disputed":
        review.conflicts = [EvidenceConflict(description="Values differ", evidence_ids=["2023", "2024"])]
    elif defect == "late":
        prior.source.published_on = date(2025, 3, 3)
    elif defect == "negative":
        for obs in prior.observations:
            obs.value = Decimal(-1)
    elif defect == "gap":
        current.observations[0].period.start = date(2024, 4, 1)
    assert annual_returns({e.evidence_id: e for e in review.evidence}, review.brief, review.conflicts) == []
