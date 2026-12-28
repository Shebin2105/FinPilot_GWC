"""Saved issuer rows plus explicitly synthetic supplemental inputs. Never investment estimates."""
from datetime import date
from decimal import Decimal as D
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import ValidationError

from app.agents.report_generator import render_markdown
from app.models.evidence import FinancialObservation, FinancialPeriod
from app.models.relative_valuation import evaluate, PE_PEERS
from app.models.schemas import FinalReport, ReportMetric, ReportLimitation
from app.tools.financial_data import financial_data
from app.tools.price_models import discount_case, intrinsic, policy_for, normalized_price
from app.tools.valuation_benchmarks import _point
from test_relative_valuation import example

ROOT = Path(__file__).resolve().parents[2]
US = "live-research-output/MSFT-20261223/MSFT.json"
INDIA = "publication-audit/trend.json"


def saved(path):
    if not (ROOT/path).is_file():
        pytest.skip("External saved snapshot not installed")
    data = json.loads((ROOT/path).read_text("utf-8-sig"))
    return FinalReport.model_validate(data.get("report", data))


def valuation(r):
    return evaluate(r.brief, r.evidence, r.conflicts, r.metrics, r.limitations, version=3)


def supplement(r, source_point, observation):
    original = next(e for e in r.evidence if e.evidence_id == source_point.evidence_id)
    # A single test provider with the same fiscal rows. Never write back to disk.
    original.source.name = "TEST DATA overlay on " + original.source.name.removeprefix("TEST DATA overlay on ")
    original.source.url = None
    original.source.reference = "Synthetic supplemental inputs for validation only"
    original.observations.append(observation)
    r.metrics.append(ReportMetric(**observation.model_dump(), evidence_id=original.evidence_id,
                                  metric_id=f"test-{len(r.metrics)}",
                                  kind="derived" if observation.method else "observed"))


def fixture(kind):
    r = saved(US if kind == "US" else INDIA)
    r.publication = None
    r.valuation_assessment = None
    r.executive_summary = []
    if kind == "bank":
        r.brief.industry = "Banks"
        r.brief.company = "Synthetic bank using test inputs"
    q = next(p for p in r.metrics if p.metric == "Quote price")
    supplement(r, q, FinancialObservation(metric="Provider beta", value=1, unit="x", period=q.period))
    if kind != "bank":
        supplement(r, q, _point(PE_PEERS, {"TEST A": D(12), "TEST B": D(18), "TEST C": D(24)},
                                q.period.end, "TEST DATA synthetic peers"))
    for row in list(r.metrics):
        if row.metric != "Net income" or row.period.label != "annual":
            continue
        def add(name, value, unit):
            supplement(r, row, FinancialObservation(metric=name, value=value, unit=unit, period=row.period))
        if kind == "bank":
            add("Common dividends paid", -60_000_000_000, "INR")
            add("Common equity", 1_000_000_000_000, "INR")
            add("Common earnings", 150_000_000_000, "INR")
        else:
            add("Diluted average shares", 7_500_000_000 if kind == "US" else 13_500_000_000, "shares")
            if kind == "US":
                add("Net borrowing", 0, "USD")
    r.valuation_v2 = valuation(r)
    return r


@pytest.mark.parametrize("kind,method", [("US","FCFE DCF"), ("India","Normalized P/E"), ("bank","Residual income")])
def test_completed_overlay(kind,method):
    r = fixture(kind)
    v = r.valuation_v2
    print(kind, v.fair, v.expensive, v.exclusions)
    assert v.primary and v.primary.method == method and v.check and v.quote_ref
    assert v.fair == v.primary.base.price
    assert abs(v.attractive/v.fair-D(".8")) < D("1e-20")
    assert v.expensive == v.primary.bull.price > v.fair
    if kind == "India":
        assert v.fair == (D("59.69")+D("51.47")+D("51.45")+D("49.295"))/4*18
    if kind == "US":
        assert len(v.primary.sensitivity)==9 and v.primary.sensitivity[4].price == v.fair
    if kind == "bank":
        assert v.check.method == "Justified P/B"
        assert abs(v.check.base.multiple - D(".11")/D(".0879")) < D("1e-20")
    assert FinalReport.model_validate_json(r.model_dump_json()).valuation_v2 == v
    bad = r.model_dump()
    bad["valuation_v2"]["fair"] = 1
    with pytest.raises(ValidationError, match="reconcile"):
        FinalReport.model_validate(bad)


def test_math():
    policy = policy_for("USD",date(2026,12,23))
    assert discount_case(D(10),D(".10"),D(0),D(0),D(".03")).price == 100
    assert discount_case(D(10),D(".029"),D(0),D(".02"),D(".03")) is None
    assert discount_case(D(10),D(".02"),D(0),D(".02"),D(".03")) is None
    assert discount_case(D(10),D(".1"),D(0),D("-.01"),D(".03")) is None
    ddm = intrinsic("Dividend discount",D(4),"test",D(".02"),D(".10"),policy)
    assert ddm.base.price.quantize(D(".01")) == 51
    bank = intrinsic("Residual income",D(100),"test",D(".02"),D(".10"),policy,D(".15"),D(".15"))
    assert bank.base.price.quantize(D(".01")) == D("162.50")
    declining = intrinsic("FCFE DCF",D(10),"test",D("-.1"),D(".1"),policy)
    assert declining.base.forecast[0] == 9 and declining.base.terminal == D(".02")
    assert normalized_price([D(1),D(2),D(3)],[D(10),D(20),D(30)],"test").bull.price == 50
    assert policy_for("USD",date(2025,1,1)) is None


def test_provider_series_and_conflict():
    r = fixture("US")
    first = valuation(r)
    for e in list(r.evidence):
        if not e.period or e.period.label != "annual":
            continue
        copy = e.model_copy(deep=True)
        copy.source.name = "Second test provider"
        copy.source.reporting_basis = "consolidated"
        copy.evidence_id = "alt-"+e.evidence_id
        r.evidence.append(copy)
        for p in list(r.metrics):
            if p.evidence_id == e.evidence_id:
                r.metrics.append(p.model_copy(update={"evidence_id":copy.evidence_id,"metric_id":"alt-"+p.metric_id}))
    result = valuation(r)
    assert result.fair == first.fair and "Second test provider" in result.assumptions[0]
    next(p for p in r.metrics if p.metric_id.startswith("alt-") and p.metric=="Diluted average shares").value *= 2
    assert valuation(r).fair is None
    assert any("conflicting" in note for note in valuation(r).exclusions)


@pytest.mark.parametrize("reason",["currency mismatch","currency_mismatch","Stale quote","Price discrepancy"])
def test_quote_exclusions(reason):
    r = fixture("US")
    r.limitations.append(ReportLimitation(item=reason,reason="test"))
    assert valuation(r).quote_ref is None and valuation(r).fair == r.valuation_v2.fair


def test_no_switch_and_no_false_threshold():
    r = fixture("US")
    r.metrics = [p for p in r.metrics if p.metric != "Net borrowing"]
    v = valuation(r)
    assert v.check and v.primary is None and v.fair is None
    r = fixture("India")
    peer = next(p for p in r.metrics if p.metric == PE_PEERS)
    peer.operands = dict.fromkeys(peer.operands,D(18))
    assert valuation(r).expensive is None
    r.brief.industry = "REIT"
    assert valuation(r).primary_method is None


def test_snapshot_replay():
    for path in (US, INDIA,"publication-audit/AAPL.json","publication-audit/reviewed.json",
                 "live-research-output/CRWV-20261224-depth/CRWV.json"):
        r = saved(path)
        assert not r.valuation_v2 and not valuation(r).fair
        assert FinalReport.model_validate_json(r.model_dump_json()) == r
    for path in ("publication-audit/reliance-sample/report.json","publication-audit/live.json"):
        with pytest.raises(ValidationError,match="Publication differs"):
            saved(path)
    r = example()
    assert r.valuation_v2 and not r.equity_ranges
    from app.agents.reader import price_constraint
    text = render_markdown(r)
    assert price_constraint(r) and price_constraint(r) in text
    assert "Fair value unavailable" not in text
    assert "Attractive at 20%" not in text


def test_provider_dilution():
    frame = lambda data: pd.DataFrame({pd.Timestamp("2024-12-31"):data})
    with patch("app.tools.financial_data.yf.Ticker") as provider:
        asset = provider.return_value
        asset.info = {"financialCurrency":"USD"}
        asset.get_income_stmt.return_value = frame({"DilutedAverageShares":110, "NetIncomeCommonStockholders":12})
        asset.get_balance_sheet.return_value = frame({"CommonStockEquity":101})
        asset.get_cash_flow.return_value = frame({"OperatingCashFlow":25,"CapitalExpenditure":-5})
        points = {p.metric:p.value for e in financial_data("TEST","annual").evidence for p in e.observations}
    assert points["Diluted average shares"] == 110 and points["Common equity"] == 101
    assert points["Common earnings"] == 12 and points["Free cash flow"] == 20


@pytest.mark.parametrize("dividend", [False, True])
def test_job_through_publication_and_export(dividend):
    from test_research_intelligence import sample
    from test_phase6 import _report
    from app.workflow.aggregation import aggregate_research
    from app.workflow.requirements import checklist
    from app.models.evidence import Evidence, Source
    from datetime import datetime, timezone

    job = sample()
    cutoff = date(2026, 6, 18)
    job.brief.as_of = cutoff
    job.brief.industry = "Software"
    job.brief.objectives = ["Dividend discount" if dividend else "Estimate DCF"]
    job.brief.checklist = checklist(job.brief.objectives[0],job.brief,{"valuation"})
    for record in job.evidence:
        if dividend:
            record.observations = [p for p in record.observations if p.metric!="Free cash flow"]
        record.observations.append(FinancialObservation(metric="Diluted average shares",
            value=1_100_000, unit="shares", period=record.period))
    period = FinancialPeriod(end=cutoff, label="quote date")
    job.evidence.append(Evidence(evidence_id="test-quote", observation="Synthetic quote",
        source=Source(name="TEST",listing="EXAMPLE",reference="test",retrieved_at=datetime(2026,6,18,tzinfo=timezone.utc)),
        observations=[FinancialObservation(metric="Provider beta",value=1,unit="x",period=period),
                      FinancialObservation(metric="Quote price",value=100,unit="USD",period=period,price_basis="snapshot")]))
    job.findings[0].evidence = list(job.evidence)
    report = _report(aggregate_research(job))
    model = report.valuation_v2
    assert model.primary and model.quote_ref and model.fair
    assert model.primary.method == ("Dividend discount" if dividend else "FCFE DCF")
    assert model.primary.base.rate == D(".0841")
    assert model.primary.starting_value.quantize(D(".01")) == (D("4") if dividend else D("9.09"))
    assert "Attractive at 20%" in render_markdown(report)
    assert "potentially overpriced" not in render_markdown(report)
    assert FinalReport.model_validate_json(report.model_dump_json()).valuation_v2 == model


def test_own_history_precedes_peers_only_with_continuous_quarters():
    from app.models.relative_valuation import PE_HISTORY
    r = fixture("India")
    quote = next(p for p in r.metrics if p.metric == "Quote price")
    dates = [date(y, m, 28) for y in range(2021,2027) for m in (3,6,9,12)
             if date(y,m,28) < quote.period.end][-20:]
    inputs = {day.isoformat():D(14) for day in dates}
    supplement(r,quote,_point(PE_HISTORY,inputs,dates[-1],"Test-only historical multiples"))
    result = valuation(r)
    assert result.primary.base.multiple == 14
    assert result.expensive is None
    old = r.metrics[-1].operands
    old["2010-01-01"] = old.pop(dates[0].isoformat())
    assert valuation(r).primary.base.multiple == 18


def test_classification_and_cross_check_disagreement():
    r = fixture("US")
    assert r.valuation_v2.disagreement
    for industry in ("Insurance", "REIT", "Conglomerate"):
        r.brief.industry = industry
        assert valuation(r).primary_method is None
    r.brief.industry = "NBFC"
    assert valuation(r).primary_method == "Residual income"
    assert valuation(r).fair is None
    r.brief.industry = "Semiconductors"
    assert valuation(r).primary_method == "Normalized P/E"
    r.brief.industry = "Software"
    for p in r.metrics:
        if p.metric == "Net income" and p.period.label == "annual":
            p.value = D(-1)
    assert valuation(r).category == "Nonpositive earnings"
