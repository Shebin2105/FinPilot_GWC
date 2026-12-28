"""V4 reference calculations and optional real, offline saved-report replays."""
import json
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pytest

from app.api.v1.analysis import ReportResource, review_valuation
from app.agents.report_generator import render_markdown
from app.tools.price_models import (
    Ineligible, cash_model, checked_cases, forecast_case, implied_assumption,
    normalized_price, policy_for, residual_model,
)
from app.tools.valuation_benchmarks import reviewed_filings


def close(actual, expected):
    assert abs(actual - D(expected)) <= D(".02")


def prices(model, expected):
    for case, value in zip((model.bear, model.base, model.bull), expected, strict=True):
        close(case.price, value)


def test_explicit_residual_income_reference():
    def case(rate, end):
        return forecast_case(D("55.11"), D(rate), D(".031"), D(".031"), D(".0872"), D(end))
    base = case(".0959", ".12")
    assert len(base.years) == 5
    assert base.years[0].opening == D("55.11")
    assert base.years[-1].roe == D(".12")
    close(sum(year.present for year in base.years), "2.27")
    close(base.terminal_value, "23.84")
    close(base.price, "72.47")
    close(base.price * D(".8"), "57.98")
    close(case(".1059", ".0872").price, "41.35")
    close(case(".0859", ".15").price, "113.40")


@pytest.mark.parametrize("roe,peer,low,high", [
    (".0872", ".15", ".0872", ".15"), (".0872", None, ".0872", ".0959"),
    (".0872", ".07", ".0872", ".0959"), (".14", ".25", ".0959", ".14"),
])
def test_automatic_endpoints_and_reverse_roe(roe, peer, low, high):
    model = residual_model(D("55.11"), D(roe), D(".0959"), D(".031"), D(peer) if peer else None)
    assert model.bear.roe == D(low) and model.bull.roe == D(high)
    assert model.base.roe == (D(low)+D(high))/2
    assert model.bear.growth == model.base.growth == model.bull.growth == D(".031")
    assert abs(implied_assumption(model, model.base.price) - model.base.roe) < D("1e-20")


@pytest.mark.parametrize("method,start,growth,expected", [
    ("FCFE DCF", "10", ".12", ("152.19","199.90","280.12")),
    ("Dividend discount", "4", ".08", ("56.71","74.51","104.45")),
])
def test_cash_fade_and_scenarios(method, start, growth, expected):
    policy = policy_for("INR", date(2026,12,24))
    model = cash_model(method, D(start), "test", D(growth), D(".10"), policy)
    prices(model, expected)
    assert model.base.years[-1].growth == D(".04")
    if method == "FCFE DCF":
        assert abs(implied_assumption(model, model.base.price)-D(growth)) < D("1e-20")


def test_inclusive_quartiles_and_invalid_inputs():
    eps = list(map(D, (40,25,50,45,60)))
    multiples = list(map(D, (9,12,15,18,21)))
    model = normalized_price(eps, multiples, "test")
    prices(model, ("528","660","792"))
    with pytest.raises(Ineligible):
        normalized_price(eps[:2], multiples, "test")
    with pytest.raises(Ineligible):
        checked_cases(model.bull, model.base, model.bear)
    for start, rate in [(0,".10"), (-1,".10"), (10,".04"), (10,".03")]:
        with pytest.raises(Ineligible):
            forecast_case(D(start),D(rate),D(".10"),D(".04"))
    with pytest.raises(Ineligible):
        residual_model(D(12),D(".10"),D(".05"),D(".04"),None)


def saved(name):
    file = Path(__file__).resolve().parents[2]/"publication-audit"/"valuation-v3"/(name+".json")
    if not file.is_file():
        pytest.skip("Optional local saved report missing")
    return ReportResource.model_validate(json.loads(file.read_text("utf8"))["report"])


def test_catalog_cutoff_and_provider_first():
    brief = saved("IDFC").brief
    future = brief.model_copy(update={"as_of":date(2026,10,1)})
    assert not reviewed_filings(future, []).evidence
    old = reviewed_filings(brief.model_copy(update={"as_of":date(2027,4,1)}), [])
    assert not old.evidence and "Stale" in old.unavailable_data[0].reason
    records = reviewed_filings(brief, []).evidence
    assert len(records) == 4
    points = {o.metric:o for o in records[0].observations}
    assert points["First quarter PAT"].period.end == date(2026,6,30)
    assert points["Second quarter PAT"].period.start == date(2026,7,1)
    assert points["YTD profit"].value == points["First quarter PAT"].value + points["Second quarter PAT"].value
    assert not reviewed_filings(brief, records).evidence
    assert len(reviewed_filings(brief, records[:2]).evidence) == 2
    assert not reviewed_filings(brief.model_copy(update={"currency":"USD"}), []).evidence


@pytest.mark.parametrize("name,fair", [("HDFCBANK.NS","582.76"), ("IDFC","52.45")])
def test_bank_replay(name, fair):
    original = saved(name)
    before = original.model_dump_json()
    report = review_valuation(original)
    assert original.model_dump_json() == before
    assert review_valuation(report) == report
    v = report.valuation_v2
    assert v.version == 4
    close(v.fair, fair)
    assert v.margin_prices[20] == v.attractive
    base = v.primary.base
    close(v.check.base.price, v.primary.starting_value*(base.roe-base.terminal)/(base.rate-base.terminal))
    if name == "HDFCBANK.NS":
        assert report.evidence == original.evidence
        assert v.peer_roe is None and v.confidence_notes
        close(v.implied*100, "10.85")
    else:
        assert v.initial_roe == D(".0872")
        close(v.peer_roe*100, "8.6342")
        assert v.primary.bull.roe == base.rate
        close(v.implied*100, "12.1434")


@pytest.mark.parametrize("name", ["MSFT","NVDA"])
def test_equity_replay_disagreement_and_growth_warning(name):
    report = review_valuation(saved(name))
    v = report.valuation_v2
    assert v.disagreement and v.fair == v.primary.base.price
    assert any("EPS rose" in warning for warning in v.confidence_notes)
    assert "Inconclusive" in render_markdown(report)
    if name == "MSFT":
        close(v.fair, "147.29")
        assert any(row.interim for row in v.cash_bridge)
        close(v.implied*100, "80.92")


def test_interim_supplement_only_fills_matching_gaps():
    from app.tools.valuation_recovery import preview
    original = saved("IDFC")
    issuer = reviewed_filings(original.brief, []).evidence[0]
    # Synthetic provider observation deliberately differs from the catalog ROE.
    reported = issuer.observations[0].model_copy(update={"value": D(".0975")})
    source = issuer.source.model_copy(update={"name": "Test provider", "reference": "Synthetic test"})
    partial = issuer.model_copy(update={"source": source, "evidence_id":"provider", "observations":[reported]})
    records = [*original.evidence, partial]
    fallback = reviewed_filings(original.brief, records)
    assert all(o.metric != "Annualized YTD ROE" for e in fallback.evidence for o in e.observations)
    value = preview(original.brief, records + fallback.evidence)
    assert value.initial_roe == D(".0975")
    assert value.primary.starting_value == D("57.34")
    other = partial.model_copy(update={"source":source.model_copy(update={"reporting_basis":"consolidated"})})
    assert not reviewed_filings(original.brief, [other]).evidence


def test_provider_bank_peers_stay_with_the_requested_listing(monkeypatch):
    import pandas as pd
    from app.tools import valuation_benchmarks as bench
    from app.tools.valuation_recovery import preview

    original = saved("HDFCBANK.NS")
    brief = original.brief
    dates = pd.to_datetime(["2026-03-31", "2025-03-31"])
    industry = brief.industry

    class Company:
        def __init__(self, ticker):
            self.profit = {"AAA.NS":8, "BBB.NS":9, "CCC.NS":10}[ticker]

        def get_income_stmt(self, **kwargs):
            return pd.DataFrame([[self.profit, 1]], columns=dates, index=["NetIncomeCommonStockholders"])

        def get_balance_sheet(self, **kwargs):
            return pd.DataFrame([[110, 90]], columns=dates, index=["CommonStockEquity"])

    monkeypatch.setattr(bench.yf, "Ticker", Company)
    monkeypatch.setattr(bench, "fetch", lambda result, label, fn: fn())
    monkeypatch.setattr(bench, "now", lambda: original.evidence[0].source.retrieved_at)
    peers = bench.Result()
    bench._bank_peers(peers, brief, [(ticker, {"industry":industry}) for ticker in ("AAA.NS","BBB.NS","CCC.NS")])
    assert len(peers.evidence) == 3
    assert all(e.source.listing == brief.ticker for e in peers.evidence)
    assert preview(brief, original.evidence + peers.evidence).peer_roe == D(".09")
    unrelated = saved("IDFC")
    assert preview(unrelated.brief, unrelated.evidence + peers.evidence).peer_roe is None
