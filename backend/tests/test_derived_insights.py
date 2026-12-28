"""Independent fictional statement and price inputs for publication calculations."""
from datetime import date, timedelta
from decimal import Decimal as D
from math import log, sqrt
from statistics import stdev

import pytest

from app.agents.derived_insights import CLOSE, derive
from app.models.evidence import Evidence, FinancialObservation
from app.models.schemas import FinalReport, ReportMetric
from app.tools.sessions import session_for

AS_OF = "2026-12-22"
YR0, YR1 = "2025-03-31", "2026-03-31"
Q0, Q1 = "2025-09-30", "2026-09-30"


def record(end, values, label="annual", *, publisher="Example", issued=None, basis=None,
           listing="TEST.NS", currency="INR", start=None, bars=()):
    source = dict(name=publisher, listing=listing, reference="fiction", published_on=issued,
                  retrieved_at=AS_OF + "T12:00:00Z", reporting_basis=basis)
    obs = []
    for name, raw in values.items():
        value, unit = raw if isinstance(raw, tuple) else (raw, currency)
        obs.append(FinancialObservation(metric=name, value=value, unit=unit,
                                        period=dict(end=end, start=start, label=label)))
    if bars:
        for instant, close in [bars[0], bars[-1]]:
            obs.append(FinancialObservation(metric=CLOSE, value=close, unit=currency,
                                            period=dict(end=instant, label="daily"), price_basis="session_close"))
    return Evidence(evidence_id=f"{publisher}-{label}-{end}", source=source,
                    period=dict(end=end, label=label, start=start), observation="fiction",
                    observations=obs, price_bars=[dict(date=d, close=v) for d, v in bars])


def results(*items, conflicts=()):
    metrics = [ReportMetric(metric_id=f"{idx}-{n}", evidence_id=e.evidence_id, **obs.model_dump())
               for idx, e in enumerate(items) for n, obs in enumerate(e.observations)]
    report = FinalReport(report_id="fiction", research_id="test", generated_at=AS_OF + "T12:30:00Z",
                         summary="test", evidence=items, metrics=metrics, conflicts=conflicts,
                         brief=dict(company="Example", ticker="TEST.NS", as_of=AS_OF,
                                    objectives=["research"], exchange="NSE", currency="INR"))
    insights = derive(report)
    assert len(insights) == len({i.id for i in insights})
    assert all(set(i.references) <= {m.metric_id for m in metrics} for i in insights)
    return {i.id: i for i in insights}


def test_forward_multiple_needs_positive_same_snapshot_inputs():
    quotes = {"Trailing P/E": (20, "x"), "Forward P/E": (15, "x")}
    comparison = results(record(AS_OF, quotes, "quote date"))["earnings_basis"]
    assert "forecast" in comparison.text and len(comparison.references) == 2
    for invalid in (0, -1):
        assert "earnings_basis" not in results(record(
            AS_OF, {**quotes, "Forward P/E": (invalid, "x")}, "quote date"))
    assert "earnings_basis" not in results(
        record(AS_OF, {"Trailing P/E": (20, "x")}, "quote date"),
        record("2026-12-21", {"Forward P/E": (15, "x")}, "quote date"))


def history(bars):
    return record(bars[-1][0], {}, "daily", bars=bars, start=bars[0][0])


def test_growth_distinguishes_latest_quarter_from_annual_and_price_window():
    rows = [
        record(YR0, {"Revenue": 1000, "Net income": 100}),
        record(YR1, {"Revenue": 1100, "Net income": 116}),
        record(Q0, {"Revenue": 200, "Net income": 30, "Diluted EPS": (10, "INR/share")}, "quarterly"),
        record(Q1, {"Revenue": 260, "Net income": 36, "Diluted EPS": (14, "INR/share")}, "quarterly"),
        history([("2025-12-22", 100), (AS_OF, 80)]),
    ]
    insights = results(*rows)
    assert list(insights)[:2] == ["divergence", "quarterly_growth"]
    assert insights["divergence"].value == D("-0.2")
    assert all(s in insights["divergence"].text for s in ("−20.00%", "+16.00%", "+20.00%", "31 Mar 2026"))
    growth = insights["quarterly_growth"]
    assert growth.value == D("0.30") and len(growth.references) == 6
    assert all(s in growth.text for s in ("30 Sep 2026", "+30.00%", "+40.00%", "+10.00%", "do not show why"))
    assert "quarterly_growth" not in results(rows[3])
    assert "above" not in results(*rows[:3], record(Q1, {"Revenue": 230}, "quarterly"))["quarterly_growth"].text


def test_cash_bridge_signed_capex_and_comparable_margins():
    before = {"Operating cash flow": 100, "Capital expenditure": -70, "Free cash flow": 30,
              "Gross margin": ("0.4", "fraction"), "Operating margin": ("0.15", "fraction"),
              "Net margin": ("0.1", "fraction")}
    after = {"Operating cash flow": 110, "Capital expenditure": -50, "Free cash flow": 60,
             "Gross margin": ("0.43", "fraction"), "Operating margin": ("0.1481", "fraction"),
             "Net margin": ("0.104", "fraction"), "EBIT": 104, "Operating income": 96}
    r = results(record(YR0, before), record(YR1, after))
    assert r["fcf_bridge"].value == 30 and "66.67%" in r["fcf_bridge"].text
    assert "−₹20.00" in r["fcf_bridge"].text and "+₹10.00" in r["fcf_bridge"].text
    assert len(r["fcf_bridge"].references) == 6
    assert all(s in r["margins"].text for s in ("+3.00 pp", "−0.19 pp", "+0.40 pp", "below the operating line"))
    assert r["operating_profit"].value == 8
    after.pop("Net margin")
    after["Free cash flow"] = 61
    omitted = results(record(YR0, before), record(YR1, after))
    assert "margins" not in omitted and "fcf_bridge" not in omitted


def test_gross_debt_cash_net_debt_and_coverage_with_quarterly_basis():
    annual = {"Total debt": 120, "Cash and equivalents": 60, "EBITDA": 30, "EBIT": 24, "Interest expense": 4}
    r = results(record(YR0, {"Total debt": 100, "Cash and equivalents": 20}), record(YR1, annual),
                record("2026-06-30", {"Total debt": 120, "Cash and equivalents": 70}, "quarterly"),
                record(Q1, {"Total debt": 110, "Cash and equivalents": 75, "EBITDA": 7}, "quarterly"))
    assert r["annual_leverage"].value == 60
    assert all(s in r["annual_leverage"].text for s in ("+20.00%", "+200.00%", "−25.00%"))
    assert r["quarterly_leverage"].value == 35 and "−30.00%" in r["quarterly_leverage"].text
    assert all(s in r["annual_coverage"].text for s in ("50.00%", "2.0×", "6.0×"))
    assert "5.0× the quarter" in r["quarterly_coverage"].text
    assert "quarterly_leverage" not in results(record(Q1, {"Total debt": 120}, "quarterly"))
    assert "annual_leverage" not in results(record(YR1, {**annual, "Net debt": 90}))


def test_valuation_context_uses_the_correct_time_basis():
    old = {"Stockholders equity": 400, "Diluted EPS": (10, "INR/share")}
    items = [record(YR1, {"Stockholders equity": 600, "Net income": 100, "Free cash flow": 60}),
             record(AS_OF, {"Market capitalization": 1500, "Quote price": 160, "Price / book": (3, "x"),
                            "Trailing EPS": (16, "INR/share")}, "quote date"),
             history([("2025-12-22", 200), (AS_OF, 160)])]
    r = results(*items, record(YR0, old, issued="2025-04-22"))
    assert r["multiple_change"].value == -10
    assert "20.0×" in r["multiple_change"].text and "10.0×" in r["multiple_change"].text
    assert r["book_return"].value == D("0.2") and "average equity" in r["book_return"].text
    assert r["fcf_yield"].value == D("0.04") and "4.00%" in r["fcf_yield"].text
    assert "year-end equity" in results(*items)["book_return"].text
    assert "multiple_change" not in results(*items, record(YR0, old))
    assert "multiple_change" not in results(*items, record(YR0, old, issued="2026-01-01"))


@pytest.mark.parametrize("last,expected", [(90, "had not regained"), (111, "regained"), (120, "regained")])
def test_actual_peak_trough_and_current_drawdown(last, expected):
    bars = [("2026-12-14", 90), ("2026-12-15", 100), ("2026-12-16", 75), ("2026-12-17", last)]
    row = results(history(bars))["drawdown"]
    assert row.value == D("-0.25")
    assert all(s in row.text for s in ("15 Dec 2026", "16 Dec 2026", "25.00%", expected))
    if last == 90:
        assert "10.00% below" in row.text
    else:
        assert "had not regained" not in row.text


def test_annualized_daily_volatility_requires_an_unbroken_calendar():
    start = date(2026, 10, 1)
    dates = [start + timedelta(days=i) for i in range(56)]
    bars = [(d, 100 + i) for i, d in enumerate(dates) if session_for("NSE", d).status == "open"]
    returns = [log(second[1] / first[1]) for first, second in zip(bars, bars[1:])]
    row = results(history(bars))["volatility"]
    assert float(row.value) == pytest.approx(sqrt(252) * stdev(returns))
    expected = sqrt(252) * stdev(returns[-20:]) * 100
    assert f"{expected:.2f}%" in row.text
    assert "volatility" not in results(history(bars[:8] + bars[9:]))
    assert "drawdown" not in results(history(bars))


def test_rsi_context_only_when_displayable():
    row = results(record(AS_OF, {"14-session RSI": ("31.3", "0–100")}, "daily"))["rsi"]
    assert "just above" in row.text and "31.3" in row.text
    assert not results(record(AS_OF, {"14-session RSI": (130, "0–100")}, "daily"))


def test_complete_quarters_sum_to_annual_without_including_ytd_data():
    q = [record(d, {"Revenue": 25}, "quarterly") for d in ("2025-06-30", Q0, "2025-12-31", YR1)]
    years = [record(YR0, {"Revenue": 82}), record(YR1, {"Revenue": 101})]
    mismatch = results(*years, *q)["revenue_reconciliation"]
    assert mismatch.value == -1 and len(mismatch.references) == 5
    assert "revenue_reconciliation" not in results(*years, *q[:-1])
    assert "revenue_reconciliation" not in results(years[0], record(YR1, {"Revenue": 100}), *q)
    assert "revenue_reconciliation" not in results(*years, *q[:-1], record(
        YR1, {"Revenue": 100}, "quarterly", start="2025-04-01"))


def test_incompatible_or_disputed_values_do_not_produce_insights():
    fcf = record(YR1, {"Free cash flow": 60})
    cap = record(AS_OF, {"Market capitalization": 1500}, "quote date")
    assert not results(fcf, record(AS_OF, {"Market capitalization": 1500}, "quote date", currency="USD"))
    assert not results(fcf, record(AS_OF, {"Market capitalization": 1500}, "quote date", listing="DIFFERENT.NS"))
    assert not results(fcf, record(AS_OF, {"Market capitalization": 0}, "quote date"))
    assert not results(fcf, cap, conflicts=[dict(description="disputed", evidence_ids=[fcf.evidence_id, cap.evidence_id])])
    assert not results(fcf, cap, record(YR1, {"Free cash flow": 40}, publisher="Different"))
    assert not results(fcf, record("2026-09-30", {"Net income": 25}, "annual"), cap)



def test_recent_trend_uses_only_the_last_twenty_complete_sessions():
    cutoff = date.fromisoformat(AS_OF)
    sessions = [cutoff - timedelta(days=n) for n in reversed(range(55))
                if session_for("NSE", cutoff - timedelta(days=n)).status == "open"]
    # The first price is outside the window. Last twenty have a mean of 101.
    series = list(zip(sessions[-21:], [1000] + [100]*19 + [120], strict=True))
    trend = results(history(series))["recent_trend"]
    assert trend.value == D(120) / 101 - 1
    assert "₹101.00" in trend.text and "18.81% above" in trend.text
    assert "recent_trend" not in results(history(series[-19:]))
    assert "recent_trend" not in results(history(series[:7] + series[8:]))
    bad = record(AS_OF, {"20-session SMA": 108}, "daily", publisher="Other")
    assert "recent_trend" not in results(history(series), bad)
    # A gap before the calculation window does not invalidate the recent mean.
    old_gap = [(sessions[-26], 99), *series[-20:]]
    assert results(history(old_gap))["recent_trend"].value == trend.value
    assert "volatility" not in results(history(old_gap))


def test_session_returns_and_volume_use_exact_disjoint_windows():
    cutoff = date.fromisoformat(AS_OF)
    dates = [cutoff - timedelta(days=n) for n in reversed(range(55))
             if session_for("NSE", cutoff - timedelta(days=n)).status == "open"][-21:]
    # 100 to 120 over twenty returns. Five returns start at 125.
    prices = [100] + [125]*19 + [120]
    item = history(list(zip(dates, prices, strict=True)))
    for bar, volume in zip(item.price_bars, [999999]+[100]*15+[80]*5, strict=True):
        bar.volume = D(volume)
    out = results(item)
    assert out["session_returns"].value == D("-0.04")
    assert "+20.00%" in out["session_returns"].text
    assert out["session_volume"].value == D("-0.20")
    assert "lighter" in out["session_volume"].text
    item.price_bars[-10].volume = None
    assert "session_volume" not in results(item)
    assert "session_returns" in results(item)
    last_twenty = results(history(list(zip(dates[1:], prices[1:], strict=True))))
    assert "20-session change" not in last_twenty["session_returns"].text
    stale_dates = [d for d in dates if d < cutoff - timedelta(days=8)]
    old = [cutoff - timedelta(days=n) for n in reversed(range(72))
           if session_for("NSE", cutoff - timedelta(days=n)).status == "open"]
    stale = history([(day,100) for day in old if day <= stale_dates[-1]])
    assert not {"recent_trend","session_returns","session_volume"} & results(stale).keys()
