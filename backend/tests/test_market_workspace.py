from datetime import date, datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.api.v1.market import chart_history
from app.main import create_app
from app.models.evidence import DailyBar, Source


def series():
    start = date(2026, 1, 5)
    dates = (start + timedelta(days=index) for index in range(60))
    return [
        DailyBar(date=day, close=101 + index, open=100 + index, high=102 + index,
                 low=99 + index, volume=1000 + index)
        for index, day in enumerate(day for day in dates if day.weekday() < 5)
    ]


def test_price_chart_uses_dated_source_bars_and_indicator_warmup():
    bars = series()
    source = Source(name="Fixture", reference="Generated test bars", retrieved_at=datetime.now(timezone.utc))
    chart = chart_history("TEST", "USD", source, bars, "price-evidence")
    assert [p.day for p in chart.points] == [bar.date for bar in bars]
    assert chart.evidence_id == "price-evidence"
    assert chart.points[0].rsi is None and chart.points[0].sma is None
    assert chart.points[-1].rsi == 100 and chart.points[-1].signal is not None
    assert chart.points[-1].drawdown == 0
    invalid = bars[0].model_copy(update={"high": bars[0].low})
    assert chart_history("TEST", "USD", source, [invalid]).points[0].high is None


def test_valuation_grid_keeps_inputs_and_rejects_incompatible_terminal_growth():
    body = {"cash_flows": [100, 105, 110], "discount": 0.09, "growth": 0.02, "unit": "USD", "basis": "fcff"}
    with TestClient(create_app()) as client:
        response = client.post("/api/v1/market/valuation", json=body)
        assert response.status_code == 200
        grid = response.json()
        assert grid["cells"][2][2] == grid["value"]
        assert grid["cells"][0][2] > grid["cells"][4][2]
        invalid = client.post("/api/v1/market/valuation", json={**body, "growth": 0.09})
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "invalid_valuation"


def test_overview_serves_one_cached_read_per_symbol(monkeypatch):
    from app.api.v1 import market
    from app.tools.market_data import Result

    calls = []
    def result(ticker):
        calls.append(ticker)
        return Result()

    monkeypatch.setattr(market, "market_data", result)
    monkeypatch.setattr(market, "historical_prices", lambda *_: Result())
    monkeypatch.setattr(market, "monotonic", lambda: 600)
    market._quote.cache_clear()
    market._history.cache_clear()
    with TestClient(create_app()) as client:
        first = client.get("/api/v1/market/overview", params={"tickers": "AAPL,AAPL,^GSPC"})
        second = client.get("/api/v1/market/overview", params={"tickers": "AAPL,^GSPC"})
    assert first.json() == second.json()
    assert sorted(calls) == ["AAPL", "^GSPC"]
    assert all(value["price"] is None for value in first.json())
    market._quote.cache_clear()
    market._history.cache_clear()


def test_market_search_separates_provider_listing_namespaces(monkeypatch):
    from app.api.v1 import market
    from app.tools.market_data import finnhub_symbol, symbol

    rows = [market.SearchMatch(ticker="INFY.NS", exchange="NSE"),
            market.SearchMatch(ticker="INFY", exchange="NYSE"),
            market.SearchMatch(ticker="500209.BO", exchange="BSE")]
    monkeypatch.setattr(market, "_search", lambda *_: rows)
    assert [r.ticker for r in market.search("Infosys", "india")] == ["INFY.NS", "500209.BO"]
    assert [r.ticker for r in market.search("Infosys", "us")] == ["INFY"]
    assert symbol("^NSEBANK") == "^NSEBANK"
    assert not finnhub_symbol("INFY.NS") and not finnhub_symbol("^NSEBANK")


def test_exchange_day_uses_local_market_timezone():
    from datetime import datetime, timezone
    from app.tools.market_data import exchange_date

    instant = datetime(2026, 12, 21, 22, tzinfo=timezone.utc)
    assert exchange_date(instant, "Asia/Kolkata").isoformat() == "2026-12-22"
    assert exchange_date(instant, "America/New_York").isoformat() == "2026-12-21"
