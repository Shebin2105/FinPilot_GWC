"""Deterministic session and quote checks. All prices are synthetic."""
from datetime import date, datetime, timedelta, timezone
from types import MappingProxyType
from unittest.mock import Mock

import pandas as pd
import pytest
from pydantic import SecretStr

from app.tools import market_data as market
from app.tools.sessions import quote_status, session_for


def utc(value):
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


@pytest.fixture
def yahoo(monkeypatch):
    monkeypatch.setattr(market.get_settings(), "finnhub_api_key", SecretStr(""))
    asset = Mock()
    monkeypatch.setattr(market.yf, "Ticker", lambda _: asset)
    return asset


@pytest.mark.parametrize("exchange,day,status", [
    ("NMS", "2025-01-09", "closed"),
    ("NYSE", "2026-07-03", "closed"),
    ("NSE", "2026-01-15", "closed"),
    ("NSI", "2026-01-26", "closed"),
    ("NSI", "2026-02-01", "open"),
    ("NSE", "2026-11-08", "open"),
    ("NYSE", "2026-11-08", "closed"),
    ("NYSE", "2030-11-01", "unconfirmed"),
    ("Unknown", "2026-11-02", "unconfirmed"),
])
def test_schedule_coverage(exchange, day, status):
    assert session_for(exchange, date.fromisoformat(day)).status == status


def test_local_hours_dst_and_holiday_closure():
    get_close = lambda day: session_for("NasdaqGS", date.fromisoformat(day)).closes
    assert get_close("2026-07-01").astimezone(timezone.utc).hour == 20
    assert get_close("2026-12-01").astimezone(timezone.utc).hour == 21
    assert get_close("2026-11-27").astimezone(timezone.utc).hour == 18
    assert session_for("NSI", date(2025, 10, 21)).closes == utc("2025-10-21T09:15:00")
    stamp = utc("2026-12-24T18:00:00")
    assert quote_status("NMS", None, stamp, utc("2026-12-28T10:00:00")) == "close"
    assert quote_status("NMS", None, stamp, utc("2026-12-28T22:00:00")) == "stale"
    assert quote_status("NMS", "Invalid/Place", stamp, stamp) == "unconfirmed"
    assert quote_status("NMS", None, stamp, stamp - timedelta(minutes=1)) == "future"


def test_stale_price_does_not_reach_multiples_and_fallback_is_dated(yahoo, monkeypatch):
    current = utc("2026-12-22T22:00:00")
    monkeypatch.setattr(market, "now", lambda: current)
    yahoo.info = dict(longName="Example", regularMarketPrice=50, marketCap=1000, exchange="NMS",
                      currency="USD", marketState="CLOSED", exchangeDataDelayedBy=0, trailingPE=10,
                      regularMarketTime=utc("2026-09-21T20:00:00").timestamp())
    monkeypatch.setattr(market.get_settings(), "finnhub_api_key", SecretStr("mock"))
    responses = Mock(side_effect=[{"ticker": "EXM"}, {"t": (current - timedelta(hours=1)).timestamp(), "c": 70}])
    monkeypatch.setattr(market, "finnhub", responses)
    result = market.market_data("EXM")
    assert result.data[0]["session_status"] == "stale" and result.data[0]["price"] is None
    assert result.data[0]["market_cap"] is None and not result.evidence[0].observations
    assert result.evidence[-1].observations[0].value == 70
    assert result.evidence[-1].observations[0].price_basis == "snapshot"
    assert responses.call_count == 2


def test_intraday_is_not_a_close_despite_state_or_delay(yahoo, monkeypatch):
    current = utc("2026-12-22T22:00:00")
    monkeypatch.setattr(market, "now", lambda: current)
    yahoo.info = dict(regularMarketPrice=50, exchange="NMS", currency="USD",
                      regularMarketTime=utc("2026-12-22T20:00:00").timestamp(),
                      marketState="CLOSED", exchangeDataDelayedBy=0)
    assert market.market_data("EXM").evidence[0].observations[0].price_basis == "snapshot"
    yahoo.info["regularMarketTime"] = utc("2026-12-22T21:00:00").timestamp()
    assert market.market_data("EXM").evidence[0].observations[0].price_basis == "session_close"
    yahoo.info["exchangeDataDelayedBy"] = 15
    assert market.market_data("EXM").evidence[0].observations[0].price_basis == "snapshot"


def test_history_early_close_excludes_holiday_and_unfinished_bar(yahoo, monkeypatch):
    current = utc("2026-11-27T17:59:00")
    yahoo.history_metadata = {"exchangeName": "NMS", "currency": "USD", "currentTradingPeriod": {
        "regular": {"start": current.replace(hour=14, minute=30).timestamp(),
                    "end": current.replace(hour=18, minute=0).timestamp()}}}
    yahoo.history.return_value = pd.DataFrame(
        {"Close": [1, 2, 3]}, index=pd.date_range("2026-11-25", periods=3))
    monkeypatch.setattr(market, "now", lambda: current)
    window = ("EXM", date(2026, 11, 25), date(2026, 11, 28))
    assert [b.close for b in market.historical_prices(*window).evidence[0].price_bars] == [1]
    current += timedelta(minutes=2)
    assert [b.close for b in market.historical_prices(*window).evidence[0].price_bars] == [1, 3]


def test_indian_session_converts_index_to_local_dates(yahoo, monkeypatch):
    monkeypatch.setattr(market, "now", lambda: utc("2026-02-03T21:00:00"))
    yahoo.history_metadata = {"exchangeName": "NSI", "currency": "INR"}
    yahoo.history.return_value = pd.DataFrame(
        {"Close": [10, 11]}, index=pd.date_range("2026-01-31T18:30:00Z", periods=2))
    result = market.historical_prices("EXM.NS", date(2026, 2, 1), date(2026, 2, 3))
    assert [b.date.day for b in result.evidence[0].price_bars] == [1, 2]
    yahoo.history_metadata["exchangeTimezoneName"] = "Unknown/Location"
    assert not market.historical_prices("EXM.NS", date(2026, 2, 1), date(2026, 2, 3)).data


def test_unconfirmed_session_never_tagged_as_confirmed_close(yahoo):
    yahoo.history_metadata = {"currency": "USD"}
    yahoo.history.return_value = pd.DataFrame({"Close": [1]}, index=pd.to_datetime(["2025-01-01"]))
    result = market.historical_prices("EXM", date(2025, 1, 1), date(2025, 1, 2))
    assert result.data[0]["session_status"] == "unconfirmed"
    assert result.evidence[0].observations[0].price_basis is None
    assert any(gap.item == "Trading dates" for gap in result.unavailable_data)


def test_lazy_metadata_reaches_chart_and_watchlist(yahoo, monkeypatch):
    from app.api.v1 import market as api

    current = utc("2026-12-23T16:00:00")
    monkeypatch.setattr(market, "now", lambda: current)
    monkeypatch.setattr(api, "now", lambda: current)
    yahoo.info = dict(symbol="EXM", currency="USD", regularMarketPrice=105, exchange="NMS",
                      regularMarketTime=current.timestamp(), marketState="REGULAR")
    yahoo.history_metadata = MappingProxyType(dict(
        symbol="EXM", currency="USD", exchangeName="NMS", exchangeTimezoneName="America/New_York"))
    yahoo.history.return_value = pd.DataFrame({"Close": [95, 100, 103]},
                                              index=pd.date_range("2026-12-21", periods=3))
    api._history.cache_clear()
    api._quote.cache_clear()
    try:
        chart = api.history("EXM")
        assert [point.close for point in chart.points] == [95, 100]
        quote = api.overview("EXM")[0]
        assert quote.sparkline == [95, 100]
        assert quote.change_percent == pytest.approx(5)
        yahoo.history.assert_called_once()
    finally:
        api._history.cache_clear()
        api._quote.cache_clear()


def test_history_mapping_still_rejects_wrong_symbol(yahoo):
    yahoo.history_metadata = MappingProxyType(dict(symbol="OTHER", currency="USD"))
    yahoo.history.return_value = pd.DataFrame({"Close": [100]}, index=pd.to_datetime(["2025-12-01"]))
    result = market.historical_prices("EXM", date(2025, 12, 1), date(2025, 12, 2))
    assert not result.data and result.unavailable_data[0].item == "Listing"


def test_yahoo_formatted_session_boundaries(yahoo, monkeypatch):
    monkeypatch.setattr(market, "now", lambda: utc("2026-12-23T11:00:00"))
    regular = {"start": pd.Timestamp("2026-12-23 09:15", tz="Asia/Kolkata"),
               "end": pd.Timestamp("2026-12-23 15:35", tz="Asia/Kolkata")}
    yahoo.history_metadata = MappingProxyType(dict(symbol="^NSEI", currency="INR", exchangeName="NSI",
                                                  currentTradingPeriod={"regular": regular}))
    yahoo.history.return_value = pd.DataFrame({"Close": [100]}, index=pd.to_datetime(["2026-12-23"]))
    result = market.historical_prices("^NSEI", date(2026, 12, 23), date(2026, 12, 24))
    assert result.evidence[0].price_bars[0].close == 100
    assert market.timestamp(pd.Timestamp("2026-12-23 15:30")) is None


@pytest.mark.parametrize("baseline,expected", [(100, 5), (None, None), (0, None)])
def test_missing_intervening_session_uses_only_quote_previous_close(yahoo, monkeypatch, baseline, expected):
    from app.api.v1 import market as api

    current = utc("2026-12-23T16:00:00")
    monkeypatch.setattr(market, "now", lambda: current)
    monkeypatch.setattr(api, "now", lambda: current)
    yahoo.info = dict(symbol="EXM", currency="USD", regularMarketPrice=105, exchange="NMS",
                      regularMarketTime=current.timestamp(), regularMarketPreviousClose=baseline)
    yahoo.history_metadata = MappingProxyType(dict(symbol="EXM", currency="USD", exchangeName="NMS"))
    yahoo.history.return_value = pd.DataFrame({"Close": [80]}, index=pd.to_datetime(["2026-12-21"]))
    api._history.cache_clear()
    api._quote.cache_clear()
    try:
        quote = api.overview("EXM")[0]
        assert quote.sparkline == [80]
        assert quote.change_percent == pytest.approx(expected) if expected is not None else quote.change_percent is None
        assert "previous_close" not in market.market_data("EXM").model_dump(mode="json")
    finally:
        api._history.cache_clear()
        api._quote.cache_clear()
