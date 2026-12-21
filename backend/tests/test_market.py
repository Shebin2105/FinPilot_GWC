from datetime import date, datetime, timezone
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import SecretStr

from app.tools import market_data as m


def test_bad_symbol():
    with pytest.raises(ValueError):
        m.market_data("../bad")


def test_partial_quote_preserves_conflict(monkeypatch):
    monkeypatch.setattr(m.get_settings(), "finnhub_api_key", SecretStr("mock"))
    with (
        patch.object(m.yf, "Ticker") as asset,
        patch.object(
            m,
            "finnhub",
            side_effect=[{"marketCapitalization": 2}, {"c": 12, "t": 1700000000}],
        ),
    ):
        asset.return_value.info = {
            "regularMarketPrice": 10,
            "exchangeDataDelayedBy": 15,
            "regularMarketTime": 1700000000,
        }
        result = m.market_data("abc")
        assert result.data[0]["timing"] == "delayed"
        assert result.data[1]["market_cap"] == 2000000
        assert result.data[2]["price"] == 12 and result.data[0]["price"] == 10
        assert result.unavailable_data


def test_history():
    with patch.object(m.yf, "Ticker") as asset:
        asset.return_value.history_metadata = {"currency": "USD"}
        asset.return_value.history.return_value = pd.DataFrame(
            {"Close": [10]}, index=pd.to_datetime(["2025-01-01"])
        )
        result = m.historical_prices("abc", date(2025, 1, 1), date(2025, 1, 3))
        assert result.data[0]["bars"][0]["close"] == 10
        assert result.unavailable_data


def test_history_excludes_weekends_and_unfinished_current_session(monkeypatch):
    instant = datetime(2025, 1, 6, 17, tzinfo=timezone.utc)
    monkeypatch.setattr(m, "now", lambda: instant)
    with patch.object(m.yf, "Ticker") as asset:
        asset.return_value.history_metadata = {
            "currency": "USD", "exchangeName": "NMS",
            "currentTradingPeriod": {"regular": {
                "start": instant.replace(hour=14).timestamp(), "end": instant.replace(hour=21).timestamp(),
            }},
        }
        asset.return_value.history.return_value = pd.DataFrame(
            {"Close": [10, 11, 12]}, index=pd.to_datetime(["2025-01-03", "2025-01-05", "2025-01-06"])
        )
        result = m.historical_prices("ABC", date(2025, 1, 3), date(2025, 1, 7))
        assert [bar["date"] for bar in result.data[0]["bars"]] == [date(2025, 1, 3)]
        assert all("unconfirmed current" not in item.reason for item in result.unavailable_data)


def test_rate_limit_and_candles(monkeypatch):
    from yfinance.exceptions import YFRateLimitError

    monkeypatch.setattr(m.get_settings(), "finnhub_api_key", SecretStr("mock"))
    candles = {
        "s": "ok",
        "t": [1735689600],
        "c": [3],
        "h": [4],
        "l": [1],
        "o": [2],
        "v": [5],
    }
    with (
        patch.object(m.yf, "Ticker") as asset,
        patch.object(m, "finnhub", return_value=candles),
    ):
        asset.return_value.history.side_effect = YFRateLimitError()
        result = m.historical_prices("ABC", date(2025, 1, 1), date(2025, 1, 3))
        assert result.errors[0].code == "rate_limit"
        assert result.data[0]["bars"][0]["close"] == 3
        assert result.evidence[0].source.name == "Finnhub"
        assert asset.return_value.history.call_count == 1


def test_bounded_failure(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(m.get_settings(), "data_retries", 1)
    operation = Mock(side_effect=RuntimeError("private provider message"))
    result = m.Result()
    assert m.fetch(result, "fixture", operation) is None
    assert operation.call_count == 2
    assert "private" not in result.model_dump_json()


def test_indicator_tool_with_dates():
    from app.tools.contracts import TOOLS

    tool = next(t for t in TOOLS if t.name == "technical_indicators")
    with patch.object(m.yf, "Ticker") as asset:
        asset.return_value.history_metadata = {"currency": "USD"}
        asset.return_value.history.return_value = pd.DataFrame(
            {
                "Open": 10,
                "High": 13,
                "Low": 8,
                "Close": 11,
                "Volume": [10] * 20 + [15] * 20,
            },
            index=pd.date_range("2025-01-01", periods=40),
        )
        output = tool.invoke(
            {"ticker": "ABC", "start": "2025-01-01", "end": "2025-03-01"}
        )
        metrics = output["data"][0]["metrics"]
        assert metrics["volume_change"] == 0.5
        assert metrics["support"] == 8 and metrics["resistance"] == 13
        assert output["evidence"][0]["period"]["end"] == "2025-02-09"


@pytest.mark.parametrize(
    "state,age,expected",
    [
        ("REGULAR", 5, "live"),
        ("REGULAR", 3600, "unknown"),
        ("CLOSED", 3600, "historical"),
    ],
)
def test_quote_age(monkeypatch, state, age, expected):
    monkeypatch.setattr(m.get_settings(), "finnhub_api_key", SecretStr(""))
    with patch.object(m.yf, "Ticker") as asset:
        asset.return_value.info = {
            "regularMarketPrice": 20,
            "regularMarketTime": m.now().timestamp() - age,
            "exchangeDataDelayedBy": 0,
            "marketState": state,
        }
        assert m.market_data("ABC").data[0]["timing"] == expected
