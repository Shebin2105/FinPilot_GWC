from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from yfinance import Ticker

from app.tools.financial_data import financial_data


@pytest.mark.parametrize(
    "frequency,expected", [("annual", "yearly"), ("quarterly", "quarterly")]
)
def test_periods(frequency, expected):
    with patch("app.tools.financial_data.yf.Ticker") as ticker:
        asset = ticker.return_value
        asset.info = {"financialCurrency": "EUR"}
        asset.get_income_stmt.return_value = pd.DataFrame(
            {pd.Timestamp("2025-12-31"): {"Total Revenue": 100, "Net Income": 25, "EBITDA": 10}}
        )
        asset.get_balance_sheet.return_value = pd.DataFrame(
            {
                pd.Timestamp("2025-12-31"): {
                    "Current Debt": 4,
                    "Long Term Debt": 8,
                    "Stockholders Equity": 6,
                    "Current Liabilities": 0,
                    "Cash And Cash Equivalents": 4,
                }
            }
        )
        asset.get_cash_flow.return_value = pd.DataFrame()
        result = financial_data("XYZ", frequency)
        for method in (
            asset.get_income_stmt,
            asset.get_balance_sheet,
            asset.get_cash_flow,
        ):
            method.assert_called_once_with(freq=expected, pretty=True)
        metrics = result.data[0]["metrics"]
        assert metrics["net_margin"] == 0.25 and metrics["debt_to_equity"] == 2
        assert metrics["current_ratio"] is None
        assert result.evidence[0].period.label == frequency
        observations = {item.metric: item for item in result.evidence[0].observations}
        assert observations["Net debt"].value == 8
        assert observations["Net debt"].operands == {"total debt": 12, "cash and equivalents": 4}
        assert observations["Net debt / EBITDA"].value == Decimal("0.8")
        assert result.unavailable_data


def test_actual_provider_methods_format_raw_statement_fields():
    end = pd.Timestamp("2025-09-30")
    series = SimpleNamespace(
        get_income_time_series=lambda freq: pd.DataFrame(
            {end: {"TotalRevenue": 100, "NetIncome": 25, "DilutedEPS": 2.5}}
        ),
        get_balance_sheet_time_series=lambda freq: pd.DataFrame(
            {end: {"TotalDebt": 18, "StockholdersEquity": 9}}
        ),
        get_cash_flow_time_series=lambda freq: pd.DataFrame(
            {end: {"FreeCashFlow": 30}}
        ),
    )
    asset = SimpleNamespace(info={"financialCurrency": "USD"}, _fundamentals=SimpleNamespace(financials=series))
    for name in ("get_income_stmt", "get_balance_sheet", "get_cash_flow"):
        setattr(asset, name, getattr(Ticker, name).__get__(asset))

    with patch("app.tools.financial_data.yf.Ticker", return_value=asset):
        result = financial_data("AAPL", "annual")

    row, = result.data
    assert row["metrics"]["revenue"] == 100
    assert row["metrics"]["net_income"] == 25
    assert row["metrics"]["debt_to_equity"] == 2
    assert row["statements"]["income"]["Diluted EPS"] == 2.5
    assert row["statements"]["cash_flow"]["Free Cash Flow"] == 30
    assert row["evidence_id"] == result.evidence[0].evidence_id
