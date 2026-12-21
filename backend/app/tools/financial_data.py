"""Financial statements grouped by frequency and fiscal period end."""

from datetime import date
from typing import Literal

from app.models.evidence import FinancialObservation, FinancialPeriod
from app.tools.calculator import ratio
from app.tools.market_data import Result, fetch, number, symbol, yahoo, yf


def optional_ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return ratio(numerator, denominator)


def financial_data(ticker: str, frequency: Literal["annual", "quarterly"]) -> Result:
    """Get statements, earnings and ratios for one reporting frequency."""
    ticker = symbol(ticker)
    freq = {"annual": "yearly", "quarterly": "quarterly"}.get(frequency)
    if not freq:
        raise ValueError("Choose annual or quarterly")
    result = Result()
    asset = yf.Ticker(ticker)
    info = fetch(result, "Yahoo reporting currency", lambda: asset.info) or {}
    currency = info.get("financialCurrency") if isinstance(info, dict) else None
    if not currency:
        result.missing("financialCurrency")
    periods = {}
    for name, method in (
        ("income", asset.get_income_stmt),
        ("balance", asset.get_balance_sheet),
        ("cash_flow", asset.get_cash_flow),
    ):
        # The metric and evidence contracts use spaced statement labels.
        frame = fetch(result, name, lambda method=method: method(freq=freq, pretty=True))
        if frame is None or frame.empty:
            result.missing(name)
            continue
        for end, column in frame.items():
            if end.date() > date.today():
                result.missing(name, "Excluded a future reporting period")
                continue
            values = {key: number(value) for key, value in column.items()}
            periods.setdefault(end.date(), {})[name] = values
    for end, statements in sorted(periods.items(), reverse=True):
        income = statements.get("income", {})
        balance = statements.get("balance", {})
        for missing in {"income", "balance", "cash_flow"} - statements.keys():
            result.missing(f"{end} {missing}")
        revenue = income.get("Total Revenue")
        profit = income.get("Net Income")
        debt = balance.get("Total Debt")
        derived_debt = debt is None
        if debt is None:
            short, long = balance.get("Current Debt"), balance.get("Long Term Debt")
            if short is not None and long is not None:
                debt = short + long
        metrics = {
            "revenue": revenue,
            "net_income": profit,
            "debt": debt,
            "net_margin": optional_ratio(profit, revenue),
            "debt_to_equity": optional_ratio(debt, balance.get("Stockholders Equity")),
            "current_ratio": optional_ratio(
                balance.get("Current Assets"), balance.get("Current Liabilities")
            ),
        }
        for key, value in metrics.items():
            if value is None:
                result.missing(f"{end} {key}")
        period = FinancialPeriod(end=end, label=frequency)
        cash_flow = statements.get("cash_flow", {})
        cash = balance.get("Cash And Cash Equivalents")
        ebitda = income.get("EBITDA")
        net_debt = debt - cash if debt is not None and cash is not None and min(debt, cash) >= 0 else None
        assets, equity = balance.get("Total Assets"), balance.get("Stockholders Equity")
        operands = {
            "Net margin": {"net income": profit, "revenue": revenue},
            "Gross margin": {"gross profit": income.get("Gross Profit"), "revenue": revenue},
            "Operating margin": {"operating income": income.get("Operating Income"), "revenue": revenue},
            "Debt-to-equity": {"debt": debt, "stockholders’ equity": balance.get("Stockholders Equity")},
            "Current ratio": {"current assets": balance.get("Current Assets"), "current liabilities": balance.get("Current Liabilities")},
            "Net debt": {"total debt": debt, "cash and equivalents": cash},
            "Net debt / EBITDA": {"net debt": net_debt, "EBITDA": ebitda},
        }
        if derived_debt:
            operands["Total debt"] = {"current debt": balance.get("Current Debt"), "long-term debt": balance.get("Long Term Debt")}
        observations = [
            FinancialObservation(
                metric=metric, value=value, unit=unit, period=period,
                method={
                    "Net margin": "Net income ÷ revenue", "Gross margin": "Gross profit ÷ revenue",
                    "Operating margin": "Operating income ÷ revenue", "Debt-to-equity": "Total debt ÷ stockholders’ equity",
                    "Current ratio": "Current assets ÷ current liabilities",
                    "Net debt": "Total debt minus cash and equivalents",
                    "Net debt / EBITDA": "Net debt ÷ EBITDA",
                    **({"Total debt": "Current debt + long-term debt"} if derived_debt else {}),
                }.get(metric),
                operands={key: amount for key, amount in operands.get(metric, {}).items() if amount is not None},
            )
            for metric, value, unit in (
                ("Revenue", revenue, currency), ("Net income", profit, currency), ("Total debt", debt, currency),
                ("Operating cash flow", cash_flow.get("Operating Cash Flow"), currency),
                ("Free cash flow", cash_flow.get("Free Cash Flow"), currency),
                ("Operating income", income.get("Operating Income"), currency),
                ("Gross profit", income.get("Gross Profit"), currency),
                ("EBITDA", ebitda, currency),
                ("Cash and equivalents", cash, currency),
                ("Total assets", assets, currency), ("Stockholders equity", equity, currency),
                ("Total liabilities", balance.get("Total Liabilities Net Minority Interest"), currency),
                ("Capital expenditure", cash_flow.get("Capital Expenditure"), currency),
                ("Net debt", net_debt, currency),
                ("Net debt / EBITDA", optional_ratio(net_debt, ebitda) if ebitda is not None and ebitda > 0 else None, "x"),
                ("Diluted EPS", income.get("Diluted EPS"), f"{currency}/share" if currency else None),
                ("Net margin", metrics["net_margin"], "fraction"),
                ("Gross margin", optional_ratio(income.get("Gross Profit"), revenue), "fraction"),
                ("Operating margin", optional_ratio(income.get("Operating Income"), revenue), "fraction"),
                ("Debt-to-equity", metrics["debt_to_equity"], "x"),
                ("Current ratio", metrics["current_ratio"], "x"),
            )
            if value is not None and unit
        ]
        result.record(
            {
                "ticker": ticker,
                "frequency": frequency,
                "end": end,
                "currency": currency,
                "statements": statements,
                "metrics": metrics,
                "units": {
                    "monetary": currency,
                    "ratios": "fraction",
                    "EPS": "currency/share",
                    "share_counts": "shares",
                },
            },
            yahoo(ticker, "financials/").model_copy(update={
                "reference": f"{frequency} statements to {end}",
                "related_urls": {
                    "Balance sheet": yahoo(ticker, "balance-sheet/").url,
                    "Cash flow": yahoo(ticker, "cash-flow/").url,
                },
            }),
            f"{ticker} {frequency} financial statements",
            period,
            observations=observations,
        )
    return result
