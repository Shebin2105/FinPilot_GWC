"""Financial statements grouped by frequency and fiscal period end."""

from datetime import date
from typing import Literal

from app.models.evidence import FinancialObservation, FinancialPeriod
from app.tools.calculator import free_cash_flow, ratio
from app.tools.market_data import Result, fetch, number, symbol, yahoo, yf


# Yahoo sometimes returns API field names despite pretty=True. Match only equivalent labels.
_ALIASES = {
    "IssuanceOfDebt": "Issuance Of Debt", "RepaymentOfDebt": "Repayment Of Debt",
    "CommonStockEquity": "Common Stock Equity", "NetIncomeCommonStockholders": "Net Income Common Stockholders",
    "DilutedAverageShares": "Diluted Average Shares", "OrdinarySharesNumber": "Ordinary Shares Number",
    "NetIssuancePaymentsOfDebt": "Net Issuance Payments Of Debt",
    "CommonStockDividendPaid": "Common Stock Dividend Paid", "BasicAverageShares": "Basic Average Shares",
    "ResearchAndDevelopment": "Research And Development",
    "TotalRevenue": "Total Revenue", "NetIncome": "Net Income", "OperatingIncome": "Operating Income",
    "GrossProfit": "Gross Profit", "DilutedEPS": "Diluted EPS", "OperatingCashFlow": "Operating Cash Flow",
    "FreeCashFlow": "Free Cash Flow", "CapitalExpenditure": "Capital Expenditure",
    "TotalAssets": "Total Assets", "StockholdersEquity": "Stockholders Equity", "TotalDebt": "Total Debt",
    "CurrentDebt": "Current Debt", "LongTermDebt": "Long Term Debt", "InterestExpense": "Interest Expense",
    "CurrentAssets": "Current Assets", "CurrentLiabilities": "Current Liabilities",
    "CashAndCashEquivalents": "Cash And Cash Equivalents",
    "TotalLiabilitiesNetMinorityInterest": "Total Liabilities Net Minority Interest",
}


def optional_ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return ratio(numerator, denominator)


def financial_data(ticker: str, frequency: Literal["annual", "quarterly"]) -> Result:
    """Get statements, earnings and ratios for one reporting frequency."""
    return statement_snapshot(ticker, frequency, pretty=True)


def statement_snapshot(ticker: str, frequency: Literal["annual", "quarterly"], *, pretty: bool) -> Result:
    """Keep raw and display-label reads subject to the same currency and identity checks."""
    ticker = symbol(ticker)
    freq = {"annual": "yearly", "quarterly": "quarterly"}.get(frequency)
    if not freq:
        raise ValueError("Choose annual or quarterly")
    result = Result()
    asset = yf.Ticker(ticker)
    info = fetch(result, "Yahoo reporting currency", lambda: asset.info) or {}
    if isinstance(info, dict) and info.get("symbol") and str(info["symbol"]).upper() != ticker:
        result.missing("ticker", "Yahoo statement profile does not match the requested listing")
        return result
    currency = info.get("financialCurrency") if isinstance(info, dict) else None
    if not isinstance(currency, str) or len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        currency = None
    elif currency != currency.upper():
        # Never silently scale a minor unit such as GBp into GBP.
        currency = None
    if not currency:
        result.missing("financialCurrency")
    periods = {}
    for name, method in (
        ("income", asset.get_income_stmt),
        ("balance", asset.get_balance_sheet),
        ("cash_flow", asset.get_cash_flow),
    ):
        # The metric and evidence contracts use spaced statement labels.
        frame = fetch(result, name, lambda method=method: method(freq=freq, pretty=pretty))
        if frame is None or frame.empty:
            result.missing(name)
            continue
        for end, column in frame.items():
            if not hasattr(end, "date") or not isinstance(end.date(), date) or str(end) == "NaT":
                result.missing(name, "Excluded an invalid financial period")
                continue
            if end.date() > date.today():
                result.missing(name, "Excluded a future reporting period")
                continue
            values = {}
            conflicts = set()
            for raw, value in column.items():
                key = _ALIASES.get(raw, raw)
                value = number(value)
                if key in conflicts or value is None:
                    continue
                if key in values and value != values[key]:
                    conflicts.add(key)
                    values.pop(key)
                    result.missing(f"{end.date()} {key}", "Conflicting statement labels for the same field")
                    continue
                values[key] = value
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
            if short is not None and long is not None and min(short, long) >= 0:
                debt = short + long
        if debt is not None and debt < 0:
            result.missing(f"{end} debt", "Total debt cannot be negative")
            debt = None
        current_assets = balance.get("Current Assets")
        liabilities = balance.get("Current Liabilities")
        if current_assets is not None and current_assets < 0:
            current_assets = None
        metrics = {
            "revenue": revenue,
            "net_income": profit,
            "debt": debt,
            "net_margin": optional_ratio(profit, revenue),
            "debt_to_equity": optional_ratio(debt, balance.get("Stockholders Equity")),
            "current_ratio": optional_ratio(current_assets, liabilities),
        }
        for key, value in metrics.items():
            if value is None:
                result.missing(f"{end} {key}")
        period = FinancialPeriod(end=end, label=frequency)
        cash_flow = statements.get("cash_flow", {})
        cash = balance.get("Cash And Cash Equivalents")
        operating = cash_flow.get("Operating Cash Flow")
        capex = cash_flow.get("Capital Expenditure")
        fcf = cash_flow.get("Free Cash Flow")
        derive_fcf = fcf is None and operating is not None and capex is not None
        if derive_fcf:
            fcf = free_cash_flow(operating, abs(capex))
        quick_parts = {"cash and equivalents": cash,
                       "short-term investments": balance.get("Other Short Term Investments"),
                       "receivables": balance.get("Receivables")}
        quick_assets = (sum(quick_parts.values())
                        if all(v is not None and v >= 0 for v in quick_parts.values()) else None)
        ebit, interest = income.get("EBIT"), income.get("Interest Expense")
        ebitda = income.get("EBITDA")
        net_debt = debt - cash if debt is not None and cash is not None and min(debt, cash) >= 0 else None
        assets, equity = balance.get("Total Assets"), balance.get("Stockholders Equity")
        operands = {
            "Free cash flow margin": {"free cash flow": fcf, "revenue": revenue},
            "Cash conversion": {"operating cash flow": operating, "net income": profit},
            "Interest coverage": {"EBIT": ebit, "interest expense": interest},
            "Quick ratio": {"quick assets": quick_assets, "current liabilities": liabilities, **quick_parts},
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
        if derive_fcf:
            operands["Free cash flow"] = {"operating cash flow": operating, "capital expenditure": abs(capex)}
        current_debt = balance.get("Current Debt")
        if current_debt and current_debt > 0 and cash is not None and cash >= 0:
            operands["Cash / current debt"] = {"cash and equivalents": cash, "current debt": current_debt}
        borrowing = cash_flow.get("Net Issuance Payments Of Debt")
        issued = cash_flow.get("Issuance Of Debt")
        repaid = cash_flow.get("Repayment Of Debt")
        if borrowing is None and issued is not None and repaid is not None and issued >= 0 >= repaid:
            borrowing = issued + repaid
            operands["Net borrowing"] = {"debt issued": issued, "signed repayments": repaid}
        observations = [
            FinancialObservation(
                metric=metric, value=value, unit=unit, period=period,
                method={
                    **({"Net borrowing": "Debt issued plus signed repayments"} if "Net borrowing" in operands else {}),
                    **({"Free cash flow": "Operating cash flow minus absolute capital expenditure"} if derive_fcf else {}),
                    "Free cash flow margin": "Free cash flow ÷ revenue",
                    "Cash conversion": "Operating cash flow ÷ positive net income",
                    "Interest coverage": "EBIT ÷ positive interest expense",
                    "Quick ratio": "Quick assets (cash and equivalents + other short-term investments + receivables) ÷ current liabilities",
                    "Net margin": "Net income ÷ revenue", "Gross margin": "Gross profit ÷ revenue",
                    "Operating margin": "Operating income ÷ revenue", "Debt-to-equity": "Total debt ÷ stockholders’ equity",
                    "Current ratio": "Current assets ÷ current liabilities",
                    "Net debt": "Total debt minus cash and equivalents",
                    "Cash / current debt": "Cash and equivalents divided by current debt. Excludes undrawn facilities.",
                    "Net debt / EBITDA": "Net debt ÷ EBITDA",
                    **({"Total debt": "Current debt + long-term debt"} if derived_debt else {}),
                }.get(metric),
                operands={key: amount for key, amount in operands.get(metric, {}).items() if amount is not None},
            )
            for metric, value, unit in (
                ("Revenue", revenue, currency), ("Net income", profit, currency), ("Total debt", debt, currency),
                ("Operating cash flow", operating, currency),
                ("Current debt", current_debt, currency),
                ("Cash / current debt", optional_ratio(cash, current_debt) if "Cash / current debt" in operands else None, "x"),
                ("Inventory", balance.get("Inventory"), currency),
                ("Research and development", income.get("Research And Development"), currency),
                ("Net borrowing", borrowing, currency),
                ("Common dividends paid", cash_flow.get("Common Stock Dividend Paid"), currency),
                ("Ordinary shares", balance.get("Ordinary Shares Number"), "shares"),
                ("Diluted average shares", income.get("Diluted Average Shares"), "shares"),
                ("Common equity", balance.get("Common Stock Equity"), currency),
                ("Common earnings", income.get("Net Income Common Stockholders"), currency),
                ("Basic average shares", income.get("Basic Average Shares"), "shares"),
                ("Free cash flow", fcf, currency),
                ("Free cash flow margin", optional_ratio(fcf, revenue), "fraction"),
                ("Cash conversion", optional_ratio(operating, profit), "x"),
                ("Interest coverage", optional_ratio(ebit, interest), "x"),
                ("Quick ratio", optional_ratio(quick_assets, liabilities), "x"),
                ("EBIT", ebit, currency),
                ("Interest expense", interest, currency),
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
                "listing": ticker,
                "reference": f"{frequency} statements to {end}. Publication date unavailable",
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
