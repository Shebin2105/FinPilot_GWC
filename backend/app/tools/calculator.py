"""Ratios are multiples. Growth, returns, margins and profitability use percent."""

from math import isfinite
from typing import Literal

Metric = Literal[
    "growth",
    "return",
    "cagr",
    "profit_margin",
    "roe",
    "roa",
    "debt_to_equity",
    "current_ratio",
    "pe",
    "ev_multiple",
    "interest_coverage",
    "payout_ratio",
    "fcf_margin",
    "net_debt_to_ebitda",
]


def validate(*values):
    if any(
        isinstance(x, bool) or not isinstance(x, (float, int)) or not isfinite(x)
        for x in values
    ):
        raise ValueError("Finite numbers required")


def ratio(numerator, denominator):
    validate(numerator, denominator)
    if denominator == 0:
        raise ValueError("Zero denominator")
    value = numerator / denominator
    validate(value)
    return value


def free_cash_flow(operating_cash_flow: float, capital_expenditures: float) -> float:
    """Free cash flow = operating cash flow - capital expenditures.

    Capital expenditures are the spending amount as a nonnegative number, not a
    negative cash-flow-statement line. Output is in the input monetary unit and
    may be negative.
    """
    validate(operating_cash_flow, capital_expenditures)
    if capital_expenditures < 0:
        raise ValueError("Capital expenditures must be a nonnegative spending amount")
    value = operating_cash_flow - capital_expenditures
    validate(value)
    return value


def net_debt(
    total_debt: float,
    cash_and_equivalents: float,
    short_term_investments: float = 0.0,
) -> float:
    """Net debt = total debt - cash and equivalents - short-term investments.

    All inputs are nonnegative amounts in one monetary unit. Output is in that
    unit; a negative result means net cash.
    """
    validate(total_debt, cash_and_equivalents, short_term_investments)
    if min(total_debt, cash_and_equivalents, short_term_investments) < 0:
        raise ValueError("Debt, cash and investments must be nonnegative")
    value = total_debt - cash_and_equivalents - short_term_investments
    validate(value)
    return value


def enterprise_value(
    market_cap: float,
    net_debt_value: float,
    minority_interest: float = 0.0,
    preferred_equity: float = 0.0,
) -> float:
    """Enterprise value = market cap + net debt + minority interest + preferred equity.

    Pass net debt computed with the debt definition you want (for example from
    net_debt()). Market cap, minority interest and preferred equity must be
    nonnegative; net debt may be negative. Output is in the input monetary unit.
    """
    validate(market_cap, net_debt_value, minority_interest, preferred_equity)
    if min(market_cap, minority_interest, preferred_equity) < 0:
        raise ValueError(
            "Market cap, minority interest and preferred equity must be nonnegative"
        )
    value = market_cap + net_debt_value + minority_interest + preferred_equity
    validate(value)
    return value


def interest_coverage(ebit: float, interest_expense: float) -> float:
    """Interest coverage = EBIT / interest expense, as a multiple.

    Interest expense is a positive amount; EBIT may be negative. Use the same
    period and monetary unit for both.
    """
    validate(ebit, interest_expense)
    if interest_expense <= 0:
        raise ValueError("Positive interest expense required")
    return ratio(ebit, interest_expense)


def payout_ratio(dividends: float, net_income: float) -> float:
    """Payout ratio = dividends / net income * 100, in percent.

    Dividends are the nonnegative total paid to common holders. Net income must
    be positive because a payout against a loss is not meaningful.
    """
    validate(dividends, net_income)
    if dividends < 0 or net_income <= 0:
        raise ValueError("Nonnegative dividends and positive net income required")
    return ratio(dividends, net_income) * 100


def calculate(
    metric: Metric, numerator: float, denominator: float, years: float | None = None
) -> float:
    """For growth, return or CAGR supply ending then starting value.
    For margin use profit/revenue, ROE or ROA use income/average equity or assets.
    Use debt/equity, current assets/liabilities, price/EPS or EV/operating metric.
    Added metrics: interest_coverage is EBIT/interest expense (multiple),
    payout_ratio is dividends/net income (percent), fcf_margin is free cash
    flow/revenue (percent), and net_debt_to_ebitda is net debt/EBITDA (multiple).
    """
    multiple = ratio(numerator, denominator)
    if metric in ("growth", "return", "cagr"):
        if denominator <= 0:
            raise ValueError("Positive starting value required")
        if metric == "cagr":
            validate(years)
            if years <= 0 or numerator < 0:
                raise ValueError(
                    "CAGR needs positive years and nonnegative ending value"
                )
            multiple = multiple ** (1 / years)
        value = (multiple - 1) * 100
    elif metric in ("profit_margin", "roe", "roa"):
        value = multiple * 100
    elif metric in ("debt_to_equity", "current_ratio", "pe", "ev_multiple"):
        value = multiple
    elif metric == "interest_coverage":
        value = interest_coverage(numerator, denominator)
    elif metric == "payout_ratio":
        value = payout_ratio(numerator, denominator)
    elif metric == "fcf_margin":
        if denominator <= 0:
            raise ValueError("Positive revenue required")
        value = multiple * 100
    elif metric == "net_debt_to_ebitda":
        if denominator <= 0:
            raise ValueError("Positive EBITDA required")
        value = multiple
    else:
        raise ValueError("Unsupported metric")
    validate(value)
    return value


def discounted_cash_flow(
    cash_flows: list[float], discount_rate: float, terminal_growth: float
) -> float:
    """Present value of annual end-year cash flows plus a growing perpetuity.
    Use consistent monetary units and decimal rates. Last cash flow is terminal base.
    """
    if not cash_flows:
        raise ValueError("Projected cash flows required")
    validate(*cash_flows, discount_rate, terminal_growth)
    if not -1 < terminal_growth < discount_rate or cash_flows[-1] <= 0:
        raise ValueError(
            "Require -1 < growth < discount rate and positive terminal cash flow"
        )
    terminal = (
        cash_flows[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    )
    value = sum(
        flow / (1 + discount_rate) ** year for year, flow in enumerate(cash_flows, 1)
    )
    value += terminal / (1 + discount_rate) ** len(cash_flows)
    validate(value)
    return value
