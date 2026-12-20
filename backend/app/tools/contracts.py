"""LangChain entry points with JSON-safe results and source references."""

from functools import wraps
from typing import Literal

from langchain_core.tools import StructuredTool

from app.models.evidence import Source
from app.models.schemas import ResearchError
from app.tools.calculator import Metric, calculate, discounted_cash_flow
from app.tools.financial_data import financial_data
from app.tools.market_data import (
    Result,
    historical_prices,
    market_data,
    now,
    resolve_company,
)
from app.tools.news_search import news_search
from app.tools.technical_indicators import technical_indicators


def calculation(name, value, unit, inputs):
    result = Result()
    source = Source(name="FinPilot calculator", reference=name, retrieved_at=now())
    result.record(
        {"metric": name, "value": value, "unit": unit, "inputs": inputs},
        source,
        name,
        value=value,
        unit=unit,
        assumptions=[f"{key}={item}" for key, item in inputs.items()],
    )
    return result


def financial_metric(
    metric: Metric, numerator: float, denominator: float, years: float | None = None
) -> Result:
    """Compute growth, return or CAGR (end/start, years for CAGR), profit margin
    (profit/revenue), ROE or ROA (income/average equity or assets), debt/equity,
    current assets/liabilities, price/EPS or enterprise value/operating metric.
    For interest coverage use EBIT/interest expense, for payout use dividends/net
    income, for FCF margin use free cash flow/revenue, and for net leverage use
    net debt/EBITDA.
    """
    value = calculate(metric, numerator, denominator, years)
    unit = (
        "x"
        if metric in (
            "debt_to_equity",
            "current_ratio",
            "pe",
            "ev_multiple",
            "interest_coverage",
            "net_debt_to_ebitda",
        )
        else "%"
    )
    return calculation(
        metric,
        value,
        unit,
        {"numerator": numerator, "denominator": denominator, "years": years},
    )


def dcf(
    cash_flows: list[float], discount_rate: float, terminal_growth: float, unit: str,
    cash_flow_basis: Literal["fcff", "fcfe", "unspecified"] = "unspecified",
) -> Result:
    """Use fcff with WACC for enterprise value, or fcfe with cost of equity for
    total equity value. Pass a currency for total amounts and rates as decimals.
    """
    if cash_flow_basis not in {"fcff", "fcfe", "unspecified"} or len(unit) != 3 or not unit.isascii() or not unit.isupper() or not unit.isalpha():
        raise ValueError("DCF requires a supported cash-flow basis and an unscaled three-letter currency")
    value = discounted_cash_flow(cash_flows, discount_rate, terminal_growth)
    return calculation(
        "DCF",
        value,
        unit,
        {
            "cash_flows": cash_flows,
            "discount_rate": discount_rate,
            "terminal_growth": terminal_growth,
            "cash_flow_basis": cash_flow_basis,
        },
    )


def as_tool(function):
    def invalid(_):
        error = ResearchError(
            stage=function.__name__,
            code="invalid_input",
            message="Check tool arguments, ranges and assumptions",
            occurred_at=now(),
        )
        return Result(errors=[error]).model_dump(mode="json")

    @wraps(function)
    def invoke(**kwargs):
        try:
            return function(**kwargs).model_dump(mode="json")
        except (ValueError, ArithmeticError) as exc:
            return invalid(exc)

    return StructuredTool.from_function(invoke, handle_validation_error=invalid)


TOOLS = [
    as_tool(fn)
    for fn in (
        market_data,
        historical_prices,
        financial_data,
        technical_indicators,
        news_search,
        financial_metric,
        dcf,
    )
]

RESOLVE_COMPANY_TOOL = as_tool(resolve_company)
BRIEFING_TOOLS = [RESOLVE_COMPANY_TOOL, next(t for t in TOOLS if t.name == "market_data")]
