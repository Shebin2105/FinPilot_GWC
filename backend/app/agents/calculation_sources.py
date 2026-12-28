"""Trace calculator operands to observations the specialist received."""

from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agents.research_tools import observation_date
from app.models.evidence import FinancialPeriod
from app.models.schemas import comparable_periods
from app.tools.calculator import Metric

_REVENUE = {"Total Revenue", "revenue"}
_INCOME = {"Net Income", "net_income"}
_PRICE = {"price", "close", "min_close", "max_close"}
_EBITDA = {"EBITDA", "Normalized EBITDA"}
_CASH_FLOW = {"Free Cash Flow"}
_GROWTH_FIELDS = (_REVENUE | _INCOME | _PRICE | _EBITDA | _CASH_FLOW
                  | {"Diluted EPS", "Operating Income", "Operating Cash Flow", "volume"})

_METRIC_FIELDS = {
    "growth": (_GROWTH_FIELDS, _GROWTH_FIELDS),
    "return": (_PRICE, _PRICE),
    "cagr": (_GROWTH_FIELDS, _GROWTH_FIELDS),
    "profit_margin": (_INCOME, _REVENUE),
    "roe": (_INCOME, {"Stockholders Equity"}),
    "roa": (_INCOME, {"Total Assets"}),
    "debt_to_equity": ({"debt", "Total Debt"}, {"Stockholders Equity"}),
    "current_ratio": ({"Current Assets"}, {"Current Liabilities"}),
    "pe": (_PRICE, {"Diluted EPS", "Basic EPS"}),
    "ev_multiple": ({"enterprise_value"}, _EBITDA | {"EBIT", "Operating Income", *_REVENUE}),
    "interest_coverage": ({"EBIT", "Operating Income"}, {"Interest Expense"}),
    "payout_ratio": ({"Cash Dividends Paid", "Common Stock Dividend Paid"}, _INCOME),
    "fcf_margin": (_CASH_FLOW, _REVENUE),
    "net_debt_to_ebitda": ({"Net Debt"}, _EBITDA),
}
_SAME_FIELDS = (_REVENUE, _INCOME, _PRICE)
_PERIOD_METRICS = {"growth", "return", "cagr"}
_SAME_STATEMENT = {
    "profit_margin", "roe", "roa", "debt_to_equity", "current_ratio",
    "interest_coverage", "payout_ratio", "fcf_margin", "net_debt_to_ebitda",
}


def _dec(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    try:
        number = Decimal(str(value))
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


class Observation(NamedTuple):
    field: str
    value: Decimal
    day: date | None
    path: str


class ObservedOperand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(description="Evidence ID of an observed tool row.")
    field: str = Field(description="Exact observed field, or a dotted path such as last_bar.close.")


class GroundedMetricRequest(BaseModel):
    """Compute a metric from two observed fields. For growth, return and CAGR, put the newer observation first."""

    model_config = ConfigDict(extra="forbid")

    metric: Metric
    numerator: ObservedOperand
    denominator: ObservedOperand
    years: float | None = Field(default=None, description="Elapsed years between observations for CAGR.")


def _values(row: dict[str, Any], fields: set[str], day: date | None = None, prefix: str = ""):
    day = observation_date(row.get("date") or row.get("end") or row.get("as_of")) or day
    for key, value in row.items():
        path = f"{prefix}.{key}" if prefix else key
        if key in fields and (number := _dec(value)) is not None:
            yield Observation(key, number, day, path)
        if isinstance(value, dict):
            yield from _values(value, fields, day, path)
        elif key in {"bars", "recent_bars"} and isinstance(value, list):
            for index, bar in enumerate(value):
                if isinstance(bar, dict):
                    yield from _values(bar, fields, day, f"{path}.{index}")


def _compatible(metric: str, args: dict[str, Any], rows, left_pair, right_pair) -> bool:
    if metric in {"roa", "roe"}:
        # Aggregation uses the average of two balance dates.
        return False
    left_id, left = left_pair
    right_id, right = right_pair
    if metric in _SAME_STATEMENT and left_id != right_id:
        return False
    for key in ("currency", "frequency"):
        first, second = rows[left_id].get(key), rows[right_id].get(key)
        if first and second and first != second:
            return False
    if metric in {"pe", "ev_multiple"} and rows[right_id].get("frequency") == "quarterly":
        return False
    if metric not in _PERIOD_METRICS:
        return True
    same_measure = left.field == right.field or any(
        {left.field, right.field} <= group for group in _SAME_FIELDS
    )
    if not same_measure or left.day is None or right.day is None or left.day <= right.day:
        return False
    frequency = rows[left_id].get("frequency")
    if metric == "growth" and frequency in {"annual", "quarterly"} and not comparable_periods(
        FinancialPeriod(end=right.day, label=frequency), FinancialPeriod(end=left.day, label=frequency)
    ):
        return False
    if metric == "cagr":
        years = _dec(args.get("years"))
        elapsed = Decimal((left.day - right.day).days) / Decimal("365.2425")
        return years is not None and abs(years - elapsed) <= Decimal("0.03")
    return True


def metric_sources(args: dict[str, Any], rows: dict[str, dict[str, Any]]) -> list[str]:
    """Find compatible observed fields for both operands and return their evidence IDs."""
    metric = args.get("metric")
    if not isinstance(metric, str) or metric not in _METRIC_FIELDS:
        return []
    numerator, denominator = (_dec(args.get(key)) for key in ("numerator", "denominator"))
    if numerator is None or denominator is None:
        return []
    numerator_fields, denominator_fields = _METRIC_FIELDS[metric]
    left = [(eid, obs) for eid, row in rows.items()
            for obs in _values(row, numerator_fields) if obs.value == numerator]
    right = [(eid, obs) for eid, row in rows.items()
             for obs in _values(row, denominator_fields) if obs.value == denominator]
    for left_pair in left:
        for right_pair in right:
            if _compatible(metric, args, rows, left_pair, right_pair):
                return list(dict.fromkeys((left_pair[0], right_pair[0])))
    return []


def resolve_metric_inputs(args: dict[str, Any], rows: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Resolve model-supplied evidence references to the calculator's numeric contract."""
    if not any(isinstance(args.get(key), dict) for key in ("numerator", "denominator")):
        return args, metric_sources(args, rows)
    try:
        request = GroundedMetricRequest.model_validate(args)
    except ValidationError:
        return args, []
    operands = []
    for reference, fields in zip((request.numerator, request.denominator), _METRIC_FIELDS[request.metric]):
        row = rows.get(reference.evidence_id, {})
        matches = {
            (obs.field, obs.value, obs.day): obs for obs in _values(row, fields)
            if reference.field in {obs.path, obs.field}
        }
        if len(matches) != 1:
            return args, []
        operands.append((reference.evidence_id, next(iter(matches.values()))))
    left, right = operands
    if not _compatible(request.metric, args, rows, left, right):
        return args, []
    inputs = {
        "metric": request.metric, "numerator": float(left[1].value), "denominator": float(right[1].value),
    }
    if request.years is not None:
        inputs["years"] = request.years
    return inputs, list(dict.fromkeys((left[0], right[0])))
