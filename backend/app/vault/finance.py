"""Closed, replayable document calculations. Values are in base currency or percent units."""

import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal

from app.tools.calculator import free_cash_flow, net_debt, ratio
from app.vault.chunks import Fact
from app.vault.retrieval import EvidenceHit, SearchResult
from pydantic import BaseModel, ConfigDict

PRECISION = 42
SCALES = {
    1: "",
    1000: "thousand",
    100000: "lakh",
    1000000: "million",
    10000000: "crore",
    1000000000: "billion",
}
Operation = Literal[
    "observed",
    "change",
    "growth",
    "cagr",
    "margin",
    "margin_change",
    "fcf",
    "cash_conversion",
    "net_debt",
    "current_ratio",
    "fcf_change",
    "capex_change",
    "revenue_effect",
    "margin_effect",
]


class BoundCell(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    ref: str
    cell: Fact

    @property
    def amount(self):
        return Decimal(self.cell.amount)


class Calculation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    operation: Operation
    metric: str
    inputs: tuple[BoundCell, ...]
    value: Decimal
    unit: str
    display: str
    formula: str
    precision: int = PRECISION

    @property
    def refs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(x.ref for x in self.inputs))

    @property
    def periods(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(x.cell.period for x in self.inputs))

    def replay(self, sources: dict[str, EvidenceHit]) -> bool:
        if any(c.ref not in sources or c.cell not in sources[c.ref].facts for c in self.inputs):
            return False
        try:
            return self == calculate(self.id, self.operation, self.inputs)
        except (ArithmeticError, ValueError):
            return False


def period_key(period: str) -> tuple[str, int] | None:
    """Keep annual, quarterly, interim and dated observations separate."""
    match = re.fullmatch(r"(Q[1-4]|H[12]|9M)?(FY)?(20\d{2}|\d\d)(?:[-/](\d\d))?", period)
    if match:
        part, fiscal, year, end = match.groups()
        if len(year) == 2 and not fiscal:
            return None
        year = int(year) + (2000 if len(year) == 2 else 0)
        if end and (not fiscal or (year + 1) % 100 != int(end)):
            return None
        return (part or "") + (fiscal or "calendar") + ("-range" if end else ""), year
    try:
        d = date.fromisoformat(period)
        return d.strftime("date-%m-%d"), d.year
    except ValueError:
        return None


def display_value(value: Decimal, unit: str, source: Fact) -> str:
    suffix = {"percent": "%", "pp": " percentage points", "multiple": "×"}.get(unit)
    if suffix is None:
        value = value / source.scale
        suffix = " " + " ".join(x for x in (source.currency, SCALES[source.scale]) if x)
        if unit == "per_share":
            suffix += "/share"
    if 0 < abs(value) < Decimal(".005"):
        return f"{value:.3E}{suffix}"
    return f"{value:,.2f}{suffix}"


PAIR_OPERANDS = {
    "margin": ("net_income", "revenue"),
    "fcf": ("operating_cash_flow", "capital_expenditure"),
    "cash_conversion": ("operating_cash_flow", "net_income"),
    "current_ratio": ("current_assets", "current_liabilities"),
    "net_debt": ("debt", "cash"),
}
BRIDGES = {
    "margin_change": ("revenue", "net_income"),
    "revenue_effect": ("revenue", "net_income"),
    "margin_effect": ("revenue", "net_income"),
    "fcf_change": ("operating_cash_flow", "capital_expenditure"),
}


def _check_shape(op: Operation, cells: tuple[BoundCell, ...]) -> int:
    facts = [c.cell for c in cells]
    if not facts or any(not c.amount.is_finite() or c.cell.scale not in SCALES for c in cells):
        raise ValueError("invalid_operand")
    if op == "observed":
        if len(facts) != 1:
            raise ValueError("cell_count")
        return 0
    first = facts[0]
    if (
        not first.scope
        or first.forecast
        or len(
            {
                ((f.issuer or "").casefold(), f.scope, f.basis, f.currency, f.unit, f.forecast)
                for f in facts
            }
        )
        != 1
    ):
        raise ValueError("incompatible_basis")
    if first.unit != "percent" and not first.currency:
        raise ValueError("currency_unknown")
    if op in PAIR_OPERANDS or op in BRIDGES:
        expected = PAIR_OPERANDS[op] if op in PAIR_OPERANDS else BRIDGES[op] * 2
        if tuple(f.metric for f in facts) != expected or first.unit != "money":
            raise ValueError("wrong_metric")
        if first.period != facts[1].period or facts[-2].period != facts[-1].period:
            raise ValueError("different_dates")
        if op in PAIR_OPERANDS:
            return 0
    elif len(facts) != 2 or first.metric != facts[1].metric:
        raise ValueError("wrong_metric")
    for a, b in zip(facts[: len(facts) // 2], facts[len(facts) // 2 :], strict=True):
        if a.label.casefold() != b.label.casefold():
            raise ValueError("different_definition")
    left, right = period_key(first.period), period_key(facts[-1].period)
    if not left or not right or left[0] != right[0] or right[1] <= left[1]:
        raise ValueError("incompatible_period")
    return right[1] - left[1]


def calculate(key: str, op: Operation, inputs: tuple[BoundCell, ...]) -> Calculation:
    years = _check_shape(op, inputs)
    first = inputs[0].cell
    metric = first.metric
    unit = first.unit
    values = [c.amount for c in inputs]
    with localcontext() as ctx:
        ctx.prec = PRECISION
        if op == "observed":
            value, formula = values[0], "Reported cell × disclosed unit scale"
        elif op == "change":
            value, formula = values[1] - values[0], "Closing value − opening value"
            if unit == "percent":
                unit = "pp"
        elif op == "capex_change" and metric == "capital_expenditure":
            value, formula = (
                abs(values[1]) - abs(values[0]),
                "Closing spending magnitude − opening spending magnitude",
            )
        elif op in {"growth", "cagr"}:
            start, end = values
            if start <= 0 or unit == "percent" or (op == "cagr" and end <= 0):
                raise ValueError("invalid_growth_base")
            unit = "percent"
            if op == "growth":
                value, formula = 100 * ratio(end - start, start), "100 × (end − start) / start"
            else:
                if not re.fullmatch(r"(?:FY|calendar)(?:-range)?", period_key(first.period)[0]):
                    raise ValueError("annual_period_required")
                value = 100 * (ratio(end, start) ** (Decimal(1) / years) - 1)
                formula = f"100 × ((end / start)^(1/{years}) − 1)"
        elif op in PAIR_OPERANDS:
            a, b = values
            if op in {"margin", "current_ratio", "cash_conversion"} and b <= 0:
                raise ValueError("nonpositive_denominator")
            if op == "margin":
                metric, unit, value, formula = (
                    "net_margin",
                    "percent",
                    100 * ratio(a, b),
                    "100 × net income / revenue",
                )
            elif op == "fcf":
                metric, value, formula = (
                    "free_cash_flow",
                    free_cash_flow(a, abs(b)),
                    "Operating cash flow − |capital expenditure|",
                )
            elif op == "cash_conversion":
                metric, unit, value, formula = (
                    "cash_conversion",
                    "multiple",
                    ratio(a, b),
                    "Operating cash flow / net income",
                )
            elif op == "current_ratio":
                if a < 0:
                    raise ValueError("invalid_current_assets")
                metric, unit, value, formula = (
                    "current_ratio",
                    "multiple",
                    ratio(a, b),
                    "Current assets / current liabilities",
                )
            else:
                if (
                    first.label.casefold() != "total debt"
                    or inputs[1].cell.label.casefold() != "cash and cash equivalents"
                ):
                    raise ValueError("debt_definition")
                metric, value, formula = (
                    "net_debt",
                    net_debt(a, b),
                    "Total debt − cash and cash equivalents",
                )
        elif op in BRIDGES:
            a, b, c, d = values
            if op == "fcf_change":
                metric = "free_cash_flow"
                value = free_cash_flow(c, abs(d)) - free_cash_flow(a, abs(b))
                formula = "Change in operating cash flow − change in |capital expenditure|"
            else:
                if min(a, c) <= 0:
                    raise ValueError("invalid_sales")
                m0, m1 = ratio(b, a), ratio(d, c)
                if op == "margin_change":
                    metric, unit, value, formula = (
                        "net_margin",
                        "pp",
                        100 * (m1 - m0),
                        "100 × (closing net margin − opening net margin)",
                    )
                elif op == "revenue_effect":
                    metric, value, formula = (
                        "net_income",
                        (c - a) * m0,
                        "Change in sales × opening net margin",
                    )
                else:
                    metric, value, formula = (
                        "net_income",
                        c * (m1 - m0),
                        "Closing sales × change in fractional net margin",
                    )
        else:
            raise ValueError("unknown_operation")
        return Calculation(
            id=key,
            operation=op,
            metric=metric,
            inputs=inputs,
            value=value,
            unit=unit,
            display=display_value(value, unit, first),
            formula=formula,
        )


class Analysis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    calculations: tuple[Calculation, ...]
    issues: tuple[str, ...]
    conflicts: tuple[str, ...]

    def select(self, operation: str, metric: str | None = None) -> list[Calculation]:
        return [
            c
            for c in self.calculations
            if c.operation == operation and (metric is None or metric == c.metric)
        ]


def analyze(result: SearchResult) -> Analysis:
    """Bind local references, retain disputes and run only relevant, compatible comparisons."""
    plan = result.plan
    issues = []
    conflicts = []
    records = []
    groups = defaultdict(list)
    identities = set()
    requested = set(plan.topics)

    def run(op, *args):
        try:
            row = calculate(f"K{len(records) + 1}", op, args)
        except (ArithmeticError, ValueError) as err:
            issues.append(str(err) if isinstance(err, ValueError) else "numeric_range")
            return
        records.append(row)

    for i, hit in enumerate(result.evidence, 1):
        for f in hit.facts:
            if plan.periods and f.period not in plan.periods:
                continue
            if requested and f.metric not in requested:
                continue
            if plan.scope and f.scope != plan.scope:
                issues.append("incompatible_basis")
                continue
            if hit.flags or f.forecast:
                issues.append("forecast" if f.forecast else "uncertain_cells")
                continue
            cell = BoundCell(ref=f"E{i}", cell=f)
            issuer = f.issuer.casefold() if f.issuer else hit.document
            if (
                issuer,
                f.metric,
                f.period,
                f.basis,
                f.scope,
                f.currency,
                f.unit,
                f.label.casefold(),
                cell.amount,
            ) in identities:
                continue
            identities.add(
                (
                    issuer,
                    f.metric,
                    f.period,
                    f.basis,
                    f.scope,
                    f.currency,
                    f.unit,
                    f.label.casefold(),
                    cell.amount,
                )
            )
            run("observed", cell)
            groups[(issuer, f.metric, f.period)].append(cell)
    series = defaultdict(dict)
    for (issuer, metric, period), items in groups.items():
        if len(items) > 1:
            if (
                len(
                    {
                        (
                            c.cell.scope,
                            c.cell.currency,
                            c.cell.unit,
                            c.cell.basis,
                            c.cell.label.casefold(),
                        )
                        for c in items
                    }
                )
                > 1
            ):
                issues.append("incompatible_basis")
            else:
                conflicts.append(metric + " " + period)
            continue
        series[issuer, period][metric] = items[0]
    entities = {issuer for issuer, _ in series}
    if len(entities) > 1:
        issues.append("multiple_entities")
    for issuer in sorted(entities):
        periods = [p for name, p in series if name == issuer]
        for p in periods:
            cells = series[issuer, p]
            for op, pair in PAIR_OPERANDS.items():
                if set(pair) <= cells.keys():
                    run(op, *(cells[k] for k in pair))
        if len(periods) < 2 or plan.intent not in {"compare", "explain"}:
            continue
        keys = [period_key(p) for p in periods]
        if any(k is None for k in keys) or len({k[0] for k in keys}) != 1:
            issues.append("incompatible_period")
            continue
        ordered = sorted(periods, key=period_key)
        if plan.periods and set(ordered) != set(plan.periods):
            issues.append("missing_period")
            continue
        a, b = series[issuer, ordered[0]], series[issuer, ordered[-1]]
        for m in sorted(a.keys() & b.keys()):
            if m == "capital_expenditure":
                run("capex_change", a[m], b[m])
                continue
            run("change", a[m], b[m])
            if a[m].cell.unit != "percent":
                if a[m].amount > 0:
                    run("growth", a[m], b[m])
                else:
                    issues.append("nonpositive_base")
                if re.search(r"\bcagr\b|annualized growth", plan.question, re.I):
                    run("cagr", a[m], b[m])
        for op, pair in BRIDGES.items():
            if set(pair) <= a.keys() & b.keys():
                run(op, *(row[k] for row in (a, b) for k in pair))
    # A company's reported definition may differ from the mechanical reconstruction.
    # Keep both values visible, quarantine trend and bridge results that rely on them.
    disputed = set()
    for c in records:
        if c.operation not in {"margin", "fcf"}:
            continue
        for given in records:
            if given.operation != "observed" or given.metric != c.metric or given.periods != c.periods:
                continue
            a, b = given.inputs[0].cell, c.inputs[0].cell
            if (a.scope, a.issuer, a.basis) != (b.scope, b.issuer, b.basis) or (
                not a.issuer
                and result.evidence[int(given.refs[0][1:]) - 1].document
                != result.evidence[int(c.refs[0][1:]) - 1].document
            ):
                continue
            if c.operation == "fcf" and a.currency != b.currency:
                issues.append("incompatible_basis")
                continue
            # Respect the disclosed precision of the reported value.
            half_unit = (
                Decimal(5).scaleb((given.value / Decimal(a.scale)).as_tuple().exponent - 1) * a.scale
            )
            if abs(c.value - given.value) > half_unit:
                disputed.add(c.metric)
                conflicts.append(c.metric + " " + a.period)
    if disputed:
        records = [
            c
            for c in records
            if c.operation in {"observed", "margin", "fcf"}
            or (c.metric not in disputed and not ("net_margin" in disputed and c.operation in BRIDGES))
        ]
    return Analysis(
        calculations=tuple(records), issues=tuple(dict.fromkeys(issues)), conflicts=tuple(conflicts)
    )
