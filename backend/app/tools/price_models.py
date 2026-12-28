"""Reproducible per-share equity sensitivities. No forecast or market quote is an input."""
from collections import defaultdict
from datetime import date
from statistics import quantiles
from decimal import Decimal as D, localcontext
import re
from statistics import stdev
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.workflow.sectors import profile


class EquityRange(BaseModel):
    method: Literal["DCF", "DDM"]
    currency: str
    low: D
    fair: D
    high: D
    rates: tuple[D, D, D]
    growth: D
    terminal_growth: D
    years: int
    starting_cash_per_share: D
    references: list[str]
    evidence_ids: list[str]
    assumptions: list[str]


class EarningsVariation(BaseModel):
    currency: str
    standard_deviation: D
    references: list[str]


INPUTS = {
    "DCF": ("Free cash flow", "Net borrowing", "Ordinary shares"),
    "DDM": ("Common dividends paid", "Basic average shares", "Net income"),
    "earnings": ("Net income",),
}
SHARES = {"Ordinary shares", "Basic average shares"}
RATES = (D(".12"), D(".10"), D(".08"))


def _history(brief, records, conflicts, metrics, method):
    """Use one statement per year, same publisher and basis. Never bridge missing years."""
    blocked = {eid for c in conflicts for eid in c.evidence_ids}
    fields = INPUTS[method]
    by_source = defaultdict(lambda: defaultdict(dict))
    latest = None
    for e in records:
        if (not e.available_by(brief.as_of) or e.source.listing != brief.ticker or
                e.source.reporting_basis == "standalone"):
            continue
        for p in e.observations:
            if p.period and p.period.label == "annual" and p.metric in {*fields, "Revenue", "Net income"}:
                latest = max(latest or p.period.end, p.period.end)
    if not latest or not 0 <= (brief.as_of - latest).days <= 475:
        return []
    source = {e.evidence_id: e for e in records}
    for p in metrics:
        e = source.get(p.evidence_id)
        if (not e or e.evidence_id in blocked or not e.available_by(brief.as_of) or
                e.source.listing != brief.ticker or e.source.reporting_basis == "standalone" or
                p.metric not in fields or not p.period or p.period.label != "annual" or
                p.unit != ("shares" if p.metric in SHARES else brief.currency) or
                p.kind not in {"observed", "derived"} or abs(p.value.adjusted()) > 24):
            continue
        row = by_source[e.source.name, e.source.reporting_basis][p.period.end]
        if p.metric in row and row[p.metric].value != p.value:
            return []
        row[p.metric] = p
    candidates = []
    for history in by_source.values():
        dates = sorted(history)[-3:]
        if (len(dates) != 3 or dates[-1] != latest or
                any(not 350 <= (b-a).days <= 380 for a, b in zip(dates, dates[1:]))):
            continue
        rows = [history[d] for d in dates]
        if all(set(row) == set(fields) and len({p.evidence_id for p in row.values()}) == 1 for row in rows):
            candidates.append(rows)
    return candidates[0] if len(candidates) == 1 else []


def discounted(base, rate, growth, terminal, years):
    """Five-year FCFE plus perpetuity, or Gordon growth with no explicit forecast years."""
    if base <= 0 or rate <= terminal or min(growth, terminal) <= -1 or not 0 <= years <= 10:
        raise ValueError("Invalid equity scenario")
    pv = D(0)
    for year in range(1, years + 1):
        base *= 1 + growth
        pv += base / (1 + rate) ** year
    return pv + base * (1 + terminal) / (rate - terminal) / (1 + rate) ** years


def ranges(brief, records, conflicts, metrics=None):
    if not brief.currency or not re.fullmatch("[A-Z]{3}", brief.currency):
        return []
    if metrics is None:
        from app.models.schemas import ReportMetric
        metrics = [ReportMetric(metric_id=f"{e.evidence_id}:{i}", evidence_id=e.evidence_id,
                                kind="derived" if p.method else "observed", **p.model_dump())
                   for e in records for i, p in enumerate(e.observations)]
    sector = profile(brief)
    financial = (sector and sector.name in {"Banking", "NBFC", "Insurance"}) or re.search(
        r"financial services|credit services|mortgage|reit", f"{brief.sector} {brief.industry}", re.I)
    results = []
    with localcontext() as ctx:
        ctx.prec = 36
        for method in ("DCF", "DDM"):
            if method == "DCF" and financial:
                continue
            rows = _history(brief, records, conflicts, metrics, method)
            if not rows:
                continue
            series = []
            for row in rows:
                a, b, c = [row[name].value for name in INPUTS[method]]
                if method == "DCF":
                    if min(a, a + b, c) <= 0:
                        break
                    series.append((a + b) / c)
                else:
                    if not (a < 0 and b > 0 and -a < c):
                        break
                    series.append(-a / b)
            if len(series) != 3 or max(series) > 3 * min(series):
                continue
            if method == "DDM" and series != sorted(series):
                continue
            historical = (series[-1] / series[0]).sqrt() - 1
            growth = min(historical, D(".05") if method == "DCF" else D(".02"))
            terminal = min(growth, D(".02"))
            years = 5 if method == "DCF" else 0
            base = sum(series) / 3 if years else series[-1]
            prices = [discounted(base, rate, growth, terminal, years) for rate in RATES]
            if prices[0] < D(".01"):
                continue
            results.append(EquityRange(
                method=method, currency=brief.currency, low=prices[0], fair=prices[1], high=prices[2],
                growth=growth, terminal_growth=terminal, years=years, rates=RATES, starting_cash_per_share=base,
                references=[row[k].metric_id for row in rows for k in INPUTS[method]],
                evidence_ids=[next(iter(row.values())).evidence_id for row in rows],
                assumptions=[
                    ("Three-year mean of (free cash flow + net borrowing) / year-end ordinary shares as an equity cash-flow proxy. "
                     "Five years at historical compound growth capped at 5%, then perpetual growth capped at 2%."
                     if years else "Gordon model using latest common dividends paid / average basic shares as a dividend proxy. "
                     "Perpetual growth follows historical compound growth capped at 2%. Special dividends may distort this proxy."),
                    "Illustrative required equity returns of 12%, 10% and 8%. These are sensitivity assumptions, not issuer forecasts.",
                    "Assumes comparable share counts, no future dilution and stable annual payment timing.",
                ]))
    return results


def earnings_variation(brief, records, conflicts, metrics):
    rows = _history(brief, records, conflicts, metrics, "earnings")
    if rows:
        incomes = [r["Net income"] for r in rows]
        return EarningsVariation(currency=brief.currency, standard_deviation=stdev([p.value for p in incomes]),
                                 references=[p.metric_id for p in incomes])


# Frozen policy for reproducible V2 replays. Add dated vintages rather than
# replacing a vintage used by a saved report.
class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class RatePolicy(Contract):
    effective: date
    rf: D
    erp: D
    terminal: D
    ceiling: D
    growth_cap: D
    source: str
    explanation: str
    premium_source: str = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ctryprem.html"
    growth_shift: D = D(".03")
    rate_shift: D = D(".01")
    terminal_shift: D = D(".005")


ERP_SOURCE = "https://pages.stern.nyu.edu/~adamodar/pdfiles/country/val2dayEurope2026.pdf"
INFLATION_SOURCE = "https://aswathdamodaran.blogspot.com/2026/02/data-update-5-for-2026-risk-and-hurdle.html"
VINTAGES = {
    "USD": (RatePolicy(
        effective=date(2026, 3, 1), rf=D(".0395"), erp=D(".0446"),
        terminal=D(".02"), ceiling=D(".03"), growth_cap=D(".15"), source=ERP_SOURCE,
        explanation="Jan 2026 Damodaran USD default-adjusted rate and total US ERP. "
                    "Growth caps and terminal assumptions are FinPilot scenario policy.",
    ),),
    "INR": (RatePolicy(
        effective=date(2026, 3, 1), rf=D(".0571"), erp=D(".0708"),
        terminal=D(".04"), ceiling=D(".05"), growth_cap=D(".18"), source=ERP_SOURCE,
        explanation="Jan 2026 total India ERP includes country risk (Damodaran country risk table, India). INR risk-free proxy uses "
                    "USD 3.95% plus India 4% less US 2.24% expected inflation (additive approximation). "
                    "Growth limits are scenario assumptions. Inflation source " + INFLATION_SOURCE,
    ),),
}


def policy_for(currency: str, cutoff: date) -> RatePolicy | None:
    return max((v for v in VINTAGES.get(currency, ()) if 0 <= (cutoff-v.effective).days <= 365),
               key=lambda v: v.effective, default=None)


Method = Literal["FCFE DCF", "Dividend discount", "Residual income", "Justified P/B", "Normalized P/E"]


class ForecastYear(Contract):
    year: int
    opening: D
    growth: D
    roe: D | None
    closing: D
    flow: D
    factor: D
    present: D


class Scenario(Contract):
    years: tuple[ForecastYear, ...] = ()
    terminal_value: D | None = None
    discounted_terminal: D | None = None
    price: D
    rate: D | None = None
    growth: D | None = None
    terminal: D | None = None
    multiple: D | None = None
    roe: D | None = None
    terminal_share: D | None = None
    forecast: tuple[D, ...] = ()


class SensitivityCell(Contract):
    rate: D
    terminal: D
    price: D | None


class Estimate(Contract):
    method: Method
    formula: str
    starting_value: D
    starting_basis: str
    bear: Scenario | None
    base: Scenario
    bull: Scenario | None
    sensitivity: tuple[SensitivityCell, ...] = ()


class Ineligible(ValueError):
    """Expected input or economic constraint, safe to display to the reader."""


def mean(values: list[D]) -> D:
    return sum(values, D(0)) / len(values)


def fade(start: D, end: D) -> tuple[D, ...]:
    return tuple(start + (end - start) * i / 4 for i in range(5))


def discount_case(start: D, rate: D, growth: D, terminal: D,
                  ceiling: D) -> Scenario | None:
    if (start <= 0 or rate <= 0 or rate - terminal < D(".01")
            or not 0 <= terminal <= ceiling or growth <= -1):
        return None
    balance = start
    flows = []
    pv = D(0)
    for year, step in enumerate(fade(growth, terminal), 1):
        balance *= 1 + step
        flow = balance
        flows.append(flow)
        pv += flow / (1 + rate)**year
    continuing = balance * (1 + terminal)
    tail = continuing / (rate - terminal) / (1 + rate)**5
    value = pv + tail
    if value <= 0:
        return None
    return Scenario(price=value, rate=rate, growth=growth, terminal=terminal,
                    terminal_share=tail/value, forecast=tuple(flows))


def intrinsic(method: Method, start: D, basis: str, growth: D, rate: D,
              policy: RatePolicy, roe: D | None = None, long_roe: D | None = None, *,
              constrain_book: bool = False) -> Estimate:
    formulas = {
        "FCFE DCF": "PV of five annual FCFE per diluted share + PV of year-six FCFE / (Ke - g)",
        "Dividend discount": "PV of five annual dividends per share + PV of year-six dividend / (Ke - g)",
        "Residual income": "Book per share + PV of (ROE - Ke) x opening book + PV of continuing residual income",
        "Justified P/B": "Book per share x (sustainable ROE - g) / (Ke - g)",
    }
    if method not in formulas or start <= 0:
        raise Ineligible("Positive starting per-share amount required")

    def case(direction: int, terminal_step: int | None = None) -> Scenario | None:
        k = rate - policy.rate_shift * direction
        g = policy.terminal + policy.terminal_shift * (direction if terminal_step is None else terminal_step)
        first = min(policy.growth_cap, growth + (direction * policy.growth_shift if terminal_step is None else 0))
        if constrain_book and method in {"Residual income", "Justified P/B"}:
            if not roe or not long_roe or min(roe, long_roe) <= 0:
                return None
            g = max(D(0), min(g, long_roe * growth / roe))
            first = max(D(0), min(first, roe))
        if k <= 0 or k - g < D(".01") or not 0 <= g <= policy.ceiling:
            return None
        if method == "Justified P/B":
            if long_roe is None or long_roe <= g:
                return None
            multiple = (long_roe - g) / (k - g)
            return Scenario(price=start * multiple, multiple=multiple, rate=k, terminal=g, roe=long_roe)
        if method == "Residual income":
            if roe is None or long_roe is None or long_roe <= g:
                return None
            book = start
            pv = start
            residuals = []
            for year, (r, step) in enumerate(zip(fade(roe, long_roe), fade(first, g)), 1):
                if not 0 <= step <= r:
                    return None
                income = (r - k) * book
                residuals.append(income)
                pv += income / (1 + k)**year
                book *= 1 + step
            tail = (long_roe - k) * book / (k - g) / (1 + k)**5
            if pv + tail <= 0:
                return None
            return Scenario(price=pv+tail, rate=k, terminal=g, growth=first,
                            roe=long_roe, forecast=tuple(residuals), terminal_share=tail/(pv+tail))
        return discount_case(start, k, first, g, policy.ceiling)

    base = case(0)
    if base is None:
        raise Ineligible("Check positive value, sustainable payout, growth ceiling and Ke - g >= 1 percentage point")
    grid = []
    if method == "FCFE DCF":
        for i in (1, 0, -1):
            for j in (-1, 0, 1):
                result = case(i, j)
                grid.append(SensitivityCell(rate=rate-i*policy.rate_shift,
                                            terminal=policy.terminal+j*policy.terminal_shift,
                                            price=result.price if result else None))
    return Estimate(method=method, formula=formulas[method], starting_value=start,
                    starting_basis=basis, base=base, bear=case(-1), bull=case(1), sensitivity=tuple(grid))


def normalized_price(eps: list[D], multiples: list[D], label: str) -> Estimate:
    if len(eps) < 3 or mean(eps) <= 0 or len(multiples) < 3 or min(multiples) <= 0:
        raise Ineligible("Need positive normalized EPS and comparable positive multiples")
    average = mean(eps)
    lower, middle, upper = quantiles(multiples, n=4, method="inclusive")
    def price(pe: D) -> Scenario:
        return Scenario(price=pe * average, multiple=pe)
    return Estimate(method="Normalized P/E", starting_value=average,
                    starting_basis=f"{len(eps)}-year average diluted EPS x {label} (inclusive quartiles)",
                    formula="Mean annual diluted EPS x trailing P/E benchmark",
                    bear=price(lower), base=price(middle), bull=price(upper))


def forecast_case(start: D, rate: D, growth: D, terminal: D,
                  roe0: D | None = None, end: D | None = None) -> Scenario:
    """V4. Bank flows are residual earnings on opening book, other flows are closing cash."""
    bank = roe0 is not None
    if start <= 0:
        raise Ineligible("Starting book value or cash flow must be positive")
    if rate <= 0 or rate <= terminal or terminal < 0 or growth <= -1:
        raise Ineligible("Require positive Ke above nonnegative terminal growth and initial growth above −100%")
    if bank != (end is not None) or bank and growth != terminal:
        raise Ineligible("Residual income requires two ROE endpoints and constant book growth")
    balance = start
    years = []
    for year in range(1, 6):
        step = growth + (terminal-growth)*year/5
        roe = roe0 + (end-roe0)*year/5 if bank else None
        closing = balance*(1+step)
        flow = (roe-rate)*balance if bank else closing
        factor = 1/(1+rate)**year
        years.append(ForecastYear(year=year, opening=balance, growth=step, roe=roe,
                                  closing=closing, flow=flow, factor=factor, present=flow*factor))
        balance = closing
    tail = balance*((end-rate) if bank else (1+terminal))/(rate-terminal)
    discounted_tail = tail/(1+rate)**5
    price = sum(y.present for y in years) + discounted_tail + (start if bank else D(0))
    return Scenario(price=price, rate=rate, growth=growth, terminal=terminal, roe=end,
                    terminal_value=tail, discounted_terminal=discounted_tail, years=tuple(years),
                    forecast=tuple(y.flow for y in years),
                    terminal_share=discounted_tail/price if price else None)


def checked_cases(bear: Scenario, base: Scenario, bull: Scenario) -> dict[str, Scenario]:
    if not bear.price <= base.price <= bull.price:
        raise Ineligible("Scenario order failed. Bear must be at or below base and base at or below bull")
    if bear.price <= 0:
        raise Ineligible("A scenario produced a nonpositive per-share estimate")
    return dict(bear=bear, base=base, bull=bull)


def residual_model(book: D, roe: D, rate: D, growth: D, peer: D | None) -> Estimate:
    if roe < rate:
        low, high = roe, max(rate, peer if peer is not None else rate)
    else:
        low, high = rate, roe
    cases = checked_cases(*(
        forecast_case(book, rate-shift*D(".01"), growth, growth, roe, target)
        for shift, target in ((-1, low), (0, (low+high)/2), (1, high))
    ))
    return Estimate(method="Residual income", starting_value=book, starting_basis="Common book value per share",
                    formula="Book value + PV of five annual residual earnings + PV of continuing residual earnings",
                    **cases)


def cash_model(method: Method, start: D, basis: str, growth: D, rate: D, policy: RatePolicy) -> Estimate:
    if method not in {"Dividend discount", "FCFE DCF"}:
        raise Ineligible("Expected dividend or FCFE cash flows")
    cases = checked_cases(*(
        forecast_case(start, rate-d*policy.rate_shift, growth+d*policy.growth_shift,
                      policy.terminal+d*policy.terminal_shift) for d in (-1, 0, 1)
    ))
    grid = []
    if method == "FCFE DCF":
        for i in (1, 0, -1):
            for j in (-1, 0, 1):
                k, g = rate-i*policy.rate_shift, policy.terminal+j*policy.terminal_shift
                price = forecast_case(start, k, growth, g).price if k > g >= 0 else None
                grid.append(SensitivityCell(rate=k, terminal=g, price=price))
    return Estimate(method=method, starting_value=start, starting_basis=basis,
                    formula="Five discounted cash flows plus year-six cash flow divided by Ke minus terminal growth, discounted five years",
                    sensitivity=tuple(grid), **cases)


def implied_assumption(model: Estimate, quote: D) -> D | None:
    """Invert only the base case. Never feed the solved rate into a scenario."""
    base = model.base
    if quote <= 0 or not base.years or model.method not in {"Residual income", "FCFE DCF"}:
        return None
    if model.method == "Residual income":
        first, last = base.years[0].roe, base.roe
        initial = (5*first-last)/4
        def value(target: D) -> D:
            return forecast_case(model.starting_value, base.rate, base.growth, base.terminal,
                                 initial, target).price
        # Constant book growth makes the value affine in terminal ROE.
        intercept = value(D(0))
        slope = value(D(1))-intercept
        return (quote-intercept)/slope if slope > 0 else None
    def cash_price(initial: D) -> D:
        return forecast_case(model.starting_value, base.rate, initial, base.terminal).price
    low, high = D("-.99"), D("5")
    if not cash_price(low) <= quote <= cash_price(high):
        return None
    for _ in range(100):
        mid = (low+high)/2
        if cash_price(mid) < quote:
            low = mid
        else:
            high = mid
    return (low+high)/2
