"""Deterministic relative valuation. Forecasts and historical earnings stay separate."""
from __future__ import annotations

from datetime import date, timezone
from urllib.parse import urlsplit
from decimal import Decimal as D, localcontext
import re
from typing import TYPE_CHECKING, Literal

from app.tools.price_models import cash_model, residual_model, implied_assumption, checked_cases
from app.tools.price_models import Contract, Estimate, Ineligible, Method, RatePolicy, intrinsic, mean, normalized_price, policy_for

if TYPE_CHECKING:
    from app.models.schemas import FinalReport, ReportMetric, ResearchBrief, ReportLimitation, EvidenceConflict
    from app.models.evidence import Evidence
from statistics import median, quantiles

from pydantic import BaseModel

from app.workflow.sectors import profile

BASES = {"Trailing P/E": "Trailing EPS", "Forward P/E": "Forward EPS", "Price / book": "Book value per share"}
BENCHMARKS = {f"{source} · {basis}" for source in ("Peer median", "5-year median") for basis in BASES}
METRICS = BENCHMARKS | set(BASES.values()) | {
    "PEG", "Forward P/E", "Estimated EPS growth (5y)", "Net debt / EBITDA", "Interest coverage",
    "Stockholders equity", "Operating income",
}


class MultipleComparison(BaseModel):
    current: str
    benchmark: str
    premium: D
    implied_price: D | None = None


class ValuationAssessment(BaseModel):
    verdict: str
    explanation: str
    references: list[str]
    comparisons: list[MultipleComparison]
    notes: list[str]
    historical_growth: D | None = None
    growth_peg: D | None = None
    lynch_price: D | None = None


def _annual(report, records, blocked):
    """Only one comparable issuer statement per period, newest first."""
    groups = {}
    for p in report.metrics:
        e = records[p.evidence_id]
        if (not p.period or p.period.label != "annual" or e.source.listing != report.brief.ticker
                or p.evidence_id in blocked or e.source.reporting_basis == "standalone"):
            continue
        if p.metric not in {"Net income", "Free cash flow", "Diluted EPS", "Stockholders equity",
                            "Interest coverage", "Net debt / EBITDA"}:
            continue
        unit = ("x" if p.metric in {"Interest coverage", "Net debt / EBITDA"} else
                report.brief.currency + ("/share" if p.metric == "Diluted EPS" else ""))
        if unit == p.unit:
            key = e.source.name, e.source.reporting_basis
            groups.setdefault(key, {}).setdefault(p.period.end, {}).setdefault(p.evidence_id, {})[p.metric] = p
    candidates = []
    for history in groups.values():
        dates = sorted(history, reverse=True)[:3]
        if (len(dates) < 2 or not 0 <= (report.brief.as_of - dates[0]).days <= 475
                or any(not 350 <= (a-b).days <= 380 for a, b in zip(dates, dates[1:]))
                or any(len(history[d]) != 1 for d in dates)):
            continue
        rows = [next(iter(history[d].values())) for d in dates]
        if all("Diluted EPS" in r for r in rows):
            candidates.append(rows)
    if getattr(getattr(report, "valuation_v2", None), "version", None) in (3, 4):
        eligible = _eligible(report.brief, report.metrics, records, blocked)
        rows, _ = statements(eligible, records, report.brief.as_of, report.brief.currency)
        series = rows[:3]
        if len(series) >= 2 and all("Diluted EPS" in row for row in series):
            return series
        return []
    return candidates[0] if len(candidates) == 1 else []


def assess_price(report):
    brief = report.brief
    if not brief.currency:
        return None
    records = {e.evidence_id: e for e in report.evidence}
    blocked = {eid for c in report.conflicts for eid in c.evidence_ids}
    v2 = getattr(report, "valuation_v2", None)
    quotes = [p for p in report.metrics if p.metric == "Quote price" and p.period and p.value > 0
              and p.unit == brief.currency and p.kind == "observed" and p.price_basis
              and records[p.evidence_id].source.listing == brief.ticker]
    if not quotes:
        return None
    if v2:
        quotes = [p for p in quotes if p.metric_id == v2.quote_ref]
        if not quotes:
            return None
    q = max(quotes, key=lambda p: p.period.end)
    day = q.period.end
    if (not 0 <= (brief.as_of - day).days <= 7 or q.evidence_id in blocked
            or any(p.period.end == day and p.value != q.value for p in quotes)
            or any(l.item in {"Price discrepancy", "Stale quote", "currency_mismatch"} for l in report.limitations)):
        return None
    quote = {p.metric: p for p in report.metrics if p.evidence_id == q.evidence_id and p.period == q.period
             and p.value > 0 and p.kind == "observed"}
    refs = [q.metric_id]
    notes, comparisons = [], []
    discount = premium = warning = False
    for p in report.metrics:
        if (p.metric not in BENCHMARKS or not p.period or p.evidence_id in blocked
                or records[p.evidence_id].source.listing != brief.ticker or p.unit != "x" or p.value <= 0):
            continue
        source, basis = p.metric.split(" · ")
        peer = source == "Peer median"
        if v2 and not valid_benchmark(p, day, peer):
            continue
        if (peer and p.period.end != day or not peer and not 0 <= (day-p.period.end).days <= 155
                or (len(p.operands) < 3 if peer else len(p.operands) != 20)
                or min(p.operands.values()) <= 0 or median(p.operands.values()) != p.value):
            continue
        current = quote.get(basis)
        if not current or current.unit != "x":
            continue
        per_share = quote.get(BASES[basis])
        implied = None
        if per_share and per_share.unit == brief.currency + "/share":
            refs.append(per_share.metric_id)
            if abs(current.value * per_share.value / q.value - 1) > D(".05"):
                notes.append(f"{basis} does not reconcile with its per-share input within 5%. Comparison excluded.")
                warning = True
                continue
            implied = p.value * per_share.value
        gap = current.value / p.value - 1
        discount |= gap <= D("-.10")
        premium |= gap >= D(".10")
        refs.extend([current.metric_id, p.metric_id])
        comparisons.append(MultipleComparison(current=current.metric_id, benchmark=p.metric_id,
                                              premium=gap, implied_price=implied))

    pe, forward, peg = (quote.get(k) for k in ("Trailing P/E", "Forward P/E", "PEG"))
    for item in (pe, forward, peg, quote.get("Price / book")):
        if item:
            refs.append(item.metric_id)
    if pe and forward:
        notes.append(f"Forward P/E is {forward.value / pe.value - 1:+.1%} versus trailing P/E. "
                     "Forecast earnings can change and may use a different accounting basis.")
        if forward.value > pe.value:
            warning = True
            notes.append("The higher forward multiple may reflect weaker projected earnings. Verify the forecast basis.")
    if peg:
        notes.append(f"Provider PEG is {peg.value:.2f}×. Its forecast window is unspecified.")
    if v2:
        eligible = _eligible(brief, report.metrics, records, blocked)
        rows = statements(eligible, records, brief.as_of, brief.currency)[0][:3]
        if len(rows) < 2 or not all("Diluted EPS" in row for row in rows):
            rows = []
    else:
        rows = _annual(report, records, blocked)
    historical = growth_peg = lynch = None
    quality = False
    sector = profile(brief)
    lender = sector and sector.name in {"Banking", "NBFC", "Insurance"}
    if rows:
        eps = [r["Diluted EPS"] for r in rows]
        refs.extend(p.metric_id for p in eps)
        if min(p.value for p in eps) > 0:
            change = eps[0].value / eps[-1].value
            historical = (change.sqrt() if len(eps) == 3 else change) - 1
            notes.append(f"Annualized diluted EPS growth was {historical:+.1%} from "
                         f"{eps[-1].period.end} to {eps[0].period.end}.")
        if historical is None or eps[0].value < eps[1].value:
            warning = True
            notes.append("Annual EPS declined or included a loss. A low multiple may reflect earnings pressure.")
        latest, prior = rows[:2]
        if all("Stockholders equity" in row for row in (latest, prior)) and "Net income" in latest:
            a, b = latest["Stockholders equity"], prior["Stockholders equity"]
            profit = latest["Net income"]
            refs.extend([a.metric_id, b.metric_id, profit.metric_id])
            if min(a.value, b.value) > 0:
                roe = profit.value * 2 / (a.value + b.value)
                notes.append(f"Latest return on average equity was {roe:.1%}.")
                quality = roe > 0
            else:
                notes.append("Nonpositive equity prevents a meaningful ROE check.")
        if not lender:
            cash = [row.get("Free cash flow") for row in rows]
            leverage = latest.get("Net debt / EBITDA")
            coverage = latest.get("Interest coverage")
            refs.extend(p.metric_id for p in [*cash, leverage, coverage] if p)
            durable = all(p and p.value > 0 for p in cash)
            if any(p and p.value <= 0 for p in cash):
                warning = True
                notes.append("Free cash flow was nonpositive in at least one fiscal year.")
            elif durable:
                notes.append(f"Free cash flow was positive in all {len(rows)} fiscal years checked.")
            if leverage:
                notes.append(f"Net debt / EBITDA was {leverage.value:.2f}×.")
            if coverage:
                notes.append(f"Interest coverage was {coverage.value:.2f}×.")
            if (leverage and leverage.value > 3) or (coverage and coverage.value < 2):
                warning = True
                notes.append("Debt screen flagged leverage above 3× or interest coverage below 2×.")
            quality = bool(quality and durable and (leverage or coverage))
        else:
            notes.append("Review credit quality and regulatory capital separately for this financial issuer.")
            quality = False

    forecast = next((p for p in report.metrics if p.metric == "Estimated EPS growth (5y)"
                     and p.unit == "fraction" and p.period and p.period.end == brief.as_of
                     and records[p.evidence_id].source.listing == brief.ticker and p.evidence_id not in blocked), None)
    if forecast:
        refs.append(forecast.metric_id)
        notes.append(f"Five-year expected EPS growth is {forecast.value:.1%} annually. Revision date unavailable.")
        if forecast.value <= 0:
            warning = True
            notes.append("Nonpositive expected growth makes a growth-adjusted multiple unreliable.")
        elif pe and pe.unit == "x":
            growth_peg = pe.value / (forecast.value * 100)
            notes.append(f"Trailing P/E divided by forecast growth in percentage points gives PEG {growth_peg:.2f}×. "
                         "A value below one is only a preliminary screen.")
            trailing = quote.get("Trailing EPS")
            cyclical = sector and sector.name in {"Semiconductors", "Oil and gas", "Automobiles", "Real estate"}
            if (not v2 and trailing and trailing.unit == brief.currency + "/share" and quality and not warning and not cyclical
                    and len(rows) == 3 and rows[0]["Diluted EPS"].value > rows[1]["Diluted EPS"].value > rows[2]["Diluted EPS"].value > 0
                    and abs(pe.value * trailing.value / q.value - 1) <= D(".05")):
                lynch = trailing.value * forecast.value * 100
                refs.append(trailing.metric_id)
                notes.append("Lynch check uses trailing EPS times projected annual growth in percentage points. "
                             "It is a heuristic and does not set the verdict.")
    if not quality:
        notes.append("The profitability, cash flow and debt checks are incomplete or unsuitable for this issuer.")
    if growth_peg is not None:
        if growth_peg > 1 and discount:
            notes.append("The stock trades below a benchmark but its trailing P/E exceeds expected annual growth "
                         "in percentage points. Growth alone does not confirm the discount.")
        if growth_peg < 1 and premium:
            notes.append("Expected growth may help explain the premium. Revisions could remove that support.")
    directions = set()
    intrinsic = []
    for band in report.equity_ranges:
        refs.extend(band.references)
        position = "below" if q.value < band.low else "above" if q.value > band.high else "inside"
        directions.add(position)
        intrinsic.append(f"{position} the {band.method} range")
        notes.append(f"The quote is {q.value / band.fair - 1:+.1%} versus the {band.method} base estimate.")
    if v2:
        notes.append("Relative comparisons are independent of the primary model.")
    elif not directions:
        notes.append("No supported intrinsic range is available for confirmation.")
    if not comparisons:
        verdict, reason = "Insufficient comparisons", "No matched peer or five-year multiple supports a relative judgment."
    elif (discount and premium or len(directions) > 1 or discount and "above" in directions
          or premium and "below" in directions):
        verdict = "Mixed signals"
        if discount and premium:
            reason = "One multiple trades at a discount while another trades at a premium. The benchmarks point in different directions."
        else:
            relative = "a discount" if discount else "a premium" if premium else "little difference"
            reason = f"The multiples show {relative}, but the share price is " + " and ".join(intrinsic) + "."
    elif discount:
        if warning or not quality:
            verdict, reason = "Discount needs review", "A lower multiple alone cannot rule out deteriorating fundamentals."
        elif growth_peg is not None and growth_peg > 1:
            verdict, reason = "Relatively cheap", "The peer or historical discount is not confirmed by the growth screen. Forecast PEG exceeds one."
        elif directions == {"below"}:
            verdict, reason = "Potentially undervalued", "The multiples show a discount and the quote is below each available intrinsic range."
        else:
            verdict, reason = "Relatively cheap", ("A lower multiple alone does not establish intrinsic value." if v2 else "The discount lacks confirmation below the intrinsic range.")
    elif premium:
        if growth_peg is not None and growth_peg < 1:
            verdict, reason = "Relatively expensive", "The stock trades at a premium, though forecast PEG below one suggests growth may explain it."
        elif directions == {"above"}:
            verdict, reason = "Potentially overvalued", "The multiples show a premium and the quote exceeds each available intrinsic range."
        else:
            verdict, reason = "Relatively expensive", "The premium may reflect expected growth. Intrinsic overvaluation is unconfirmed."
    else:
        verdict, reason = "Near benchmark", "Matched multiples are within 10% of their medians. That does not establish fair value."
    return ValuationAssessment(verdict=verdict, explanation=reason, comparisons=comparisons, notes=notes,
                               references=list(dict.fromkeys(refs)), historical_growth=historical,
                               growth_peg=growth_peg, lynch_price=lynch)


class CashBridge(Contract):
    end: date
    interim: bool
    operating: D | None
    capex: D | None
    borrowing: D
    diluted: D
    free_cash: D
    per_share: D
    flags: tuple[str, ...]


class ValuationV2(Contract):
    margin_prices: tuple[D, ...] = ()
    implied: D | None = None
    confidence_notes: tuple[str, ...] = ()
    cash_bridge: tuple[CashBridge, ...] = ()
    initial_roe: D | None = None
    peer_roe: D | None = None
    version: Literal[2, 3, 4] = 2
    published_ref: str | None = None
    as_of: date
    currency: str | None
    category: str
    reason: str
    primary_method: Method | None
    check_method: Method | None
    primary: Estimate | None = None
    check: Estimate | None = None
    policy: RatePolicy | None = None
    quote_ref: str | None = None
    quote_reason: str | None = None
    references: list[str] = []
    exclusions: list[str] = []
    assumptions: list[str] = []
    fair: D | None = None
    attractive: D | None = None
    expensive: D | None = None
    disagreement: bool = False


class MultipleReference(Contract):
    """A relative price comparison, never substituted into primary model outputs."""
    input_ref: str
    benchmark_ref: str
    median_price: D
    upper_price: D | None


class ValuationView(ValuationV2):
    comparison: MultipleReference | None = None
    closing_ref: str | None = None


SHARE_INPUTS = {"Ordinary shares", "Diluted average shares", "Basic average shares"}
ANNUAL = SHARE_INPUTS | {
    "Net debt / EBITDA", "Interest coverage",
    "Revenue", "Net income", "Common earnings", "Common equity", "Stockholders equity",
    "Free cash flow", "Net borrowing", "Common dividends paid", "Diluted EPS",
}
PE_HISTORY = "5-year median · Trailing P/E"
PE_PEERS = "Peer median · Trailing P/E"
Row = dict[str, "ReportMetric"]


def _material(a: D, b: D) -> bool:
    return abs(a-b) > max(abs(a), abs(b)) * D(".01")


def statements(points: list[ReportMetric], records: dict[str, Evidence], cutoff: date,
               currency: str) -> tuple[list[Row], list[str]]:
    groups: dict[tuple[str, str], dict[date, Row]] = {}
    seen: dict[tuple[date, str], list[D]] = {}
    conflicts = set()
    for p in points:
        if p.metric not in ANNUAL or not p.period or p.period.label != "annual":
            continue
        unit = "shares" if p.metric in SHARE_INPUTS else currency + ("/share" if p.metric == "Diluted EPS" else "")
        if p.metric in {"Net debt / EBITDA", "Interest coverage"}:
            unit = "x"
        if p.unit != unit:
            continue
        source = records[p.evidence_id].source
        basis = (source.reporting_basis or "unspecified").casefold()
        if basis == "standalone":
            continue
        day = p.period.end
        row = groups.setdefault((source.name, basis), {}).setdefault(day, {})
        values = seen.setdefault((day, p.metric), [])
        if any(_material(p.value, other) for other in values):
            conflicts.add((day, p.metric))
        values.append(p.value)
        old = row.get(p.metric)
        if old is None or (source.retrieved_at, p.metric_id) > (
                records[old.evidence_id].source.retrieved_at, old.metric_id):
            row[p.metric] = p
    notes = [f"Excluded conflicting {name} for {day} (>1% difference)" for day, name in sorted(conflicts)]
    candidates = []
    for (name, basis), history in groups.items():
        dates = sorted(history, reverse=True)[:5]
        if (cutoff - dates[0]).days > 475:
            continue
        rows = []
        for i, day in enumerate(dates):
            if i and not 350 <= (dates[i-1]-day).days <= 380:
                break
            rows.append({k: v for k, v in history[day].items() if (day, k) not in conflicts})
        complete = set.intersection(*(set(row) for row in rows[:3]))
        score = (dates[0] == max(k[0] for k in seen), len(rows) >= 3, len(complete), basis == "consolidated", dates[0], len(rows), name, basis)
        candidates.append((score, rows))
    if not candidates:
        return [], notes + ["No recent eligible annual statements in the reporting currency"]
    _, rows = max(candidates, key=lambda item: item[0])
    return rows, notes


def comparable_quote(points: list[ReportMetric], cutoff: date, currency: str,
                     limitations: list[ReportLimitation]) -> tuple[ReportMetric | None, str | None]:
    for issue in limitations:
        if issue.item.casefold().replace("_", " ") in {"price discrepancy", "stale quote", "currency mismatch"}:
            return None, issue.item.replace("_", " ")
    quotes = [p for p in points if p.metric == "Quote price" and p.kind == "observed"
              and p.price_basis and p.period and 0 <= (cutoff-p.period.end).days <= 7]
    if not quotes:
        return None, "No confirmed quote within seven days"
    latest = max(quotes, key=lambda p: (p.period.end, p.metric_id))
    if latest.unit != currency or latest.value <= 0:
        return None, "Nonpositive quote or currency mismatch"
    if any(p.period.end == latest.period.end and (p.value != latest.value or p.unit != currency) for p in quotes):
        return None, "Conflicting prices on the same date"
    return latest, None


def classify(brief: ResearchBrief, rows: list[Row], version: int = 3) -> tuple[str, str, Method | None, Method | None]:
    sector = profile(brief)
    name = sector.name if sector else ""
    industry = f"{brief.industry or ''} {brief.sector or ''}".lower()
    if re.search(r"insurance|insurer|\breits?\b|real estate investment trust|conglomerate", industry):
        return "Specialized", "Sector-specific asset or segment valuation inputs required", None, None
    if version >= 3 and name in {"Banking", "NBFC"}:
        return name, "Lending operations depend on equity capital and returns on book", "Residual income", "Justified P/B"
    if not rows or not any(key in rows[0] for key in ("Net income", "Diluted EPS", "Common earnings")):
        return "Unclassified", "Latest annual earnings unavailable", None, None
    if any(rows[0][key].value <= 0 for key in ("Net income", "Common earnings", "Diluted EPS") if key in rows[0]):
        return "Nonpositive earnings", "Latest annual earnings do not support a price estimate", None, None
    if name in {"Banking", "NBFC"}:
        return name, "Lending operations depend on equity capital and returns on book", "Residual income", "Justified P/B"
    if name in {"Semiconductors", "Automobiles", "Oil and gas"} or re.search("steel|mining|metals|commodit", industry):
        return "Cyclical", "Normalize earnings across annual periods to reduce cycle sensitivity", "Normalized P/E", "FCFE DCF"
    if not industry.strip() or ("financial services" in industry and not name):
        return "Unclassified", "Operating company classification needs verified industry data", None, None
    if len(rows) < 3:
        return "Short history", "Need three consecutive annual statements", None, None
    recent = rows[:3]
    if all("Free cash flow" in r and r["Free cash flow"].value > 0 for r in recent) and (
            max(r["Free cash flow"].value for r in recent) <= 3*min(r["Free cash flow"].value for r in recent)):
        return "Cash generating", "Three positive annual free cash flows, subject to FCFE stability", "FCFE DCF", "Normalized P/E"
    if all("Common dividends paid" in r and r["Common dividends paid"].value < 0 for r in recent):
        return "Dividend payer", "Recurring payouts with weak cash flow coverage data", "Dividend discount", "Normalized P/E"
    return "Comparisons only", "Insufficient recurring cash flow or dividend history", None, None


def _growth(values: list[D]) -> D | None:
    if len(values) < 2 or min(values) <= 0:
        return None
    return (values[0]/values[-1]) ** (D(1)/(len(values)-1)) - 1


def valid_benchmark(point: ReportMetric, anchor: date, peer: bool) -> bool:
    if not point.period or point.period.label != "benchmark" or point.unit != "x":
        return False
    values = point.operands
    if len(values) < 3 or min(values.values()) <= 0 or median(values.values()) != point.value:
        return False
    if peer:
        return point.period.end == anchor and len({k.strip().casefold() for k in values}) == len(values)
    if len(values) != 20 or not 0 <= (anchor - point.period.end).days <= 155:
        return False
    try:
        dates = sorted(date.fromisoformat(key) for key in values)
    except ValueError:
        return False
    return dates[-1] == point.period.end and all(75 <= (b-a).days <= 110 for a,b in zip(dates,dates[1:]))


_FIELD_DISPUTE = re.compile(
    r"Different (\S+) values for (.+?) for the period ending (\d{4}-\d{2}-\d{2})"
    r"(?:\. Reporting bases differ or are unspecified\. Do not combine these observations)?"
)
_CASH_FIELDS = {"Free cash flow", "Operating cash flow", "Capital expenditure"}
_EARNINGS_FIELDS = {"Net income", "Common earnings", "Trailing P/E", "Trailing EPS"}


def _review_inputs(report: FinalReport) -> tuple[list[ReportMetric], list[EvidenceConflict]]:
    """Scope identifiable disputes to their fields. Unknown disputes still block whole records."""
    excluded: dict[str, set[str]] = {}
    unresolved = []
    for conflict in report.conflicts:
        ids = set(conflict.evidence_ids)
        text = " ".join(conflict.description.split())
        match = _FIELD_DISPUTE.fullmatch(text)
        if match:
            unit, field, end = match.groups()
            if field in {"Quote price", "Unadjusted closing price"}:
                unresolved.append(conflict)
                continue
            rows = [p for p in report.metrics if p.evidence_id in ids and p.metric == field
                    and p.unit == unit and p.period and p.period.end.isoformat() == end]
            if {p.evidence_id for p in rows} != ids or len({p.value for p in rows}) < 2:
                unresolved.append(conflict)
                continue
            for eid in ids:
                rejected = excluded.setdefault(eid, set())
                rejected.add(field)
                if field in _CASH_FIELDS:
                    rejected.update(_CASH_FIELDS)
                if field in _EARNINGS_FIELDS:
                    rejected.update(_EARNINGS_FIELDS)
                if field in SHARE_INPUTS:
                    rejected.update(SHARE_INPUTS | {"Diluted EPS", "Book value per share"})
            continue
        # A warning about comparing TTM multiples with annual earnings does not
        # contest the recorded share price or book value. Release only these fields.
        if (re.search(r"\btrailing P/E\b", text, re.I)
                and re.search(r"\b(?:FY\s*\d{4}|annual)\b.*\bnet income\b", text, re.I)
                and re.search(r"\b(?:TTM|trailing basis)\b", text, re.I)
                and re.search(r"\b(?:blend|blended|combine|combined|comparable|comparability)\b", text, re.I)
                and not re.search(r"price|quote|book|P/B|share count|currency|listing|ticker|restat|split", text, re.I)):
            for eid in ids:
                excluded.setdefault(eid, set()).update(
                    p.metric for p in report.metrics if p.evidence_id == eid
                    and p.metric not in {"Quote price", "Book value per share", "Price / book"}
                )
            continue
        unresolved.append(conflict)

    def safe(p: ReportMetric) -> bool:
        if not excluded.keys().isdisjoint(p.input_evidence_ids):
            return False
        if p.evidence_id not in excluded:
            return True
        return p.kind == "observed" and p.metric not in excluded[p.evidence_id]

    return [p for p in report.metrics if safe(p)], unresolved


def _relative_reference(brief: ResearchBrief, points: list[ReportMetric],
                        quote: ReportMetric) -> MultipleReference | None:
    """Reprice today's per-share input at one matched distribution of multiples."""
    sector = profile(brief)
    lender = sector and sector.name in {"Banking", "NBFC", "Insurance"}
    bases = ("Price / book", "Trailing P/E") if lender else ("Trailing P/E", "Price / book")
    snapshot = [p for p in points if p.kind == "observed" and p.period == quote.period]
    for basis in bases:
        values = [p for p in snapshot if p.metric == BASES[basis]]
        if len({(p.value, p.unit) for p in values}) != 1:
            continue
        amount = next((p for p in values if p.evidence_id == quote.evidence_id), None)
        if not amount or amount.unit != f"{quote.unit}/share" or amount.value <= 0:
            continue
        if any(p.unit != "x" or abs(p.value * amount.value / quote.value - 1) > D(".05")
               for p in snapshot if p.metric == basis):
            continue
        for group in ("5-year median", "Peer median"):
            candidates = [p for p in points if p.metric == f"{group} · {basis}"
                          and valid_benchmark(p, quote.period.end, group == "Peer median")]
            if not candidates:
                continue
            latest = max(candidates, key=lambda p: (p.period.end, p.metric_id))
            if any(p.period.end == latest.period.end and p.operands != latest.operands for p in candidates):
                continue
            upper = quantiles(latest.operands.values(), n=4, method="inclusive")[2]
            return MultipleReference(
                input_ref=amount.metric_id, benchmark_ref=latest.metric_id,
                median_price=amount.value * latest.value,
                upper_price=amount.value * upper if upper > latest.value else None,
            )
    return None


def _last_close(points: list[ReportMetric], brief: ResearchBrief) -> ReportMetric | None:
    closes = [p for p in points if p.metric == "Unadjusted closing price" and p.kind == "observed"
              and p.price_basis == "session_close" and p.period.label == "daily"
              and 0 <= (brief.as_of-p.period.end).days <= 7]
    if not closes:
        return None
    latest = max(closes, key=lambda p: (p.period.end, p.metric_id))
    if latest.value <= 0 or latest.unit != brief.currency:
        return None
    if any(p.period.end == latest.period.end and (p.value != latest.value or p.unit != latest.unit)
           for p in closes):
        return None
    return latest


def valuation_view(report: FinalReport) -> ValuationView | None:
    """Supplement an incomplete report at read time without rewriting its original V4 inputs."""
    original = report.valuation_v2
    if original and (original.version != 4 or (original.primary and original.quote_ref)):
        return None
    # A missing specialist section should not erase an independently observed
    # market price. Preserve older reports that already carry their own scenarios.
    if not original and (report.equity_ranges or report.valuation_assessment
                         or any(p.kind == "scenario" for p in report.metrics)):
        return None
    points, unresolved = _review_inputs(report)
    scoped = len(unresolved) != len(report.conflicts)
    if not original or scoped:
        v = evaluate(report.brief, report.evidence, unresolved, points, report.limitations)
    else:
        v = original
    if original and original.primary and v.primary != original.primary:
        return None
    notes = list(v.exclusions)
    if scoped:
        notes.append("Only separate, directly recorded inputs were retained from disputed records. "
                     "The conflicts remain in the evidence register.")
    comparison = None
    closing_ref = None
    refs = list(v.references)
    if not v.primary and not v.check:
        records = {e.evidence_id: e for e in report.evidence}
        blocked = {eid for issue in unresolved for eid in issue.evidence_ids}
        eligible = _eligible(report.brief, points, records, blocked)
        quote = next((p for p in eligible if p.metric_id == v.quote_ref), None)
        if quote:
            with localcontext() as ctx:
                ctx.prec = 34
                comparison = _relative_reference(report.brief, eligible, quote)
            if comparison:
                refs.extend([comparison.input_ref, comparison.benchmark_ref])
        elif (v.quote_reason == "No confirmed quote within seven days"
              and not any(p.metric == "Quote price" and p.evidence_id in blocked for p in report.metrics)):
            close = _last_close(eligible, report.brief)
            if close:
                closing_ref = close.metric_id
                refs.append(closing_ref)
    data = v.model_dump()
    data.update(references=list(dict.fromkeys(refs)), exclusions=notes)
    return ValuationView(**data, comparison=comparison, closing_ref=closing_ref)


class Inputs:
    def __init__(self, rows: list[Row], points: list[ReportMetric], cutoff: date,
                 policy: RatePolicy | None, quote: ReportMetric | None, version: int = 2):
        self.version = version
        self.rows = rows
        self.points = points
        self.cutoff = cutoff
        self.policy = policy
        self.quote = quote
        self.refs: list[str] = []
        self.notes: list[str] = []
        self.confidence: list[str] = []
        self.bridge: list[CashBridge] = []
        self.initial_roe = self.peer_roe = None

    def read(self, key: str, count: int = 3) -> list[D]:
        if len(self.rows) < count or any(key not in row for row in self.rows[:count]):
            raise Ineligible(f"Need {count} consecutive annual observations of {key}")
        points = [row[key] for row in self.rows[:count]]
        self.refs.extend(p.metric_id for p in points)
        return [p.value for p in points]

    def benchmark(self) -> Estimate:
        count = 0
        for row in self.rows:
            if "Diluted EPS" not in row:
                break
            count += 1
        if count < 3:
            raise Ineligible("Need three or more years of comparable diluted EPS")
        eps = self.read("Diluted EPS", count)
        if self.version == 4 and all(x > y for x, y in zip(eps, eps[1:])):
            self.confidence.append("Normalized P/E has low confidence. EPS rose every year, so its average lags recent earnings.")
        anchor = self.quote.period.end if self.quote else self.cutoff
        for name in (PE_HISTORY, PE_PEERS):
            choices = []
            for p in self.points:
                if p.metric == name and valid_benchmark(p, anchor, name == PE_PEERS):
                    choices.append(p)
            if choices:
                latest = max(choices, key=lambda p: (p.period.end, p.metric_id))
                if any(p.period == latest.period and _material(p.value, latest.value) for p in choices):
                    raise Ineligible("Conflicting benchmark multiples")
                self.refs.append(latest.metric_id)
                if count < 5:
                    self.notes.append(f"Only {count} years of EPS available. May omit part of the cycle.")
                return normalized_price(eps, list(latest.operands.values()), name)
        raise Ineligible("No eligible five-year or peer median trailing P/E")

    def rate(self, policy: RatePolicy) -> D:
        for name in ("Provider beta", "Beta"):
            candidates = [p for p in self.points if p.metric == name and p.unit == "x" and p.period
                          and 0 <= (self.cutoff-p.period.end).days <= 30 and 0 < p.value <= 5]
            if candidates:
                p = max(candidates, key=lambda x: (x.period.end, x.metric_id))
                if any(x.period == p.period and _material(x.value, p.value) for x in candidates):
                    raise Ineligible("Conflicting estimates of beta")
                self.refs.append(p.metric_id)
                self.notes.append(f"Ke = risk-free rate + {name} {p.value:.3f} x total ERP. No additional country spread.")
                return policy.rf + p.value * policy.erp
        raise Ineligible("Missing recent positive beta")

    def sustainable(self) -> tuple[D, D, D]:
        equities = self.read("Common equity")
        income = self.read("Common earnings", 2)
        payouts = self.read("Common dividends paid", 1 if self.version >= 3 else 2)
        if min(equities + income) <= 0 or any(not 0 <= -p <= n for p, n in zip(payouts, income)):
            raise Ineligible("Need positive common equity, profit and sustainable dividend payments")
        returns = [2*n/(equities[i]+equities[i+1]) for i, n in enumerate(income)]
        retention = 1 + payouts[0]/income[0]
        sustainable = returns[0] * retention
        self.notes.append(f"Latest ROE {returns[0]:.2%} x retention {retention:.2%} supports {sustainable:.2%} growth.")
        return returns[0], mean(returns), sustainable

    def estimate(self, method: Method, cyclical: bool) -> Estimate:
        if method == "Normalized P/E":
            return self.benchmark()
        policy = self.policy
        if policy is None:
            raise Ineligible("No dated cost-of-equity assumptions for this currency and date")
        if method in {"Residual income", "Justified P/B"}:
            roe, long_roe, growth = self.sustainable()
            shares = self.read("Ordinary shares", 1)[0]
            if shares <= 0:
                raise Ineligible("Nonpositive ordinary shares")
            book = self.read("Common equity", 1)[0]/shares
            rate = self.rate(policy)
            if self.version == 3:
                ceiling = long_roe * growth / roe
                self.notes.append(
                    f"Terminal book growth capped at two-year ROE times latest retention ({ceiling:.2%}). "
                    "Each forecast year's growth is limited by its return on equity."
                )
                policy = policy.model_copy(update={"terminal": min(policy.terminal, ceiling)})
            return intrinsic(method, book, "Common equity / period-end shares. ROE fades to two-year mean.",
                             growth, rate, policy, roe, long_roe, constrain_book=self.version == 3)
        if method == "Dividend discount":
            shares = self.read("Basic average shares")
            payouts = self.read("Common dividends paid")
            profits = self.read("Net income")
            if min(shares) <= 0 or any(not 0 < -p <= n for p, n in zip(payouts, profits)):
                raise Ineligible("Common dividends must be covered by earnings")
            amounts = [-p/s for p, s in zip(payouts, shares)]
            if max(amounts) > min(amounts)*D("1.5") or amounts != sorted(amounts, reverse=True):
                raise Ineligible("Unstable dividends or possible special distribution")
            basis = "Annual dividend proxy from common cash payments / basic average shares"
        else:
            missing = [key for key in ("Free cash flow", "Net borrowing", "Diluted average shares")
                       if len(self.rows) < 3 or any(key not in r for r in self.rows[:3])]
            if missing:
                raise Ineligible("Need three annual periods of " + ", ".join(missing))
            shares = self.read("Diluted average shares")
            if min(shares) <= 0:
                raise Ineligible("Nonpositive diluted share count")
            amounts = [(f+b)/s for f, b, s in zip(self.read("Free cash flow"), self.read("Net borrowing"), shares)]
            if min(amounts) <= 0 or not cyclical and max(amounts) > 3*min(amounts):
                raise Ineligible("FCFE is nonpositive or too unstable for this model")
            basis = "(Free cash flow + net borrowing) / diluted average shares"
        changes = [a/b-1 for a,b in zip(amounts, amounts[1:])]
        smooth = max(changes)-min(changes) <= D(".10")
        average = cyclical or not smooth
        start = mean(amounts) if average else amounts[0]
        growths = [_growth(amounts)]
        for key in ("Revenue", "Diluted EPS", "Free cash flow"):
            if all(key in row for row in self.rows[:3]):
                growths.append(_growth(self.read(key)))
        growth = median(x for x in growths if x is not None)
        try:
            _, _, sustainable = self.sustainable()
            growth = min(growth, sustainable)
        except Ineligible as exc:
            self.notes.append(f"ROE x retention check unavailable. {exc}")
        rate = self.rate(policy)
        if self.version == 4:
            self.notes.append(f"Median historical growth after any retention limit {growth:.3%}. Initial cap {policy.growth_cap:.1%}.")
            return cash_model(method, start, ("Three-year mean. " if average else "Latest year. ") + basis,
                              min(growth, policy.growth_cap), rate, policy)
        return intrinsic(method, start, ("Three-year mean. " if average else "Latest year. ") + basis,
                         growth, rate, policy)


def evaluate(brief: ResearchBrief, evidence: list[Evidence], conflicts: list[EvidenceConflict],
             metrics: list[ReportMetric], limitations: list[ReportLimitation], *, version: Literal[2, 3, 4] = 4) -> ValuationV2:
    with localcontext() as ctx:
        ctx.prec = 34
        return _evaluate(brief, evidence, conflicts, metrics, limitations, version=version)


def _eligible(brief: ResearchBrief, metrics: list[ReportMetric], records: dict[str, Evidence],
              blocked: set[str]) -> list[ReportMetric]:
    return [p for p in metrics if p.evidence_id in records and p.evidence_id not in blocked
            and blocked.isdisjoint(p.input_evidence_ids) and p.kind in {"observed", "derived"}
            and p.period and p.period.end <= brief.as_of and abs(p.value.adjusted()) <= 24
            and records[p.evidence_id].source.listing == brief.ticker
            and records[p.evidence_id].available_by(brief.as_of)]


PUBLISHED_VALUE = "Published fair value"
FAIR_VALUE_PUBLISHERS = {
    "morningstar.com": "Morningstar",
    "morningstar.in": "Morningstar India",
    "simplywall.st": "Simply Wall St",
}


def publication_provider(url: str) -> str | None:
    """Accept editorial articles only, excluding portfolios, community estimates and redirects."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").removeprefix("www.")
        if (parts.scheme != "https" or parts.port not in (None, 443) or parts.username is not None
                or any(c.isspace() or c == "\\" for c in url)):
            return None
    except ValueError:
        return None
    path = parts.path.lower()
    if host == "simplywall.st" and not re.fullmatch(r"/stocks/[\w/-]+/news/[\w-]+/?", path):
        return None
    if host.startswith("morningstar.") and not path.startswith(("/stocks/", "/posts/", "/articles/")):
        return None
    return FAIR_VALUE_PUBLISHERS.get(host)


def published_reference(brief: ResearchBrief, records: dict[str, Evidence],
                        points: list[ReportMetric]) -> ReportMetric | None:
    valid = []
    for p in points:
        if (p.metric != PUBLISHED_VALUE or p.kind != "observed" or p.unit != f"{brief.currency}/share"
                or p.period.label != "publication" or p.value <= 0):
            continue
        record = records[p.evidence_id]
        src = record.source
        stamp = src.published_at
        if (not stamp or not src.url or publication_provider(str(src.url)) != src.name
                or stamp > src.retrieved_at or stamp.astimezone(timezone.utc).date() != p.period.end
                or not 0 <= (brief.as_of-p.period.end).days <= 90):
            continue
        if any(o.metric == p.metric and o.value == p.value and o.unit == p.unit and o.period == p.period
               for o in record.observations):
            valid.append(p)
    if not valid:
        return None
    latest = max(p.period.end for p in valid)
    same_day = [p for p in valid if p.period.end == latest]
    if len({p.value for p in same_day}) > 1:
        return None
    return min(same_day, key=lambda p: p.metric_id)


def _quarter_order_only(description: str) -> bool:
    """Scope a claim-level ordering error without overriding any value or basis dispute."""
    text = " ".join(description.casefold().split())
    if not re.match(r"^(?:fundamental|valuation|risk) claim (?:reverses chronology|misorders quarters):", text):
        return False
    if len(set(re.findall(r"\bq[1-4]\s*(?:fy)?\d{4}\b", text))) < 2:
        return False
    if not re.search(r"\b(precedes|follows|before|after)\b", text):
        return False
    if re.search(r"mismatch|restat|disagree|conflict|incorrect|different|inconsisten|disput|basis|currency", text):
        return False
    # An unsupported secondary line may be named alongside the chronology error.
    # Never exempt annual model fields called into question in the same note.
    if "annual" in text:
        assertion = re.search(r"annual (?:evidence|statement) reports only [^,]+, not (.+)$", text)
        if not assertion:
            return False
        return bool(re.fullmatch(r"(?:the stated )?interest expense(?: [a-z]{3})? [\d.,/ bnmk]+", assertion[1]))
    return True


def _evaluate(brief: ResearchBrief, evidence: list[Evidence], conflicts: list[EvidenceConflict],
              metrics: list[ReportMetric], limitations: list[ReportLimitation], *, version: Literal[2, 3, 4] = 4) -> ValuationV2:
    currency = brief.currency or ""
    blocked: set[str] = set()
    narrative: set[str] = set()
    for conflict in conflicts:
        if version >= 3 and _quarter_order_only(conflict.description):
            narrative.update(conflict.evidence_ids)
        else:
            blocked.update(conflict.evidence_ids)
    records = {e.evidence_id: e for e in evidence}
    points = _eligible(brief, metrics, records, blocked)
    if narrative:
        allowed = ANNUAL - {"Interest coverage"}
        points = [p for p in points if p.evidence_id not in narrative or (
            p.metric in allowed and p.period.label == "annual" and p.kind == "observed"
            and any(o.metric == p.metric and o.value == p.value and o.unit == p.unit and o.period == p.period
                    for o in records[p.evidence_id].observations)
        )]
    rows, notes = statements(points, records, brief.as_of, currency)
    if narrative:
        notes.append("Quarterly chronology disputed. Only independently recorded annual inputs retained from those records.")
    quote, reason = comparable_quote(points, brief.as_of, currency, limitations)
    category, why, primary, check = classify(brief, rows, version)
    policy = policy_for(currency, brief.as_of)
    inputs = Inputs(rows, points, brief.as_of, policy, quote, version)
    if version == 4 and len(rows) < 3:
        inputs.confidence.append("Fewer than three consecutive annual statements.")
    if version == 4 and primary == "FCFE DCF":
        inputs.bridge = cash_bridge(inputs, records, currency)
    if blocked:
        notes.append("Disputed source records excluded before model selection")
    if rows and rows[0] and not (version == 4 and primary == "Residual income"):
        source = records[next(iter(rows[0].values())).evidence_id].source
        inputs.notes.append(f"{source.name} | {source.reporting_basis or 'basis unspecified'} | consecutive annual periods")
        inputs.refs.extend(p.metric_id for row in rows[:3] for k,p in row.items()
                           if k in {"Net income", "Common earnings", "Free cash flow", "Diluted EPS"})
    if quote:
        inputs.refs.append(quote.metric_id)
    def run(method: Method | None) -> Estimate | None:
        if not method:
            return None
        try:
            if version == 4 and method == "Residual income":
                return bank_estimate(inputs, records, currency)
            if version == 4 and method == "Justified P/B":
                if not main:
                    raise Ineligible("Needs a valid residual income scenario set")
                base = main.base
                multiple = (base.roe-base.terminal)/(base.rate-base.terminal)
                if multiple <= 0:
                    raise Ineligible("Nonpositive justified multiple")
                from app.tools.price_models import Scenario
                return Estimate(method=method, starting_value=main.starting_value, starting_basis=main.starting_basis,
                                formula="Book per share × (base terminal ROE − g) / (Ke − g)",
                                base=Scenario(price=main.starting_value*multiple, multiple=multiple,
                                              roe=base.roe, rate=base.rate, terminal=base.terminal),
                                bear=None, bull=None)
            result = inputs.estimate(method, category == "Cyclical")
            if version == 4 and method == "Normalized P/E":
                checked_cases(result.bear, result.base, result.bull)
            return result
        except Ineligible as exc:
            notes.append(f"{method} unavailable. {exc}")
            return None
    main = run(primary)
    secondary = run(check)
    fair = main.base.price if main else None
    high = main.bull.price if main and main.bull and main.bull.price > fair else None
    published = published_reference(brief, records, points) if version >= 3 and not main else None
    if published:
        inputs.refs.append(published.metric_id)
    implied = implied_assumption(main, quote.value) if version == 4 and main and quote else None
    if quote and version == 4 and main and main.method == "FCFE DCF" and implied is None:
        notes.append("Market-implied growth outside the −99% to 500% search interval")
    if version == 4:
        inputs.confidence.extend(note.reason for note in limitations if note.item == "Valuation filing")
        if not main:
            inputs.confidence.append("No eligible primary estimate. " + (notes[-1] if notes else why))
        if primary == "FCFE DCF" and not any(x.interim for x in inputs.bridge):
            inputs.confidence.append("No complete recent interim FCFE breakdown. Annual inputs only.")
        if any("Dated filing fallback" in (records[p.evidence_id].source.reference or "")
               for p in points if p.metric_id in inputs.refs):
            inputs.notes.append("Provider coverage supplemented by a dated issuer filing.")
    margins = tuple(fair*(100-i)/100 for i in range(51)) if version == 4 and fair and quote else ()
    return ValuationV2(margin_prices=margins, implied=implied, confidence_notes=tuple(inputs.confidence), cash_bridge=tuple(inputs.bridge),
                       initial_roe=inputs.initial_roe, peer_roe=inputs.peer_roe,
                       published_ref=published.metric_id if published else None, version=version, as_of=brief.as_of, currency=brief.currency, category=category, reason=why,
                       primary_method=primary, check_method=check, primary=main, check=secondary,
                       policy=policy, quote_ref=quote.metric_id if quote else None, quote_reason=reason,
                       fair=fair, attractive=fair*D(".80") if fair else None, expensive=high,
                       disagreement=bool(fair and secondary and abs(secondary.base.price/fair-1) > D(".25")),
                       references=list(dict.fromkeys(inputs.refs)), exclusions=notes,
                       assumptions=list(dict.fromkeys(inputs.notes)))


def cash_bridge(inputs: Inputs, records: dict[str, Evidence], currency: str) -> list[CashBridge]:
    """Reconcile FCFE to its statement, including fields omitted by earlier report projections."""
    series = []
    prior = None
    for row in reversed(inputs.rows[:3]):
        if not {"Free cash flow", "Net borrowing", "Diluted average shares"} <= row.keys():
            prior = None
            continue
        point = row["Free cash flow"]
        components = {o.metric:o.value for o in records[point.evidence_id].observations
                      if o.period == point.period and o.unit == currency}
        operating = components.get("Operating cash flow")
        expense = components.get("Capital expenditure")
        capex = abs(expense) if expense is not None else None
        debt = row["Net borrowing"].value
        shares = row["Diluted average shares"].value
        if shares <= 0:
            continue
        flags = []
        free = point.value
        if operating is not None and capex is not None:
            if _material(free, operating-capex):
                flags.append("Reported FCF differs from operating cash flow less capex")
            if operating > 0 and capex/operating > D(".6"):
                flags.append("Capex consumed over 60% of operating cash flow")
            if prior and prior.capex and abs(capex/prior.capex-1) > D(".30"):
                flags.append("Capex changed more than 30% year over year")
            if prior and prior.operating is not None and (operating-prior.operating)*(
                    free+debt-prior.free_cash-prior.borrowing) < 0:
                flags.append("Operating cash flow and FCFE moved in opposite directions")
        if free and abs(debt/free) > D(".20"):
            flags.append("Net borrowing exceeded 20% of free cash flow in magnitude")
        inputs.refs.extend(p.metric_id for p in inputs.points if p.evidence_id == point.evidence_id
                           and p.metric in {"Capital expenditure", "Operating cash flow"} and p.unit == currency)
        prior = CashBridge(end=point.period.end, interim=False, operating=operating, capex=capex,
                           borrowing=debt, diluted=shares, free_cash=free, per_share=(free+debt)/shares,
                           flags=tuple(flags))
        series.append(prior)
    last = max((row.end for row in series), default=date.min)
    groups = {}
    for p in inputs.points:
        if (inputs.cutoff-p.period.end).days > 155 or p.period.end <= last or p.period.label not in {"interim", "quarterly"}:
            continue
        name = p.metric.removeprefix("Interim ").lower()
        key = {"capex":"capital expenditure","diluted shares":"diluted average shares"}.get(name,name)
        if key in {"operating cash flow","capital expenditure","diluted average shares","net borrowing"}:
            if p.unit == ("shares" if key == "diluted average shares" else currency):
                groups.setdefault((p.period.end,p.evidence_id), {})[key] = p
    for (day, _), group in sorted(groups.items(), reverse=True):
        if len(group) != 4 or group["diluted average shares"].value <= 0:
            continue
        operating = group["operating cash flow"].value
        capex = abs(group["capital expenditure"].value)
        debt = group["net borrowing"].value
        shares = group["diluted average shares"].value
        inputs.refs.extend(p.metric_id for p in group.values())
        series.append(CashBridge(end=day, interim=True, operating=operating, capex=capex,
                                 borrowing=debt, diluted=shares, free_cash=operating-capex,
                                 per_share=(operating-capex+debt)/shares,
                                 flags=("Interim period only. Excluded from annual growth and starting cash flow.",)))
        break
    return series


def bank_estimate(inputs: Inputs, records: dict[str, Evidence], currency: str) -> Estimate:
    if not inputs.policy:
        raise Ineligible("No dated cost-of-equity policy")
    rate = inputs.rate(inputs.policy)
    relevant = {"Annualized YTD ROE", "Interim book value per share", "Common equity",
                "Ordinary shares", "Common earnings", "Common dividends paid", "YTD profit",
                "YTD dividends paid", "First quarter PAT", "Second quarter PAT"}
    groups = {}
    for p in inputs.points:
        if p.metric not in relevant:
            continue
        source = records[p.evidence_id].source
        basis = source.reporting_basis or "unspecified"
        if p.unit not in {currency, currency+"/share", "fraction", "shares"}:
            continue
        if p.period.label not in {"annual","quarterly","interim"}:
            continue
        # Only combine issuer disclosures tied to the exact YTD interval and accounting basis.
        name = source.name
        if (p.period.label == "interim" and p.period.start and basis != "unspecified"):
            name = f"{source.listing} disclosures from {p.period.start}"
        key = (name, basis, p.period.label, p.period.end)
        group = groups.setdefault(key, {})
        if p.metric in group and _material(p.value, group[p.metric].value):
            raise Ineligible(f"Conflicting {p.metric} on the same reporting basis")
        group[p.metric] = p

    def read(row, name, unit=currency):
        point = row.get(name)
        if point is None or point.unit != unit:
            return None
        return point.value

    def book_value(row):
        reported = read(row, "Interim book value per share", currency+"/share")
        if reported is not None:
            return reported
        equity, shares = read(row,"Common equity"), read(row,"Ordinary shares","shares")
        if equity is not None and shares and shares > 0:
            return equity/shares
        return None

    def retain(row, keys):
        inputs.refs.extend(row[key].metric_id for key in sorted(keys) if key in row)

    candidates = []
    for (name, basis, label, day), row in groups.items():
        if label not in {"interim", "quarterly"} or basis == "unspecified" or (inputs.cutoff-day).days > 155:
            continue
        point = row.get("Annualized YTD ROE")
        book = book_value(row)
        if not point or point.kind != "observed" or point.unit != "fraction" or book is None:
            continue
        start = point.period.start
        if not start or not 75 <= (day-start).days <= 280:
            continue
        if any(row[k].period.start != start for k in ("YTD profit", "YTD dividends paid") if k in row):
            continue
        pat = read(row,"YTD profit")
        paid = read(row,"YTD dividends paid")
        if pat is not None:
            for (_, other_basis, frequency, _), quarter in groups.items():
                if frequency != "quarterly" or other_basis != basis:
                    continue
                for metric in ("First quarter PAT", "Second quarter PAT"):
                    item = quarter.get(metric)
                    if item and item.unit == currency and item.period.start and start <= item.period.start <= item.period.end <= day:
                        if metric in row and row[metric].value != item.value:
                            raise Ineligible("Conflicting same-basis quarter profits")
                        row[metric] = item
            first, second = row.get("First quarter PAT"), row.get("Second quarter PAT")
            if first and second and (first.period.start != start or second.period.end != day
                                     or (second.period.start-first.period.end).days != 1
                                     or pat != first.value + second.value):
                raise Ineligible("Quarter profits do not reconcile to reported YTD profit")
        retention = 1-paid/pat if pat and pat>0 and paid is not None and 0 <= paid <= pat else None
        candidates.append((day, 2, name, basis, point.value, book, retention, [row], start))

    annual = [(key, row) for key,row in groups.items() if key[2]=="annual"]
    for (name,basis,_,day), row in annual:
        equity = read(row,"Common equity")
        if equity is None or equity <= 0 or (inputs.cutoff-day).days > 475:
            continue
        prior = [read(old,"Common equity") for (n,b,_,d),old in annual
                 if n==name and b==basis and 350 <= (day-d).days <= 380]
        earnings = read(row,"Common earnings")
        book = book_value(row)
        if len(prior)==1 and prior[0] and prior[0]>0 and earnings is not None and book is not None:
            paid = read(row,"Common dividends paid")
            retention = 1+paid/earnings if earnings>0 and paid is not None and 0 <= -paid <= earnings else None
            previous = next(old for (n,b,_,d),old in annual if n==name and b==basis and 350 <= (day-d).days <= 380)
            candidates.append((day,0,name,basis,2*earnings/(equity+prior[0]),book,retention,[row,previous],None))
        if basis == "unspecified":
            continue
        quarters = sorted((d,q) for (n,b,l,d),q in groups.items()
                          if n==name and b==basis and l=="quarterly" and day < d)
        used = []
        total = D(0)
        last = day
        for d,q in quarters[:3]:
            net = read(q,"Common earnings")
            end_equity = read(q,"Common equity")
            if not 75 <= (d-last).days <= 105 or net is None or not end_equity or end_equity <= 0:
                break
            used.append(q)
            total += net
            last = d
            if book_value(q) is None or (inputs.cutoff-d).days > 155:
                continue
            payouts = [read(item,"Common dividends paid") for item in used]
            retention = None
            if total>0 and all(x is not None and x <= 0 for x in payouts) and -sum(payouts)<=total:
                retention = 1+sum(payouts)/total
            from datetime import timedelta
            candidates.append((d,1,name,basis,8*total/len(used)/(equity+end_equity),book_value(q),
                               retention,[row,*used],day+timedelta(days=1)))
    if not candidates:
        raise Ineligible("Need matching book value and reported YTD or comparable annual earnings and equity")
    day, rank, name, basis, roe, book, retention, rows, start = max(candidates,key=lambda x:(x[0],x[1],x[2]))
    for row in rows:
        retain(row, {"Common earnings","Common equity","Common dividends paid","Ordinary shares",
                     "Annualized YTD ROE","Interim book value per share","YTD profit","YTD dividends paid",
                     "First quarter PAT","Second quarter PAT"})
    label = ("Annual ROE","Derived annualized YTD ROE","Reported annualized YTD ROE")[rank]
    if rank == 2:
        name = records[rows[0]["Annualized YTD ROE"].evidence_id].source.name
    inputs.notes.append(f"{label} {roe:.4%} · {start or 'year'} to {day} · {name} · {basis}. Book per share {book:.4f}.")
    inputs.initial_roe = roe
    if rank == 0:
        inputs.confidence.append("No comparable interim ROE and book value. Using annual earnings and average equity.")
    if rank == 1:
        inputs.confidence.append("Reported YTD ROE missing. Annualized from consecutive quarterly earnings.")
    if basis == "unspecified":
        inputs.confidence.append("Reporting basis unspecified. Only the same provider’s annual series is used.")
    if retention is None:
        growth = inputs.policy.terminal
        inputs.confidence.append("Retention could not be verified. Currency growth assumption used.")
    else:
        growth = max(D(0),min(inputs.policy.terminal,roe*retention))
        inputs.notes.append(f"Retention {retention:.4%} based on period cash dividends and earnings. Growth limited by ROE × retention.")
    inputs.notes.append(f"Constant book growth {growth:.4%} in every case. Unadjusted Ke {rate:.4%}.")
    peers = {}
    for p in inputs.points:
        if (p.metric.startswith("Peer annualized ROE · ") and p.period.end == day and p.period.start == start
                and p.unit == "fraction" and (records[p.evidence_id].source.reporting_basis or "unspecified") == basis):
            code = p.metric.split(" · ")[1]
            source = records[p.evidence_id].source
            if not code or code == source.listing or code != source.issuer_id or not source.url:
                continue
            if basis == "unspecified" and source.name != name:
                continue
            if code in peers and peers[code].value != p.value:
                raise Ineligible("Conflicting peer returns on equity")
            peers[code] = p
    if len(peers)>=3:
        inputs.peer_roe = median(p.value for p in peers.values())
        inputs.refs.extend(p.metric_id for p in peers.values())
        inputs.notes.append(f"Peer median ROE {inputs.peer_roe:.4%}. " +
                            ", ".join(f"{key} {p.value:.4%}" for key,p in sorted(peers.items())))
        if roe < rate and inputs.peer_roe < rate:
            inputs.notes.append("Peer median below Ke. Unadjusted Ke sets the bull ROE floor.")
    else:
        inputs.confidence.append("Fewer than three comparable peer ROEs. " + (
            "Bull ROE capped at unadjusted Ke." if roe < rate else
            "Latest ROE already exceeds or equals Ke, so it sets the bull ROE."))
    return residual_model(book,roe,rate,growth,inputs.peer_roe)
