"""Editorial rules for new publications and exports. Original audit records remain intact."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal

from app.agents.derived_insights import ANNUAL, QUARTER, QUOTE, _Inputs
import re

from app.models.publication_format import day, money, pct
from app.models.schemas import DerivedInsight, FinalReport, Publication, ReportMetric

_MACHINE = re.compile(
    r"\b(?:workflow|provider returned|model (?:failed|could not)|tool calls?|rate.limit|"
    r"token (?:limit|budget|allowance)|insufficient eligible|unsupported claim|"
    r"evidence supports \d+ of|research (?:is incomplete|coverage)|"
    r"omitted from|lacked sufficient evidence for inclusion|structured_summary|"
    r"insufficient evidence for inclusion|verify missing|the news review failed|"
    r"technical coverage is partial|(?:news|research) coverage (?:is|are) partial|"
    r"the available evidence is too limited|no validated figures|no usable findings|"
    r"the company feed establishes|the report (?:omits|lacks)|"
    r"(?:specialist|agent) (?:failed|returned)|data (?:was|were) not supplied)\b", re.I
)
_ABSENT_PRICE = re.compile(
    r"\b(?:missing|absent|unavailable|not (?:supplied|provided|available|stated)|"
    r"undetermined|no (?:FCFE |DCF |intrinsic )?(?:DCF|fair value|valuation))\b", re.I
)
_PRICE = re.compile(r"\b(?:DCF|FCFE|intrinsic value|fair value|margin of safety)\b", re.I)


def editorial_text(text: str, report: FinalReport) -> str:
    result = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip()):
        if re.search(r"\b(?:fair value|normalized P/E|dividend discount|residual income|DCF|FCFE|check|comparison) unavailable\b", sentence, re.I):
            continue
        if _MACHINE.search(sentence):
            continue
        if report.valuation_v2 and report.valuation_v2.fair and _PRICE.search(sentence) and _ABSENT_PRICE.search(sentence):
            continue
        result.append(sentence)
    return " ".join(result)


def price_constraint(report: FinalReport) -> str:
    value = report.valuation_v2
    if not value:
        return ""
    if value.fair:
        if value.quote_reason:
            return "The estimate stands alone because the quote and valuation cannot be compared reliably."
        return ""
    reasons = " ".join(value.exclusions).casefold()
    if value.category == "Nonpositive earnings":
        return "Losses make a positive earnings multiple an unreliable basis for a share price."
    if value.category == "Specialized":
        return "An asset or segment valuation would require a breakdown of the underlying businesses."
    if value.primary_method == "Normalized P/E":
        if "diluted eps" in reasons.split("fcfe dcf")[0]:
            return "A full earnings cycle requires a longer series of comparable diluted earnings."
        return "A normalized price requires a comparable historical or peer earnings multiple."
    if value.primary_method == "Dividend discount":
        if "covered" in reasons:
            return "Dividends exceeded earnings in the comparison period. Projecting that payout could overstate value."
        if "unstable" in reasons:
            return "The payout history does not support a stable dividend growth assumption."
    if "net borrowing" in reasons and value.primary_method == "FCFE DCF":
        return "Estimating cash available to shareholders requires borrowing and repayment figures for each year."
    if "diluted average shares" in reasons:
        return "A reliable per-share estimate requires comparable diluted share counts."
    if "beta" in reasons or "cost-of-equity" in reasons:
        return "A discounted estimate requires a defensible cost of equity for this currency and period."
    if value.primary_method == "Residual income":
        return "A bank valuation requires comparable common equity, returns and dividend retention."
    if "conflicting" in reasons:
        return "The underlying statements disagree on inputs needed for a per-share estimate."
    return "A durable earnings or cash-flow base has yet to be established for a per-share estimate."


def uncertainties(report: FinalReport) -> Iterator[str]:
    """Publish consequences of material gaps without repeating every failed attempt."""
    if report.conflicts:
        yield "Differences in reporting basis or source values can affect comparisons. See the figures in dispute."
    if report.valuation_v2 and report.valuation_v2.quote_reason:
        yield "Check quote date, currency and share basis before comparing the market price with a model."
    relevant = [gap for gap in report.limitations if not gap.rejected_claim]
    issues = " ".join(f"{gap.item} {gap.reason}" for gap in relevant).casefold()
    annual = {p.metric for p in report.metrics if p.period and p.period.label == "annual"}
    quarterly = {p.metric for p in report.metrics if p.period and p.period.label == "quarterly"}
    if "segment" in issues and not any(name.startswith("Segment ") for name in annual | quarterly):
        yield "Company totals can mask differences in growth and profitability between business segments."
    if "quarter" in issues and "cash flow" in issues and "Operating cash flow" not in quarterly:
        yield "Annual cash generation may conceal seasonal swings in collections and working capital."
    if "unconfirmed" in issues or "in-progress" in issues:
        yield "Daily trend measures exclude an unconfirmed close."
    if "currency_mismatch" in issues and not report.valuation_v2:
        yield "Price and financial statements require a common currency before comparison."
    if "benchmark" in issues and not any(p.metric.startswith("Relative price") for p in report.metrics):
        yield "An absolute price move alone cannot distinguish company performance from broader market moves."
    if any(s.specialist == "news" for s in report.sections):
        if not any(e.event or e.source.form for e in report.evidence):
            yield "Check the latest issuer announcements before treating historical trends as current catalysts."
    if report.coverage:
        gaps = [k for k,v in report.coverage.risk_categories.items()
                if v == "unassessed" and k in {"regulatory", "operational", "business", "market", "financial"}]
        if gaps:
            yield "The measured risks do not rule out " + ", ".join(gaps) + " exposure."


@dataclass(frozen=True)
class Relationship:
    insight: DerivedInsight
    monitor: str
    condition: str


def _connection(key: str, title: str, text: str, points: list[ReportMetric],
                monitor: str, condition: str, priority: int) -> Relationship:
    return Relationship(
        DerivedInsight(
            id=f"link_{key}", topic="synthesis", title=title, text=text,
            priority=priority, references=list(dict.fromkeys(p.metric_id for p in points)),
        ),
        monitor,
        condition,
    )


def _conversion(index: _Inputs) -> Relationship | None:
    profit = index.get(ANNUAL, "Net income")
    cash = index.get(ANNUAL, "Operating cash flow")
    if not index.compatible(profit, cash) or profit.value <= 0:
        return None
    ratio = cash.value / profit.value
    gap = cash.value - profit.value
    if gap < 0:
        reading = (
            f"Cash from operations fell {money(-gap, cash.unit)} short of net income. "
            "A persistent gap would leave less cash for investment than reported earnings suggest."
        )
        condition = "Collections catching up with sales could narrow the gap between earnings and cash."
    elif gap > 0:
        reading = (
            f"Operations brought in {money(gap, cash.unit)} more than net income. "
            "Working capital releases and noncash expenses can both account for the difference."
        )
        condition = "If inventory or receivables absorb more cash, the conversion advantage could fade."
    else:
        reading = "Operations generated cash equal to reported earnings before capital spending."
        condition = "Rising working capital needs could push cash generation below earnings."
    return _connection(
        "conversion", "How much profit turned into cash",
        f"For the year ended {day(cash.period.end)}, operating cash flow was {pct(ratio)} of net income. "
        + reading, [cash, profit],
        "Compare cash collections with sales and check changes in receivables at the next filing.",
        condition, 1,
    )


def _financing(index: _Inputs) -> Relationship | None:
    debt = index.pair("Total debt")
    flow = index.pair("Free cash flow")
    if not debt or not flow or not index.compatible(*debt, *flow):
        return None
    if any(a.period.end != b.period.end for a, b in zip(debt, flow)):
        return None
    delta = debt[1].value - debt[0].value
    latest = flow[1].value
    if not delta or min(d.value for d in debt) < 0:
        return None
    if latest <= 0 and delta > 0:
        conclusion = "Borrowings rose in a year with no positive free cash flow. Refinancing terms matter more if that persists."
        trigger = "A return to positive free cash flow would ease reliance on outside funding."
    elif latest <= 0:
        conclusion = "Debt fell despite weak cash generation. Check asset sales, cash balances and equity issuance before assuming the reduction can continue."
        trigger = "Continued cash outflows could constrain further debt reduction."
    elif delta > 0:
        conclusion = "Debt rose despite positive free cash flow. Funding for acquisitions and distributions can explain why the two move together."
        trigger = "Higher interest costs could reduce the benefit of positive free cash flow."
    else:
        conclusion = "Positive free cash flow coincided with lower borrowings. The cash flow statement can clarify how repayments were funded."
        trigger = "A slowdown in cash generation would leave less room for further debt reduction."
    return _connection(
        "funding", "Cash generation and funding needs",
        f"In the year to {day(flow[1].period.end)}, free cash flow was {money(latest, flow[1].unit)} "
        f"and total debt {'rose' if delta > 0 else 'fell'} by {money(abs(delta), debt[1].unit)}. "
        + conclusion, [*debt, flow[1]],
        "Compare upcoming borrowing maturities with cash left after investment.", trigger, 3,
    )


def _momentum(index: _Inputs) -> Relationship | None:
    annual = index.pair("Revenue")
    quarter = index.pair("Revenue", QUARTER)
    if not annual or not quarter or not index.compatible(*annual, *quarter):
        return None
    if not 0 <= (quarter[1].period.end - annual[1].period.end).days <= 365:
        return None
    if min(annual[0].value, quarter[0].value) <= 0 or min(annual[1].value, quarter[1].value) < 0:
        return None
    year_change = annual[1].value / annual[0].value - 1
    quarter_change = quarter[1].value / quarter[0].value - 1
    spread = quarter_change - year_change
    if abs(spread) < Decimal("0.01"):
        conclusion = "The two growth rates were within one percentage point of each other."
    elif spread > 0:
        conclusion = "The quarter outpaced the annual comparison. One strong comparison can reflect timing or a weak prior year."
    else:
        conclusion = "The quarter lagged the annual comparison. Extending the annual growth rate into forecasts could overstate demand."
    return _connection(
        "pace", "How current sales compare with the annual trend",
        f"Revenue changed {pct(quarter_change, signed=True)} year over year in the quarter to "
        f"{day(quarter[1].period.end)}, versus {pct(year_change, signed=True)} in the year to "
        f"{day(annual[1].period.end)}. {conclusion}", [*quarter, *annual],
        "Check the next quarter’s year-over-year sales growth alongside changes in volume and price.",
        "A second quarter at the same pace would strengthen the case for using recent sales trends in forecasts.",
        2,
    )


def _pricing(report: FinalReport, index: _Inputs) -> Relationship | None:
    model = report.valuation_v2
    if not model or not model.fair or model.fair <= 0 or not model.currency or model.quote_reason:
        return None
    quote = index.get(QUOTE, "Quote price")
    if not quote or quote.metric_id != model.quote_ref or quote.unit != model.currency or quote.value <= 0:
        return None
    points = [p for p in report.metrics if p.metric_id in model.references]
    if not points:
        return None
    premium = quote.value / model.fair - 1
    direction = "above" if premium > 0 else "below"
    comparison = f"{pct(abs(premium))} {direction}" if premium else "equal to"
    if abs(premium) < Decimal("0.00005") and premium:
        comparison = f"less than 0.01% {direction}"
    text = (
        f"At {money(quote.value, quote.unit, True)} on {day(quote.period.end)}, the share price was "
        f"{comparison} the {model.primary_method} estimate of {money(model.fair, quote.unit, True)}."
    )
    if model.disagreement and model.check:
        alternative = money(model.check.base.price, quote.unit, True)
        text += f" The independent check gives {alternative}. That spread makes the choice of model material."
    elif model.primary and model.primary.base.terminal_share is not None and model.primary.base.terminal_share > Decimal("0.5"):
        text += " More than half of the estimate depends on cash flows beyond the explicit forecast period."
    elif premium > 0:
        text += "The premium would require better economics or a lower required return to justify it under this model."
    else:
        text += "The comparison depends on sustaining the operating assumptions behind the estimate."
    return _connection(
        "pricing", "What the market price implies", text, [quote, *points],
        "Compare the next reported results with the assumptions in the valuation workspace.",
        "A higher required return would generally reduce the present value of future distributions."
        if model.primary_method != "Normalized P/E" else
        "A lower sustainable earnings base would reduce the price supported by the same multiple.",
        0,
    )


def relationships(report: FinalReport) -> list[Relationship]:
    index = _Inputs(report)
    financial = re.search(r"bank|insurance|financial services|credit services|nbfc",
                          f"{report.brief.sector or ''} {report.brief.industry or ''}", re.I)
    candidates = [_pricing(report, index), _momentum(index)]
    if not financial:
        candidates.extend([_conversion(index), _financing(index)])
    return sorted([entry for entry in candidates if entry], key=lambda x: x.insight.priority)


def _unique(lines: list[str], maximum: int) -> list[str]:
    return list(dict.fromkeys(line.strip() for line in lines if line.strip()))[:maximum]


def reader_publication(report: FinalReport, base: Publication) -> Publication:
    """Project a versioned reader view. Keep the checklist in the structured audit."""
    seen = set()

    def distinct(items: list[DerivedInsight]) -> list[DerivedInsight]:
        result = []
        for item in items:
            text = editorial_text(item.text, report)
            key = re.sub(r"\W+", " ", text.casefold()).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            caveats = [line for c in item.caveats if (line := editorial_text(c, report))]
            result.append(item.model_copy(update={"text": text, "caveats": caveats}))
        return result

    thesis = editorial_text(base.thesis, report)
    if not thesis:
        thesis = "The figures below describe the business at the research date."
    notes = list(dict.fromkeys(uncertainties(report)))
    connections = relationships(report)
    findings = distinct(base.findings)
    risks = distinct(base.risks)
    sections = distinct(base.sections)
    conditions = [entry.condition for entry in connections]
    monitors = [entry.monitor for entry in connections]
    added = distinct([entry.insight for entry in connections])
    if added and len(thesis.split()) < 85:
        lead = added.pop(0)
        thesis = f"{thesis} {lead.text}" if base.thesisReferences else lead.text
        refs = list(dict.fromkeys([*base.thesisReferences, *lead.references]))
    else:
        refs = base.thesisReferences
    return base.model_copy(update={
        "thesisReferences": refs,
        "monitors": _unique([*monitors, *base.monitors], 5),
        "conditions": _unique([*conditions, *base.conditions], 3),
        "thesis": thesis,
        "findings": findings,
        "risks": risks,
        "sections": [*added, *sections],
        "limitations": notes,
        "caveat": "Factors that could affect the assessment" if notes else "Sources and assumptions",
        "assumptions": [line for s in base.assumptions if (line := editorial_text(s, report))],
    })
