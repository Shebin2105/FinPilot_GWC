"""Format validated figures and assemble a plain-language executive brief."""

from decimal import Decimal
import re

from app.models.schemas import ExecutiveFinding, FinalReport, ReportComparison, ReportMetric
from app.agents.observed_findings import mentions_company

_TITLES = {"fundamental": "Business performance", "technical": "Price and trading",
           "news": "Recent developments", "valuation": "Valuation", "risk": "Main risks"}
_SIGNALS = ("14-session RSI", "MACD histogram", "Recent versus prior 20-session average volume")


def format_value(value: Decimal, unit: str) -> str:
    if unit in {"fraction", "%"}:
        return f"{value * (100 if unit == 'fraction' else 1):,.2f}%"
    if unit == "x":
        return f"{value:,.2f}×"
    if unit in {"0-100", "0–100"}:
        return f"{value:,.1f} out of 100"
    if re.fullmatch(r"[A-Z]{3}", unit) or unit == "shares":
        for scale, suffix in ((10**12, "T"), (10**9, "B"), (10**6, "M")):
            if abs(value) >= scale:
                return f"{value / scale:,.2f}{suffix} {unit}"
    if unit == "shares":
        return f"{value:,.0f} shares"
    places = 4 if 0 < abs(value) < Decimal("0.01") else 2
    return f"{value:,.{places}f} {unit}"


def metric_label(point: ReportMetric) -> str:
    if point.kind == "scenario":
        return f"DCF scenario · {point.value_basis}"
    if point.metric == "Quote price" and point.price_basis == "snapshot":
        return "Quote snapshot (regular-session close unconfirmed)"
    if point.metric == "pe" and point.evidence_id.startswith("annual-pe:"):
        return "Price divided by the latest fiscal year's diluted EPS"
    return {"pe": "Price-to-earnings", "ev_multiple": "Enterprise-value multiple"}.get(point.metric, point.metric)


def _end(point: ReportMetric) -> str:
    return point.period.end.isoformat() if point.period else ""


def _as_of(point: ReportMetric) -> str:
    return f" as of {point.period.end}" if point.period else ""


def _latest(points: list[ReportMetric]) -> dict[str, ReportMetric]:
    return {point.metric: point for point in sorted(points, key=_end)}


def _change(report: FinalReport, metrics: dict, name: str):
    """Honor explicit interim objectives and skip comparisons with disputed inputs."""
    interim = re.search(r"\b(?:quarters?|quarterly|qoq|q[1-4])\b", " ".join(report.brief.objectives), re.I)
    request = " ".join(report.brief.objectives)
    yoy = bool(re.search(r"\b(?:yoy|year.over.year|prior.year)\b", request, re.I))
    qoq = bool(re.search(r"\b(?:qoq|quarter.over.quarter|prior.quarter)\b", request, re.I))
    for label in (("quarterly",) if interim or qoq else ("annual", "quarterly")):
        found = []
        for delta in report.comparisons:
            if not all(ref in metrics for ref in delta.references):
                continue
            first, last = (metrics[ref] for ref in delta.references)
            if last.metric == name and last.period.label == label:
                year_apart = (last.period.end - first.period.end).days >= 350
                if label == "quarterly" and ((yoy and not year_apart) or (qoq and year_apart)):
                    continue
                found.append((first, last, delta))
        if found:
            return max(found, key=lambda row: row[1].period.end)
    return None


def _describe(first: ReportMetric, last: ReportMetric, delta: ReportComparison) -> str:
    name, unit = last.metric, last.unit
    up, flat = delta.difference > 0, delta.difference == 0
    margin = unit in {"fraction", "%"}
    verb = ("was unchanged" if flat else ("widened" if up else "narrowed") if "margin" in name.lower()
            else "rose" if up else "fell")
    size = ""
    if not flat:
        if margin:
            points = abs(delta.difference) * (100 if unit == "fraction" else 1)
            size = f", a {'gain' if up else 'drop'} of {points:,.2f} percentage points"
        else:
            percent = f", {abs(delta.percent_change):,.2f}%" if delta.percent_change is not None else ""
            size = f", a change of {format_value(abs(delta.difference), unit)}{percent}"
    return (f"{name} {verb} from {format_value(first.value, unit)} to {format_value(last.value, unit)}{size} "
            f"({last.period.label} periods ending {first.period.end} and {last.period.end}).")


def technical_context(points: list[ReportMetric]) -> tuple[str, list[str]]:
    notes, refs = [], []
    for point in points:
        if point.metric == "14-session RSI" and 0 <= point.value <= 100:
            reading = ("above the conventional 70 threshold" if point.value > 70 else
                       "below the conventional 30 threshold" if point.value < 30 else
                       "within the conventional 30–70 band")
            notes.append(f"RSI, which weighs recent gains against losses over 14 sessions, was "
                         f"{point.value:.1f}{_as_of(point)}, {reading}.")
        elif point.metric == "MACD histogram":
            relation = "above" if point.value > 0 else "below" if point.value < 0 else "at"
            notes.append(f"MACD, which compares faster and slower price averages, was {relation} "
                         f"its signal line{_as_of(point)}.")
        elif point.metric == _SIGNALS[2]:
            way = "higher" if point.value > 0 else "lower" if point.value < 0 else "different"
            notes.append(f"Average volume over the latest 20 sessions was {abs(point.value) * 100:.2f}% {way} "
                         f"than over the 20 before{_as_of(point)}; this measures activity, not direction.")
        else:
            continue
        refs.append(point.metric_id)
    return " ".join(notes), refs


def _business(report, metrics):
    rows = {name: row for name in ("Revenue", "Net margin", "Operating cash flow")
            if (row := _change(report, metrics, name))}
    text, refs = [], []
    for first, last, delta in rows.values():
        text.append(_describe(first, last, delta))
        refs += delta.references
    if not rows:
        interim = re.search(r"\b(?:quarters?|quarterly|qoq|q[1-4])\b", " ".join(report.brief.objectives), re.I)
        for name, point in _latest([p for p in metrics.values()
                                    if (not interim or (p.period and p.period.label == "quarterly")) and p.metric in
                                    {"Revenue", "Net margin", "Operating cash flow"}]).items():
            text.append(f"{name} was {format_value(point.value, point.unit)}{_as_of(point)}; "
                        "no comparable earlier period is available.")
            refs.append(point.metric_id)
    if not text:
        return "", [], ""
    headline = ""
    windows = {(a.period.label, a.period.end, b.period.end) for a, b, _ in rows.values()}
    same_money = len({rows[n][1].unit for n in ("Revenue", "Operating cash flow") if n in rows}) <= 1
    if len(rows) == 3 and len(windows) == 1 and same_money:
        signs = [rows[n][2].difference for n in ("Revenue", "Net margin", "Operating cash flow")]
        if all(s > 0 for s in signs):
            headline = "Sales, profit per unit of sales and operating cash flow all improved over the same period."
            text.append("The company earned more revenue, kept a larger share of sales as profit and generated more cash.")
        elif all(s < 0 for s in signs):
            headline = "Sales, net margin and operating cash flow all weakened over the same period."
        elif signs[0] > 0 and signs[1] < 0 and signs[2] < 0:
            headline = "Revenue grew, but the company earned less per unit of sales and generated less operating cash."
            text.append("Check cost pressures and working capital before treating sales growth as stronger performance.")
        elif signs[0] > 0 and signs[2] < 0:
            headline = "Sales grew while operating cash flow fell, weakening the cash backing for growth."
            text.append("Check receivables, inventory and payment timing to assess whether this gap could persist.")
        else:
            headline = "Sales, net margin and operating cash flow did not all move in the same direction."
    if not headline and "Revenue" in rows and "Operating cash flow" in rows and len(windows) == 1 and same_money:
        sales, cash = (rows[name][2].difference for name in ("Revenue", "Operating cash flow"))
        if sales > 0 and cash == 0:
            headline = "Higher sales did not translate into more operating cash over the same period."
        elif sales > 0 and cash < 0:
            headline = "Sales increased while operating cash flow fell. Check the timing of collections and payments."
    if rows:
        text.append("These figures alone do not show why the changes happened or whether they will last.")
    return " ".join(text), refs, headline or (text[0] if text else "")


def _trading(report, metrics):
    closes = sorted((p for p in metrics.values() if p.metric == "Unadjusted closing price" and p.period), key=_end)
    text, refs, headline = [], [], ""
    if closes:
        last = closes[-1]
        series = [p for p in closes if (p.unit, p.period.label) == (last.unit, last.period.label)]
        first = series[0]
        by_day = {}
        for point in series:
            by_day.setdefault(point.period.end, set()).add(point.value)
        if first.period.end < last.period.end and all(len(v) == 1 for v in by_day.values()) and first.value > 0:
            move = (last.value - first.value) / first.value * 100
            headline = (f"The closing price moved {move:+.2f}% from {format_value(first.value, first.unit)} on "
                        f"{first.period.end} to {format_value(last.value, last.unit)} on {last.period.end}.")
            text += [headline, "Prices are unadjusted, so splits or dividends can distort this comparison."]
            refs += [first.metric_id, last.metric_id]
        else:
            text.append(f"A price trend cannot be established; the latest close was "
                        f"{format_value(last.value, last.unit)} on {last.period.end}.")
            refs.append(last.metric_id)
    latest = _latest(list(metrics.values()))
    note, note_refs = technical_context([latest[n] for n in _SIGNALS if n in latest])
    if note:
        text += ["Short-window signals, separate from the price comparison:", note,
                 "They describe past trading and are weak guides to future prices."]
        refs += note_refs
    checks = [g for g in report.limitations if g.item in {"Price discrepancy", "Stale quote"}]
    if checks:
        flagged = {eid for g in checks for eid in g.evidence_ids}
        text += [g.reason for g in checks]
        text.append("The quote needs reconciliation before use.")
        refs += [p.metric_id for p in metrics.values() if p.evidence_id in flagged]
    return " ".join(text), refs, headline


def _news(report, excluded: set[str]):
    sources = {e.evidence_id: e.source for e in report.evidence}
    events = {e.evidence_id: e.event for e in report.evidence}
    dated = []
    for claim in report.claims:
        if claim.kind != "source_observation" or claim.claim_id in excluded:
            continue
        eid = claim.evidence_ids[0]
        source, event = sources[eid], events[eid]
        if event and event.authority in {"speculation", "commentary"}:
            continue
        day = source.published_at.date() if source.published_at else source.published_on
        if day and mentions_company(claim.statement, report.brief.company, report.brief.ticker):
            dated.append((day, claim))
    dated.sort(key=lambda row: row[0], reverse=True)
    text = [f"Reported on {day}: “{claim.statement.rstrip('.')}”." for day, claim in dated[:2]]
    if text:
        text.append("A headline alone does not establish any effect on revenue, earnings or the share price.")
    return " ".join(text), [claim.claim_id for _, claim in dated[:2]]


def _valuation(report, metrics):
    latest = _latest(list(metrics.values()))
    text, refs = [], []
    cap = latest.get("Market capitalization")
    if cap:
        text.append(f"Market capitalization, the market price of all the equity, was "
                    f"{format_value(cap.value, cap.unit)}{_as_of(cap)}.")
        refs.append(cap.metric_id)
        if any(g.item in {"Price discrepancy", "Stale quote"} and cap.evidence_id in g.evidence_ids
               for g in report.limitations):
            text.append("Its underlying quote is flagged for reconciliation.")
    multiples = [latest[name] for name in ("Trailing P/E", "Forward P/E", "PEG", "pe", "Trailing P/S", "Price / book", "EV/EBITDA", "ev_multiple") if name in latest]
    for point in multiples:
        text.append(f"{metric_label(point)} was {format_value(point.value, point.unit)}{_as_of(point)}.")
        refs.append(point.metric_id)
    if multiples and not report.valuation_assessment:
        text.append("A multiple alone cannot establish whether the shares are cheap or expensive.")
    meaning = {
        "enterprise value": "It covers debt and equity, so it cannot be compared with market capitalization "
                            "or a share price without a supported bridge.",
        "equity value": "It is a total for all equity, not a per-share value.",
        "unclassified cash flow value": "Its cash-flow basis is unspecified, so it cannot be compared with market values.",
    }
    scenarios = [p for p in metrics.values() if p.kind == "scenario"]
    for point in scenarios:
        text.append(f"A DCF (discounted cash flow) scenario gives {format_value(point.value, point.unit)} as "
                    f"{point.value_basis}. {meaning[point.value_basis]}")
        refs.append(point.metric_id)
    headline = ("The DCF result depends on its assumptions and is not an established fair value." if scenarios
                else "The available evidence leaves fair value undetermined.")
    if report.equity_ranges:
        headline = "These are sensitivity estimates. A lower required return increases the modeled price."
        for band in report.equity_ranges:
            low, fair, high = [format_value(v, band.currency + "/share") for v in (band.low, band.fair, band.high)]
            text.append(f"The illustrative {band.method} fair value is {fair}, with estimates from {low} to {high}.")
            refs.extend(band.references)
    if assessment := report.valuation_assessment:
        headline = f"{assessment.verdict}. {assessment.explanation}"
        refs.extend(assessment.references)
        if assessment.comparisons:
            comp = assessment.comparisons[0]
            target = metrics[comp.benchmark]
            text.append(f"The stock trades at {comp.premium:+.1%} versus {target.metric} of {target.value:.2f}×.")
    if v := getattr(report, "valuation_v2", None):
        if v.primary:
            price = format_value(v.fair, v.currency + "/share")
            headline = f"{v.primary.method} estimates fair value at {price}."
            if v.quote_ref in metrics and not v.quote_reason:
                headline += f" The quote is {metrics[v.quote_ref].value / v.fair - 1:+.1%} relative to that estimate."
            if v.disagreement:
                headline += " The independent check differs by more than 25%."
            refs.extend(v.references)
        else:
            from app.agents.reader import price_constraint
            headline = price_constraint(report)
    if not text and not report.valuation_assessment and not refs:
        return "", [], headline
    text.append(headline)
    return " ".join(text), refs, headline


def _risks(report, metrics):
    latest = _latest(list(metrics.values()))
    text, refs = [], []
    if debt := _change(report, metrics, "Total debt"):
        text.append(_describe(*debt))
        refs += debt[2].references
    elif point := latest.get("Total debt"):
        text.append(f"Total debt was {format_value(point.value, point.unit)}{_as_of(point)}.")
        refs.append(point.metric_id)
    for name in ("Current ratio", "Interest coverage", "Maximum drawdown", "Annualized volatility",
                 "Annualized downside deviation"):
        if not (point := latest.get(name)):
            continue
        value = format_value(point.value, point.unit)
        since = f" from {point.period.start} to {point.period.end}" if point.period and point.period.start else _as_of(point)
        if name == "Current ratio":
            cover = "exceeded" if point.value > 1 else "were below" if point.value < 1 else "equalled"
            text.append(f"Current ratio was {value}{since}: near-term assets {cover} near-term liabilities.")
        elif name == "Interest coverage":
            text.append(f"Interest coverage was {value}{since}. This compares earnings before interest and taxes "
                        "with interest expense. It does not measure cash available for principal repayments.")
        elif name == "Annualized downside deviation":
            text.append(f"Annualized downside deviation was {value}{since}. It measures the size of negative daily "
                        "returns relative to zero and does not set a limit on future losses.")
        elif name == "Maximum drawdown":
            text.append(f"Maximum drawdown, the largest past peak-to-trough fall, was {value}{since}.")
        else:
            text.append(f"Annualized volatility, a measure of how much the price swung, was {value}{since}.")
        refs.append(point.metric_id)
    categories = report.coverage.risk_categories if report.coverage else {}
    missing = [key for key, value in categories.items() if value == "unassessed"]
    if missing:
        text.append(f"Not assessed for lack of evidence: {', '.join(missing)} risk. This does not mean the risk is low.")
    return " ".join(text), refs


def executive_summary(report: FinalReport) -> list[ExecutiveFinding]:
    """Overall takeaway first, then one plain-language finding per area."""
    disputed = {eid for conflict in report.conflicts for eid in conflict.evidence_ids}
    excluded = {p.metric_id for p in report.metrics if disputed.intersection([p.evidence_id, *p.input_evidence_ids])}
    excluded.update(c.claim_id for c in report.claims if disputed.intersection(c.evidence_ids))
    metrics = {point.metric_id: point for point in report.metrics if point.metric_id not in excluded}
    business, business_refs, business_line = _business(report, metrics)
    trading, trading_refs, trading_line = _trading(report, metrics)
    news, news_refs = _news(report, excluded)
    valuation, valuation_refs, valuation_line = _valuation(report, metrics)
    risks, risk_refs = _risks(report, metrics)
    bodies = {"fundamental": (business, business_refs), "technical": (trading, trading_refs),
              "news": (news, news_refs), "valuation": (valuation, valuation_refs), "risk": (risks, risk_refs)}
    requested = {section.specialist for section in report.sections}
    # Deterministic filler paragraphs would only repeat the figures above.
    analysis = {a.scope: a for a in report.analysis if excluded.isdisjoint(a.references)
                and report.generation_mode == "model_assisted"}

    def commentary(item):
        return f"Analyst interpretation: {item.interpretation.rstrip('.')}. {item.uncertainty.rstrip('.')}."

    out = []
    for role, title in _TITLES.items():
        text, refs = bodies[role]
        if item := analysis.get(role):
            text, refs = f"{text} {commentary(item)}".strip(), [*refs, *item.references]
        if not text and role not in requested:
            continue
        out.append(ExecutiveFinding(topic=title, text=text or "The available evidence is too limited to draw a conclusion.",
                                    references=list(dict.fromkeys(refs))))

    lead = [line for line in (business_line, trading_line) if line]
    refs = [*(business_refs if business_line else []), *(trading_refs[:2] if trading_line else [])]
    if valuation or "valuation" in requested:
        lead.append(valuation_line)
        refs += valuation_refs
    if not metrics:
        lead.append("No validated figures are available for an overall financial conclusion.")
    if disputed:
        lead.append("Conflicting evidence was excluded from this summary. Review the disputed sources before drawing conclusions.")
    if item := analysis.get("outlook") or analysis.get("synthesis"):
        lead.append(commentary(item))
        refs += item.references
    if report.brief.investment_horizon and "outlook" not in analysis:
        lead.append("The historical observations alone cannot establish a forecast for the requested horizon.")
    if not lead:
        lead.append("The available figures describe individual exposures without establishing an overall trend.")
    if report.status != "complete":
        coverage = report.coverage
        areas = [*coverage.incomplete_areas, *coverage.failed_areas] if coverage else []
        lead.append("The research is incomplete" + (f" in: {', '.join(areas)}." if areas else
                    "; see the research limitations."))
    out.insert(0, ExecutiveFinding(topic="Overall takeaway", text=" ".join(lead), references=list(dict.fromkeys(refs))))
    return out
