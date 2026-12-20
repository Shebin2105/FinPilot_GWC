"""Format validated figures and assemble a plain-language executive brief."""

from decimal import Decimal
import re

from app.models.schemas import ExecutiveFinding, FinalReport, ReportMetric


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
    return {"pe": "Price-to-earnings", "ev_multiple": "Enterprise-value multiple"}.get(point.metric, point.metric)


def executive_summary(report: FinalReport) -> list[ExecutiveFinding]:
    """Select one or two meaningful figures per area, with context and traceable references."""
    metrics = {point.metric_id: point for point in report.metrics}
    claims = {claim.claim_id: claim for claim in report.claims}
    out = []
    checks = [gap for gap in report.limitations if gap.item in {"Price discrepancy", "Stale quote"}]
    titles = {"fundamental": "Business performance", "technical": "Price and trading",
              "news": "Recent developments", "valuation": "Valuation", "risk": "Main risks"}
    latest = {item.scope: item for item in report.analysis}

    def add(topic, text, refs=()):
        out.append(ExecutiveFinding(topic=topic, text=text, references=list(dict.fromkeys(refs))))

    def read_point(point):
        day = f" as of {point.period.end}" if point.period else ""
        return f"{point.metric} was {format_value(point.value, point.unit)}{day}"

    for section in report.sections:
        role = section.specialist
        points = [metrics[ref] for ref in section.references if ref in metrics]
        by_name = {}
        for point in sorted(points, key=lambda value: value.period.end.isoformat() if value.period else ""):
            by_name[point.metric] = point
        changes = {}
        for delta in report.comparisons:
            if not set(delta.references) <= set(section.references):
                continue
            last = metrics[delta.references[-1]]
            key = (last.metric, last.period.label)
            if key not in changes or metrics[changes[key].references[-1]].period.end < last.period.end:
                changes[key] = delta
        topic = titles[role]
        if role == "fundamental":
            chunks, refs = [], []
            for name in ("Revenue", "Net margin", "Operating cash flow"):
                delta = changes.get((name, "annual"))
                if delta:
                    first, last = (metrics[ref] for ref in delta.references)
                    verb = "rose" if delta.difference > 0 else "fell" if delta.difference < 0 else "held steady"
                    text = f"{name} {verb} to {format_value(last.value, last.unit)}"
                    if delta.difference and last.unit == "fraction":
                        text += f", a change of {abs(delta.difference) * 100:.2f} percentage points"
                    elif delta.difference and delta.percent_change is not None:
                        text += f", {abs(delta.percent_change):.2f}% {'higher' if delta.difference > 0 else 'lower'}"
                    chunks.append(f"{text} ({last.period.end} versus {first.period.end}).")
                    refs.extend(delta.references)
                elif name in by_name:
                    chunks.append(read_point(by_name[name]) + ".")
                    refs.append(by_name[name].metric_id)
            if chunks:
                interpretation = latest.get(role)
                annual = [changes.get((name, "annual")) for name in ("Revenue", "Net margin", "Operating cash flow")]
                meaning = (
                    "Sales growth came with wider margins and stronger cash generation."
                    if all(change and change.difference > 0 for change in annual) else
                    "The comparison shows how sales translated into profit and cash."
                )
                add(topic, " ".join(chunks) + " " + (
                    interpretation.interpretation.rstrip(".") + "." if interpretation else
                    meaning
                ), [*refs, *(interpretation.references if interpretation else [])])
                continue
        if role == "technical":
            change = changes.get(("Unadjusted closing price", "daily"))
            recent = [by_name.get(name) for name in (
                "14-session RSI", "MACD histogram", "Recent versus prior 20-session average volume",
            )]
            if change:
                first, last = (metrics[ref] for ref in change.references)
                move = f" ({change.percent_change:+.2f}% price change)" if change.percent_change is not None else ""
                lead = (f"The closing price went from {format_value(first.value, first.unit)} on {first.period.end} "
                        f"to {format_value(last.value, last.unit)} on {last.period.end}{move}.")
                note, refs = technical_context([point for point in recent if point])
                add(topic, lead + (" " + note if note else "") + (
                    " The quote needs reconciliation before use." if checks else ""
                ), [*change.references, *refs, *(point.metric_id for point in points
                   if any(point.evidence_id in check.evidence_ids for check in checks))])
                continue
        if role == "valuation":
            scenario = next((point for point in points if point.kind == "scenario"), None)
            if scenario:
                add(topic, f"The {scenario.value_basis} scenario is {format_value(scenario.value, scenario.unit)}. "
                    "It assumes projected cash flows and discount rates. A share-price comparison requires a "
                    "compatible equity value and an appropriate share count.", [scenario.metric_id])
                continue
            multiple = by_name.get("pe") or by_name.get("ev_multiple")
            if multiple:
                add(topic, f"The calculated {metric_label(multiple).lower()} is {format_value(multiple.value, multiple.unit)}. "
                    "The multiple describes what the market assigns to the measured earnings or operating base. "
                    "A fair-value conclusion needs additional evidence.", [multiple.metric_id])
                continue
            anchor = None if checks else by_name.get("Market capitalization") or by_name.get("Quote price")
            add(topic, (read_point(anchor) + ". " if anchor else "") +
                "Available evidence leaves fair value undetermined.", [anchor.metric_id] if anchor else [])
            continue
        if role == "risk":
            selected = [by_name[name] for name in ("Total debt", "Current ratio", "Maximum drawdown") if name in by_name]
            uncovered = [key for key, value in (report.coverage.risk_categories if report.coverage else {}).items()
                         if value == "unassessed"]
            if selected:
                meaning = []
                if any(point.metric == "Current ratio" for point in selected):
                    meaning.append("The current ratio compares near-term assets with near-term liabilities.")
                if any(point.metric == "Total debt" for point in selected):
                    meaning.append("Debt can limit funding flexibility when borrowing costs rise.")
                if any(point.metric == "Maximum drawdown" for point in selected):
                    meaning.append("Drawdown measures a past peak-to-trough loss.")
                add(topic, ". ".join(read_point(point) for point in selected) + ". "
                    + " ".join(meaning) +
                    (f" Evidence is still needed for {', '.join(uncovered)} risks." if uncovered else ""),
                    [point.metric_id for point in selected])
                continue
        interpretation = latest.get(role)
        headline = next((claims[ref] for ref in section.references if ref in claims and
                         claims[ref].kind == "source_observation"), None) if role == "news" else None
        if headline:
            add(topic, f"The feed reported “{headline.statement.rstrip('.')}”. " +
                (interpretation.uncertainty.rstrip(".") + "." if interpretation else
                 "Its effect on financial performance remains uncertain."),
                [headline.claim_id, *(interpretation.references if interpretation else [])])
        elif interpretation:
            add(topic, interpretation.interpretation.rstrip(".") + ". " + interpretation.uncertainty.rstrip(".") + ".",
                interpretation.references)
        else:
            add(topic, "The available evidence is too limited to draw a conclusion.")

    outlook = latest.get("outlook") or latest.get("synthesis")
    if outlook:
        add("Overall assessment", outlook.interpretation.rstrip(".") + ". " + outlook.uncertainty.rstrip(".") + ".",
            outlook.references)
    elif checks:
        add("Overall assessment", "Reconcile the conflicting or stale market quote before relying on it for a valuation comparison.")
    elif report.status != "complete" and report.coverage:
        open_areas = [*report.coverage.incomplete_areas, *report.coverage.failed_areas]
        if open_areas:
            add("Overall assessment", f"Treat conclusions on {', '.join(open_areas)} as provisional until the outstanding evidence is available.")
    return out


def technical_context(points: list[ReportMetric]) -> tuple[str, list[str]]:
    notes, refs = [], []
    for point in points:
        if point.metric == "14-session RSI" and 0 <= point.value <= 100:
            reading = ("above the conventional 70 threshold" if point.value > 70 else
                       "below the conventional 30 threshold" if point.value < 30 else
                       "within the conventional 30–70 band")
            notes.append(f"The 14-session RSI was {point.value:.1f}, {reading}, on a momentum scale of 0 to 100.")
        elif point.metric == "MACD histogram":
            relation = "above" if point.value > 0 else "below" if point.value < 0 else "at"
            notes.append(f"The MACD line was {relation} its signal line. This describes recent momentum within the longer trend.")
        elif point.metric == "Recent versus prior 20-session average volume":
            notes.append(f"Average volume over the latest 20 sessions changed {point.value * 100:+.2f}% versus the preceding 20. "
                         "That shows how trading activity changed across the two windows.")
        else:
            continue
        refs.append(point.metric_id)
    return " ".join(notes), refs
