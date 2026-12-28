"""Build a reader-facing view without mutating the evidence or hiding a failed review."""
from collections import defaultdict
from pathlib import Path
import json
import re

from app.agents.derived_insights import derive
from app.agents.reader import reader_publication
from app.models.publication_format import day, money
from app.models.schemas import CoverageRow, DerivedInsight, FinalReport, Publication

POLICY = json.loads((Path(__file__).parents[1] / "models/publication_policy.json").read_text(encoding="utf8"))
LEAK = re.compile("|".join(POLICY["deny"]), re.I)
AREAS = dict(fundamental="Financial performance", technical="Price and trading",
             news="Recent developments", valuation="Valuation", risk="Risk assessment")
_MISLEADING = re.compile(
    r"\b(?:weak RSI|low stochastic|skew|elevated|commodity shock|regulatory shock|"
    r"unassessed include|market.price decline (?:confirms|shows)|the company feed establishes|"
    r"no evidence found|no matching articles|no usable value|unsupported claim|"
    r"not returned by|tool requested|verify missing|model could not|insufficient eligible|"
    r"final close and volume|the first close|qualified research outlook)\b", re.I)


def readable(text: str) -> bool:
    return bool(text.strip()) and not LEAK.search(text) and not _MISLEADING.search(text)


class Sentences:
    def __init__(self):
        self.seen = []

    def keep(self, text: str) -> str:
        out = []
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip()):
            if not readable(sentence) or len(sentence.split()) > 40:
                continue
            words = set(re.findall(r"\w+(?:\.\d+)?", sentence.casefold()))
            numbers = re.findall(r"[+−-]?\d+(?:\.\d+)?", sentence)
            if not words or any(n == numbers and len(words & s) / len(words | s) >= POLICY["similarity"]
                                for s, n in self.seen):
                continue
            self.seen.append((words, numbers))
            out.append(sentence.rstrip(".") + "." if sentence[-1] not in "!?" else sentence)
        return " ".join(out)


def coverage(report):
    rows = []
    grouped = defaultdict(list)
    for result in report.coverage.objectives if report.coverage else ():
        if result.requirement.essential and result.status != "inapplicable":
            grouped[result.requirement.owner].append(result)
    sections = {s.specialist: s for s in report.sections}
    for area in dict.fromkeys([*sections, *grouped]):
        section = sections.get(area)
        complete = section and section.status == "complete"
        has_data = bool(section and section.references)
        for result in grouped[area] or [None]:
            status = result.status if result else "supported" if complete else "partial"
            if not has_data:
                status = "unavailable"
            elif status == "disputed" or (not result and not complete):
                status = "partial"
            reason = {"supported": "The evidence covers this question.",
                      "partial": "Some evidence or interpretation is missing.",
                      "unavailable": "No verified answer was available."}[status]
            if result and result.status == "disputed":
                reason = "Sources disagree."
            elif section and section.status == "failed" and has_data:
                reason = "Earlier findings remain available after an incomplete review."
            elif result and result.status == "supported" and not complete:
                reason = "Evidence covers this objective. Other work in the area was incomplete."
            label = AREAS[area]
            if result:
                req = result.requirement
                names = [m for m in req.metrics if readable(m)]
                short = ", ".join(names[:2]) or label
                label = f"{short} ({req.frequency})"
            rows.append(CoverageRow(area=area, label=label, status=status, reason=reason))
    if "technical" not in sections and re.search(r"\b(?:market|price) trend", " ".join(report.brief.objectives), re.I):
        prices = any(m.metric == "Unadjusted closing price" for m in report.metrics)
        rows.append(CoverageRow(area="technical", label="Price trend", status="partial" if prices else "unavailable",
            reason="Only historical prices were assessed." if prices else "No verified price series was available."))
    return rows


def _limits(report):
    reasons = defaultdict(set)
    for gap in report.limitations:
        text = (gap.reason + " " + gap.item).lower()
        if "unconfirmed" in text or "in-progress" in text:
            yield "The latest session lacked a confirmed closing price."
        elif "weekly" in text:
            yield "Weekly price history was unavailable."
        elif "segment" in text:
            if not any(p.metric.startswith("Segment ") for p in report.metrics):
                yield "The sources did not separate results by business segment."
        elif "benchmark" in text:
            if not any(p.metric.startswith("Relative price") for p in report.metrics):
                yield "No matching market index series was available."
        elif "quarter" in text and "cash flow" in text:
            if not any(p.metric == "Operating cash flow" and p.period and p.period.label == "quarterly"
                       for p in report.metrics):
                yield "Quarterly cash flow figures were unavailable."
        elif gap.rejected_claim:
            reasons["unsupported"].add(gap.item)
        else:
            reasons[gap.specialist or "research"].add(gap.item)
    if report.conflicts:
        yield "Sources disagree on some figures. The calculations exclude disputed inputs."
    if reasons.pop("unsupported", None):
        yield "Some statements lacked sufficient evidence for inclusion."
    if "valuation" in reasons and any("peer" in (g.item + g.reason).lower() for g in report.limitations):
        yield "The sources did not establish a comparable set of peer valuations."
    if reasons and not report.sections:
        yield "The available sources did not support a full assessment."
    if any(s.specialist == "news" for s in report.sections) and not any(
            e.source.form or e.event and e.event.authority == "disclosure" for e in report.evidence):
        yield "No exchange filing or confirmed results announcement was identified in the news sources."


def _additional(report):
    # Qualitative claims already passed the report's evidence, attribution and numerical checks.
    by_ref = {p.metric_id: p for p in report.metrics}
    for note in report.analysis:
        if note.scope == "outlook":
            continue
        names = {by_ref[r].metric for r in note.references if r in by_ref}
        if note.scope == "technical" and ("MACD" not in note.interpretation or "MACD histogram" not in names):
            continue
        if note.scope == "risk" and re.search(r"regulat|operations|commodity", note.interpretation, re.I):
            continue
        if note.scope == "news" or not readable(note.interpretation) or re.search(
            r"\b(?:moderate|low|high)\b|\bsupplied (?:valuation|findings)|\b(?:This|That|It) (?:means|shows|suggests|is|could)\b", note.interpretation, re.I
        ):
            continue
        if re.search(r"\bmargins? (improved|rose|increased)|\bcash generation\b", note.interpretation, re.I):
            continue
        yield DerivedInsight(id="analysis_" + note.scope, topic=note.scope, priority=40,
            title=AREAS.get(note.scope, "Combined assessment"), text=note.interpretation,
            caveats=[note.uncertainty] if readable(note.uncertainty) else [],
            references=note.references, basis="observed")
    for p in report.metrics:
        if p.metric.startswith("Relative ") and p.period and p.unit == "fraction":
            index = next((name for code,name in (("^NSEI","Nifty 50"),("^GSPC","S&P 500")) if code in p.operands), "the index")
            yield DerivedInsight(id="relative_" + p.metric_id, topic="technical", priority=16,
                title=p.metric, text=f"{p.metric} was {p.value*100:+.2f} pp versus {index} through {day(p.period.end)}.".replace("-", "−"),
                references=[p.metric_id], value=p.value, unit=p.unit)
        if p.metric == "Recorded distributions and splits" and p.period:
            yield DerivedInsight(id="actions_" + p.metric_id, topic="technical", priority=17,
                title="Corporate actions", text=f"Dividends or splits recorded in the price history totaled {p.value:g}. Bonus issues were not separately identified.",
                references=[p.metric_id], value=p.value, unit=p.unit, basis="observed")


def _fallback(report):
    for name in ("Revenue", "Net income", "Free cash flow", "Quote price"):
        candidates = [p for p in report.metrics if p.metric == name and p.period and p.unit == report.brief.currency
                      and not any(p.evidence_id in c.evidence_ids for c in report.conflicts)]
        if not candidates:
            continue
        p = max(candidates, key=lambda t: t.period.end)
        if any(t.period == p.period and t.value != p.value for t in candidates):
            continue
        quote = name == "Quote price"
        wording = "on" if quote else "for the period ended"
        yield DerivedInsight(id="observation_" + p.metric_id, topic="technical" if quote else "fundamental",
            title=name, text=f"{name} was {money(p.value, p.unit, quote)} {wording} {day(p.period.end)}.",
            references=[p.metric_id], priority=30, value=p.value, unit=p.unit, basis="observed")


def publish(report: FinalReport, *, version: int = 4) -> Publication:
    rows = coverage(report)
    supported = sum(row.status == "supported" for row in rows)
    caveat = f"Evidence supports {supported} of {len(rows)} objectives." if rows else "No objectives could be assessed."
    if report.status != "complete":
        caveat += " The appendix explains the remaining gaps."
    core = derive(report, version=version)
    if version >= 3:
        # A technical-only question should lead with the supported price comparison.
        if not any(item.priority <= 4 for item in core):
            core = [item.model_copy(update={"priority": 1}) if item.id == "recent_trend" else item
                    for item in core]
    if len([x for x in core if x.topic != "risk"]) < 3:
        core.extend(_fallback(report))
    core.extend(_additional(report))
    seen = Sentences()
    findings, risks, sections = [], [], []
    for item in sorted(core, key=lambda x: x.priority):
        text = seen.keep(item.text)
        if not text:
            continue
        cleaned = item.model_copy(update={"text": text, "caveats": [t for c in item.caveats if (t := seen.keep(c))]})
        if item.topic == "risk" and len(risks) < 2:
            risks.append(cleaned)
        elif item.priority <= 4 or (item.priority == 30 and len(findings) < 3):
            findings.append(cleaned)
        else:
            sections.append(cleaned)
    thesis = "The available evidence is too limited for a broad conclusion."
    thesis_refs = []
    if findings:
        lead = findings.pop(0)
        thesis = lead.text + (" " + lead.caveats[0] if lead.caveats else "")
        thesis_refs = lead.references
    elif report.valuation_assessment:
        thesis = report.valuation_assessment.explanation
        thesis_refs = report.valuation_assessment.references
    elif risks:
        thesis = "The clearest evidence concerns risk. The assessment is limited to the measures shown below."
    conditions, monitors = [], []
    names = {p.metric for p in report.metrics}
    for name, watch, change in (
        ("Operating margin", "Operating margin in the next comparable results.",
         "If operating margin falls year over year, each unit of sales will contribute less operating profit."),
        ("Free cash flow", "Operating cash flow alongside capital spending.",
         "If spending rises faster in absolute terms than operating cash flow, free cash flow will fall."),
        ("Net debt", "Cash balances and outstanding borrowings at the next reporting date.",
         "If debt rises without an equal increase in cash, net debt will rise."),
    ):
        if name in names:
            monitors.append(watch)
            conditions.append(change)
    if version >= 3:
        indexed = {item.id: item for item in core}
        if "recent_trend" in indexed:
            monitors.append("The next confirmed closes relative to the rolling 20-session average.")
            if not conditions:
                conditions.append("A sustained move across the rolling average would change the short-term price signal.")
        if "fcf_bridge" in indexed and "Lower spending accounted" in indexed["fcf_bridge"].text:
            conditions = [("A rebound in capital spending could reverse part of the free cash flow gain "
                           "unless operating cash flow keeps pace.") if line.startswith("If spending rises") else line
                          for line in conditions]
    if report.valuation_assessment and not conditions:
        monitors.append("Earnings revisions and changes in comparable valuations.")
    assumptions = list(dict.fromkeys(a for a in report.assumptions if readable(a) and
                        re.search(r"unadjusted|discount rate|fiscal year|growth rate|reporting currency", a, re.I)
                        and not re.search(r"\d|https?://|=", a)))
    publication = Publication(version=version, thesis=thesis, thesisReferences=thesis_refs, findings=findings, risks=risks, sections=sections, coverage=rows,
                       monitors=monitors, conditions=conditions, caveat=caveat, assumptions=assumptions,
                       limitations=list(dict.fromkeys(_limits(report))))
    return reader_publication(report, publication) if version == 4 else publication

