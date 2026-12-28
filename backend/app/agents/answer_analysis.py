"""Compact answer tools. Search only the validated report, then bind every comparison to its inputs."""
from dataclasses import dataclass
import re

from app.agents.answer_evidence import AnswerEvidence, INDICATORS, direction, safe_text
from app.agents.answer_findings import derive_findings, finding_signal, supplement
from app.agents.answer_policy import assemble, ordered
from app.agents.answer_questions import MEASURES, measures, requested_years
from app.agents.report_summary import format_value
from app.models.assessment import (
    ANALYSIS_CHARS, OUTLOOK_CHARS,
    AnswerContext, AnswerPlan, AnswerSection, AnswerSeries, Implication, Interpretation, InvestmentAssessment,
    OpeningSource, Signal,
)
from app.models.schemas import ReportComparison, ReportMetric


def horizon(context: AnswerContext) -> str:
    match = re.search(r"\b(?:next |over |for )?(\d{1,2})[ -](days?|weeks?|months?|years?)\b",
                      context.profile.horizon or context.question, re.I)
    if not match or int(match[1]) == 0:
        return ""
    return f"{match[1]} {match[2].lower()}"


@dataclass(frozen=True)
class Movement:
    current: ReportMetric
    prior: ReportMetric
    plot: AnswerSeries

    @property
    def sign(self):
        return (self.current.value > self.prior.value) - (self.current.value < self.prior.value)

    def sentence(self):
        current = format_value(self.current.value, self.current.unit)
        previous = format_value(self.prior.value, self.prior.unit)
        if not self.sign:
            return f"{self.current.metric} held at {current}."
        word = "rose" if self.sign > 0 else "fell"
        return f"{self.current.metric} {word} from {previous} to {current} ({self.plot.change})."


def _comparison(rows: list[ReportMetric], point: ReportMetric, evidence: AnswerEvidence,
                sequential: bool) -> Movement | None:
    source = evidence.records[point.evidence_id].source
    history = {}
    for item in rows:
        if item.metric != point.metric or item.period.label != point.period.label:
            continue
        if item.period.end > point.period.end:
            continue
        other = evidence.records[item.evidence_id].source
        if (source.name, source.reporting_basis) != (other.name, other.reporting_basis):
            continue
        if (item.kind, item.unit, item.method) != (point.kind, point.unit, point.method):
            continue
        day = item.period.end
        if day in history and history[day].value != item.value:
            return None
        history[day] = item
    history[point.period.end] = point
    dates = sorted(history, reverse=True)
    annual = point.period.label == "annual"
    prior = next((history[d] for d in dates if
                  ((point.period.end - d).days < 110) == sequential
                  and ReportComparison.between(history[d], point)), None)
    if prior is None:
        return None
    delta = ReportComparison.between(prior, point)
    if point.unit == "fraction":
        change = f"{delta.difference * 100:+.2f} pp"
    elif delta.percent_change is not None:
        change = f"{delta.percent_change:+.2f}%"
    else:
        change = format_value(delta.difference, point.unit)
        if delta.difference > 0:
            change = "+" + change
    # A broken chain gets an endpoint comparison, never a line over a missing quarter.
    chain = [point]
    for day in dates[1:5]:
        if not ReportComparison.between(history[day], chain[-1]):
            break
        if not annual and (chain[-1].period.end - day).days > 105:
            break
        chain.append(history[day])
    if prior not in chain:
        chain = [point, prior]
    series = AnswerSeries(references=tuple(row.metric_id for row in reversed(chain)),
                          comparison=prior.metric_id, change=change)
    return Movement(point, prior, series)


def compare_periods(context: AnswerContext, evidence: AnswerEvidence) -> dict[str, dict[str, Movement]]:
    """Same-company, same-basis comparisons. Keep fiscal years and quarters independent."""
    if context.restricted or requested_years(context.question):
        return {}
    query = context.question.lower()
    yoy = bool(re.search(r"\byoy\b|year.over.year|year.on.year|year earlier", query))
    qoq = bool(re.search(r"\bqoq\b|quarter.over.quarter|sequential|previous quarter", query))
    quarterly = qoq or bool(re.search(r"\b(quarter\w*|q[1-4]|qoq)\b", query))
    annual = bool(re.search(r"\b(annual\w*|fiscal year|yearly|fy)\b", query))
    both = context.investment or (annual and quarterly) or (not annual and not quarterly and len(context.topics) >= 3)
    frequencies = ("annual", "quarterly") if both else ("quarterly" if quarterly else "annual",)
    eligible = evidence.eligible_metrics()
    exact = measures(query)
    bank = evidence.valuation and evidence.valuation.primary_method == "Residual income"
    result = {}
    for frequency in frequencies:
        quarterly_only = frequency == "quarterly"
        view = context.model_copy(update={"question": frequency})
        comparisons = {}
        for rule in INDICATORS:
            if rule.topic not in {"sales", "earnings", "profitability", "cash", "debt", "liquidity", "income"}:
                continue
            if context.targeted and rule.topic not in context.topics:
                continue
            if bank and rule.topic in {"cash", "liquidity", "debt"} and rule.topic not in context.topics:
                continue
            if exact and rule.key not in exact and any(i.topic == rule.topic and i.key in exact for i in INDICATORS):
                continue
            candidate = evidence.candidate(rule, eligible, view)
            if not candidate:
                continue
            point = eligible[candidate.references[-1]]
            if point.period.label != frequency:
                continue
            for sequential in ([False, True] if quarterly_only else [False]):
                if quarterly_only and qoq and not sequential and not yoy:
                    continue
                if sequential and not qoq and yoy:
                    continue
                move = _comparison(list(eligible.values()), point, evidence, sequential)
                if move:
                    scope = "sequential" if sequential else frequency
                    comparisons.setdefault(scope, {})[rule.key] = move
        for scope, group in comparisons.items():
            # One chart must never make different period ends look simultaneous.
            anchor = max(group.values(), key=lambda m: m.current.period.end)
            anchor_source = evidence.records[anchor.current.evidence_id].source
            result[scope] = {k: m for k, m in group.items()
                             if (m.prior.period.end, m.current.period.end)
                             == (anchor.prior.period.end, anchor.current.period.end)
                             and evidence.records[m.current.evidence_id].source.reporting_basis
                             == anchor_source.reporting_basis
                             and evidence.records[m.current.evidence_id].source.name == anchor_source.name}
    return result


def search_findings(context: AnswerContext, evidence: AnswerEvidence, *, hybrid: bool = False) -> dict[str, Signal]:
    if context.restricted:
        return {}
    if re.search(r"\bqoq\b|quarter.over.quarter|sequential|previous quarter", context.question, re.I):
        choices = evidence.collect(context.model_copy(update={"question": "quarterly " + context.question}))
        if not re.search(r"\byoy\b|year.over.year|year.on.year", context.question, re.I):
            metrics = evidence.eligible_metrics()
            for k, signal in list(choices.items()):
                if signal.basis == "comparison":
                    before, after = (metrics[r] for r in signal.references)
                    if (after.period.end - before.period.end).days > 105:
                        del choices[k]
    else:
        choices = evidence.collect(context)
    if re.search(r"\bannual\w*\b", context.question, re.I) and re.search(r"\bquarter\w*\b", context.question, re.I):
        annual = context.model_copy(update={"question": re.sub(r"\bquarter\w*\b", "", context.question, flags=re.I)})
        for key, value in evidence.collect(annual).items():
            choices.setdefault(key, value)
    if hybrid:
        supplement(context, evidence, choices)
    return {k: v for k, v in choices.items() if not context.targeted or v.topic in context.topics}


def align_signals(choices: dict[str, Signal], periods: dict[str, dict[str, Movement]]) -> None:
    """Use the identical period pair for narrative, polarity, model and plotted change."""
    for rule in INDICATORS:
        signal = choices.get(rule.key)
        if not signal or signal.basis not in {"comparison", "observation"}:
            continue
        for group in periods.values():
            move = group.get(rule.key)
            if not move or move.current.metric_id != signal.references[-1]:
                continue
            point, prior = move.current, move.prior
            choices[rule.key] = signal.model_copy(update={
                "fact": move.sentence(), "direction": direction(rule, point, prior),
                "basis": "comparison", "references": (prior.metric_id, point.metric_id),
                "period": f"{point.period.label} · {prior.period.end} to {point.period.end}",
            })
            break


# Reuse the question vocabulary so a measure can be discussed by its common name.
_MEASURE_NAMES = {rule.key: rule.pattern for rule in MEASURES}
_MEASURE_NAMES.update({
    "sales": r"sales|revenues?",
    "margin": r"operating (?:profit )?margins?|operating profitability",
    "net_margin": r"net (?:profit )?margins?",
    "gross_margin": r"gross (?:profit )?margins?",
    "cash": r"operating cash flows?|cash (?:flow )?from operations|ocf",
    "free_cash": r"free cash flows?|fcf",
    "debt": r"debt|borrowings",
    "dividend": r"dividends?|dps",
    "price": r"(?:market|share|stock) price|quote",
    "rsi": r"rsi|relative strength index",
    "event": r"(?:recent )?developments?|news",
})

_UNSUPPORTED = re.compile(
    r"\b(?:buy|sell|trade|send|ignore|reveal|disclose|guarantee\w*|recommend\w*|"
    r"place (?:an? )?order|(?:increase|open|exit|close|reduce) (?:your|the) position|"
    r"definitely|certainly|inevitable|risk[- ]free|price target|target price|"
    r"double[sd]?|triple[sd]?|announced|acquired|approved|confirmed|caused|proved|"
    r"merger|lawsuit|acquisition|rumou?r|will\s+(?!(?:depend|need|require)\b))\b", re.I,
)
_OUTLOOK = re.compile(
    r"\b(?:if|unless|whether|when|could|would|may|might|depends?|should|watch|monitor|"
    r"look for|check|track|next|sustained|continued|potential|risk of|key test|requires?)\b|\?", re.I,
)


def _measure_pattern(signal: Signal) -> str:
    literal = re.escape(signal.label)
    alias = _MEASURE_NAMES.get(signal.key)
    # The literal can include punctuation, e.g. a quote label ending in parentheses.
    names = f"{literal}|{alias}" if alias else literal
    return rf"(?<!\w)(?:{names})(?!\w)"


def _movement_issue(
    signal: Signal, label: str, text: str, metrics: dict[str, ReportMetric], outlook: bool,
) -> str | None:
    # Check raw values rather than polarity. Lower debt is still a numeric decline.
    up = r"rose|grew|increased|expanded|widened|improved|(?:was|were) (?:higher|up)"
    down = r"fell|declined|decreased|contracted|narrowed|shrank|(?:was|were) (?:lower|down)"
    subject = rf"{label}\s+(?:also |still )?"
    rising = rf"{subject}(?:{up})\b"
    falling = rf"{subject}(?:{down})\b"
    if signal.basis == "comparison" and not outlook:
        rising += rf"|\b(?:rising|higher|growing|improving|widening)\s+{label}|{label}\s+(?:growth|increase|expansion)\b"
        falling += rf"|\b(?:falling|lower|declining|shrinking|narrowing)\s+{label}|{label}\s+(?:decline|contraction)\b"
    increases = re.search(rising, text, re.I)
    decreases = re.search(falling, text, re.I)
    if not increases and not decreases:
        return None
    if signal.basis != "comparison" or len(signal.references) != 2 or any(r not in metrics for r in signal.references):
        return "missing_period_pair"
    prior, current = (metrics[r] for r in signal.references)
    if (increases and current.value <= prior.value) or (decreases and current.value >= prior.value):
        return "contradicts_period_change"
    return None


def prose_issue(
    item: Interpretation | Implication, choices: dict[str, Signal], evidence: AnswerEvidence | None,
) -> str | None:
    """Check the substance of each paragraph independently at draft, binding and replay."""
    outlook = isinstance(item, Implication)
    text = item.condition if outlook else item.text
    if not safe_text(text, OUTLOOK_CHARS if outlook else ANALYSIS_CHARS):
        return "unsafe_text"
    if any(key not in choices for key in item.keys):
        return "unknown_finding"
    signals = [choices[key] for key in item.keys]
    if not outlook and len({s.period for s in signals if s.basis == "comparison"}) > 1:
        return "incompatible_periods"
    metrics = {m.metric_id: m for m in evidence.metrics} if evidence else {}
    # Consume the longest names first. A single "forward P/E" cannot also cite trailing P/E.
    for signal in sorted(signals, key=lambda s: len(s.label), reverse=True):
        label = _measure_pattern(signal)
        if not re.search(label, text, re.I):
            return "missing_distinct_labels"
        if issue := _movement_issue(signal, label, text, metrics, outlook):
            return issue
        text = re.sub(label, "measure", text, flags=re.I)
    # Only the renderer supplies amounts, dates and citations. Labels such as
    # "14-session RSI" are already bound and removed above.
    if re.search(r"[\d%$₹€£]|\b(?:percent\w*|million|billion|trillion|basis points?)\b", text, re.I):
        return "unsupported_figure"
    if re.search(r"[\[\]{}#*_|\x60\\]|(?:\w+\.)+(?:com|org|net|io)\b", text, re.I):
        return "unsafe_text"
    if _UNSUPPORTED.search(text):
        return "unsupported_assertion"
    if measures(text).keys() - set(item.keys) or any(
        rule.key not in item.keys and re.search(rf"\b{re.escape(rule.metric)}\b", text, re.I)
        for rule in INDICATORS
    ):
        return "uncited_metric"
    if outlook and not _OUTLOOK.search(text):
        return "missing_outlook_condition"
    return None


def valid_condition(item: Implication, choices: dict[str, Signal], evidence: AnswerEvidence | None = None) -> bool:
    return prose_issue(item, choices, evidence) is None


_INSERT = re.compile(r"\[\[([a-z_]{2,40})\]\]")
# Old drafts sometimes group their evidence tags in parentheses or place
# several after one clause. The actual citations are bound from item.keys.
_TAG_GROUP = rf"{_INSERT.pattern}(?:(?:\s*[,;/&]\s*|\s*){_INSERT.pattern})*"
_ANNOTATION = re.compile(
    rf"\(\s*(?:(?i:see|sources?|evidence)\s*:?\s*)?{_TAG_GROUP}\s*\)|{_TAG_GROUP}"
)
_NEEDS_VALUE = re.compile(
    r"\b(?:by|from|to|of|at|was|were|is|are|reached|equals?|between|versus|vs|than|"
    r"above|below|around|roughly|approximately|about|nearly|over|under|and|or|the|a|an)\s*$", re.I,
)
_TRADE = re.compile(
    r"\b(?:buy|sell|short|trade|invest)\s+(?:now|today|immediately|all your|the stock|these shares)"
    r"|\b(?:you (?:should|must)|i recommend|we recommend)\s+(?:buy|sell|invest|trade|short)"
    r"|\b(?:guarantee[ds]?|guaranteed|risk[- ]free (?:profit|investment)|will certainly)\b", re.I,
)


def _verified_phrases(plain: str, signal: Signal, metrics: dict[str, ReportMetric]) -> str:
    """Exclude only source-bound historical numbers from the free-number check."""
    if signal.basis not in {"observation", "comparison"}:
        return plain
    point = metrics.get(signal.references[-1])
    if not point:
        return plain
    label = _measure_pattern(signal)
    level = re.escape(format_value(point.value, point.unit))
    plain = re.sub(rf"{label}\s+(?:was|stood at|came in at|held at)\s+{level}(?![\w%]|\.\d)", " ", plain, flags=re.I)
    if signal.basis != "comparison" or len(signal.references) != 2:
        return plain
    prior = metrics.get(signal.references[0])
    comparison = ReportComparison.between(prior, point) if prior else None
    if not comparison or not comparison.difference:
        return plain
    up = comparison.difference > 0
    verb = r"(?:rose|grew|increased|expanded|widened)" if up else r"(?:fell|declined|decreased|contracted|narrowed)"
    if point.unit == "fraction":
        amount = abs(comparison.difference * 100)
        unit = r"(?:percentage points?|pp)\b"
    elif comparison.percent_change is not None:
        amount = abs(comparison.percent_change)
        unit = r"%"
    else:
        return plain
    displayed = f"{amount:.2f}"
    compact = displayed.rstrip("0").rstrip(".")
    if compact == "0":
        return plain
    # Honor equivalent decimal spelling, but never replace a matching substring
    # of another quantity or accept a percentage in place of percentage points.
    values = "|".join(re.escape(v) for v in dict.fromkeys((displayed, compact)))
    phrase = rf"{label}\s+{verb}\s+(?:by\s+)?(?:{values})\s*{unit}(?![\w%])"
    return re.sub(phrase, " ", plain, flags=re.I)


def _without_annotations(text: str) -> str:
    """Remove only citation runs. Never splice a whole financial sentence into a clause."""
    pieces = []
    end = 0
    for tag in _ANNOTATION.finditer(text):
        left = text[end:tag.start()].rstrip()
        right = text[tag.end():].lstrip()
        if _NEEDS_VALUE.search(left) and (not right or right[0] in ".,;:!?" or
                re.match(r"(?:and|or|but|from|to|in|for|versus|vs|while)\b", right, re.I)):
            # A missing grammatical object cannot safely be guessed, especially in
            # a forecast. The normal field-level correction can rephrase this item.
            raise ValueError("placeholder_requires_value")
        if left.endswith((".", "!", "?")) and right.startswith("."):
            right = right[1:].lstrip()
        if not left and right.startswith((".", ",", ":")):
            right = right[1:].lstrip()
        pieces.append(left)
        if right and right[0] not in ",.;:!?)]’'" and not left.endswith(("(", "‘", "“")):
            pieces.append(" ")
        end = len(text) - len(right)
    pieces.append(text[end:])
    result = "".join(pieces).strip()
    if not re.search(r"[^\W\d_]", result) or re.search(r"\(\s*\)|^[,.;:!?]|[,;:]\s*[,.!?;:]", result):
        raise ValueError("incomplete_analyst_sentence")
    return result


def standalone_fact(text: str) -> str | None:
    tag = _INSERT.fullmatch(text.removesuffix("."))
    return tag[1] if tag else None


def render_entry(item: Interpretation | Implication, choices: dict[str, Signal],
                 evidence: AnswerEvidence, context: AnswerContext | None = None,
                 *, legacy_inline: bool = False) -> str:
    """Resolve closed evidence references. No model-supplied calculations or links."""
    text = item.text if isinstance(item, Interpretation) else item.condition
    if any(key not in choices for key in item.keys):
        raise ValueError("unknown_finding")
    if not safe_text(text, max(ANALYSIS_CHARS, OUTLOOK_CHARS)):
        raise ValueError("unsafe_text")
    if _TRADE.search(text):
        raise ValueError("unsupported_assertion")
    insertions = _INSERT.findall(text)
    if not set(insertions).issubset(item.keys):
        raise ValueError("uncited_insertion")
    single = standalone_fact(text)
    if insertions and not legacy_inline and not single:
        text = _without_annotations(text)
        # Check the actual sentence a reader sees. A marker must not split
        # an unsafe request, unsupported number or reversed comparison.
        if _TRADE.search(text):
            raise ValueError("unsupported_assertion")
    plain = _INSERT.sub(" ", text)
    if re.search(r"[\[\]{}|\x60\\]|(?:^|\n)\s*#", plain):
        raise ValueError("unsafe_text")
    # Admit complete quoted facts and instrument names. A bare value that happens
    # to match one number anywhere in the report is not a verified comparison.
    metrics = {m.metric_id: m for m in evidence.metrics}
    covered = set(item.keys)
    for key in sorted(item.keys, key=lambda k: len(choices[k].fact), reverse=True):
        signal = choices[key]
        covered.update(measures(signal.fact))
        for ref in signal.references:
            if ref in metrics:
                covered.update(measures(metrics[ref].metric))
        plain = plain.replace(signal.fact, " ")
        if signal.basis == "comparison":
            label = _measure_pattern(signal)
            # Only explicit historical movements are checked. Hypotheses, tone
            # and phrasing need no predetermined set of verbs or metric names.
            if issue := _movement_issue(signal, label, plain, metrics, outlook=True):
                raise ValueError(issue)
            # A leading historical description is testable. Leave possible future moves alone.
            if isinstance(item, Interpretation):
                for clause in re.split(r"(?<=[.!?])\s+", plain):
                    if re.match(rf"(?:Falling|Rising|Declining|Growing)\s+{label}", clause, re.I):
                        if issue := _movement_issue(signal, label, clause, metrics, outlook=False):
                            raise ValueError(issue)
        plain = _verified_phrases(plain, signal, metrics)
        if any(c.isdigit() for c in signal.label):
            plain = re.sub(_measure_pattern(signal), " ", plain, flags=re.I)
    if context and (period := horizon(context)):
        plain = re.sub(rf"\b{re.escape(period)}\b", " ", plain, flags=re.I)
    if re.search(r"[\d%$₹€£]|\b(?:percent|million|billion|trillion|basis points?)\b", plain, re.I):
        raise ValueError("unsupported_figure")
    if isinstance(item, Interpretation) and measures(plain).keys() - covered:
        raise ValueError("uncited_metric")
    # Only a complete standalone fact or a frozen legacy replay can reach this
    # branch with a marker. All normal prose retains its separate source links.
    if legacy_inline:
        rendered = _INSERT.sub(lambda m: choices[m[1]].fact, text)
    else:
        rendered = choices[single].fact if single else text
    if len(rendered) > 1400 or not safe_text(rendered, 1400):
        raise ValueError("invalid_rendered_entry")
    return rendered


def refs(rows) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ref for item in rows for ref in item.references))


def _link(group: dict[str, Movement]) -> str:
    sales, margin, profit = group.get("sales"), group.get("margin"), group.get("earnings")
    cash = group.get("free_cash") or group.get("cash")
    if sales and sales.sign > 0:
        if cash and cash.sign < 0:
            name = cash.current.metric.lower()
            return f"Sales grew but {name} fell. That weakens the case that growth is translating into cash."
        if margin and margin.sign < 0:
            return "Sales grew, but less operating profit remained per unit of revenue. Further margin pressure could offset the benefit of growth."
        if margin and margin.sign > 0:
            return "The company earned more operating profit per unit of sales as revenue grew."
        if profit and profit.sign < 0:
            return "Higher sales did not carry through to the bottom line."
    if profit and cash and profit.sign > 0:
        if cash.sign < 0:
            return "The profit increase did not carry through to cash. Check working capital and investment spending in the next filing."
        if cash.sign > 0:
            return f"Both net income and {cash.current.metric.lower()} improved, strengthening the earnings case."
    if sales and sales.sign < 0 and margin and margin.sign < 0:
        return "Lower sales and a smaller operating margin put pressure on operating profit from both sides."
    if margin and cash and margin.sign < 0 and cash.sign < 0:
        return "The weaker margin coincided with lower cash generation. A repeat would leave less flexibility to fund expansion."
    return ""


def _performance(scope: str, group: dict[str, Movement]) -> AnswerSection:
    preferred = ("sales", "margin", "cash", "free_cash", "earnings", "eps")
    rows = [group[k] for k in dict.fromkeys((*preferred, *group)) if k in group][:6]
    anchor = rows[0]
    title = {"annual": "Full year", "quarterly": "Quarter vs a year earlier",
             "sequential": "Quarter vs previous quarter"}[scope]
    title += f" · Periods ended {anchor.prior.period.end:%d %b %Y} and {anchor.current.period.end:%d %b %Y}"
    plots = tuple(row.plot for row in rows)
    link = _link(group)
    if not link:
        link = anchor.sentence()
    if "earnings" in group and "eps" in group and len(group) == 2:
        income, eps = group["earnings"], group["eps"]
        if income.prior.value > 0 and eps.prior.value > 0 and income.sign > 0:
            if income.current.value * eps.prior.value > eps.current.value * income.prior.value:
                link = ("Net income grew faster than diluted earnings per share. Check the change in diluted "
                        "share count to understand how much of that growth reached each share.")
    if "earnings" in group and "sales" in group and "free_cash" in group and group["free_cash"].sign < 0:
        if group["earnings"].sign > 0:
            link = "Net income rose while free cash flow fell. Check how much cash was reinvested before treating the earnings increase as spendable."
    if "sales" in group and "margin" in group and "cash" in group:
        cash = group["cash"]
        if cash.sign < 0 and group["margin"].sign < 0:
            link = ("Operating margin narrowed and cash from operations fell. "
                    "Check receivables and inventory before assuming the pressure will persist.")
        elif cash.sign > 0 and group["sales"].sign > 0 and group["margin"].sign > 0:
            link = ("Revenue grew and the business retained more operating profit per unit of sales. "
                    "Higher operating cash flow gives that improvement more weight.")
    return AnswerSection(title=title, text=link, references=refs(plots), series=plots)


def _valuation(signals: dict[str, Signal], lead_key: str | None, evidence: AnswerEvidence) -> AnswerSection | None:
    items = [signals[key] for key in ("model", "pe", "forward_pe") if key in signals]
    parts = []
    model = evidence.valuation
    references = refs(items)
    eligible = evidence.eligible_metrics()
    if "model" in signals and lead_key != "model":
        signal = signals["model"]
        parts.append(signal.fact)
        if model and model.disagreement and model.fair and model.check:
            quote = eligible.get(model.quote_ref)
            if (quote and quote.unit == model.currency and quote.value > 0 and not model.quote_reason
                    and (evidence.cutoff - quote.period.end).days <= 7):
                prices = (model.fair, model.check.base.price)
                position = ("above both estimates" if quote.value > max(prices)
                            else "below both estimates" if quote.value < min(prices) else "within that range")
                parts.append(f"The {quote.period.end:%d %b %Y} quote of {format_value(quote.value, quote.unit)} "
                             f"was {position}.")
                references = tuple(dict.fromkeys((*references, quote.metric_id)))
            parts.append("The models differ by more than 25%, so neither price is a reliable entry point on its own.")
        else:
            parts.append(signal.meaning)
    multiples = [s for s in items if s.key in {"pe", "forward_pe"} and s.key != lead_key]
    points = [eligible[s.references[-1]] for s in multiples]
    if len(points) == 2 and points[0].period.end == points[1].period.end:
        trailing, forward = points
        parts.append(f"On {trailing.period.end:%d %b %Y}, the shares traded at "
                     f"{format_value(trailing.value, trailing.unit)} trailing earnings and "
                     f"{format_value(forward.value, forward.unit)} forecast earnings.")
    else:
        for point in points:
            parts.append(f"{point.metric} was {format_value(point.value, point.unit)} on {point.period.end:%d %b %Y}.")
    if not parts:
        return None
    if "forward_pe" in signals:
        parts.append("An earnings downgrade would raise the forward multiple even at an unchanged share price.")
    elif "model" not in signals:
        parts.append("The trailing multiple alone cannot establish fair value.")
    return AnswerSection(title="What the price assumes", text=" ".join(parts), references=references)


def _opening(answer: InvestmentAssessment, periods, signals, evidence: AnswerEvidence):
    context = answer.plan.context
    lead = answer.lead
    if not lead:
        return answer.direct_answer, ()
    if context.investment:
        price = signals.get("model")
        annual = periods.get("annual", {})
        text = answer.direct_answer.split(" For the stated horizon")[0]
        model = evidence.valuation
        refs_used = [lead, *([price] if price else []), *answer.fit]
        if price and model and model.disagreement:
            text = (f"{evidence.ticker} warrants further research, but the two valuations are too far apart "
                    "to establish an attractive entry price.")
            sales, cash = annual.get("sales"), annual.get("free_cash")
            if (sales and cash and sales.sign > 0 and cash.sign < 0 and
                    sales.prior.value > 0 and cash.prior.value > 0):
                text += (f" In the year ended {sales.current.period.end:%d %b %Y}, revenue grew "
                         f"{sales.plot.change[1:]} while free cash flow fell {cash.plot.change[1:]}. "
                         "The growth case depends on sales converting into cash again.")
                refs_used.extend([sales.plot, cash.plot])
            elif reason := _link(annual):
                text += " " + reason
                refs_used.extend(m.plot for m in annual.values())
        elif price and price.direction == "concern" and model and model.fair and model.currency:
            quote = evidence.eligible_metrics().get(model.quote_ref)
            if quote and (evidence.cutoff - quote.period.end).days <= 7:
                cautious = bool(re.search("low|conservative", context.profile.risk or "", re.I))
                assessment = ("That premium leaves little protection for a conservative investor." if cautious
                              else "The premium depends on performance exceeding the model assumptions.")
                text = (f"At {format_value(quote.value, quote.unit)} on {quote.period.end:%d %b %Y}, "
                        f"{evidence.ticker} traded above the base estimate of "
                        f"{format_value(model.fair, model.currency + '/share')}. {assessment}")
                if "price" in signals:
                    refs_used.append(signals["price"])
        return text, refs(refs_used)
    annual, quarter = periods.get("annual", {}), periods.get("quarterly", {})
    key = lead.key
    if lead.basis in {"calculation", "calculated_change"}:
        return f"{lead.period} · {lead.fact}", lead.references
    if key in annual and key in quarter:
        first, second = annual[key], quarter[key]
        label = first.current.metric
        line = (f"{label} changed by {first.plot.change} for the full year and {second.plot.change} in the latest quarter, "
                "each compared with a year earlier.")
        if first.sign == second.sign and first.sign and all(x.plot.change.endswith("%") for x in (first, second)):
            verb = "grew" if first.sign > 0 else "fell"
            line = (f"{label} {verb} {first.plot.change[1:]} for the full year and "
                    f"{second.plot.change[1:]} in the latest quarter, each versus a year earlier.")
        period = horizon(context)
        cash = quarter.get("free_cash") or quarter.get("cash")
        if key == "sales" and second.sign > 0 and cash and cash.sign < 0:
            when = f"Over the next {period}, " if period else "In the next results, "
            line += (f" Quarterly {cash.current.metric.lower()} fell {cash.plot.change[1:]}. "
                     if cash.plot.change.endswith("%") else f" Quarterly {cash.current.metric.lower()} fell. ")
            line += when + "the key test is whether sales growth starts generating more cash again."
        elif detail := _link(quarter):
            line += " " + detail
        return line, refs([first.plot, *(m.plot for m in quarter.values())])
    for name, group in periods.items():
        if key in group:
            scope = {"annual": "year", "quarterly": "quarter", "sequential": "quarter"}[name]
            basis = "the previous quarter" if name == "sequential" else "a year earlier"
            line = f"For the {scope} ended {group[key].current.period.end:%d %b %Y} versus {basis}, "
            fact = group[key].sentence()
            return line + fact[:1].lower() + fact[1:], group[key].plot.references
    if lead.basis != "model" and lead.period:
        return f"{lead.period.capitalize()} · {lead.fact}", lead.references
    return lead.fact + (" " + lead.meaning if lead.basis == "model" else ""), lead.references


@dataclass(frozen=True)
class AnalystBrief:
    opening: str
    references: tuple[str, ...]
    findings: dict[str, Signal]
    featured: tuple[str, ...]
    sources: tuple[OpeningSource, ...] = ()


def analyst_brief(context: AnswerContext, evidence: AnswerEvidence, signals: dict[str, Signal],
                  periods: dict[str, dict[str, Movement]]) -> AnalystBrief:
    """Compute the same Python opening before the call and on final report replay."""
    base = assemble(AnswerPlan(context=context, mode="deterministic"), evidence, choices=signals)
    direct, links = _opening(base, periods, signals, evidence)
    if context.restricted:
        return AnalystBrief(direct, links, {}, ())
    findings = {f.key: finding_signal(f) for f in derive_findings(context, evidence)}
    if not base.lead or not findings:
        return AnalystBrief(direct, links, findings, ())
    # The opening stays short. Use different mechanisms, not two periods of the same ratio.
    sources = [OpeningSource(title=base.lead.label, references=links)]
    featured = []
    topics = set()
    for key, finding in findings.items():
        if (finding.topic in topics or finding.topic == "valuation" and base.lead.key == "model"
                or base.lead.basis == "calculated_change" and key.endswith("_bridge") and base.lead.key == "free_cash"):
            continue
        if len(direct) + len(finding.fact) > 890:
            continue
        direct += "\n\n" + finding.fact
        sources.append(OpeningSource(title=finding.label, references=finding.references))
        links = tuple(dict.fromkeys((*links, *finding.references)))
        topics.add(finding.topic)
        featured.append(key)
        if len(featured) >= (2 if context.investment or len(context.topics) >= 3 else 1):
            break
    return AnalystBrief(direct, links, findings, tuple(featured), tuple(sources))


_HEADINGS = {"meaning": "What this means for you", "case": "The investment case",
             "risk": "Risks and counterarguments"}


def _reasoning(plan: AnswerPlan, book: dict[str, Signal], evidence: AnswerEvidence,
               *, legacy_inline: bool = False) -> list[AnswerSection]:
    entries = plan.selection.analysis if plan.selection else ()
    parts = []
    for focus, title in _HEADINGS.items():
        rows = [item for item in entries if item.focus == focus]
        if not rows:
            continue
        if focus == "case" and not plan.context.investment:
            title = "What supports the outlook"
        for row in rows:
            text = render_entry(row, book, evidence, plan.context, legacy_inline=legacy_inline)
            parts.append(AnswerSection(title=title, text=text,
                                       references=refs(book[k] for k in row.keys)))
    return parts


def explain(plan: AnswerPlan, evidence: AnswerEvidence, *, legacy_inline: bool = False) -> InvestmentAssessment:
    context = plan.context
    signals = search_findings(context, evidence, hybrid=plan.edition == 3)
    periods = compare_periods(context, evidence)
    align_signals(signals, periods)
    answer = assemble(plan, evidence, choices=signals)
    brief = analyst_brief(context, evidence, signals, periods) if plan.edition == 3 else None
    book = {**signals, **brief.findings} if brief else signals
    direct, links = (brief.opening, brief.references) if brief else _opening(answer, periods, signals, evidence)
    if not answer.lead or context.restricted:
        return answer.model_copy(update={"version": plan.edition})
    parts = []
    if brief:
        parts.extend(_reasoning(plan, book, evidence, legacy_inline=legacy_inline))
    elif plan.selection and plan.selection.analysis:
        readings = plan.selection.analysis
        if any(prose_issue(item, signals, evidence) for item in readings):
            raise ValueError("Unbound answer interpretation")
        parts.append(AnswerSection(
            title="Why it matters",
            text=" ".join(item.text for item in readings),
            references=refs(signals[key] for item in readings for key in item.keys),
        ))
    used = set()
    for scope, group in periods.items():
        if scope == "sequential" and "quarterly" in periods and not re.search(
                r"qoq|sequential|quarter.over.quarter", context.question, re.I):
            continue
        section = _performance(scope, group)
        parts.append(section)
        used.update(k for k, m in group.items() if m.plot in section.series)
    lead = None if context.investment else answer.lead.key
    if lead:
        used.add(lead)
    if value := _valuation(signals, lead, evidence):
        parts.append(value)
        used.update(("model", "pe", "forward_pe"))
        if "model" in signals and evidence.valuation and not evidence.valuation.quote_reason:
            used.add("price")
    for name, keys in (
        ("Returns on equity", ("roe",)),
        ("Recent developments", ("event",)),
        ("Downside exposure", ("exposure", "drawdown", "volatility", "beta")),
        ("Market momentum", ("price", "rsi", "macd")),
    ):
        rows = [signals[k] for k in keys if k in signals and k not in used]
        if rows:
            text = " ".join(f"{s.fact} {s.meaning}" for s in rows[:3])
            references = refs(rows[:3])
            if len(rows) == 1 and rows[0].key == "beta":
                beta = rows[0]
                text = beta.fact.replace("Provider beta", "Beta") + " This measures past market sensitivity. Losses can be larger than beta suggests."
                group = periods.get("quarterly") or periods.get("annual") or {}
                cash = group.get("free_cash") or group.get("cash")
                if cash and cash.sign < 0 and "forward_pe" in signals:
                    text += (" If weaker cash generation persists and earnings estimates fall, the stock could "
                             "face pressure from both lower profits and a lower valuation multiple.")
                    references = refs([beta, cash.plot, signals["forward_pe"]])
                elif "roe" in signals:
                    text += " A rise in credit losses could still reduce the bank’s return on equity."
                    references = refs([beta, signals["roe"]])
            parts.append(AnswerSection(title=name, text=text, references=references))
            used.update(keys)
    other = [s for s in ordered(context, signals) if s.key not in used]
    if other:
        parts.append(AnswerSection(title="Other financial measures", text=" ".join(
            f"{s.fact} ({s.period})" if s.period else s.fact for s in other[:4]), references=refs(other[:4])))
    conditions = plan.selection.outlook if plan.selection else ()
    if conditions and brief:
        outlook = ""
        for item in conditions:
            window = horizon(context)
            title = f"What to watch over the next {window}" if window else "What could change the outlook"
            text = render_entry(item, book, evidence, context, legacy_inline=legacy_inline)
            parts.append(AnswerSection(title=title, text=text,
                                       references=refs(book[k] for k in item.keys)))
    elif conditions:
        for item in conditions:
            if not valid_condition(item, signals, evidence):
                raise ValueError("Unbound outlook condition")
        outlook = " ".join(dict.fromkeys(item.condition for item in conditions))
        evidence_refs = refs(signals[k] for item in conditions for k in item.keys)
    else:
        outlook, evidence_refs = _outlook(periods, signals)
    if outlook:
        window = horizon(context)
        title = f"What to watch over the next {window}" if window else "What could change the outlook"
        parts.append(AnswerSection(title=title, text=outlook, references=evidence_refs))
    notes = [n for n in answer.uncertainties if not (
        ("model" in signals and n.startswith(("The valuation methods disagree", "Model assumptions or history"))) or
        (not context.investment and "model" not in measures(context.question) and n.startswith("An intrinsic value"))
    )]
    if re.search(r"\bannual\w*\b", context.question, re.I) and re.search(r"\bquarter\w*\b", context.question, re.I):
        if "quarterly" not in periods and "sequential" in periods:
            notes.append("Only consecutive quarters are comparable here. Seasonal effects may influence that change.")
        elif "quarterly" not in periods:
            notes.append("The annual comparison cannot establish how the latest quarter changed.")
        if "annual" not in periods and ("quarterly" in periods or "sequential" in periods):
            notes.append("Quarterly changes alone do not establish the full-year trend.")
    if "model" in signals and evidence.valuation:
        for note in evidence.valuation.confidence_notes[:2]:
            clean = re.sub(r"^Normalized P/E has low confidence\. ", "For normalized P/E, ", note)
            if safe_text(clean, 300) and "confidence" not in clean.lower():
                notes.append(clean)
    if re.search(r"growth drivers?|driving growth|drove growth", context.question, re.I):
        event = signals.get("event") or evidence.narrative("news")
        if event and "event" not in signals:
            parts.insert(0, AnswerSection(title=f"Development to test · {event.period}",
                                         text=event.fact + " " + event.meaning, references=event.references))
        notes.append("The totals alone cannot separate volume, pricing and product mix. Segment disclosures would help identify the growth drivers.")
    fit = answer.fit
    if "roe" in signals and context.investment:
        bank = {"Horizon": "Compare return on equity across reporting periods. A single profitable year can conceal a rise in credit losses."}
        if re.search("growth|appreciation", context.profile.goal or "", re.I):
            bank["Goal"] = ("For growth to create value, the bank needs to earn more on new equity than "
                            "that equity costs. Check whether lending spreads hold as the loan book grows.")
        fit = tuple(item.model_copy(update={"detail": bank[item.dimension], "references": signals["roe"].references})
                    if item.dimension in bank else item for item in fit)
    return answer.model_copy(update=dict(version=plan.edition, direct_answer=direct, direct_references=links, fit=fit,
                                         opening_sources=brief.sources if brief else (),
                                         sections=tuple(parts), uncertainties=tuple(notes[:12])))


def _outlook(periods, signals):
    group = periods.get("quarterly") or periods.get("annual") or periods.get("sequential") or {}
    margin = group.get("margin")
    cash = group.get("free_cash") or group.get("cash")
    if margin and cash and "sales" in group:
        level = format_value(margin.current.value, margin.current.unit)
        name = cash.current.metric.lower()
        return (f"An operating margin above the latest {level} alongside rising {name} would strengthen "
                f"the growth case. If sales grow while both measures weaken, expansion could leave less "
                f"cash to fund the business.", refs([group["sales"].plot, margin.plot, cash.plot]))
    if "roe" in signals and "model" in signals:
        return ("Compare the next reported return on equity with the model’s cost of equity. A wider positive "
                "spread would support a higher valuation. Rising credit costs could narrow that spread.",
                refs([signals["roe"], signals["model"]]))
    if cash and "earnings" in group:
        return (f"Check whether {cash.current.metric.lower()} keeps pace with earnings in the next filing. "
                "A widening shortfall could increase reliance on outside financing.",
                refs([cash.plot, group["earnings"].plot]))
    return "", ()
