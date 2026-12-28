"""Read-only tools for constructing answer candidates from validated research."""
from dataclasses import dataclass
from datetime import date
import re

from app.agents.answer_questions import requested_years
from app.agents.guardrails import detect_prompt_injection
from app.agents.publication import readable
from app.agents.report_summary import format_value, metric_label
from app.models.assessment import AnswerContext, Direction, Key, Signal, Topic
from app.models.evidence import Evidence
from app.models.relative_valuation import ValuationV2
from app.models.schemas import Claim, ReportComparison, ReportMetric, ReportSection


@dataclass(frozen=True)
class Indicator:
    key: Key
    topic: Topic
    metric: str
    unit: str
    interpretation: str
    monitor: str
    # A direction is meaningful only for comparable periods, never a level alone.
    improving: int = 0


INDICATORS = (
    Indicator(
        "sales", "sales", "Revenue", "currency",
        "Sales measure demand in money terms. Higher sales need not mean higher profits.",
        "Compare the next revenue change with operating margin to see how much growth reaches earnings.",
        1,
    ),
    Indicator(
        "earnings", "earnings", "Net income", "currency",
        "Net income includes items that may not recur. Cash generation helps test earnings quality.",
        "Check whether cash from operations moves with net income in the next comparable period.",
        1,
    ),
    Indicator(
        "eps", "earnings", "Diluted EPS", "per_share",
        "Per-share earnings reflect changes in both profit and the diluted share count.",
        "Compare diluted share count and total earnings before attributing EPS growth to operations.",
        1,
    ),
    Indicator(
        "margin", "profitability", "Operating margin", "fraction",
        "This measures how much of each unit of sales remains after operating costs.",
        "Look for sustained operating margin changes alongside revenue in the next filing.",
        1,
    ),
    Indicator(
        "net_margin", "profitability", "Net margin", "fraction",
        "Net margin captures taxes and financing as well as operations.",
        "Check whether the margin change also appears in operating profit.",
        1,
    ),
    Indicator(
        "cash", "cash", "Operating cash flow", "currency",
        "Operating cash helps fund investment and debt service before capital spending.",
        "Check whether cash generation persists after working-capital movements reverse.",
        1,
    ),
    Indicator(
        "free_cash", "cash", "Free cash flow", "currency",
        "Cash left after capital spending affects flexibility to repay debt or fund distributions.",
        "Compare operating cash and capital spending separately in the next filing.",
        1,
    ),
    Indicator(
        "debt", "debt", "Total debt", "currency",
        "Debt is a financing commitment. Maturities and interest costs determine near-term pressure.",
        "Compare debt due within a year with cash and operating inflows.",
        -1,
    ),
    Indicator(
        "liquidity", "liquidity", "Current ratio", "x",
        "Coverage depends on how quickly receivables and inventory turn into cash.",
        "Check the next balance sheet for liquid assets relative to short-term obligations.",
    ),
    Indicator(
        "dividend", "income", "Dividend per share", "per_share",
        "A past distribution does not commit the company to the same future payment.",
        "Check the next declared dividend and the cash or capital available to support it.",
    ),
    Indicator(
        "gross_margin", "profitability", "Gross margin", "fraction",
        "Gross margin reflects the share of sales left after direct costs.",
        "Check whether cost pressure carries through to the next operating margin.",
        1,
    ),
    Indicator(
        "forward_pe", "valuation", "Forward P/E", "x",
        "This multiple relies on forecast earnings and can change when estimates are revised.",
        "Check earnings revisions before comparing future and historical multiples.",
    ),
    Indicator(
        "beta", "risk", "Provider beta", "x",
        "Beta measures sensitivity to a benchmark. It does not bound potential losses.",
        "Review the benchmark and estimation window when assessing market exposure.",
    ),
    Indicator(
        "macd", "trend", "MACD histogram", "currency",
        "The histogram measures the gap between the MACD line and its signal.",
        "Compare changes in momentum with closing prices and trading volume.",
    ),
    Indicator(
        "pe", "valuation", "Trailing P/E", "x",
        "A trailing earnings multiple alone cannot establish fair value.",
        "Compare the multiple with a consistent earnings basis and a matched peer group.",
    ),
    Indicator(
        "price", "price", "Quote price", "currency",
        "This is a dated market quote. Intrinsic value depends on separate assumptions.",
        "Recheck the quote and its timestamp before relying on the price comparison.",
    ),
    Indicator(
        "rsi", "trend", "14-session RSI", "oscillator",
        "RSI summarizes recent momentum. It cannot establish long-term earning power.",
        "Look for confirmation in subsequent closing prices and trading volume.",
    ),
    Indicator(
        "drawdown", "risk", "Maximum drawdown", "fraction",
        "The largest recorded peak-to-trough decline is a historical stress example. Losses could be larger.",
        "Compare the depth and recovery time of new declines with the observed drawdown.",
    ),
    Indicator(
        "volatility", "risk", "Annualized volatility", "fraction",
        "Volatility measures dispersion in both directions and does not cap potential losses.",
        "Check whether volatility persists across comparable windows and market conditions.",
    ),
)


def safe_text(value: str, limit: int) -> bool:
    return bool(
        value.strip()
        and len(value) <= limit
        and not detect_prompt_injection(value)
        and not re.search(r"https?://|www\.|[<>]|\b(?:api[_ -]?key|password|authorization)\b", value, re.I)
        and not re.search(r"[\x00-\x08\x0b-\x1f\u202a-\u202e\u2066-\u2069]", value)
    )


def compatible(rule: Indicator, point: ReportMetric, currency: str | None) -> bool:
    if rule.unit == "currency":
        return bool(currency and point.unit == currency)
    if rule.unit == "per_share":
        return bool(currency and point.unit == currency + "/share")
    if rule.unit == "oscillator":
        return point.unit in {"0-100", "0–100"} and 0 <= point.value <= 100
    return point.unit == rule.unit


def direction(rule: Indicator, current: ReportMetric, previous: ReportMetric | None) -> Direction:
    if rule.key == "drawdown" and current.value < 0:
        return "concern"
    if rule.topic in {"earnings", "profitability", "cash"} and current.value < 0:
        return "concern"
    if not previous or previous.value == current.value or not rule.improving:
        return "context"
    if rule.topic == "debt" and current.value < previous.value:
        # A smaller liability by itself says nothing about how it was repaid.
        return "context"
    return "support" if (current.value > previous.value) == (rule.improving > 0) else "concern"


@dataclass
class AnswerEvidence:
    cutoff: date
    currency: str | None
    ticker: str
    sections: list[ReportSection]
    metrics: list[ReportMetric]
    claims: list[Claim]
    records: dict[str, Evidence]
    disputed: set[str]
    valuation: ValuationV2 | None
    has_conflict: bool
    sector: str = ""
    industry: str = ""

    def trusted(self, identifiers: list[str]) -> bool:
        if not identifiers or self.disputed.intersection(identifiers):
            return False
        for identifier in identifiers:
            record = self.records.get(identifier)
            if not record or not record.available_by(self.cutoff):
                return False
            if record.source.listing and record.source.listing != self.ticker:
                return False
            if detect_prompt_injection(record.observation):
                return False
        return True

    def eligible_metrics(self) -> dict[str, ReportMetric]:
        allowed = {ref for s in self.sections if s.status != "failed" for ref in s.references}
        return {
            m.metric_id: m for m in self.metrics
            if m.metric_id in allowed and m.kind in {"derived", "observed"}
            and m.period and m.period.end <= self.cutoff
            and self.trusted([m.evidence_id, *m.input_evidence_ids])
        }

    def candidate(self, rule: Indicator, metrics: dict[str, ReportMetric], context: AnswerContext) -> Signal | None:
        matches = [
            p for p in metrics.values()
            if p.metric == rule.metric and compatible(rule, p, self.currency)
        ]
        if not matches:
            return None
        if rule.topic in {"sales", "earnings", "profitability", "cash", "debt", "liquidity", "income"}:
            frequency = "quarterly" if re.search(r"\b(?:quarter\w*|q[1-4]|qoq)\b", context.question, re.I) else "annual"
            subset = [p for p in matches if p.period.label == frequency]
            if not subset and frequency == "quarterly":
                return None
            matches = subset or [p for p in matches if p.period.label == "quarterly"]
        years = requested_years(context.question)
        if years and not context.investment:
            matches = [p for p in matches if p.period.end.year in years]
            if set(years) != {p.period.end.year for p in matches}:
                return None
        if not matches:
            return None
        matches.sort(key=lambda p: (p.period.end, p.metric_id), reverse=True)
        point = matches[0]
        end = point.period.end
        # Do not silently backfill a blocked, conflicting or incompatible latest period.
        if not years or context.investment:
            for other in self.metrics:
                if (other.metric == point.metric and other.period and other.period.label == point.period.label
                        and end < other.period.end <= self.cutoff):
                    return None
        age = (self.cutoff - end).days
        max_age = {"annual": 475, "quarterly": 155, "interim": 155}.get(point.period.label, 30)
        if (age > max_age and (not years or context.investment)) or (rule.topic == "price" and age > 7):
            return None
        if any(p.period.end == end and p.value != point.value for p in matches):
            return None
        prior = self.previous(point, matches[1:], context)
        period = f"{point.period.label} · {end}"
        fact = f"{metric_label(point)} was {format_value(point.value, point.unit)}."
        refs = [point.metric_id]
        if prior:
            movement = "rose" if point.value > prior.value else "fell"
            if point.value == prior.value:
                fact = f"{metric_label(point)} held at {format_value(point.value, point.unit)}."
            else:
                fact = (
                    f"{metric_label(point)} {movement} from {format_value(prior.value, prior.unit)} "
                    f"to {format_value(point.value, point.unit)}."
                )
            delta = ReportComparison.between(prior, point)
            if delta and delta.difference and point.unit == "fraction":
                fact += f" The change was {delta.difference * 100:+.2f} percentage points."
            elif delta and delta.percent_change is not None and delta.difference:
                fact += f" The change was {delta.percent_change:+.2f}%."
            refs.insert(0, prior.metric_id)
            period = f"{point.period.label} · {prior.period.end} to {end}"
        return Signal(
            key=rule.key,
            topic=rule.topic,
            label=metric_label(point),
            period=period,
            fact=fact,
            meaning=rule.interpretation,
            watch=rule.monitor,
            direction=direction(rule, point, prior),
            references=tuple(refs),
            basis="comparison" if prior else "observation",
        )

    def previous(self, point: ReportMetric, others: list[ReportMetric], context: AnswerContext):
        if point.period.label not in {"annual", "quarterly"}:
            return None
        current = self.records[point.evidence_id].source
        annual_change = re.search(r"\b(?:yoy|year.over.year)\b", context.question, re.I)
        for candidate in others:
            source = self.records[candidate.evidence_id].source
            if (current.name, current.reporting_basis) != (source.name, source.reporting_basis):
                continue
            if not ReportComparison.between(candidate, point):
                continue
            if annual_change and (point.period.end - candidate.period.end).days < 350:
                continue
            if any(x.period.end == candidate.period.end and x.value != candidate.value for x in others):
                return None
            return candidate
        return None

    def scenario(self, metrics: dict[str, ReportMetric]) -> Signal | None:
        v = self.valuation
        if not v or not v.primary or not v.fair or not self.currency or v.currency != self.currency:
            return None
        # The engine validates all inputs, even inputs outside the specialist's display table.
        rows = {p.metric_id: p for p in self.metrics}
        references = tuple(dict.fromkeys(v.references))
        if not references or len(references) > 256:
            return None
        for ref in references:
            p = rows.get(ref)
            if not p or not self.trusted([p.evidence_id, *p.input_evidence_ids]):
                return None
        unit = self.currency + "/share"
        quote = metrics.get(v.quote_ref)
        fact = f"{v.primary.method} estimates {format_value(v.fair, unit)}."
        meaning = "This scenario depends on its inputs. Revisit them when the next results arrive."
        sign: Direction = "context"
        if v.disagreement and v.check:
            fact += f" {v.check.method} gives {format_value(v.check.base.price, unit)}."
            meaning = "The estimates differ by more than 25%. The price evidence is inconclusive."
        elif quote and not v.quote_reason and quote.unit == self.currency and quote.value > 0:
            fact += f" The quote was {format_value(quote.value, unit)} on {quote.period.end}."
            if quote.value > v.fair:
                sign = "concern"
                meaning = "The quote exceeds the base estimate. Stronger performance would be needed to justify the premium."
            elif v.attractive and quote.value <= v.attractive:
                sign = "support"
                meaning = "The quote meets the model’s default 20% margin. That cushion depends on the assumptions holding."
            else:
                meaning = "The quote is within the base estimate but does not meet the default 20% margin."
        else:
            meaning = "Without a comparable market quote this estimate cannot establish a discount."
        return Signal(
            key="model", topic="valuation", label="Valuation", period=str(v.as_of),
            fact=fact, meaning=meaning, direction=sign, references=references, basis="model",
            watch="Recheck the primary assumptions and independent estimate when the next results are released.",
        )

    def narrative(self, role: str) -> Signal | None:
        scope = {ref for s in self.sections if s.specialist == role and s.status != "failed" for ref in s.references}
        for claim in self.claims:
            if claim.claim_id not in scope or not self.trusted(claim.evidence_ids):
                continue
            text = claim.statement
            if not safe_text(text, 300) or not readable(text):
                continue
            if re.search(r"\d|\b(?:buy|sell|guarantee\w*|must invest|will|certainly)\b", text, re.I):
                continue
            if role == "news":
                dates = []
                for eid in claim.evidence_ids:
                    source = self.records[eid].source
                    day = source.published_on or (source.published_at.date() if source.published_at else None)
                    if day and source.url and 0 <= (self.cutoff-day).days <= 90:
                        dates.append(day)
                if not dates:
                    continue
                return Signal(
                    key="event", label="Recent development", topic="news", period=str(max(dates)),
                    fact=text, references=(claim.claim_id,), basis="interpretation", direction="context",
                    meaning="A reported event alone does not establish its effect on earnings.",
                    watch="Check the next company disclosure for quantified revenue, cost or timing effects.",
                )
            if role == "risk" and claim.risk_category:
                return Signal(
                    key="exposure", label=f"{claim.risk_category.capitalize()} exposure", topic="risk",
                    fact=text, references=(claim.claim_id,), basis="interpretation", direction="concern",
                    meaning="This is an exposure to investigate. Its likelihood and financial impact may differ.",
                    watch="Check the next risk disclosures for changes in exposure and evidence of mitigation.",
                )
        return None

    def bank_return(self) -> Signal | None:
        model = self.valuation
        if not model or model.initial_roe is None or not model.primary:
            return None
        rate = model.primary.base.rate
        if rate is None or not model.references or len(model.references) > 256:
            return None
        inputs = [p for p in self.metrics if p.metric_id in model.references
                  and p.metric in {"Annualized YTD ROE", "Common earnings", "Common equity"}]
        if not inputs or not all(self.trusted([p.evidence_id, *p.input_evidence_ids]) for p in inputs):
            return None
        day = max(p.period.end for p in inputs if p.period)
        reported = any(p.metric == "Annualized YTD ROE" and p.period.end == day and p.kind == "observed"
                       for p in inputs)
        label = "Reported annualized ROE" if reported else "Model starting ROE"
        spread = model.initial_roe - rate
        if spread < 0:
            meaning = "Returns start below the model’s equity cost. Closing the gap would require better profitability."
        elif spread > 0:
            meaning = "Returns start above the model’s equity cost. Credit losses or funding pressure could erode that spread."
        else:
            meaning = "The opening return matches the model’s equity cost, leaving no initial excess return."
        return Signal(
            key="roe", topic="profitability", label=label, period=str(day),
            fact=f"{label} was {model.initial_roe:.2%} against a modeled cost of equity of {rate:.2%}.",
            meaning=meaning, basis="model", references=tuple(model.references),
            direction="concern" if spread < 0 else "support" if spread > 0 else "context",
            watch="Compare the next reported ROE with funding costs, provisions and capital adequacy.",
        )

    def collect(self, context: AnswerContext) -> dict[str, Signal]:
        metrics = self.eligible_metrics()
        bank = self.valuation and self.valuation.primary_method == "Residual income"
        rules = INDICATORS
        if bank:
            rules = [rule for rule in rules if rule.topic not in {"cash", "debt", "liquidity"}
                     or context.targeted and rule.topic in context.topics]
        entries = [self.candidate(rule, metrics, context) for rule in rules]
        if bank:
            entries.append(self.bank_return())
        entries.extend((self.scenario(metrics), self.narrative("risk"), self.narrative("news")))
        return {entry.key: entry for entry in entries if entry}
